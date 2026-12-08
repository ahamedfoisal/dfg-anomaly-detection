import os
import hashlib
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from ae_helper import ae_scores, train_autoencoder
from omrq_evaluation import (
    EVALUATION_VERSION, PAIRWISE_NORMALIZATION, RANKING_KEYS, ranking_metrics,
)


def _array_fingerprint(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _module_fingerprint(module, parameters_only=False):
    if module is None:
        return "not_applicable"
    items = module.named_parameters() if parameters_only else module.state_dict().items()
    digest = hashlib.sha256()
    for name, tensor in items:
        digest.update(name.encode())
        digest.update(_array_fingerprint(tensor.detach().cpu().numpy()).encode())
    return digest.hexdigest()


def _stream_seed(seed, round_index, purpose):
    return int(np.random.SeedSequence([seed, round_index, purpose]).generate_state(1)[0])


def fit_rare_item_detector(
    X_train,
    alpha=1.0,
    binary_threshold=0.5,
    use_log_rarity=True,
    normalize_by_active=True,
):
    Xb = (X_train > binary_threshold).astype(np.float32)
    p = (Xb.sum(axis=0) + alpha) / (len(Xb) + 2 * alpha)
    rarity_w = -np.log(p) if use_log_rarity else 1.0 - p
    return {
        "rarity_w": rarity_w,
        "binary_threshold": binary_threshold,
        "normalize_by_active": normalize_by_active,
    }


def rare_item_scores(model, X):
    Xb = (X > model["binary_threshold"]).astype(np.float32)
    scores = Xb @ model["rarity_w"]
    if model["normalize_by_active"]:
        active_counts = Xb.sum(axis=1)
        scores = scores / np.maximum(active_counts, 1.0)
    return scores.astype(np.float64)


def _minmax(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < eps:
        return np.zeros_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo + eps)


def _cosine_bonus(X, positives, eps=1e-12):
    if positives.size == 0:
        return np.zeros(len(X), dtype=np.float64)

    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)
    Pn = positives / (np.linalg.norm(positives, axis=1, keepdims=True) + eps)
    sims = Xn @ Pn.T
    return np.maximum(sims.max(axis=1), 0.0)


def _pairwise_dist_mean(X):
    if len(X) < 2:
        return 0.0
    diffs = X[:, None, :] - X[None, :, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=2))
    iu = np.triu_indices(len(X), k=1)
    return float(dists[iu].mean())


def _torch_pairwise_dist_mean(X, eps=1e-8):
    if X.size(0) < 2:
        return torch.tensor(0.0, device=X.device)
    diffs = X[:, None, :] - X[None, :, :]
    dists = torch.sqrt(torch.sum(diffs * diffs, dim=2) + eps)
    iu = torch.triu_indices(X.size(0), X.size(0), offset=1, device=X.device)
    return dists[iu[0], iu[1]].mean()


def _binary_entropy(X, eps=1e-12):
    if len(X) == 0:
        return 0.0
    p = np.asarray(X, dtype=np.float64).mean(axis=0)
    p = np.clip(p, eps, 1.0 - eps)
    h = -p * np.log(p) - (1.0 - p) * np.log(1.0 - p)
    return float(h.mean())


@dataclass
class OracleFeedback:
    top_k_idx: np.ndarray
    revealed_X: np.ndarray
    revealed_y: np.ndarray
    confirmed_tp: np.ndarray
    missed_positive_idx: np.ndarray
    missed_positive_X: np.ndarray
    q_next: np.ndarray


class Oracle:
    """
    Mediates the asymmetric feedback in Algorithm 1.

    The defender receives exact labels only for Top-k ranked payload rows.
    The attacker receives only a compressed summary of positives missed by Top-k.
    """

    def __init__(
        self,
        processes_csv="ProcessAll.csv",
        labels_csv="clearscope_main.csv",
        id_col_proc="UUID",
        id_col_label="uuid",
        seed=42,
        max_benign=None,
    ):
        self.rng = np.random.default_rng(seed)
        procs = pd.read_csv(processes_csv)
        labels = pd.read_csv(labels_csv)

        procs["_uuid_norm"] = procs[id_col_proc].astype(str).str.lower()
        labels["_uuid_norm"] = labels[id_col_label].astype(str).str.lower()
        malicious_ids = set(labels["_uuid_norm"].tolist())
        y = procs["_uuid_norm"].isin(malicious_ids).astype(int).to_numpy()

        self.feature_cols = [c for c in procs.columns if c.startswith("X")]
        if not self.feature_cols:
            raise ValueError("No feature columns starting with 'X' found.")

        self.X = procs[self.feature_cols].astype(np.float32).to_numpy()
        self.y = y.astype(int)
        self.X_benign = self.X[self.y == 0]
        self.X_malicious = self.X[self.y == 1]
        self.max_benign = None if max_benign in (None, 0) else int(max_benign)
        if self.max_benign is not None and len(self.X_benign) > self.max_benign:
            idx = self.rng.choice(len(self.X_benign), size=self.max_benign, replace=False)
            self.X_benign = self.X_benign[idx]

        if len(self.X_malicious) == 0:
            raise ValueError("No malicious rows found from labels CSV.")

    @property
    def input_dim(self):
        return self.X.shape[1]

    def sample_background(self, batch_size):
        replace = batch_size > len(self.X_benign)
        idx = self.rng.choice(len(self.X_benign), size=batch_size, replace=replace)
        return self.X_benign[idx].copy()

    def make_payload(self, B_t, A_t):
        X_t = np.vstack([B_t, A_t]).astype(np.float32)
        y_t = np.concatenate(
            [
                np.zeros(len(B_t), dtype=int),
                np.ones(len(A_t), dtype=int),
            ]
        )
        source = np.concatenate(
            [
                np.zeros(len(B_t), dtype=int),
                np.ones(len(A_t), dtype=int),
            ]
        )
        return X_t, y_t, source

    def reveal(self, X_t, y_t, scores, k, q_prev=None, compression="mean"):
        k_eff = min(int(k), len(X_t))
        ranking = np.argsort(-scores)
        top_k_idx = ranking[:k_eff]
        revealed_X = X_t[top_k_idx]
        revealed_y = y_t[top_k_idx]
        confirmed_tp = revealed_X[revealed_y == 1]

        missed_idx = np.array([i for i in np.where(y_t == 1)[0] if i not in set(top_k_idx)])
        missed_X = X_t[missed_idx] if len(missed_idx) else np.empty((0, X_t.shape[1]), dtype=np.float32)
        q_next = self.compress_missed(missed_X, q_prev=q_prev, mode=compression)

        return OracleFeedback(
            top_k_idx=top_k_idx,
            revealed_X=revealed_X,
            revealed_y=revealed_y,
            confirmed_tp=confirmed_tp,
            missed_positive_idx=missed_idx,
            missed_positive_X=missed_X,
            q_next=q_next,
        )

    def compress_missed(self, missed_X, q_prev=None, mode="mean", mask_threshold=0.5):
        if len(missed_X) == 0:
            if q_prev is not None:
                return q_prev.copy()
            return np.zeros(self.input_dim, dtype=np.float32)

        if mode == "mean":
            return missed_X.mean(axis=0).astype(np.float32)

        if mode == "medoid":
            center = missed_X.mean(axis=0, keepdims=True)
            i = int(np.argmin(np.sum((missed_X - center) ** 2, axis=1)))
            return missed_X[i].astype(np.float32)

        if mode == "mask":
            return (missed_X.mean(axis=0) >= mask_threshold).astype(np.float32)

        raise ValueError(f"Unknown compression mode: {mode!r}")


class EnsembleDefender:
    """
    Implements Eq. (3), Eq. (4)/(6) over ensemble weights, and Eq. (5).
    """

    all_names = ("ae", "if", "ocsvm", "rid")
    available_names = all_names + ("gae",)

    def __init__(
        self,
        input_dim,
        defender="ensemble",
        ae_latent=32,
        ae_epochs=15,
        if_n_estimators=200,
        if_max_samples=2048,
        if_n_jobs=-1,
        ocsvm_nu=0.05,
        gae_hidden=128,
        gae_latent=64,
        gae_epochs=200,
        gae_learning_rate=0.05,
        gae_k_neighbors=5,
        lambda_sim=0.25,
        weight_lr=0.2,
        reg_lambda=1e-3,
        seed=42,
        device=None,
    ):
        self.input_dim = input_dim
        if defender == "ensemble":
            self.names = self.all_names
        elif defender in self.available_names:
            self.names = (defender,)
        else:
            valid = ", ".join(("ensemble",) + self.available_names)
            raise ValueError(f"Unknown defender {defender!r}. Expected one of: {valid}")
        self.defender = defender
        self.ae_latent = ae_latent
        self.ae_epochs = ae_epochs
        self.if_n_estimators = if_n_estimators
        self.if_max_samples = if_max_samples
        self.if_n_jobs = if_n_jobs
        self.ocsvm_nu = ocsvm_nu
        self.gae_hidden = gae_hidden
        self.gae_latent = gae_latent
        self.gae_epochs = gae_epochs
        self.gae_learning_rate = gae_learning_rate
        self.gae_k_neighbors = gae_k_neighbors
        self.lambda_sim = lambda_sim
        self.weight_lr = weight_lr
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.device = device
        self.weights = np.ones(len(self.names), dtype=np.float64) / len(self.names)

    def fit(self, X_benign):
        if "ae" in self.names:
            self.ae = train_autoencoder(
                X_benign.astype(np.float32),
                latent_dim=self.ae_latent,
                epochs=self.ae_epochs,
                device=self.device,
            )

        if "if" in self.names or "ocsvm" in self.names:
            self.scaler = RobustScaler(quantile_range=(25, 75))
            Xs = self.scaler.fit_transform(X_benign)

        if "if" in self.names:
            self.iso = IsolationForest(
                n_estimators=self.if_n_estimators,
                max_samples=min(self.if_max_samples, len(Xs)),
                contamination="auto",
                bootstrap=False,
                random_state=self.seed,
                n_jobs=self.if_n_jobs,
            )
            self.iso.fit(Xs)

        if "ocsvm" in self.names:
            self.ocsvm = OneClassSVM(kernel="rbf", nu=self.ocsvm_nu, gamma="scale")
            self.ocsvm.fit(Xs)

        if "rid" in self.names:
            self.rid = fit_rare_item_detector(X_benign)

        if "gae" in self.names:
            from gae_helper import GAEDefender

            self.gae = GAEDefender(
                input_dim=self.input_dim,
                hidden_dim=self.gae_hidden,
                latent_dim=self.gae_latent,
                epochs=self.gae_epochs,
                learning_rate=self.gae_learning_rate,
                k_neighbors=self.gae_k_neighbors,
                seed=self.seed,
                device=self.device,
            ).fit(X_benign)
        return self

    def component_scores(self, X):
        X = X.astype(np.float32)
        raw = {}
        if "ae" in self.names:
            raw["ae"] = ae_scores(self.ae, X, device=self.device)
        if "if" in self.names or "ocsvm" in self.names:
            Xs = self.scaler.transform(X)
        if "if" in self.names:
            raw["if"] = -self.iso.score_samples(Xs)
        if "ocsvm" in self.names:
            raw["ocsvm"] = -self.ocsvm.score_samples(Xs)
        if "rid" in self.names:
            raw["rid"] = rare_item_scores(self.rid, X)
        if "gae" in self.names:
            raw["gae"] = self.gae.score_samples(X)
        return np.column_stack([_minmax(raw[name]) for name in self.names])

    def score(self, X):
        comps = self.component_scores(X)
        return comps @ self.weights, comps

    def update_pairwise(self, revealed_components, revealed_y):
        """Learn from inspected rows on the original payload's shared scale.

        Pass component_scores(payload)[top_k_idx], never recomputed scores of
        the positive/negative subsets. Updated weights apply next round.
        """
        if len(self.names) == 1:
            return 0.0

        components = np.asarray(revealed_components, dtype=np.float64)
        labels = np.asarray(revealed_y)
        if components.shape != (len(labels), len(self.names)):
            raise ValueError("Expected one normalized component-score row per revealed label.")
        pos_c = components[labels == 1]
        neg_c = components[labels == 0]
        if len(pos_c) == 0 or len(neg_c) == 0:
            return 0.0

        grad = self.reg_lambda * self.weights
        losses = []
        for pc in pos_c:
            for nc in neg_c:
                delta = pc - nc
                margin = float(self.weights @ delta)
                losses.append(np.logaddexp(0.0, -margin))
                grad += -delta / (1.0 + np.exp(margin))

        grad /= max(len(losses), 1)
        self.weights -= self.weight_lr * grad
        self.weights = np.maximum(self.weights, 0.0)
        s = self.weights.sum()
        if s <= 0:
            self.weights[:] = 1.0 / len(self.weights)
        else:
            self.weights /= s

        return float(np.mean(losses))

    def rerank_similarity(self, X, base_scores, confirmed_tp):
        bonus = _cosine_bonus(X.astype(np.float64), confirmed_tp.astype(np.float64))
        return np.asarray(base_scores, dtype=np.float64) + self.lambda_sim * bonus


class SurrogateNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SurrogateModel:
    """
    Differentiable approximation of defender scores, Eq. (7).
    """

    def __init__(self, input_dim, hidden_dim=128, lr=1e-3, epochs=60, device=None, seed=42):
        torch.manual_seed(seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SurrogateNet(input_dim, hidden_dim=hidden_dim).to(self.device)
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, scores):
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        y_t = torch.from_numpy(scores.astype(np.float32)).to(self.device)
        opt = optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.model.train()
        last = 0.0
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self.model(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            opt.step()
            last = float(loss.detach().cpu())
        return last

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        return self.model(X_t).detach().cpu().numpy()


class CandidateAttacker:
    """
    Practical first attacker for Eq. (12).

    It samples many plausible binary candidates from real malicious marginals and
    the oracle summary q_t, then selects the lowest-objective candidates. This
    gives adaptive Red Queen behavior without needing to rewrite GAN/D3PM
    training for discrete gradients.
    """

    def __init__(
        self,
        X_malicious,
        n_candidates=256,
        p_oracle=0.45,
        mutation_rate=0.08,
        density_strength=0.75,
        lambda_evade=1.0,
        lambda_align=0.25,
        lambda_div=0.08,
        lambda_real=0.5,
        seed=42,
    ):
        self.X_malicious = X_malicious.astype(np.float32)
        self.input_dim = X_malicious.shape[1]
        self.n_candidates = n_candidates
        self.p_oracle = p_oracle
        self.mutation_rate = mutation_rate
        self.density_strength = density_strength
        self.lambda_evade = lambda_evade
        self.lambda_align = lambda_align
        self.lambda_div = lambda_div
        self.lambda_real = lambda_real
        self.rng = np.random.default_rng(seed)
        self.mal_prob = np.clip(self.X_malicious.mean(axis=0), 0.01, 0.99)
        self.target_density = float(self.X_malicious.sum(axis=1).mean())
        self.q = self.mal_prob.astype(np.float32)

    def update_summary(self, q):
        if q is not None:
            self.q = np.clip(q.astype(np.float32), 0.0, 1.0)

    def adapt(self, surrogate, q=None):
        return 0.0

    def _sample_candidates(self, q):
        n = self.n_candidates
        seeds = self.X_malicious[
            self.rng.choice(len(self.X_malicious), size=n, replace=True)
        ].copy()

        q_prob = np.clip(q, 0.0, 1.0)
        probs = (1.0 - self.p_oracle) * self.mal_prob + self.p_oracle * q_prob
        probs = np.clip(probs, 0.01, 0.99)
        sampled = (self.rng.random((n, self.input_dim)) < probs).astype(np.float32)

        use_sampled = self.rng.random((n, self.input_dim)) < self.density_strength
        X = np.where(use_sampled, sampled, seeds).astype(np.float32)

        flips = self.rng.random(X.shape) < self.mutation_rate
        X = np.where(flips, 1.0 - X, X).astype(np.float32)
        return self._repair_density(X)

    def _repair_density(self, X):
        target = max(1, int(round(self.target_density)))
        for row in X:
            active = np.flatnonzero(row > 0.5)
            inactive = np.flatnonzero(row <= 0.5)
            if len(active) > target and len(active):
                off = self.rng.choice(active, size=len(active) - target, replace=False)
                row[off] = 0.0
            elif len(active) < target and len(inactive):
                on = self.rng.choice(inactive, size=min(target - len(active), len(inactive)), replace=False)
                row[on] = 1.0
        return X

    def generate(self, n_attacks, surrogate=None, q=None):
        q_eff = self.q if q is None else np.clip(q.astype(np.float32), 0.0, 1.0)
        candidates = self._sample_candidates(q_eff)

        if surrogate is None:
            chosen = self.rng.choice(len(candidates), size=n_attacks, replace=False)
            return candidates[chosen], {
                "attacker_objective": np.nan,
                "generated_density": float(candidates[chosen].sum(axis=1).mean()),
                "unrealism": self.unrealism(candidates[chosen]),
            }

        evasion = surrogate.predict(candidates)
        align = np.mean((candidates - q_eff[None, :]) ** 2, axis=1)
        density = (candidates.sum(axis=1) - self.target_density) ** 2 / (self.input_dim ** 2)
        objective = self.lambda_evade * evasion + self.lambda_align * align + self.lambda_real * density

        selected = []
        remaining = list(np.argsort(objective))
        while remaining and len(selected) < n_attacks:
            if not selected:
                selected.append(remaining.pop(0))
                continue
            best_i = None
            best_val = np.inf
            selected_X = candidates[selected]
            for pos, idx in enumerate(remaining[: min(50, len(remaining))]):
                div = _pairwise_dist_mean(np.vstack([selected_X, candidates[idx : idx + 1]]))
                val = objective[idx] - self.lambda_div * div
                if val < best_val:
                    best_val = val
                    best_i = pos
            selected.append(remaining.pop(best_i))

        X_sel = candidates[selected]
        return X_sel.astype(np.float32), {
            "attacker_objective": float(np.mean(objective[selected])),
            "generated_density": float(X_sel.sum(axis=1).mean()),
            "unrealism": self.unrealism(X_sel),
        }

    def unrealism(self, X):
        density_penalty = ((X.sum(axis=1).mean() - self.target_density) / self.input_dim) ** 2
        p = np.clip(self.mal_prob, 1e-6, 1.0 - 1e-6)
        marginal_penalty = np.mean((X.mean(axis=0) - p) ** 2)
        return float(density_penalty + marginal_penalty)


class _GANGenerator(nn.Module):
    def __init__(self, noise_dim, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, z):
        return torch.sigmoid(self.net(z))


class GANAttacker:
    """
    Trainable generator attacker.

    Pretraining matches the 13 real malicious rows. Per-round adaptation uses
    Eq. (12)-style differentiable terms against the learned surrogate.
    """

    def __init__(
        self,
        X_malicious,
        noise_dim=32,
        hidden_dim=128,
        pretrain_epochs=200,
        adapt_epochs=40,
        lr=1e-3,
        lambda_evade=1.0,
        lambda_align=0.25,
        lambda_div=0.05,
        lambda_real=0.5,
        seed=42,
        device=None,
    ):
        torch.manual_seed(seed)
        self.X_malicious = X_malicious.astype(np.float32)
        self.input_dim = X_malicious.shape[1]
        self.noise_dim = noise_dim
        self.adapt_epochs = adapt_epochs
        self.lambda_evade = lambda_evade
        self.lambda_align = lambda_align
        self.lambda_div = lambda_div
        self.lambda_real = lambda_real
        self.rng = np.random.default_rng(seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _GANGenerator(noise_dim, self.input_dim, hidden_dim=hidden_dim).to(self.device)
        self.opt = optim.Adam(self.model.parameters(), lr=lr)
        self.mal_prob = np.clip(self.X_malicious.mean(axis=0), 0.01, 0.99).astype(np.float32)
        self.target_density = float(self.X_malicious.sum(axis=1).mean())
        self.q = self.mal_prob.copy()
        self._pretrain(pretrain_epochs)

    def _noise(self, n):
        return torch.randn(n, self.noise_dim, device=self.device)

    def _pretrain(self, epochs):
        if epochs <= 0:
            return
        X = torch.from_numpy(self.X_malicious).float().to(self.device)
        bce = nn.BCELoss()
        self.model.train()
        for _ in range(epochs):
            idx = torch.randint(0, X.size(0), (max(16, X.size(0)),), device=self.device)
            target = X[idx]
            probs = self.model(self._noise(target.size(0)))
            loss = bce(probs, target)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def update_summary(self, q):
        if q is not None:
            self.q = np.clip(q.astype(np.float32), 0.0, 1.0)

    def _soft_objective(self, probs, surrogate, q):
        q_t = torch.from_numpy(q.astype(np.float32)).to(self.device).unsqueeze(0)
        mal_p = torch.from_numpy(self.mal_prob).to(self.device).unsqueeze(0)
        evasion = surrogate.model(probs).mean()
        align = torch.mean((probs - q_t) ** 2)
        density = torch.mean(((probs.sum(dim=1) - self.target_density) / self.input_dim) ** 2)
        marginal = torch.mean((probs.mean(dim=0, keepdim=True) - mal_p) ** 2)
        diversity = _torch_pairwise_dist_mean(probs)
        return (
            self.lambda_evade * evasion
            + self.lambda_align * align
            + self.lambda_real * (density + marginal)
            - self.lambda_div * diversity
        )

    def adapt(self, surrogate, q=None):
        q_eff = self.q if q is None else np.clip(q.astype(np.float32), 0.0, 1.0)
        surrogate.model.eval()
        self.model.train()
        last = 0.0
        for _ in range(self.adapt_epochs):
            probs = self.model(self._noise(64))
            loss = self._soft_objective(probs, surrogate, q_eff)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            last = float(loss.detach().cpu())
        return last

    def _binarize(self, probs):
        X = np.zeros_like(probs, dtype=np.float32)
        target = max(1, min(self.input_dim, int(round(self.target_density))))
        for i, row in enumerate(probs):
            top = np.argpartition(-row, target - 1)[:target]
            X[i, top] = 1.0
        return X

    def generate(self, n_attacks, surrogate=None, q=None):
        self.model.eval()
        with torch.no_grad():
            probs = self.model(self._noise(n_attacks)).detach().cpu().numpy()
        X = self._binarize(probs)
        return X, {
            "attacker_objective": np.nan,
            "generated_density": float(X.sum(axis=1).mean()),
            "unrealism": self.unrealism(X),
        }

    def unrealism(self, X):
        density_penalty = ((X.sum(axis=1).mean() - self.target_density) / self.input_dim) ** 2
        marginal_penalty = np.mean((X.mean(axis=0) - self.mal_prob) ** 2)
        return float(density_penalty + marginal_penalty)


class _DiffusionDenoiser(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, time_dim=32):
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def _time_embedding(self, t):
        half = self.time_dim // 2
        freqs = torch.exp(
            -np.log(10000) * torch.arange(0, half, device=t.device).float() / max(half, 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.time_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, x_t, t):
        return torch.sigmoid(self.net(torch.cat([x_t, self._time_embedding(t)], dim=1)))


class DiffusionAttacker:
    """
    Lightweight D3PM-style attacker.

    It pretrains a denoiser on corrupted malicious rows. During Red Queen rounds
    it adapts the denoised soft x0 prediction using the same Eq. (12)-style
    surrogate/alignment/diversity/plausibility objective.
    """

    def __init__(
        self,
        X_malicious,
        hidden_dim=128,
        diffusion_steps=50,
        pretrain_epochs=200,
        adapt_epochs=40,
        lr=1e-3,
        beta_start=1e-4,
        beta_end=2e-2,
        lambda_evade=1.0,
        lambda_align=0.25,
        lambda_div=0.05,
        lambda_real=0.5,
        seed=42,
        device=None,
    ):
        torch.manual_seed(seed)
        self.X_malicious = X_malicious.astype(np.float32)
        self.input_dim = X_malicious.shape[1]
        self.T = diffusion_steps
        self.adapt_epochs = adapt_epochs
        self.lambda_evade = lambda_evade
        self.lambda_align = lambda_align
        self.lambda_div = lambda_div
        self.lambda_real = lambda_real
        self.rng = np.random.default_rng(seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _DiffusionDenoiser(self.input_dim, hidden_dim=hidden_dim).to(self.device)
        self.opt = optim.Adam(self.model.parameters(), lr=lr)
        self.mal_prob = np.clip(self.X_malicious.mean(axis=0), 0.01, 0.99).astype(np.float32)
        self.target_density = float(self.X_malicious.sum(axis=1).mean())
        self.q = self.mal_prob.copy()
        self.betas = torch.linspace(beta_start, beta_end, diffusion_steps, device=self.device)
        gamma = torch.exp(torch.cumsum(torch.log(1.0 - self.betas), dim=0))
        self.gamma_full = torch.cat([torch.ones(1, device=self.device), gamma], dim=0)
        self.p_stat = torch.from_numpy(self.mal_prob).float().to(self.device)
        self._pretrain(pretrain_epochs)

    def _q_sample(self, x0, t):
        g = self.gamma_full[t].unsqueeze(1)
        p = g * x0 + (1.0 - g) * self.p_stat.unsqueeze(0)
        return (torch.rand_like(p) < p).float()

    def _prior_noise(self, n):
        p = self.p_stat.unsqueeze(0).expand(n, -1)
        return (torch.rand_like(p) < p).float()

    def _pretrain(self, epochs):
        if epochs <= 0:
            return
        X = torch.from_numpy(self.X_malicious).float().to(self.device)
        self.model.train()
        for _ in range(epochs):
            idx = torch.randint(0, X.size(0), (max(16, X.size(0)),), device=self.device)
            x0 = X[idx]
            t = torch.randint(1, self.T + 1, (x0.size(0),), device=self.device)
            x_t = self._q_sample(x0, t)
            pred = self.model(x_t, t)
            recon = nn.functional.binary_cross_entropy(pred, x0)
            density = ((pred.sum(dim=1).mean() - self.target_density) / self.input_dim) ** 2
            loss = recon + 0.5 * density
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def update_summary(self, q):
        if q is not None:
            self.q = np.clip(q.astype(np.float32), 0.0, 1.0)

    def _soft_sample(self, n):
        x_t = self._prior_noise(n)
        t = torch.full((n,), self.T, device=self.device, dtype=torch.long)
        return self.model(x_t, t)

    def _soft_objective(self, probs, surrogate, q):
        q_t = torch.from_numpy(q.astype(np.float32)).to(self.device).unsqueeze(0)
        mal_p = torch.from_numpy(self.mal_prob).to(self.device).unsqueeze(0)
        evasion = surrogate.model(probs).mean()
        align = torch.mean((probs - q_t) ** 2)
        density = torch.mean(((probs.sum(dim=1) - self.target_density) / self.input_dim) ** 2)
        marginal = torch.mean((probs.mean(dim=0, keepdim=True) - mal_p) ** 2)
        diversity = _torch_pairwise_dist_mean(probs)
        return (
            self.lambda_evade * evasion
            + self.lambda_align * align
            + self.lambda_real * (density + marginal)
            - self.lambda_div * diversity
        )

    def adapt(self, surrogate, q=None):
        q_eff = self.q if q is None else np.clip(q.astype(np.float32), 0.0, 1.0)
        surrogate.model.eval()
        self.model.train()
        last = 0.0
        for _ in range(self.adapt_epochs):
            probs = self._soft_sample(64)
            loss = self._soft_objective(probs, surrogate, q_eff)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            last = float(loss.detach().cpu())
        return last

    def _binarize(self, probs):
        X = np.zeros_like(probs, dtype=np.float32)
        target = max(1, min(self.input_dim, int(round(self.target_density))))
        for i, row in enumerate(probs):
            top = np.argpartition(-row, target - 1)[:target]
            X[i, top] = 1.0
        return X

    def generate(self, n_attacks, surrogate=None, q=None):
        self.model.eval()
        with torch.no_grad():
            probs = self._soft_sample(n_attacks).detach().cpu().numpy()
        X = self._binarize(probs)
        return X, {
            "attacker_objective": np.nan,
            "generated_density": float(X.sum(axis=1).mean()),
            "unrealism": self.unrealism(X),
        }

    def unrealism(self, X):
        density_penalty = ((X.sum(axis=1).mean() - self.target_density) / self.input_dim) ** 2
        marginal_penalty = np.mean((X.mean(axis=0) - self.mal_prob) ** 2)
        return float(density_penalty + marginal_penalty)


def build_attacker(
    attacker,
    X_malicious,
    seed=42,
    neural_pretrain_epochs=200,
    neural_adapt_epochs=40,
    lambda_real=0.5,
    device=None,
):
    if attacker == "candidate":
        return CandidateAttacker(X_malicious, seed=seed, lambda_real=lambda_real)
    if attacker == "gan":
        return GANAttacker(
            X_malicious,
            pretrain_epochs=neural_pretrain_epochs,
            adapt_epochs=neural_adapt_epochs,
            lambda_real=lambda_real,
            seed=seed,
            device=device,
        )
    if attacker == "diffusion":
        return DiffusionAttacker(
            X_malicious,
            pretrain_epochs=neural_pretrain_epochs,
            adapt_epochs=neural_adapt_epochs,
            lambda_real=lambda_real,
            seed=seed,
            device=device,
        )
    raise ValueError("attacker must be one of: candidate, gan, diffusion")


def _round_metrics(
    y_t,
    source,
    scores,
    k,
    attacker_info,
    defender_loss,
    surrogate_loss,
    weights,
    defender_names,
):
    unrealism = float(attacker_info.get("unrealism", 0.0))
    row = {
        "k": min(int(k), len(y_t)),
        "payload_size": int(len(y_t)),
        "total_positives": int(y_t.sum()),
        "total_generated_attacks": int(((y_t == 1) & (source == 1)).sum()),
        **ranking_metrics(y_t, source, scores, k, unrealism),
        "defender_pairwise_loss": float(defender_loss),
        "surrogate_loss": float(surrogate_loss),
        "generated_density": float(attacker_info.get("generated_density", np.nan)),
        "attacker_objective": float(attacker_info.get("attacker_objective", np.nan)),
        "unrealism": unrealism,
    }
    for name, w in zip(defender_names, weights):
        row[f"w_{name}"] = float(w)
    return row


def run_omrq(
    T=25,
    k=20,
    batch_size=512,
    n_attacks=13,
    output_dir="omrq_results",
    processes_csv="ProcessAll.csv",
    labels_csv="clearscope_main.csv",
    compression="mean",
    defender="ensemble",
    attacker="candidate",
    seed=42,
    ae_epochs=15,
    surrogate_epochs=60,
    neural_pretrain_epochs=200,
    neural_adapt_epochs=40,
    gae_hidden=128,
    gae_latent=64,
    gae_epochs=200,
    gae_learning_rate=0.05,
    gae_k_neighbors=5,
    lambda_sim=0.25,
    lambda_real=0.5,
    max_benign=None,
    save_round_payloads=True,
    adapt_attacker=True,
    adapt_defender=True,
    paired_random_streams=False,
    record_adaptation_diagnostics=False,
    payload_compression=None,
    if_n_jobs=-1,
):
    """
    Run Algorithm 1 over the local binary process-action dataset.

    Returns original-inspection and post-feedback ranking metrics. Unprefixed
    metric columns remain aliases of the post-feedback values. There is one
    oracle query per round; updated ensemble weights apply to the next round.
    """

    if min(T, k, batch_size, n_attacks) < 1:
        raise ValueError("Rounds, budget, background size, and attack count must be positive.")
    if payload_compression not in (None, "gzip"):
        raise ValueError("Payload compression must be None or 'gzip'.")
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(output_dir)
    if (out_dir / "round_metrics.csv").exists():
        raise FileExistsError(f"Results already exist in {out_dir}; choose a fresh output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_dir = out_dir / "payloads"
    if save_round_payloads:
        payload_dir.mkdir(parents=True, exist_ok=True)

    oracle = Oracle(
        processes_csv=processes_csv,
        labels_csv=labels_csv,
        seed=seed,
        max_benign=max_benign,
    )
    ae_latent = max(2, min(32, oracle.input_dim // 2))
    defender = EnsembleDefender(
        input_dim=oracle.input_dim,
        defender=defender,
        ae_latent=ae_latent,
        ae_epochs=ae_epochs,
        gae_hidden=gae_hidden,
        gae_latent=gae_latent,
        gae_epochs=gae_epochs,
        gae_learning_rate=gae_learning_rate,
        gae_k_neighbors=gae_k_neighbors,
        lambda_sim=lambda_sim,
        if_n_jobs=if_n_jobs,
        seed=seed,
    ).fit(oracle.X_benign)
    attacker_model = build_attacker(
        attacker,
        oracle.X_malicious,
        seed=seed,
        neural_pretrain_epochs=neural_pretrain_epochs,
        neural_adapt_epochs=neural_adapt_epochs,
        lambda_real=lambda_real,
    )
    surrogate = SurrogateModel(oracle.input_dim, epochs=surrogate_epochs, seed=seed)

    q = np.zeros(oracle.input_dim, dtype=np.float32)
    metrics = []
    weight_rows = []
    surrogate_ready = False
    generator_module = getattr(attacker_model, "model", None)
    initial_generator_parameters = _module_fingerprint(generator_module, parameters_only=True) if record_adaptation_diagnostics else None
    initial_generator_state = _module_fingerprint(generator_module) if record_adaptation_diagnostics else None

    for t in range(1, T + 1):
        B_t = oracle.sample_background(batch_size)
        if record_adaptation_diagnostics:
            parameter_hash_before = _module_fingerprint(generator_module, parameters_only=True)
            state_hash_before = _module_fingerprint(generator_module)
        generation_seed = _stream_seed(seed, t, 1) if paired_random_streams else None
        generation_rng = torch.random.fork_rng() if paired_random_streams else nullcontext()
        with generation_rng:
            if paired_random_streams:
                torch.manual_seed(generation_seed)
                # Candidate sampling has its own NumPy generator. Reset each
                # round so control-dependent selection cannot shift later draws.
                attacker_model.rng = np.random.default_rng(generation_seed)
            A_t, attacker_info = attacker_model.generate(
                n_attacks=n_attacks,
                surrogate=surrogate if surrogate_ready and adapt_attacker else None,
                q=q,
            )
        X_t, y_t, source = oracle.make_payload(B_t, A_t)

        scoring_weights = defender.weights.copy()
        base_scores, components = defender.score(X_t)
        feedback = oracle.reveal(X_t, y_t, base_scores, k=k, q_prev=q, compression=compression)
        inspection = ranking_metrics(
            y_t, source, base_scores, k, float(attacker_info.get("unrealism", 0.0))
        )
        assert inspection["top_k_tp"] == len(feedback.confirmed_tp)
        defender_loss = (
            defender.update_pairwise(components[feedback.top_k_idx], feedback.revealed_y)
            if adapt_defender else 0.0
        )
        # Preserve round timing: these are the scores used for inspection;
        # the weight update changes next round, not this round's base ranking.
        reranked_scores = defender.rerank_similarity(X_t, base_scores, feedback.confirmed_tp)

        surrogate_loss = surrogate.fit(X_t, reranked_scores)
        surrogate_ready = True

        q_used = q.copy()
        attacker_adapt_loss = 0.0
        if adapt_attacker:
            q = feedback.q_next
            attacker_model.update_summary(q)
            adaptation_rng = torch.random.fork_rng() if paired_random_streams else nullcontext()
            with adaptation_rng:
                if paired_random_streams:
                    torch.manual_seed(_stream_seed(seed, t, 2))
                attacker_adapt_loss = attacker_model.adapt(surrogate, q=q)

        row = _round_metrics(
            y_t=y_t,
            source=source,
            scores=reranked_scores,
            k=k,
            attacker_info=attacker_info,
            defender_loss=defender_loss,
            surrogate_loss=surrogate_loss,
            weights=defender.weights,
            defender_names=defender.names,
        )
        row["round"] = t
        row["missed_positives"] = int(len(feedback.missed_positive_X))
        row["confirmed_tp_feedback"] = int(len(feedback.confirmed_tp))
        for key in RANKING_KEYS:
            row[f"inspection_{key}"] = inspection[key]
            row[f"post_feedback_{key}"] = row[key]
        row.update({f"scoring_w_{name}": float(w) for name, w in zip(defender.names, scoring_weights)})
        row["attack_entropy"] = _binary_entropy(A_t)
        row["attacker_adapt_loss"] = float(attacker_adapt_loss)
        row["attacker_adaptation_enabled"] = bool(adapt_attacker)
        row["defender_weight_update_applied"] = bool(
            adapt_defender and len(defender.names) > 1
            and np.any(feedback.revealed_y == 1) and np.any(feedback.revealed_y == 0)
        )
        if record_adaptation_diagnostics:
            row.update({
                "background_sha256": _array_fingerprint(B_t),
                "generated_sha256": _array_fingerprint(A_t),
                "inspection_scores_sha256": _array_fingerprint(base_scores),
                "generator_summary_used_sha256": _array_fingerprint(q_used),
                "generator_parameter_hash_before": parameter_hash_before,
                "generator_parameter_hash_after": _module_fingerprint(generator_module, parameters_only=True),
                "generator_state_hash_before": state_hash_before,
                "generator_state_hash_after": _module_fingerprint(generator_module),
            })
        metrics.append(row)

        weight_row = {"round": t}
        weight_row.update({f"scoring_w_{name}": float(w) for name, w in zip(defender.names, scoring_weights)})
        weight_row.update({f"w_{name}": float(w) for name, w in zip(defender.names, defender.weights)})
        weight_rows.append(weight_row)

        if save_round_payloads:
            payload = pd.DataFrame(X_t, columns=oracle.feature_cols)
            payload["label"] = y_t
            payload["source_generated"] = source
            payload["base_score"] = base_scores
            payload["post_feedback_score"] = reranked_scores
            payload["inspected"] = False
            payload.loc[feedback.top_k_idx, "inspected"] = True
            for i, name in enumerate(defender.names):
                payload[f"component_score_{name}"] = components[:, i]
            # Compatibility alias; explicit score columns identify the stages.
            payload["score"] = reranked_scores
            extension = ".csv.gz" if payload_compression == "gzip" else ".csv"
            payload.to_csv(payload_dir / f"round_{t:03d}{extension}", index=False)

    metrics_df = pd.DataFrame(metrics)
    cols = ["round"] + [c for c in metrics_df.columns if c != "round"]
    metrics_df = metrics_df[cols]
    metrics_df.to_csv(out_dir / "round_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out_dir / "defender_weights.csv", index=False)

    config = {
        "evaluation_version": EVALUATION_VERSION,
        "pairwise_normalization": PAIRWISE_NORMALIZATION,
        "weight_update_applies_to": "next_round",
        "weight_columns": "scoring_w_*: current payload; w_*: after update, used next round",
        "oracle_queries_per_round": 1,
        "legacy_metric_columns": "post_feedback_aliases",
        "processes_csv": str(processes_csv),
        "labels_csv": str(labels_csv),
        "save_round_payloads": bool(save_round_payloads),
        "torch_num_threads": torch.get_num_threads(),
        "adapt_attacker": bool(adapt_attacker),
        "adapt_defender": bool(adapt_defender),
        "paired_random_streams": bool(paired_random_streams),
        "record_adaptation_diagnostics": bool(record_adaptation_diagnostics),
        "initial_generator_parameter_hash": initial_generator_parameters,
        "initial_generator_state_hash": initial_generator_state,
        "payload_compression": payload_compression,
        "if_n_jobs": if_n_jobs,
        "T": T,
        "k": k,
        "batch_size": batch_size,
        "n_attacks": n_attacks,
        "compression": compression,
        "defender": defender.defender,
        "attacker": attacker,
        "seed": seed,
        "ae_epochs": ae_epochs,
        "surrogate_epochs": surrogate_epochs,
        "neural_pretrain_epochs": neural_pretrain_epochs,
        "neural_adapt_epochs": neural_adapt_epochs,
        "gae_hidden": gae_hidden,
        "gae_latent": gae_latent,
        "gae_epochs": gae_epochs,
        "gae_learning_rate": gae_learning_rate,
        "gae_k_neighbors": gae_k_neighbors,
        "lambda_sim": lambda_sim,
        "lambda_real": lambda_real,
        "max_benign": None if max_benign in (None, 0) else int(max_benign),
        "n_features": oracle.input_dim,
        "n_real_malicious": int(len(oracle.X_malicious)),
        "n_real_benign": int(len(oracle.X_benign)),
    }
    pd.Series(config).to_json(out_dir / "config.json", indent=2)
    return metrics_df


if __name__ == "__main__":
    df = run_omrq(T=5, k=20, batch_size=256, ae_epochs=5, surrogate_epochs=20)
    print(df.tail().to_string(index=False))
