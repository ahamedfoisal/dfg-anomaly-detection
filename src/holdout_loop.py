"""OMRQ loop with a held-out real-anomaly evaluation (study v2-holdout).

Question: does the adversarial loop, trained only on *generated* attacks, help a
defender rank *real, unseen* anomalies?

Before anything is fitted, each (dataset, seed) is split once:
  * real positives are split by unique feature vector (so no held-out positive has
    an identical twin in the training positives): about half initialise the
    generators (the only real positives the loop ever sees), the rest are held out;
  * a benign evaluation set (20% of benign rows, at most 5,000) is held out from
    detector fitting and from the round backgrounds.
The loop itself is the standard OMRQ round (imported unchanged from omrq_loop.py);
nothing about the held-out rows ever reaches the oracle, the generator, the
surrogate or the weight update.

After fitting (round 0) and after every round, the current defender scores the
held-out set (held-out benign + held-out real positives) at two stages:
  base      current ensemble weights, no feedback;
  feedback  base + lambda_sim * cosine similarity to the bank of all generated
            attacks confirmed by the oracle so far (an analyst's case library).
Metrics: ROC-AUC, average precision (depends on the held-out prevalence, which is
recorded), R-precision (share of real anomalies in the top n_pos), recall at the
loop's inspection fraction (k / payload size, capped by k_eval / n_pos), and the number of held-out benign rows ranked above each real
anomaly ("benign before anomaly", ties counted as half).
"""
import math
from contextlib import nullcontext
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from omrq_evaluation import EVALUATION_VERSION, PAIRWISE_NORMALIZATION, RANKING_KEYS, ranking_metrics
from omrq_loop import (
    EnsembleDefender, Oracle, SurrogateModel, _array_fingerprint, _binary_entropy, _cosine_bonus,
    _module_fingerprint, _round_metrics, _stream_seed, build_attacker,
)

HOLDOUT_VERSION = "heldout_real_v1"
HELDOUT_KEYS = ("auc", "ap", "r_precision", "recall_at_budget", "mean_benign_before", "median_benign_before",
                "frac_pos_in_top_1pct")


def _rows_key(X):
    return [r.tobytes() for r in np.ascontiguousarray(X, dtype=np.float32)]


def split_holdout(X_benign_all, X_mal_all, seed, pos_frac=0.5, eval_benign_frac=0.2,
                  eval_benign_cap=5000, max_eval_pos=500, max_benign=None):
    """Seeded split, identical for every condition of a seed. Returns arrays and a report."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7777]))
    uniq, inverse = np.unique(X_mal_all, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    n_u = len(uniq)
    if n_u < 2:
        raise ValueError("Need at least two distinct positive vectors for a held-out split.")
    n_hold = min(n_u - 1, max(1, int(round(pos_frac * n_u))))
    hold_groups = rng.permutation(n_u)[:n_hold]
    hold_mask = np.isin(inverse, hold_groups)
    X_pos_train, X_pos_hold = X_mal_all[~hold_mask], X_mal_all[hold_mask]
    if len(X_pos_hold) > max_eval_pos:
        X_pos_hold = X_pos_hold[rng.choice(len(X_pos_hold), size=max_eval_pos, replace=False)]

    nb = len(X_benign_all)
    n_eval = min(int(eval_benign_cap), int(round(eval_benign_frac * nb)))
    perm = rng.permutation(nb)
    X_ben_eval, train_idx = X_benign_all[perm[:n_eval]], perm[n_eval:]
    if max_benign and len(train_idx) > int(max_benign):
        train_idx = train_idx[: int(max_benign)]
    X_ben_train = X_benign_all[train_idx]

    benign_keys = set(_rows_key(X_benign_all))
    report = {
        "unique_positive_vectors": int(n_u), "heldout_unique_vectors": int(n_hold),
        "train_positives": int(len(X_pos_train)), "heldout_positives": int(len(X_pos_hold)),
        "train_benign": int(len(X_ben_train)), "eval_benign": int(len(X_ben_eval)),
        "eval_prevalence": float(len(X_pos_hold) / (len(X_pos_hold) + len(X_ben_eval))),
        "heldout_positives_identical_to_some_benign": int(sum(k in benign_keys for k in _rows_key(X_pos_hold))),
        "heldout_positives_identical_to_train_positive": int(len(set(_rows_key(X_pos_hold)) & set(_rows_key(X_pos_train)))),
        "split_sha256": _array_fingerprint(np.concatenate([X_pos_hold.sum(0), X_ben_eval.sum(0), X_pos_train.sum(0)])),
    }
    return X_pos_train, X_pos_hold, X_ben_train, X_ben_eval, report


def heldout_metrics(y, scores, inspect_fraction):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    k = max(1, math.ceil(inspect_fraction * len(y)))
    top = np.argsort(-scores)[:k]
    b = np.sort(scores[y == 0])
    pos = scores[y == 1]
    right, left = np.searchsorted(b, pos, side="right"), np.searchsorted(b, pos, side="left")
    before = (len(b) - right) + 0.5 * (right - left)
    k1 = max(1, math.ceil(0.01 * len(y)))
    return {
        "auc": float(roc_auc_score(y, scores)), "ap": float(average_precision_score(y, scores)),
        "recall_at_budget": float(y[top].sum() / y.sum()), "k_eval": int(k),
        "r_precision": float(y[np.argsort(-scores)[: int(y.sum())]].mean()),
        "mean_benign_before": float(before.mean()), "median_benign_before": float(np.median(before)),
        "frac_pos_in_top_1pct": float(y[np.argsort(-scores)[:k1]].sum() / y.sum()),
    }


def run_omrq_holdout(
    T=30, k=9, batch_size=512, n_attacks=13, output_dir="omrq_holdout",
    processes_csv="ProcessAll.csv", labels_csv="clearscope_main.csv", compression="mean",
    defender="ensemble", attacker="candidate", seed=42, ae_epochs=50, surrogate_epochs=40,
    neural_pretrain_epochs=200, neural_adapt_epochs=40, lambda_sim=0.25, lambda_real=0.5,
    max_benign=None, save_round_payloads=True, adapt_attacker=True, adapt_defender=True,
    paired_random_streams=True, record_adaptation_diagnostics=True, payload_compression="gzip",
    if_n_jobs=1, holdout_pos_frac=0.5, eval_benign_frac=0.2, eval_benign_cap=5000, max_eval_pos=500,
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    if (out_dir / "round_metrics.csv").exists():
        raise FileExistsError(f"Results already exist in {out_dir}; choose a fresh output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_dir = out_dir / "payloads"
    if save_round_payloads:
        payload_dir.mkdir(parents=True, exist_ok=True)

    oracle = Oracle(processes_csv=processes_csv, labels_csv=labels_csv, seed=seed, max_benign=None)
    X_pos_train, X_pos_hold, X_ben_train, X_ben_eval, split = split_holdout(
        oracle.X_benign, oracle.X_malicious, seed, holdout_pos_frac, eval_benign_frac,
        eval_benign_cap, max_eval_pos, max_benign)
    oracle.X_benign, oracle.X_malicious = X_ben_train, X_pos_train   # the loop never sees the held-out rows
    X_eval = np.vstack([X_ben_eval, X_pos_hold]).astype(np.float32)
    y_eval = np.concatenate([np.zeros(len(X_ben_eval), int), np.ones(len(X_pos_hold), int)])
    inspect_fraction = k / (batch_size + n_attacks)

    ae_latent = max(2, min(32, oracle.input_dim // 2))
    dfd = EnsembleDefender(input_dim=oracle.input_dim, defender=defender, ae_latent=ae_latent,
                           ae_epochs=ae_epochs, lambda_sim=lambda_sim, if_n_jobs=if_n_jobs, seed=seed).fit(oracle.X_benign)
    attacker_model = build_attacker(attacker, oracle.X_malicious, seed=seed, neural_pretrain_epochs=neural_pretrain_epochs,
                                    neural_adapt_epochs=neural_adapt_epochs, lambda_real=lambda_real)
    surrogate = SurrogateModel(oracle.input_dim, epochs=surrogate_epochs, seed=seed)
    generator_module = getattr(attacker_model, "model", None)
    init_param = _module_fingerprint(generator_module, parameters_only=True)
    init_state = _module_fingerprint(generator_module)

    bank = np.empty((0, oracle.input_dim), dtype=np.float32)
    heldout_rows, saved_scores = [], {}

    def evaluate(t):
        base, _ = dfd.score(X_eval)
        fb = dfd.rerank_similarity(X_eval, base, bank)
        for stage, s in (("base", base), ("feedback", fb)):
            heldout_rows.append({"round": t, "stage": stage, "bank_size": int(len(bank)),
                                 **{f"w_{n}": float(w) for n, w in zip(dfd.names, dfd.weights)},
                                 **heldout_metrics(y_eval, s, inspect_fraction)})
        if t in (0, T):
            saved_scores[f"base_r{t}"], saved_scores[f"feedback_r{t}"] = base, fb

    evaluate(0)
    q = np.zeros(oracle.input_dim, dtype=np.float32)
    metrics, surrogate_ready = [], False
    for t in range(1, T + 1):
        B_t = oracle.sample_background(batch_size)
        p_before, s_before = _module_fingerprint(generator_module, parameters_only=True), _module_fingerprint(generator_module)
        gen_seed = _stream_seed(seed, t, 1)
        with (torch.random.fork_rng() if paired_random_streams else nullcontext()):
            if paired_random_streams:
                torch.manual_seed(gen_seed)
                attacker_model.rng = np.random.default_rng(gen_seed)
            A_t, info = attacker_model.generate(n_attacks=n_attacks,
                                                surrogate=surrogate if surrogate_ready and adapt_attacker else None, q=q)
        X_t, y_t, source = oracle.make_payload(B_t, A_t)
        scoring_weights = dfd.weights.copy()
        base_scores, components = dfd.score(X_t)
        feedback = oracle.reveal(X_t, y_t, base_scores, k=k, q_prev=q, compression=compression)
        inspection = ranking_metrics(y_t, source, base_scores, k, float(info.get("unrealism", 0.0)))
        d_loss = dfd.update_pairwise(components[feedback.top_k_idx], feedback.revealed_y) if adapt_defender else 0.0
        reranked = dfd.rerank_similarity(X_t, base_scores, feedback.confirmed_tp)
        s_loss = surrogate.fit(X_t, reranked)
        surrogate_ready = True
        q_used = q.copy()
        a_loss = 0.0
        if adapt_attacker:
            q = feedback.q_next
            attacker_model.update_summary(q)
            with (torch.random.fork_rng() if paired_random_streams else nullcontext()):
                if paired_random_streams:
                    torch.manual_seed(_stream_seed(seed, t, 2))
                a_loss = attacker_model.adapt(surrogate, q=q)
        if len(feedback.confirmed_tp):
            bank = np.vstack([bank, feedback.confirmed_tp.astype(np.float32)])

        row = _round_metrics(y_t=y_t, source=source, scores=reranked, k=k, attacker_info=info, defender_loss=d_loss,
                             surrogate_loss=s_loss, weights=dfd.weights, defender_names=dfd.names)
        row["round"] = t
        row["confirmed_tp_feedback"] = int(len(feedback.confirmed_tp))
        for key in RANKING_KEYS:
            row[f"inspection_{key}"] = inspection[key]
            row[f"post_feedback_{key}"] = row[key]
        row.update({f"scoring_w_{n}": float(w) for n, w in zip(dfd.names, scoring_weights)})
        row.update({
            "attack_entropy": _binary_entropy(A_t), "attacker_adapt_loss": float(a_loss),
            "attacker_adaptation_enabled": bool(adapt_attacker),
            "defender_weight_update_applied": bool(adapt_defender and len(dfd.names) > 1
                                                   and np.any(feedback.revealed_y == 1) and np.any(feedback.revealed_y == 0)),
            "background_sha256": _array_fingerprint(B_t), "generated_sha256": _array_fingerprint(A_t),
            "inspection_scores_sha256": _array_fingerprint(base_scores),
            "generator_summary_used_sha256": _array_fingerprint(q_used),
            "generator_parameter_hash_before": p_before,
            "generator_parameter_hash_after": _module_fingerprint(generator_module, parameters_only=True),
            "generator_state_hash_before": s_before, "generator_state_hash_after": _module_fingerprint(generator_module),
        })
        metrics.append(row)
        evaluate(t)
        if save_round_payloads:
            payload = pd.DataFrame(X_t, columns=oracle.feature_cols)
            payload["label"], payload["source_generated"] = y_t, source
            payload["base_score"], payload["post_feedback_score"] = base_scores, reranked
            payload["inspected"] = False
            payload.loc[feedback.top_k_idx, "inspected"] = True
            for i, n in enumerate(dfd.names):
                payload[f"component_score_{n}"] = components[:, i]
            payload.to_csv(payload_dir / f"round_{t:03d}.csv.gz", index=False)

    df = pd.DataFrame(metrics)
    df = df[["round"] + [c for c in df.columns if c != "round"]]
    df.to_csv(out_dir / "round_metrics.csv", index=False)
    pd.DataFrame(heldout_rows).to_csv(out_dir / "heldout_metrics.csv", index=False)
    pd.DataFrame({"label": y_eval, **saved_scores}).to_csv(out_dir / "heldout_scores.csv.gz", index=False)
    requested = dict(T=T, k=k, batch_size=batch_size, n_attacks=n_attacks, processes_csv=str(processes_csv),
                     labels_csv=str(labels_csv), compression=compression, defender=defender, attacker=attacker, seed=seed,
                     ae_epochs=ae_epochs, surrogate_epochs=surrogate_epochs, neural_pretrain_epochs=neural_pretrain_epochs,
                     neural_adapt_epochs=neural_adapt_epochs, lambda_sim=lambda_sim, lambda_real=lambda_real,
                     max_benign=max_benign, save_round_payloads=save_round_payloads, adapt_attacker=adapt_attacker,
                     adapt_defender=adapt_defender, paired_random_streams=paired_random_streams,
                     record_adaptation_diagnostics=record_adaptation_diagnostics, payload_compression=payload_compression,
                     if_n_jobs=if_n_jobs, holdout_pos_frac=holdout_pos_frac, eval_benign_frac=eval_benign_frac,
                     eval_benign_cap=eval_benign_cap, max_eval_pos=max_eval_pos)
    config = dict(requested, holdout_version=HOLDOUT_VERSION, evaluation_version=EVALUATION_VERSION,
                  pairwise_normalization=PAIRWISE_NORMALIZATION, oracle_queries_per_round=1,
                  initial_generator_parameter_hash=init_param, initial_generator_state_hash=init_state,
                  n_features=oracle.input_dim, split=split, inspect_fraction=inspect_fraction)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    return df
