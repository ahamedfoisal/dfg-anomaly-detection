"""Stage-explicit OMRQ metrics and recovery of historical inspection counts.

Unprefixed historical ranking columns describe the post-feedback ranking. They
remain compatibility aliases; new reports should use the explicit prefixes.
"""

import numpy as np
from sklearn.metrics import ndcg_score


EVALUATION_VERSION = "inspection_post_feedback_v2"
PAIRWISE_NORMALIZATION = "payload_shared_minmax"
RANKING_KEYS = (
    "top_k_tp", "top_k_fp", "caught_generated_at_k", "fn_at_k",
    "fn_rate_at_k", "recall_at_k", "fpr_at_k", "ndcg_at_k",
    "defender_utility", "attacker_utility",
)


def ranking_metrics(y, source, scores, k, unrealism=0.0):
    """Evaluate a ranking offline; this function never requests oracle labels.

Top-k counts follow the oracle's NumPy argsort ordering. As in historical runs,
nDCG uses sklearn's averaged-tie convention. Recall/escape concern generated
positives; the other positives, if present, still contribute to top-k TP/nDCG.
"""
    y = np.asarray(y, dtype=int)
    source = np.asarray(source, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or source.shape != y.shape or scores.shape != y.shape:
        raise ValueError("Labels, source flags, and scores must be matching vectors.")
    if not len(y) or k < 1 or not np.isfinite(scores).all():
        raise ValueError("A nonempty payload, positive budget, and finite scores are required.")
    k_eff = min(int(k), len(y))
    top = np.argsort(-scores)[:k_eff]
    tp = int(y[top].sum())
    fp = k_eff - tp
    generated = (y == 1) & (source == 1)
    total_attacks = int(generated.sum())
    caught = int(generated[top].sum())
    fn = total_attacks - caught
    if len(y) == 1:
        ndcg = float(y[0] == 1)
    else:
        ndcg = float(ndcg_score(y[None, :], scores[None, :], k=k_eff)) if y.sum() else 0.0
    recall = caught / max(total_attacks, 1)
    fpr = fp / max(int((y == 0).sum()), 1)
    fn_rate = fn / max(total_attacks, 1)
    return {
        "top_k_tp": tp, "top_k_fp": fp,
        "caught_generated_at_k": caught, "fn_at_k": fn,
        "fn_rate_at_k": fn_rate, "recall_at_k": recall,
        "fpr_at_k": fpr, "ndcg_at_k": ndcg,
        "defender_utility": ndcg + recall - fpr,
        "attacker_utility": 1.0 + fn_rate - unrealism,
    }


def evaluation_stages(frame):
    """Return an enriched copy without modifying historical values.

Recover inspection counts/rates from confirmed_tp_feedback when all positives
are generated, as in the saved campaign. Never fabricate original nDCG or the
defender utility that depends on it. New runs already contain both stages.
"""
    df = frame.copy()
    for key in RANKING_KEYS:
        explicit = f"post_feedback_{key}"
        if explicit not in df and key in df:
            df[explicit] = df[key]

    if "inspection_top_k_tp" not in df and "confirmed_tp_feedback" in df:
        tp = df["confirmed_tp_feedback"]
        k = np.minimum(df["k"], df["payload_size"])
        positives = df["total_positives"]
        benign = df["payload_size"] - positives
        if ((tp < 0) | (tp > k) | (tp > positives) | (k - tp > benign)).any():
            raise ValueError("Inconsistent historical inspection counts.")
        df["inspection_top_k_tp"] = tp
        df["inspection_top_k_fp"] = k - tp
        df["inspection_fpr_at_k"] = (k - tp) / benign.clip(lower=1)
        if (positives == df["total_generated_attacks"]).all():
            df["inspection_caught_generated_at_k"] = tp
            df["inspection_fn_at_k"] = positives - tp
            df["inspection_recall_at_k"] = tp / positives.clip(lower=1)
            df["inspection_fn_rate_at_k"] = (positives - tp) / positives.clip(lower=1)
            df["inspection_attacker_utility"] = (
                1.0 + df["inspection_fn_rate_at_k"] - df["unrealism"]
            )

    for key in RANKING_KEYS:
        for stage in ("inspection", "post_feedback"):
            col = f"{stage}_{key}"
            if col not in df:
                df[col] = np.nan
    return df
