"""Round-by-round ROC-AUC and average precision from saved payloads (no reruns).

The loop logs nDCG per round but not AUC.
Every run saves each round's payload with labels and both score stages, so AUC
is recomputed here for any study directory (main, extension or held-out).

    python experiments/compute_auc_v2.py --study-dir adaptation_controls_v2 --jobs 8
    python experiments/compute_auc_v2.py --study-dir adaptation_controls_v2_ext \
        --reference-dir adaptation_controls_v2 --jobs 8      # contrasts vs main `full`

Writes auc_rounds.csv, auc_run_summary.csv (windows all / last10) and
auc_paired_effects.csv (main-study contrasts when the five controls are present,
otherwise condition - reference `full`).
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from analyze_adaptation_controls import CONTRASTS, mean_interval

METRICS = ["inspection_auc", "post_feedback_auc", "inspection_ap", "post_feedback_ap"]


def run_rounds(run_dir):
    run_dir = Path(run_dir)
    d, a, s, c = run_dir.parts[-4:]
    rows = []
    for f in sorted((run_dir / "payloads").glob("round_*.csv.gz")):
        p = pd.read_csv(f, usecols=["label", "base_score", "post_feedback_score"])
        y = p.label.to_numpy()
        row = dict(dataset=d, attacker=a, seed=int(s.split("_")[1]), condition=c, round=int(f.name[6:9]))
        for stage, col in (("inspection", "base_score"), ("post_feedback", "post_feedback_score")):
            row[f"{stage}_auc"] = float(roc_auc_score(y, p[col]))
            row[f"{stage}_ap"] = float(average_precision_score(y, p[col]))
        rows.append(row)
    return rows


def summarize(rounds):
    out = []
    for keys, g in rounds.sort_values("round").groupby(["dataset", "attacker", "seed", "condition"]):
        for window, sel in (("all", g), ("last10", g.tail(10))):
            out.append(dict(zip(("dataset", "attacker", "seed", "condition"), keys), window=window,
                            **{m: sel[m].mean() for m in METRICS}))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--reference-dir", help="main study dir; contrasts become condition - reference full")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.study_dir).resolve()
    run_dirs = sorted(p.parent for p in out.glob("runs/*/*/seed_*/*/run_summary.json"))
    print(f"{len(run_dirs)} completed runs", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for i, r in enumerate(pool.map(run_rounds, run_dirs, chunksize=4), 1):
            rows += r
            if i % 100 == 0:
                print(f"{i}/{len(run_dirs)} runs", flush=True)
    rounds = pd.DataFrame(rows)
    rounds.to_csv(out / "auc_rounds.csv", index=False)
    runs = summarize(rounds)
    runs.to_csv(out / "auc_run_summary.csv", index=False)

    conditions = set(runs.condition)
    effects = []
    if args.reference_dir:
        ref = Path(args.reference_dir).resolve() / "auc_run_summary.csv"
        if not ref.exists():
            raise SystemExit(f"Run this script on the reference study first ({ref} missing).")
        ref = pd.read_csv(ref)
        both = pd.concat([runs, ref[ref.condition == "full"]], ignore_index=True)
        contrasts = {f"{c}_vs_full": {c: 1, "full": -1} for c in sorted(conditions)}
    else:
        both = runs
        contrasts = {n: k for n, k in CONTRASTS.items() if set(k) <= conditions}
    for (d, a, w), g in both.groupby(["dataset", "attacker", "window"]):
        for metric in METRICS:
            wide = g.pivot(index="seed", columns="condition", values=metric)
            for name, coef in contrasts.items():
                if not set(coef) <= set(wide.columns):
                    continue
                delta = sum(k * wide[c] for c, k in coef.items()).dropna()
                if len(delta) < 2:
                    continue
                est, lo, hi = mean_interval(delta)
                effects.append(dict(dataset=d, attacker=a, window=w, contrast=name, metric=metric,
                                    estimate=est, ci_low=lo, ci_high=hi, n_seeds=len(delta)))
    pd.DataFrame(effects).to_csv(out / "auc_paired_effects.csv", index=False)
    print(f"wrote auc_rounds.csv ({len(rounds)} rounds), auc_run_summary.csv, auc_paired_effects.csv ({len(effects)} estimates)")


if __name__ == "__main__":
    main()
