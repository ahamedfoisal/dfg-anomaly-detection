"""Reproduction check: v2 runs of Clearscope/aPascal/AID362 against the 225-run v1 study.

Identical code, seeds and data give identical results when the software stack
matches; small differences indicate a different numerical environment (BLAS,
torch build), not a change in method. Writes v1_v2_reproduction.csv in the v2 dir.
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
from pathlib import Path

import pandas as pd

KEYS = ["dataset", "attacker", "seed", "condition", "window"]
METRICS = ["inspection_recall_at_k", "inspection_fn_rate_at_k", "post_feedback_ndcg_at_k", "unrealism"]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--v1", required=True)
ap.add_argument("--v2", required=True)
args = ap.parse_args()
v1 = pd.read_csv(Path(args.v1) / "run_summary.csv")
v2 = pd.read_csv(Path(args.v2) / "run_summary.csv")
m = v1.merge(v2, on=KEYS, suffixes=("_v1", "_v2"))
for metric in METRICS:
    m[f"absdiff_{metric}"] = (m[f"{metric}_v1"] - m[f"{metric}_v2"]).abs()
m.to_csv(Path(args.v2) / "v1_v2_reproduction.csv", index=False)
print(f"{len(m)} matched run-windows")
print(m[[f"absdiff_{x}" for x in METRICS]].describe().loc[["mean", "max"]].to_string())
print("identical runs:", int((m[[f"absdiff_{x}" for x in METRICS]].max(axis=1) == 0).sum()))
