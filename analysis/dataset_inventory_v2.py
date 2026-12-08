"""Describe every dataset in datasets_v2.json (the paper's dataset table)."""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def describe(name, spec):
    procs = pd.read_csv(ROOT / spec["processes"])
    labels = pd.read_csv(ROOT / spec["labels"])
    ids = procs.iloc[:, 0].astype(str).str.lower()
    y = ids.isin(set(labels.iloc[:, 0].astype(str).str.lower())).to_numpy()
    X = procs[[c for c in procs.columns if c.startswith("X")]].to_numpy(dtype=np.int8)
    dens = X.sum(axis=1)
    rho = max(1, int(round(dens[y].mean())))
    keys = [tuple(r) for r in X]
    benign_keys = set(k for k, is_pos in zip(keys, y) if not is_pos)
    return {
        "dataset": name, "label": spec["label"], "family": spec["family"], "rows": len(X), "features": X.shape[1],
        "positives": int(y.sum()), "positive_pct": 100 * y.mean(), "benign_rows_used": min(int((~y).sum()), spec["max_benign"] or 10**12),
        "unique_positive_vectors": len({k for k, is_pos in zip(keys, y) if is_pos}),
        "positive_rows_sharing_benign_vector": sum(k in benign_keys for k, is_pos in zip(keys, y) if is_pos),
        "duplicate_feature_rows": int(pd.DataFrame(X).duplicated().sum()),
        "benign_median_active": float(np.median(dens[~y])), "positive_median_active": float(np.median(dens[y])),
        "positive_min_active": int(dens[y].min()), "positive_max_active": int(dens[y].max()),
        "target_density_rho": rho, "benign_share_at_least_rho_pct": 100 * float((dens[~y] >= rho).mean()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/datasets/dataset_inventory.csv")
    args = ap.parse_args()
    registry = json.loads((ROOT / "data" / "datasets_v2.json").read_text())
    rows = [describe(n, s) for n, s in registry.items() if (ROOT / s["processes"]).exists()]
    out = ROOT / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
