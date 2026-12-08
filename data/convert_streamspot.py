"""Convert the StreamSpot ALL dataset into the binary OMRQ table format.

Input:  all.tar.gz from https://github.com/sbustreamspot/sbustreamspot-data
        (one TSV, 89.8M edges: src-id, src-type, dst-id, dst-type, edge-type, graph-id).
Unit:   one row per provenance graph (600 graphs). Graphs 300-399 are the
        drive-by-download attack scenario and are labelled anomalous; the other
        five scenarios (YouTube, GMail, VGame, Download, CNN) are benign.
Features (all binary, X-prefixed):
  * for every (source-type, edge-type, destination-type) triple t
      X_has_<t>     the graph contains t at all
      X_hi50_<t>    share of the graph's edges that are t >= benign median share
      X_hi90_<t>    share >= benign 90th-percentile share
  * X_size_q<i>     graph edge count falls in benign size quartile i (one-hot)
Thresholds are computed on benign graphs only, matching benign-only detector fitting.
Constant columns are dropped.

Usage:
    python data/convert_streamspot.py --tar data/raw/streamspot/all.tar.gz --out-dir data/processed
Writes streamspot_processes.csv, streamspot_labels.csv and streamspot_meta.json.
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import collections
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ATTACK_GRAPHS = set(range(300, 400))
SCENARIOS = {0: "youtube", 1: "gmail", 2: "vgame", 3: "drive_by_download_attack", 4: "download", 5: "cnn"}


def count_triples(tar_path):
    counts = collections.defaultdict(collections.Counter)
    with tarfile.open(tar_path) as tf:
        member = next(m for m in tf.getmembers() if m.isfile())
        for raw in tf.extractfile(member):
            _, st, _, dt, et, g = raw.decode().rstrip("\n").split("\t")
            counts[int(g)][f"{st}{et}{dt}"] += 1
    return counts


def build(counts):
    graphs = sorted(counts)
    triples = sorted({t for g in graphs for t in counts[g]})
    C = np.array([[counts[g][t] for t in triples] for g in graphs], dtype=float)
    total = C.sum(axis=1)
    share = C / total[:, None]
    y = np.array([g in ATTACK_GRAPHS for g in graphs])
    feats = {}
    q50 = np.quantile(share[~y], 0.5, axis=0)
    q90 = np.quantile(share[~y], 0.9, axis=0)
    for j, t in enumerate(triples):
        feats[f"X_has_{t}"] = (C[:, j] > 0)
        # Require the triple to be present so that a zero threshold does not mark absent triples.
        feats[f"X_hi50_{t}"] = (C[:, j] > 0) & (share[:, j] >= q50[j])
        feats[f"X_hi90_{t}"] = (C[:, j] > 0) & (share[:, j] >= q90[j])
    edges = np.quantile(total[~y], [0.25, 0.5, 0.75])
    bins = np.searchsorted(edges, total, side="right")
    for i in range(4):
        feats[f"X_size_q{i + 1}"] = bins == i
    X = pd.DataFrame(feats).astype(np.int8)
    X = X.loc[:, X.nunique() > 1]
    X.insert(0, "UUID", [f"streamspot_g{g:03d}" for g in graphs])
    labels = pd.DataFrame({"uuid": [f"streamspot_g{g:03d}" for g in graphs if g in ATTACK_GRAPHS],
                           "label": "drive_by_download"})
    meta = {"graphs": len(graphs), "attack_graphs": int(y.sum()), "triples": len(triples),
            "binary_features": X.shape[1] - 1,
            "scenario_of_graph": "graph_id // 100 -> " + json.dumps(SCENARIOS),
            "benign_edge_quartiles": edges.tolist()}
    return X, labels, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    X, labels, meta = build(count_triples(args.tar))
    X.to_csv(out / "streamspot_processes.csv", index=False)
    labels.to_csv(out / "streamspot_labels.csv", index=False)
    meta["source_sha256"] = hashlib.sha256(Path(args.tar).read_bytes()).hexdigest()
    (out / "streamspot_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
