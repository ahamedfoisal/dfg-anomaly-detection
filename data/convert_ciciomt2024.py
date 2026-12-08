"""Convert CICIoMT2024 flow CSVs into the binary OMRQ table format.

Source: https://www.unb.ca/cic/datasets/iomt-dataset-2024.html (download the
"CSV" feature files for the WiFi/MQTT and/or Bluetooth subsets). Files are
organised one class per CSV (for example Benign_train.pcap.csv,
TCP_IP-DDoS-SYN1_train.pcap.csv, Recon-Port_Scan_test.pcap.csv). The class is
read from the file name: trailing split markers (_train/_test), capture suffixes
(.pcap) and numeric shard indices are stripped.

Rows:      a benign sample (capped by --max-benign) plus every row of the chosen
           positive classes (capped by --max-positive). Real positives only
           initialise generators in the loop, so the cap does not change the
           payload prevalence.
Features:  numeric columns are cut at benign quantiles (default quartiles) and
           one-hot encoded (X_<col>_b<i>); columns that are already 0/1 are
           kept as X_<col>. Constant columns are dropped.

Usage:
    python data/convert_ciciomt2024.py --list-classes --csv-dir data/raw/CICIoMT2024/WiFi_and_MQTT
    python data/convert_ciciomt2024.py --csv-dir data/raw/CICIoMT2024/WiFi_and_MQTT \
        --positive Recon-Port_Scan Recon-OS_Scan Recon-VulScan Recon-Ping_Sweep \
        --name ciciomt2024 --out-dir data/processed
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def class_of(path):
    stem = path.name
    for suffix in (".csv", ".pcap"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    stem = re.sub(r"[_-]?(train|test)$", "", stem, flags=re.I)
    stem = re.sub(r"\d+$", "", stem)
    return stem.strip("_-")


def discover(csv_dir):
    files = sorted(Path(csv_dir).rglob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files under {csv_dir}")
    by_class = {}
    for f in files:
        by_class.setdefault(class_of(f), []).append(f)
    return by_class


def read_rows(files, cap, rng, label_col=None):
    frames, seen = [], 0
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        if label_col and label_col in df.columns:
            df = df.drop(columns=[label_col])
        frames.append(df)
        seen += len(df)
    df = pd.concat(frames, ignore_index=True)
    if cap and len(df) > cap:
        df = df.iloc[rng.choice(len(df), size=cap, replace=False)].reset_index(drop=True)
    return df, seen


def binarize(benign, positive, n_bins):
    both = pd.concat([benign, positive], ignore_index=True)
    numeric = both.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    feats = {}
    for col in numeric.columns:
        values = numeric[col]
        name = re.sub(r"[^0-9A-Za-z]+", "_", col).strip("_")
        observed = set(pd.unique(values.dropna()))
        if observed <= {0, 1}:
            feats[f"X_{name}"] = values.fillna(0).astype(np.int8)
            continue
        ben = values.iloc[: len(benign)].dropna()
        edges = np.unique(np.quantile(ben, np.linspace(0, 1, n_bins + 1)[1:-1])) if len(ben) else np.array([])
        idx = np.searchsorted(edges, values.fillna(ben.median() if len(ben) else 0), side="right")
        for b in range(len(edges) + 1):
            feats[f"X_{name}_b{b}"] = (idx == b).astype(np.int8)
    X = pd.DataFrame(feats)
    return X.loc[:, X.nunique() > 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--list-classes", action="store_true")
    ap.add_argument("--positive", nargs="+", help="class names (as printed by --list-classes) treated as anomalies")
    ap.add_argument("--benign", default="Benign", help="benign class name")
    ap.add_argument("--name", default="ciciomt2024")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--max-benign", type=int, default=50000)
    ap.add_argument("--max-positive", type=int, default=5000)
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--label-column", default="Label", help="dropped if present")
    ap.add_argument("--drop", nargs="*", default=["IAT"],
                    help="raw columns to drop before binarizing (default IAT: its values track capture time, not behaviour)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    by_class = discover(args.csv_dir)
    if args.list_classes:
        for c, files in sorted(by_class.items()):
            print(f"{c:45s} {len(files)} file(s)")
        return
    if not args.positive:
        ap.error("--positive is required (see --list-classes)")
    missing = [c for c in [args.benign, *args.positive] if c not in by_class]
    if missing:
        ap.error(f"Unknown classes {missing}; available: {sorted(by_class)}")
    rng = np.random.default_rng(args.seed)
    benign, n_ben = read_rows(by_class[args.benign], args.max_benign, rng, args.label_column)
    pos_files = [f for c in args.positive for f in by_class[c]]
    positive, n_pos = read_rows(pos_files, args.max_positive, rng, args.label_column)
    benign = benign.drop(columns=[c for c in args.drop if c in benign.columns])
    positive = positive.drop(columns=[c for c in args.drop if c in positive.columns])
    X = binarize(benign, positive, args.bins)
    ids = [f"{args.name}_b{i:06d}" for i in range(len(benign))] + [f"{args.name}_p{i:06d}" for i in range(len(positive))]
    X.insert(0, "UUID", ids)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / f"{args.name}_processes.csv", index=False)
    pd.DataFrame({"uuid": ids[len(benign):], "label": "+".join(args.positive)}).to_csv(out / f"{args.name}_labels.csv", index=False)
    digest = hashlib.sha256()
    for f in sorted(by_class[args.benign] + pos_files):
        digest.update(f.name.encode()); digest.update(f.read_bytes())
    meta = {"benign_rows_available": n_ben, "positive_rows_available": n_pos, "benign_rows_kept": len(benign),
            "positive_rows_kept": len(positive), "positive_classes": args.positive, "binary_features": X.shape[1] - 1,
            "bins": args.bins, "seed": args.seed, "dropped_columns": args.drop, "source_sha256": digest.hexdigest()}
    (out / f"{args.name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
