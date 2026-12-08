"""Append a dataset to an already-planned study (main, extension or held-out).

Existing group indices are unchanged (the new dataset's groups are appended at the
end), so groups that are running or finished are unaffected. Code and
data/datasets_v2.json are not touched, so the implementation hash still matches.

    python experiments/add_dataset_v2.py --study-dir adaptation_controls_v2 --dataset ciciomt2024
    # then run only the new groups it prints, e.g.
    for i in $(seq 150 164); do python experiments/run_controls_v2.py group --index $i --output-dir adaptation_controls_v2; done
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {"adaptation_controls_v2_all_datasets": "run_controls_v2.py",
           "adaptation_controls_v2_extensions": "run_extensions_v2.py",
           "adaptation_controls_v2_heldout_real": "run_holdout_v2.py"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    out = Path(args.study_dir).resolve()
    registry = json.loads((ROOT / "data" / "datasets_v2.json").read_text())
    if args.dataset not in registry:
        raise SystemExit(f"{args.dataset} is not in datasets_v2.json")
    for key in ("processes", "labels"):
        if not (ROOT / registry[args.dataset][key]).exists():
            raise SystemExit(f"missing {registry[args.dataset][key]}; convert the dataset first")
    path = out / "study_manifest.json"
    manifest = json.loads(path.read_text())
    if args.dataset in manifest["datasets"]:
        raise SystemExit(f"{args.dataset} is already in this study")
    old = len(manifest["datasets"]) * len(manifest["attackers"]) * len(manifest["seeds"])
    manifest["datasets"].append(args.dataset)
    manifest["dataset_settings"][args.dataset] = registry[args.dataset]
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    gl = list(itertools.product(manifest["datasets"], manifest["attackers"], manifest["seeds"]))
    (out / "groups.txt").write_text("\n".join(f"{i}\t{d}\t{a}\t{s}" for i, (d, a, s) in enumerate(gl)) + "\n")
    runner = RUNNERS.get(manifest["study_version"], "<the study's runner>")
    print(f"added {args.dataset}: groups {old}-{len(gl) - 1}")
    print(f"run them with: for i in $(seq {old} {len(gl) - 1}); do "
          f"python experiments/{runner} group --index $i --output-dir {args.study_dir}; done")


if __name__ == "__main__":
    main()
