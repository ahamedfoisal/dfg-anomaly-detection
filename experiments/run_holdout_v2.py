"""Held-out real-anomaly study (v2-holdout): does the loop help find real, unseen anomalies?

Same five matched conditions, generators, seeds and datasets as the main v2 study,
but run through holdout_loop.run_omrq_holdout: half of the real positive vectors and
20% of benign rows (max 5,000) are held out before anything is fitted, and the
defender is scored on them after every round (see holdout_loop.py). The primary
evidence is heldout_metrics.csv; contrasts such as full - frozen_both on held-out
AUC at round 30 answer whether adaptation transfers to real anomalies.
Separate output dir and code hash; the main and extension studies are untouched.

Machinery below is copied from run_controls_v2.py:

All-dataset matched adaptation controls (study v2), run as independent groups.

Same design as run_adaptation_controls.py (v1, the 225-run study): five matched
conditions x three generators x five seeds per dataset, 30 rounds, k=9, 512 benign
+ 13 generated rows per round, ensemble defender. Differences:
  * datasets come from datasets_v2.json (11 datasets);
  * large benign pools are subsampled once per run (max_benign, seeded), exactly
    as in the earlier large-table runs;
  * one group = one (dataset, generator, seed) combination, running its five
    conditions back to back so matched runs share a machine and environment.

Subcommands
    plan     write study_manifest.json and groups.txt; print the array size
    group    run one group:      --index <group number>
    status   count finished runs
    worker   (internal) run one condition of one group
v1 is left untouched so the 225-run study stays verifiable.
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

STUDY_VERSION = "adaptation_controls_v2_heldout_real"
ROOT = Path(__file__).resolve().parents[1]  # repository root; dataset paths are relative to it
REGISTRY = json.loads((ROOT / "data" / "datasets_v2.json").read_text())
CONDITIONS = {
    "full": dict(adapt_attacker=True, adapt_defender=True, lambda_sim=0.25),
    "frozen_generator": dict(adapt_attacker=False, adapt_defender=True, lambda_sim=0.25),
    "frozen_weights": dict(adapt_attacker=True, adapt_defender=False, lambda_sim=0.25),
    "frozen_both": dict(adapt_attacker=False, adapt_defender=False, lambda_sim=0.25),
    "no_similarity": dict(adapt_attacker=True, adapt_defender=True, lambda_sim=0.0),
}
ATTACKERS = ("candidate", "gan", "diffusion")
SEEDS = (42, 43, 44, 45, 46)
COMMON = dict(
    T=30, k=9, batch_size=512, n_attacks=13, defender="ensemble",
    compression="mean", ae_epochs=50, surrogate_epochs=40,
    neural_pretrain_epochs=200, neural_adapt_epochs=40, lambda_real=0.5,
    holdout_pos_frac=0.5, eval_benign_frac=0.2, eval_benign_cap=5000, max_eval_pos=500,
    paired_random_streams=True, record_adaptation_diagnostics=True,
    save_round_payloads=True, payload_compression="gzip", if_n_jobs=1,
)
DATASETS = {name: (spec["processes"], spec["labels"]) for name, spec in REGISTRY.items()}


def implementation_hash(root=ROOT):
    digest = hashlib.sha256()
    for name in ("src/omrq_loop.py", "src/omrq_evaluation.py", "src/ae_helper.py", "src/holdout_loop.py", "experiments/run_holdout_v2.py", "data/datasets_v2.json"):
        digest.update(Path(name).name.encode())
        digest.update((Path(root) / name).read_bytes())
    return digest.hexdigest()


def requested_run(root, output, dataset, attacker, seed, condition):
    root, output = Path(root), Path(output)
    spec = REGISTRY[dataset]
    destination = output / "runs" / dataset / attacker / f"seed_{seed}" / condition
    kwargs = dict(COMMON, **CONDITIONS[condition], attacker=attacker, seed=seed,
                  output_dir=str(destination), processes_csv=str(root / spec["processes"]),
                  labels_csv=str(root / spec["labels"]))
    if spec.get("max_benign"):
        kwargs["max_benign"] = int(spec["max_benign"])
    provenance = {
        "study_version": STUDY_VERSION, "dataset": dataset, "condition": condition,
        "implementation_sha256": implementation_hash(root), "requested": kwargs, "threads": 1,
        "data_sha256": {key: hashlib.sha256(Path(kwargs[key]).read_bytes()).hexdigest()
                        for key in ("processes_csv", "labels_csv")},
    }
    return destination, kwargs, provenance


def completed_run(destination, provenance):
    metrics = destination / "round_metrics.csv"
    if not metrics.exists() or not (destination / "run_summary.json").exists():
        return False
    saved = json.loads((destination / "provenance.json").read_text())
    cfg = json.loads((destination / "config.json").read_text())
    with metrics.open() as stream:
        rows = list(csv.DictReader(stream))
    requested = provenance["requested"]
    complete = (
        saved == provenance and len(rows) == requested["T"]
        and [int(r["round"]) for r in rows] == list(range(1, requested["T"] + 1))
        and all(cfg.get(key) == value for key, value in requested.items() if key != "output_dir")
        and len(list((destination / "payloads").glob("round_*.csv.gz"))) == requested["T"]
        and (destination / "heldout_metrics.csv").exists()
    )
    if not complete:
        raise ValueError(f"Incompatible/incomplete completed run: {destination}; delete it or use a fresh output dir.")
    return True


def worker(output, dataset, attacker, seed, condition):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import pandas as pd
    import torch
    from holdout_loop import run_omrq_holdout as run_omrq

    torch.set_num_threads(1)
    destination, kwargs, provenance = requested_run(ROOT, output, dataset, attacker, seed, condition)
    if completed_run(destination, provenance):
        return
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    started = time.monotonic()
    rows = run_omrq(**kwargs)
    if not kwargs["adapt_defender"]:
        np.testing.assert_allclose(rows[[f"w_{n}" for n in ("ae", "if", "ocsvm", "rid")]], 0.25)
        assert not rows["defender_weight_update_applied"].any()
    if not kwargs["adapt_attacker"]:
        assert (rows.generator_parameter_hash_before == rows.generator_parameter_hash_after).all()
        assert (rows.generator_state_hash_before == rows.generator_state_hash_after).all()
        assert rows.generator_summary_used_sha256.nunique() == 1
        assert not rows.attacker_adaptation_enabled.any()
    summary = {"elapsed_seconds": time.monotonic() - started, "rounds": len(rows), "host": os.uname().nodename,
               "inspection_recall": rows.inspection_recall_at_k.mean(),
               "post_feedback_recall": rows.post_feedback_recall_at_k.mean()}
    held = pd.read_csv(destination / "heldout_metrics.csv")
    for stage in ("base", "feedback"):
        h = held[held.stage == stage].set_index("round")
        summary[f"heldout_{stage}_auc_round0"] = float(h.auc.loc[0])
        summary[f"heldout_{stage}_auc_final"] = float(h.auc.loc[kwargs["T"]])
    (destination / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def groups(datasets):
    return list(itertools.product(datasets, ATTACKERS, SEEDS))


def manifest_for(datasets):
    return {
        "study_version": STUDY_VERSION, "implementation_sha256": implementation_hash(ROOT),
        "datasets": datasets, "attackers": list(ATTACKERS), "seeds": list(SEEDS),
        "conditions": CONDITIONS, "common_settings": COMMON,
        "dataset_settings": {d: REGISTRY[d] for d in datasets},
        "primary_window": "all 30 rounds", "secondary_window": "last 10 rounds",
        "primary_metric": "heldout feedback AUC at round T", "jobs": 1,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("plan", "group", "status", "worker"))
    ap.add_argument("--output-dir", default="adaptation_controls_v2_holdout")
    ap.add_argument("--datasets", nargs="+", choices=list(REGISTRY), default=None)
    ap.add_argument("--index", type=int, help="0-based group index (see groups.txt)")
    ap.add_argument("--run", nargs=4, metavar=("DATASET", "ATTACKER", "SEED", "CONDITION"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    output = Path(args.output_dir).resolve()
    if output == ROOT:
        raise SystemExit("Keep study outputs in a separate directory.")

    if args.command == "worker":
        d, a, s, c = args.run
        worker(output, d, a, int(s), c)
        return

    manifest_path = output / "study_manifest.json"
    if args.command == "plan":
        datasets = args.datasets or list(REGISTRY)
        missing = [p for d in datasets for p in (REGISTRY[d]["processes"], REGISTRY[d]["labels"]) if not (ROOT / p).exists()]
        if missing:
            raise SystemExit("Missing data files (convert them first):\n  " + "\n  ".join(missing))
        manifest = manifest_for(datasets)
        output.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise SystemExit("A different study_manifest.json already exists; use a fresh --output-dir.")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        gl = groups(datasets)
        (output / "groups.txt").write_text("\n".join(f"{i}\t{d}\t{a}\t{s}" for i, (d, a, s) in enumerate(gl)) + "\n")
        print(f"{len(datasets)} datasets, {len(gl)} groups, {len(gl) * len(CONDITIONS)} runs, "
              f"{len(gl) * len(CONDITIONS) * COMMON['T']} rounds")
        print(f"Run groups 0-{len(gl) - 1} with: python experiments/run_holdout_v2.py group --index <i> --output-dir {args.output_dir}")
        return

    manifest = json.loads(manifest_path.read_text())
    if manifest["implementation_sha256"] != implementation_hash(ROOT):
        raise SystemExit("Code or datasets_v2.json changed since `plan`; re-plan into a fresh output dir.")
    gl = groups(manifest["datasets"])

    if args.command == "status":
        done = 0
        for d, a, s in gl:
            for c in CONDITIONS:
                dest, _, prov = requested_run(ROOT, output, d, a, s, c)
                try:
                    done += completed_run(dest, prov)
                except ValueError:
                    print(f"INCOMPLETE: {dest}")
        print(f"{done}/{len(gl) * len(CONDITIONS)} runs complete")
        return

    if args.index is None or not 0 <= args.index < len(gl):
        raise SystemExit(f"--index must be in [0, {len(gl) - 1}]")
    d, a, s = gl[args.index]
    for c in CONDITIONS:
        dest, _, prov = requested_run(ROOT, output, d, a, s, c)
        if completed_run(dest, prov):
            print(f"skip (done) {d}/{a}/{s}/{c}", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (dest / "run.log").open("w") as log:
            code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "worker", "--output-dir", str(output),
                                   "--run", d, a, str(s), c], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"Run failed ({code}): {dest}/run.log")
        print(f"done {d}/{a}/{s}/{c} in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
