"""Run matched generator/weight/similarity controls across independent seeds."""

import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time


STUDY_VERSION = "adaptation_controls_v1"
CONDITIONS = {
    "full": dict(adapt_attacker=True, adapt_defender=True, lambda_sim=0.25),
    "frozen_generator": dict(adapt_attacker=False, adapt_defender=True, lambda_sim=0.25),
    "frozen_weights": dict(adapt_attacker=True, adapt_defender=False, lambda_sim=0.25),
    "frozen_both": dict(adapt_attacker=False, adapt_defender=False, lambda_sim=0.25),
    "no_similarity": dict(adapt_attacker=True, adapt_defender=True, lambda_sim=0.0),
}
DATASETS = {
    "clearscope": ("data/processed/clearscope_processes.csv", "data/processed/clearscope_labels.csv"),
    "apascal": ("data/processed/apascal_processes.csv", "data/processed/apascal_labels.csv"),
    "aid362": ("data/processed/aid362_processes.csv", "data/processed/aid362_labels.csv"),
}
COMMON = dict(
    T=30, k=9, batch_size=512, n_attacks=13, defender="ensemble",
    compression="mean", ae_epochs=50, surrogate_epochs=40,
    neural_pretrain_epochs=200, neural_adapt_epochs=40, lambda_real=0.5,
    paired_random_streams=True, record_adaptation_diagnostics=True,
    save_round_payloads=True, payload_compression="gzip", if_n_jobs=1,
)


def implementation_hash(root):
    digest = hashlib.sha256()
    for name in ("src/omrq_loop.py", "src/omrq_evaluation.py", "src/ae_helper.py", "experiments/run_adaptation_controls.py"):
        digest.update(Path(name).name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def requested_run(root, output, dataset, attacker, seed, condition):
    destination = output / "runs" / dataset / attacker / f"seed_{seed}" / condition
    kwargs = dict(COMMON, **CONDITIONS[condition], attacker=attacker, seed=seed,
                  output_dir=str(destination), processes_csv=str(root / DATASETS[dataset][0]),
                  labels_csv=str(root / DATASETS[dataset][1]))
    provenance = {
        "study_version": STUDY_VERSION, "dataset": dataset, "condition": condition,
        "implementation_sha256": implementation_hash(root), "requested": kwargs,
        "threads": 1,
        "data_sha256": {key: hashlib.sha256(Path(kwargs[key]).read_bytes()).hexdigest()
                        for key in ("processes_csv", "labels_csv")},
    }
    return destination, kwargs, provenance


def completed_run(destination, provenance):
    metrics = destination / "round_metrics.csv"
    if not metrics.exists():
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
    )
    if not complete:
        raise ValueError(f"Incompatible/incomplete completed run: {destination}; choose a fresh output root.")
    return True


def worker(root, output, dataset, attacker, seed, condition):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import torch
    from omrq_loop import run_omrq

    torch.set_num_threads(1)
    destination, kwargs, provenance = requested_run(root, output, dataset, attacker, seed, condition)
    if completed_run(destination, provenance):
        return
    destination.mkdir(parents=True, exist_ok=True)
    previous = destination / "provenance.json"
    if previous.exists() and json.loads(previous.read_text()) != provenance:
        raise ValueError(f"Interrupted run has different provenance: {destination}")
    previous.write_text(json.dumps(provenance, indent=2) + "\n")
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
    summary = {"elapsed_seconds": time.monotonic() - started, "rounds": len(rows),
               "inspection_recall": rows.inspection_recall_at_k.mean(),
               "post_feedback_recall": rows.post_feedback_recall_at_k.mean()}
    (destination / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="adaptation_controls")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--attackers", nargs="+", choices=("candidate", "gan", "diffusion"), default=["candidate", "gan", "diffusion"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use positive jobs and distinct nonnegative seeds.")
    root, output = Path(__file__).resolve().parents[1], Path(args.output_dir).resolve()
    if output == root:
        raise ValueError("Keep study outputs in a separate directory.")
    combinations = list(itertools.product(args.datasets, args.attackers, args.seeds, args.conditions))
    if args.worker:
        if len(combinations) != 1:
            parser.error("A worker handles exactly one combination.")
        worker(root, output, *combinations[0])
        return
    print(f"Planned: {len(combinations)} runs / {len(combinations) * COMMON['T']} rounds; {args.jobs} concurrent processes", flush=True)
    if args.dry_run:
        return
    manifest = {
        "study_version": STUDY_VERSION, "implementation_sha256": implementation_hash(root),
        "datasets": args.datasets, "attackers": args.attackers, "seeds": args.seeds,
        "conditions": {key: CONDITIONS[key] for key in args.conditions}, "common_settings": COMMON,
        "primary_window": "all 30 rounds", "secondary_window": "last 10 rounds",
        "primary_metric": "inspection_recall_at_k", "jobs": args.jobs,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "study_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing study manifest differs; choose a fresh --output-dir.")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    tasks, done = [], 0
    for combination in combinations:
        destination, _, provenance = requested_run(root, output, *combination)
        if completed_run(destination, provenance):
            done += 1
        else:
            tasks.append((combination, destination))
    started = time.monotonic()

    def launch(task):
        (dataset, attacker, seed, condition), destination = task
        destination.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output-dir", str(output),
                   "--datasets", dataset, "--attackers", attacker, "--seeds", str(seed), "--conditions", condition]
        with (destination / "run.log").open("w") as log:
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Run failed: {destination}; see run.log")
        return dataset, attacker, seed, condition

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(launch, task) for task in tasks]
        try:
            for future in as_completed(futures):
                combination = future.result()
                done += 1
                print(f"[{done}/{len(combinations)}] {' / '.join(map(str, combination))} ({time.monotonic()-started:.0f}s elapsed)", flush=True)
                (output / "progress.json").write_text(json.dumps({"completed_runs": done, "planned_runs": len(combinations)}, indent=2) + "\n")
        except Exception:
            for future in futures:
                future.cancel()
            raise
    print(f"Completed {done} matched runs. Analyze with analyze_adaptation_controls.py.", flush=True)


if __name__ == "__main__":
    main()
