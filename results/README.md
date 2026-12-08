# Results

Compact outputs of the three studies in the paper (2,805 runs, 84,150 rounds). Raw
per-round payloads (scores of every row in every round, about 3.9 GB) are not included;
everything here was derived from them by the scripts in `analysis/` and
`experiments/compute_auc_v2.py`. Files over 1 MB are gzipped; pandas reads them directly.

| Folder | Study | Runs |
|---|---|---|
| `study1_main/` | Study 1: matched adaptation controls (5 conditions) | 825 |
| `study2_extensions/` | Study 2: single detectors, compressors, plausibility (7 conditions, paired with Study 1 `full`) | 1,155 |
| `study3_holdout/` | Study 3: held-out real anomalies (5 conditions) | 825 |
| `original_225run/` | the earlier 225-run study on Clearscope, aPascal and AID362, used for the reproduction check | 225 |
| `datasets/` | dataset diagnostics and converter metadata | |
| `paper_tables/`, `paper_figures/` | the paper's tables and figures, regenerated from the files above | |

Main files per study:

| File | Contents |
|---|---|
| `study_manifest.json`, `groups.txt` | design, settings and group index of the run |
| `*validation.json` | the checks every run passed (matched streams, frozen states, payload recomputation) |
| `run_summary.csv` (`ext_`, `heldout_` prefixes) | one row per run and window (all 30 rounds, last 10): mean metrics |
| `paired_effects.csv.gz` | seed-paired contrasts with 95% Student-t intervals (n = 5 seeds) |
| `paired_seed_differences.csv.gz` | the matched seed-level differences behind every interval |
| `condition_summary.csv` | condition means with intervals |
| `round_metrics.csv.gz` | per-round metrics of every run (keys: dataset, attacker, seed, condition, round) |
| `auc_rounds.csv.gz`, `auc_run_summary.csv`, `auc_paired_effects.csv` | ROC-AUC and AP per round, recomputed from payloads |
| `trajectory_seed_means.csv` | seed-mean trajectories (Study 1) |
| `v1_v2_reproduction.csv` | Study 1 runs of Clearscope, aPascal and AID362 against the original 225-run study |
| `heldout_splits.csv` | the held-out split of every dataset and seed (Study 3) |
| `RESULTS*.md` | the analysis scripts' generated reports |

`code_provenance.json` holds the SHA-256 of each code file exactly as it ran and each
study's implementation hash. The files in `src/` are byte-identical to those; the runner
scripts in `experiments/` differ only in import paths and file locations, so a study
planned from this repository has a different implementation hash than the shipped
manifests.
