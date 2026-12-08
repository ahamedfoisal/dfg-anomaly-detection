#!/usr/bin/env bash
# Smoke test: the unit tests, then the first matched group (candidate generator, seed 42)
# of every given dataset in all three studies, written to throwaway dirs under outputs/smoke/.
#
#   scripts/smoke_test.sh                  # StreamSpot only (smallest dataset, a few minutes)
#   scripts/smoke_test.sh clearscope kdd_probe
#
# The datasets must already be in data/processed/ (see data/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
DATASETS=("$@")
[ ${#DATASETS[@]} -gt 0 ] || DATASETS=(streamspot)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1

python -c "import torch_geometric; print('torch_geometric', torch_geometric.__version__)"
python -m unittest discover -s tests -v

# 15 groups per dataset (3 generators x 5 seeds); the first group of dataset i is index 15*i
for study in run_controls_v2:study1 run_extensions_v2:study2 run_holdout_v2:study3; do
  script="experiments/${study%%:*}.py"; out="outputs/smoke/${study##*:}"
  rm -rf "$out"
  python "$script" plan --output-dir "$out" --datasets "${DATASETS[@]}"
  n=$(wc -l < "$out/groups.txt")
  for i in $(seq 0 15 $((n - 1))); do python "$script" group --index "$i" --output-dir "$out"; done
done

echo "Slowest runs (seconds):"
grep -h elapsed_seconds outputs/smoke/*/runs/*/*/*/*/run_summary.json | sort -t: -k2 -n | tail -5
echo "Smoke test passed."
