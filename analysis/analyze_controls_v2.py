"""Validate and analyze the all-dataset study (v2) with the unchanged v1 analysis code.

The v1 analyzer (analyze_adaptation_controls.py) is reused verbatim; only its
links to the run registry are swapped for the v2 versions, so every validation
check (hashes, frozen states, matched streams, payload-level metric recomputation)
is identical between the two studies.

    python analysis/analyze_controls_v2.py --study-dir adaptation_controls_v2
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import json
import sys

import analyze_adaptation_controls as analysis
import run_controls_v2 as v2

analysis.implementation_hash = v2.implementation_hash
analysis.requested_run = v2.requested_run
analysis.completed_run = v2.completed_run
analysis.CONDITIONS = v2.CONDITIONS
analysis.DATA_LABELS = {name: spec["label"] for name, spec in v2.REGISTRY.items()}

if __name__ == "__main__":
    if "--study-dir" not in sys.argv:
        sys.argv += ["--study-dir", "adaptation_controls_v2"]
    analysis.main()
