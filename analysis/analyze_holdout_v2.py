"""Analyze the held-out real-anomaly study (v2-holdout).

For every run, held-out metrics are taken at round 0 (fitted detector, no loop),
at the final round, and averaged over the last 10 rounds, for both stages
(base and feedback). Effects are seed-paired, as in the main analysis:
  * the seven main-study contrasts (e.g. both_updates = full - frozen_both),
  * learning_gain = final - round 0 within each condition.
Intervals are 95% Student-t over the five seeds, per (dataset, generator) and per
dataset averaged over generators (seed-level average first, then the interval).

    python analyze_holdout_v2.py --study-dir adaptation_controls_v2_holdout
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_adaptation_controls import CONTRASTS, mean_interval
from holdout_loop import HELDOUT_KEYS
import run_holdout_v2 as ho

ROOT = Path(__file__).resolve().parents[1]
POINTS = ("round0", "final", "last10")
HEADLINE = ("auc", "r_precision", "mean_benign_before", "ap")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-dir", default="adaptation_controls_v2_holdout")
    args = ap.parse_args()
    out = Path(args.study_dir).resolve()
    manifest = json.loads((out / "study_manifest.json").read_text())
    if manifest["implementation_sha256"] != ho.implementation_hash(ROOT):
        raise SystemExit("Code changed since the study was planned.")

    rows, splits, problems = [], [], []
    for d, a, s in itertools.product(manifest["datasets"], manifest["attackers"], manifest["seeds"]):
        group = {}
        for c in manifest["conditions"]:
            dest, _, prov = ho.requested_run(ROOT, out, d, a, s, c)
            if not ho.completed_run(dest, prov):
                problems.append(f"missing: {dest}")
                continue
            cfg = json.loads((dest / "config.json").read_text())
            held = pd.read_csv(dest / "heldout_metrics.csv")
            rm = pd.read_csv(dest / "round_metrics.csv")
            group[c] = (cfg, rm)
            T = int(cfg["T"])
            for stage, h in held.groupby("stage"):
                h = h.set_index("round")
                for point, sel in (("round0", h.loc[[0]]), ("final", h.loc[[T]]), ("last10", h.loc[T - 9:T])):
                    rows.append(dict(dataset=d, attacker=a, seed=s, condition=c, stage=stage, point=point,
                                     **{m: float(sel[m].mean()) for m in HELDOUT_KEYS}))
            splits.append(dict(dataset=d, attacker=a, seed=s, condition=c, **cfg["split"]))
        if len(group) == len(manifest["conditions"]):
            ref_cfg, ref_rm = group["full"]
            for c, (cfg, rm) in group.items():
                if cfg["split"]["split_sha256"] != ref_cfg["split"]["split_sha256"]:
                    problems.append(f"split differs across conditions: {d}/{a}/{s}/{c}")
                if not (rm.background_sha256.values == ref_rm.background_sha256.values).all():
                    problems.append(f"backgrounds not matched: {d}/{a}/{s}/{c}")
    if problems:
        print("\n".join(problems[:50]))
        raise SystemExit(f"{len(problems)} problems.")

    runs = pd.DataFrame(rows)
    pooled = (runs.groupby(["dataset", "seed", "condition", "stage", "point"], as_index=False)[list(HELDOUT_KEYS)].mean()
              .assign(attacker="all"))
    allruns = pd.concat([runs, pooled], ignore_index=True)

    effects = []
    for (d, a, stage), g in allruns.groupby(["dataset", "attacker", "stage"]):
        for metric in HELDOUT_KEYS:
            for point in ("final", "last10"):
                wide = g[g.point == point].pivot(index="seed", columns="condition", values=metric)
                for name, coef in CONTRASTS.items():
                    delta = sum(w * wide[c] for c, w in coef.items())
                    est, lo, hi = mean_interval(delta)
                    effects.append(dict(dataset=d, attacker=a, stage=stage, point=point, contrast=name, metric=metric,
                                        estimate=est, ci_low=lo, ci_high=hi, n_seeds=len(delta)))
            r0 = g[g.point == "round0"].pivot(index="seed", columns="condition", values=metric)
            fin = g[g.point == "final"].pivot(index="seed", columns="condition", values=metric)
            for c in manifest["conditions"]:
                est, lo, hi = mean_interval(fin[c] - r0[c])
                effects.append(dict(dataset=d, attacker=a, stage=stage, point="final_minus_round0",
                                    contrast=f"learning_gain_{c}", metric=metric, estimate=est, ci_low=lo, ci_high=hi,
                                    n_seeds=len(fin)))
    effects = pd.DataFrame(effects)

    cond = []
    for keys, g in allruns.groupby(["dataset", "attacker", "condition", "stage", "point"]):
        row = dict(zip(("dataset", "attacker", "condition", "stage", "point"), keys), n_seeds=g.seed.nunique())
        for m in HELDOUT_KEYS:
            mu, lo, hi = mean_interval(g[m])
            row.update({f"{m}_mean": mu, f"{m}_ci_low": lo, f"{m}_ci_high": hi})
        cond.append(row)

    allruns.to_csv(out / "heldout_run_summary.csv", index=False)
    pd.DataFrame(cond).to_csv(out / "heldout_condition_summary.csv", index=False)
    effects.to_csv(out / "heldout_paired_effects.csv", index=False)
    split_df = pd.DataFrame(splits).drop_duplicates(subset=["dataset", "seed"])
    split_df.drop(columns=["attacker", "condition"]).to_csv(out / "heldout_splits.csv", index=False)
    (out / "heldout_validation.json").write_text(json.dumps({
        "status": "passed", "runs": int(len(runs) // (2 * len(POINTS))),
        "checks": ["completed-run provenance/config", "identical held-out split across conditions of a seed",
                   "matched benign backgrounds across conditions"]}, indent=2) + "\n")

    lines = ["# Held-out real anomalies: does the loop transfer?", "",
             "Generator-pooled (attacker = all), feedback stage, final round. Seed-paired 95% t-intervals.", ""]
    sel = effects[(effects.attacker == "all") & (effects.stage == "feedback")]
    for metric in HEADLINE:
        lines += [f"## {metric}", "", "| dataset | full - frozen_both | weights (full - frozen_weights) | generator (full - frozen_generator) | learning gain (full, final - round 0) |",
                  "|---|---|---|---|---|"]
        for d, g in sel[sel.metric == metric].groupby("dataset"):
            def cell(contrast, point):
                r = g[(g.contrast == contrast) & (g.point == point)].iloc[0]
                return f"{r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
            lines.append(f"| {d} | {cell('both_updates', 'final')} | {cell('weights_with_adaptive_generator', 'final')} | "
                         f"{cell('generator_with_adaptive_weights', 'final')} | {cell('learning_gain_full', 'final_minus_round0')} |")
        lines.append("")
    lines += ["## Held-out splits (first seed)", "", "```", split_df[split_df.seed == manifest["seeds"][0]]
              .drop(columns=["attacker", "condition", "split_sha256"]).to_string(index=False), "```", ""]
    (out / "RESULTS_HOLDOUT.md").write_text("\n".join(lines))
    print(f"wrote {len(effects)} paired estimates and RESULTS_HOLDOUT.md")


if __name__ == "__main__":
    main()
