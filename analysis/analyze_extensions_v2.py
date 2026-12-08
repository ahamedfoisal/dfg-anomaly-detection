"""Analyze the extension study against the main v2 study's `full` condition.

Every extension condition differs from v2 `full` in one setting (compressor,
plausibility weight, or detector), with the same dataset, generator, seed and
paired random streams. Effects are seed-paired differences  condition - full,
summarized per (dataset, generator, window) with 95% Student-t intervals over
the five seeds, exactly as in the main analysis.

    python analyze_extensions_v2.py --ext-dir adaptation_controls_v2_ext \
                                    --main-dir adaptation_controls_v2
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

from analyze_adaptation_controls import METRICS, mean_interval
import run_extensions_v2 as ext

ROOT = Path(__file__).resolve().parents[1]
CONTRAST_NAMES = {
    "medoid": "medoid_vs_mean_compressor",
    "mask": "mask_vs_mean_compressor",
    "no_plausibility": "no_plausibility_vs_default",
    "ae_only": "ae_only_vs_ensemble",
    "if_only": "if_only_vs_ensemble",
    "rid_only": "rid_only_vs_ensemble",
    "gae_only": "gae_only_vs_ensemble",
}
HEADLINE = ["inspection_recall_at_k", "inspection_ndcg_at_k", "post_feedback_ndcg_at_k", "unrealism"]


def window_rows(df, keys):
    rows = []
    for window, sel in (("all", df), ("last10", df.tail(10))):
        row = dict(keys, window=window, rounds=len(sel),
                   mixed_feedback_rounds=int(((sel.inspection_top_k_tp > 0) & (sel.inspection_top_k_tp < sel.k)).sum()))
        row.update({m: sel[m].mean() for m in METRICS})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext-dir", default="adaptation_controls_v2_ext")
    ap.add_argument("--main-dir", default="adaptation_controls_v2")
    args = ap.parse_args()
    out, main_dir = Path(args.ext_dir).resolve(), Path(args.main_dir).resolve()
    manifest = json.loads((out / "study_manifest.json").read_text())
    if manifest["implementation_sha256"] != ext.implementation_hash(ROOT):
        raise SystemExit("Code changed since the extension study was planned.")

    rows, problems, matched = [], [], 0
    combos = list(itertools.product(manifest["datasets"], manifest["attackers"], manifest["seeds"]))
    for i, (d, a, s) in enumerate(combos, 1):
        ref_dir = main_dir / "runs" / d / a / f"seed_{s}" / "full"
        if not (ref_dir / "run_summary.json").exists():
            problems.append(f"missing main-study reference run: {ref_dir}")
            continue
        ref = pd.read_csv(ref_dir / "round_metrics.csv", float_precision="round_trip")
        rows += window_rows(ref, dict(dataset=d, attacker=a, seed=s, condition="full"))
        for c in manifest["conditions"]:
            dest, _, prov = ext.requested_run(ROOT, out, d, a, s, c)
            if not ext.completed_run(dest, prov):
                problems.append(f"missing extension run: {dest}")
                continue
            df = pd.read_csv(dest / "round_metrics.csv", float_precision="round_trip")
            if len(df) != len(ref) or not np.isfinite(df[METRICS].to_numpy()).all():
                problems.append(f"bad metrics: {dest}")
                continue
            # paired random streams: identical benign backgrounds and identical first attack batch
            if not ((df.background_sha256.values == ref.background_sha256.values).all()
                    and df.generated_sha256.iloc[0] == ref.generated_sha256.iloc[0]):
                problems.append(f"not matched to v2 full: {dest}")
                continue
            matched += 1
            rows += window_rows(df, dict(dataset=d, attacker=a, seed=s, condition=c))
        if i % 15 == 0:
            print(f"loaded {i}/{len(combos)} groups", flush=True)
    if problems:
        print("\n".join(problems[:50]))
        raise SystemExit(f"{len(problems)} problems; fix or rerun before analyzing.")

    runs = pd.DataFrame(rows)
    effects, diffs = [], []
    for (d, a, w), g in runs.groupby(["dataset", "attacker", "window"]):
        for metric in METRICS:
            wide = g.pivot(index="seed", columns="condition", values=metric)
            for c in manifest["conditions"]:
                delta = wide[c] - wide["full"]
                est, lo, hi = mean_interval(delta)
                effects.append(dict(dataset=d, attacker=a, window=w, contrast=CONTRAST_NAMES[c], condition=c,
                                    metric=metric, estimate=est, ci_low=lo, ci_high=hi, n_seeds=len(delta)))
                diffs += [dict(dataset=d, attacker=a, window=w, contrast=CONTRAST_NAMES[c], metric=metric,
                               seed=seed, difference=float(v)) for seed, v in delta.items()]
    effects, diffs = pd.DataFrame(effects), pd.DataFrame(diffs)

    summary = []
    for keys, g in runs.groupby(["dataset", "attacker", "condition", "window"]):
        row = dict(zip(("dataset", "attacker", "condition", "window"), keys), n_seeds=g.seed.nunique(),
                   mean_mixed_feedback_rounds=g.mixed_feedback_rounds.mean())
        for metric in METRICS:
            m, lo, hi = mean_interval(g[metric])
            row.update({f"{metric}_mean": m, f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
        summary.append(row)

    runs.to_csv(out / "ext_run_summary.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "ext_condition_summary.csv", index=False)
    effects.to_csv(out / "ext_paired_effects.csv", index=False)
    diffs.to_csv(out / "ext_paired_seed_differences.csv", index=False)
    validation = {"status": "passed", "extension_runs": matched, "reference": str(main_dir),
                  "checks": ["completed-run provenance and config", "finite metrics",
                             "benign backgrounds identical to v2 full in every round",
                             "first generated batch identical to v2 full"]}
    (out / "ext_validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    lines = ["# Extension study: effects relative to v2 `full` (all 30 rounds)", "",
             "Seed-paired difference condition - full, 95% t-interval over 5 seeds.", ""]
    sel = effects[(effects.window == "all") & effects.metric.isin(HEADLINE)]
    for metric in HEADLINE:
        lines += [f"## {metric}", "", "| dataset | generator | " + " | ".join(CONTRAST_NAMES[c] for c in manifest["conditions"]) + " |",
                  "|---|---|" + "---|" * len(manifest["conditions"])]
        for (d, a), g in sel[sel.metric == metric].groupby(["dataset", "attacker"]):
            cells = []
            for c in manifest["conditions"]:
                r = g[g.condition == c].iloc[0]
                cells.append(f"{r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]")
            lines.append(f"| {d} | {a} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "RESULTS_EXT.md").write_text("\n".join(lines))
    print(f"{matched} extension runs matched to v2 full; wrote {len(effects)} paired estimates and RESULTS_EXT.md")


if __name__ == "__main__":
    main()
