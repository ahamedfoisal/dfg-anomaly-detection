"""Regenerate the paper's Study 1 tables from the compact tables in results/.

Paired effects are recomputed from results/study1_main/run_summary.csv with the
original analysis code (paired_contrasts), so no raw run payloads are needed.
AUC effects come from results/study1_main/auc_paired_effects.csv.

    python analysis/make_paper_tables.py                 # writes results/paper_tables/*.md
    python analysis/make_paper_tables.py --check         # also compare with the shipped paired_effects

Tables (numbering as in arXiv:2612.11099):
  III  interval counts over the 33 dataset/generator settings, per contrast
  IV   inspection-recall interval counts by data family
  IX   per-setting weight-learning and generator-adaptation contrasts
  X    per-setting joint, interaction and similarity contrasts
  XI   statistical unrealism proxy by condition
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import json

import numpy as np
import pandas as pd

from analyze_adaptation_controls import paired_contrasts

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results" / "study1_main"
REGISTRY = json.loads((ROOT / "data" / "datasets_v2.json").read_text())
DATASET_ORDER = ["clearscope", "streamspot", "ciciomt2024", "kdd_probe", "kdd_u2r", "apascal", "aid362",
                 "reuters_corn", "monkeypox", "covertype", "celeba_bald"]
ATTACKERS = {"candidate": "Candidate", "gan": "GAN", "diffusion": "Diffusion"}
FAMILIES = ["provenance", "network", "categorical"]
CONTRASTS = [  # (contrast, label in the paper)
    ("weights_with_fixed_generator", "Weights given fixed generator"),
    ("weights_with_adaptive_generator", "Weights given adaptive generator"),
    ("generator_with_fixed_weights", "Generator given fixed weights"),
    ("generator_with_adaptive_weights", "Generator given adaptive weights"),
    ("both_updates", "Both updates vs. both frozen"),
    ("generator_weight_interaction", "Interaction"),
    ("similarity_total_effect", "Similarity (full - no sim.)"),
]
RECALL, ESCAPE, NDCG, AUC = "inspection_recall_at_k", "inspection_fn_rate_at_k", "post_feedback_ndcg_at_k", "inspection_auc"


def counts(rows):
    above, below = int((rows.ci_low > 0).sum()), int((rows.ci_high < 0).sum())
    return f"{above} / {below} / {len(rows) - above - below}"


def cell(row, identical, scale=100.0):
    if identical:
        return "0†"
    est, lo, hi = row.estimate * scale, row.ci_low * scale, row.ci_high * scale
    mark = "↑" if row.ci_low > 0 else "↓" if row.ci_high < 0 else ""
    fmt = lambda v: "0.0" if round(v, 1) == 0 else f"{v:+.1f}"
    return f"{fmt(est)}{mark} [{fmt(lo)}, {fmt(hi)}]"


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "paper_tables"))
    ap.add_argument("--check", action="store_true", help="compare recomputed effects with the shipped paired_effects")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(STUDY / "run_summary.csv", float_precision="round_trip")
    manifest = json.loads((STUDY / "study_manifest.json").read_text())
    effects, differences = paired_contrasts(runs, manifest["seeds"])
    auc = pd.read_csv(STUDY / "auc_paired_effects.csv")
    if args.check:
        shipped = pd.read_csv(STUDY / "paired_effects.csv.gz")
        keys = ["dataset", "attacker", "window", "contrast", "metric"]
        m = effects.merge(shipped, on=keys, suffixes=("", "_shipped"), validate="one_to_one")
        worst = max((m[c] - m[f"{c}_shipped"]).abs().max() for c in ("estimate", "ci_low", "ci_high"))
        assert len(m) == len(shipped) == len(effects), "effect tables do not line up"
        print(f"recomputed {len(effects)} paired effects; max abs difference from shipped table: {worst:.2e}")

    sel = lambda df, metric, window="all": df[(df.metric == metric) & (df.window == window)]
    # identical runs: every seed-level difference is exactly zero
    zero = (differences.assign(z=differences.difference == 0)
            .groupby(["dataset", "attacker", "window", "contrast", "metric"]).z.all())

    # Table III
    rows = []
    for c, label in CONTRASTS:
        e = effects[effects.contrast == c]
        rows.append([label, counts(sel(e, RECALL)), counts(sel(e, RECALL, "last10")), counts(sel(e, NDCG)),
                     counts(sel(auc[auc.contrast == c], AUC)), f"{100 * sel(e, RECALL).estimate.median():+.1f}"])
    t3 = markdown(["Contrast", "Inspection recall (all rounds)", "Inspection recall (last 10)",
                   "Post-feedback nDCG@9", "Inspection AUC", "Median (pp)"], rows)

    # Table IV
    family = {d: REGISTRY[d]["family"] for d in REGISTRY}
    rows = []
    for c, label in [x for x in CONTRASTS if x[0] != "generator_weight_interaction"]:
        e = sel(effects[effects.contrast == c], RECALL)
        rows.append([label] + [counts(e[e.dataset.map(family) == f]) for f in FAMILIES])
    t4 = markdown(["Contrast", "Provenance", "Network", "Tabular"], rows)

    def per_setting(columns):
        body, tallies = [], {i: [] for i in range(len(columns))}
        for d in DATASET_ORDER:
            for a, alabel in ATTACKERS.items():
                row = [REGISTRY[d]["label"], alabel]
                for i, (contrast, metric, scale) in enumerate(columns):
                    e = sel(effects[effects.contrast == contrast], metric)
                    r = e[(e.dataset == d) & (e.attacker == a)].iloc[0]
                    row.append(cell(r, bool(zero[(d, a, "all", contrast, metric)]), scale))
                    tallies[i].append(r)
                body.append(row)
        body.append(["Intervals >0 / <0 / incl. 0", ""] + [counts(pd.DataFrame(tallies[i])) for i in tallies])
        return body

    t9 = markdown(["Dataset", "Gen.", "W|G fixed (recall)", "W|G adapt (recall)", "G|W fixed (escape)", "G|W adapt (escape)"],
                  per_setting([("weights_with_fixed_generator", RECALL, 100), ("weights_with_adaptive_generator", RECALL, 100),
                               ("generator_with_fixed_weights", ESCAPE, 100), ("generator_with_adaptive_weights", ESCAPE, 100)]))
    t10 = markdown(["Dataset", "Gen.", "Both vs. frozen (recall)", "Interaction (recall)", "Similarity (nDCG x100)", "Similarity (recall)"],
                   per_setting([("both_updates", RECALL, 100), ("generator_weight_interaction", RECALL, 100),
                                ("similarity_total_effect", NDCG, 100), ("similarity_total_effect", RECALL, 100)]))

    # Table XI: unrealism proxy (x10^3), condition means over seeds and the adaptation effect
    means = runs[runs.window == "all"].groupby(["dataset", "attacker", "condition"]).unrealism.mean()
    eff = sel(effects[effects.contrast == "generator_with_fixed_weights"], "unrealism")
    rows = []
    for d in DATASET_ORDER:
        for a, alabel in ATTACKERS.items():
            r = eff[(eff.dataset == d) & (eff.attacker == a)].iloc[0]
            mark = "↑" if r.ci_low > 0 else "↓" if r.ci_high < 0 else ""
            rows.append([REGISTRY[d]["label"], alabel] + [f"{1e3 * means[(d, a, c)]:.1f}" for c in ("frozen_both", "frozen_weights", "full")]
                        + [f"{1e3 * r.estimate:+.2f}{mark} [{1e3 * r.ci_low:+.2f}, {1e3 * r.ci_high:+.2f}]"])
    t11 = markdown(["Data", "Gen.", "Init. (both frozen)", "Adapt (frozen weights)", "Full", "Adaptation effect"], rows)

    for name, text in (("table3_contrast_counts", t3), ("table4_family_counts", t4), ("table9_weights_generator", t9),
                       ("table10_joint_similarity", t10), ("table11_unrealism", t11)):
        (out / f"{name}.md").write_text(text)
    print(f"wrote 5 tables to {out}")


if __name__ == "__main__":
    main()
