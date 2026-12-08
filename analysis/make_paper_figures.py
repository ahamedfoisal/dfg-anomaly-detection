"""Regenerate the paper's data figures (Figs. 2-5 of arXiv:2612.11099) from results/.

Each figure is written as a PNG together with a CSV of the exact values it plots.

    python analysis/make_paper_figures.py            # writes results/paper_figures/

  Fig. 2  inspection recall@9 of the full loop, generator x defender (Studies 1 and 2)
  Fig. 3  held-out AUC of real anomalies: round 0, both frozen and full loop (Study 3)
  Fig. 4  Study 1 paired contrasts with 95% intervals, grouped by data family
  Fig. 5  seed-mean inspection recall@9 per round, all settings and conditions (Study 1)
"""
import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from analyze_adaptation_controls import mean_interval

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REGISTRY = json.loads((ROOT / "data" / "datasets_v2.json").read_text())
DATASETS = ["clearscope", "streamspot", "ciciomt2024", "kdd_probe", "kdd_u2r", "apascal", "aid362",
            "reuters_corn", "monkeypox", "covertype", "celeba_bald"]
FAMILY_LABEL = {"provenance": "provenance", "network": "network", "categorical": "tabular"}
ATTACKERS = {"candidate": "Candidate", "gan": "GAN-style", "diffusion": "Diffusion-style"}
DEFENDERS = {"full": "Ens.", "ae_only": "AE", "if_only": "IF", "rid_only": "RID", "gae_only": "GAE"}
CONDITIONS = {"full": "Full", "frozen_generator": "Frozen generator", "frozen_weights": "Frozen weights",
              "frozen_both": "Both frozen", "no_similarity": "No similarity"}
BLUE, ORANGE, GRAY = "#2166ac", "#e66101", "#999999"
CEILING = 9 / 13


def label(d):
    return REGISTRY[d]["label"]


def fig2(out):
    main = pd.read_csv(RES / "study1_main" / "run_summary.csv")
    ext = pd.read_csv(RES / "study2_extensions" / "ext_run_summary.csv")
    runs = pd.concat([main[main.condition == "full"], ext], ignore_index=True)
    runs = runs[(runs.window == "all") & runs.condition.isin(DEFENDERS)]
    values = (runs.groupby(["dataset", "attacker", "condition"]).inspection_recall_at_k.mean() * 100).rename("recall_pct").reset_index()
    values.to_csv(out / "fig2_defender_recall.csv", index=False)
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), constrained_layout=True)
    for ax, d in zip(axes.flat, DATASETS):
        grid = np.array([[values.query("dataset == @d and attacker == @a and condition == @c").recall_pct.iloc[0]
                          for c in DEFENDERS] for a in ATTACKERS])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=100 * CEILING)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] > 45 else "black", fontsize=10)
            best = int(np.argmax(grid[i]))
            ax.add_patch(Rectangle((best - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=ORANGE, linewidth=2))
        ax.set_xticks(range(len(DEFENDERS)), DEFENDERS.values())
        ax.set_yticks(range(len(ATTACKERS)), ATTACKERS.values())
        ax.set_title(f"{label(d)} ({FAMILY_LABEL[REGISTRY[d]['family']]})", fontsize=10)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "Orange box: best defender\nfor that generator\n\nInspection recall@9 (%),\nceiling 69.2",
                       transform=axes.flat[-1].transAxes, va="center")
    fig.savefig(out / "fig2_defender_recall.png", dpi=160)
    plt.close(fig)


def fig3(out):
    h = pd.read_csv(RES / "study3_holdout" / "heldout_run_summary.csv")
    h = h[h.stage == "feedback"]
    # generator-averaged per seed, then a 95% t-interval over the five seeds
    points = {"Round 0": h[(h.point == "round0") & (h.condition == "full")],
              "Both frozen, round 30": h[(h.point == "final") & (h.condition == "frozen_both")],
              "Full loop, round 30": h[(h.point == "final") & (h.condition == "full")]}
    rows = []
    for name, sel in points.items():
        per_seed = sel.groupby(["dataset", "seed"]).auc.mean()
        for d in DATASETS:
            m, lo, hi = mean_interval(per_seed.loc[d].to_numpy())
            rows.append(dict(dataset=d, point=name, auc=m, ci_low=lo, ci_high=hi))
    values = pd.DataFrame(rows)
    values.to_csv(out / "fig3_heldout_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    y = np.arange(len(DATASETS))
    for k, (name, color) in enumerate(zip(points, (GRAY, ORANGE, BLUE))):
        v = values[values.point == name].set_index("dataset").loc[DATASETS]
        ax.barh(y + (k - 1) * 0.27, v.auc, height=0.27, color=color, label=name,
                xerr=[v.auc - v.ci_low, v.ci_high - v.auc], capsize=2)
    ax.set_yticks(y, [label(d) for d in DATASETS])
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("Held-out AUC (real anomalies never seen by the loop)")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "fig3_heldout_auc.png", dpi=160)
    plt.close(fig)


def fig4(out):
    e = pd.read_csv(RES / "study1_main" / "paired_effects.csv.gz")
    panels = [("weights_with_fixed_generator", "inspection_recall_at_k", "Weights | fixed generator\n(recall)"),
              ("weights_with_adaptive_generator", "inspection_recall_at_k", "Weights | adaptive generator\n(recall)"),
              ("generator_with_fixed_weights", "inspection_fn_rate_at_k", "Generator | fixed weights\n(escape)"),
              ("generator_with_adaptive_weights", "inspection_fn_rate_at_k", "Generator | adaptive weights\n(escape)"),
              ("similarity_total_effect", "inspection_recall_at_k", "Similarity\n(recall)")]
    pairs = [(d, a) for d in DATASETS for a in ATTACKERS]
    sel = e[e.window == "all"].set_index(["contrast", "metric", "dataset", "attacker"]).sort_index()
    rows = [dict(contrast=c, metric=m, dataset=d, attacker=a, **(sel.loc[(c, m, d, a), ["estimate", "ci_low", "ci_high"]] * 100))
            for c, m, _ in panels for d, a in pairs]
    pd.DataFrame(rows).to_csv(out / "fig4_study1_contrasts.csv", index=False)
    fig, axes = plt.subplots(1, len(panels), figsize=(18, 10), sharey=True, constrained_layout=True)
    y = np.arange(len(pairs))
    for ax, (c, m, title) in zip(axes, panels):
        v = sel.loc[(c, m)].loc[pairs] * 100
        colors = np.where(v.ci_low > 0, BLUE, np.where(v.ci_high < 0, ORANGE, GRAY))
        for yi, (est, lo, hi, col) in enumerate(zip(v.estimate, v.ci_low, v.ci_high, colors)):
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=1.5)
            ax.plot(est, yi, "o", color=col, markersize=4)
        ax.axvline(0, color="black", linewidth=0.8)
        for boundary in (6, 15):  # provenance | network | tabular
            ax.axhline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("percentage points")
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, [f"{label(d)} / {ATTACKERS[a]}" for d, a in pairs], fontsize=8)
    axes[0].invert_yaxis()
    fig.savefig(out / "fig4_study1_contrasts.png", dpi=160)
    plt.close(fig)


def fig5(out):
    r = pd.read_csv(RES / "study1_main" / "round_metrics.csv.gz",
                    usecols=["dataset", "attacker", "seed", "condition", "round", "inspection_recall_at_k"])
    mean = r.groupby(["dataset", "attacker", "condition", "round"], as_index=False).inspection_recall_at_k.mean()
    mean.to_csv(out / "fig5_recall_trajectories.csv", index=False)
    colors = dict(zip(CONDITIONS, ("#2166ac", "#d6604d", "#4d9221", "#762a83", "#e6ab02")))
    fig, axes = plt.subplots(len(DATASETS), len(ATTACKERS), figsize=(12, 26), sharex=True, sharey=True, constrained_layout=True)
    for i, d in enumerate(DATASETS):
        for j, a in enumerate(ATTACKERS):
            ax = axes[i, j]
            for c, name in CONDITIONS.items():
                s = mean[(mean.dataset == d) & (mean.attacker == a) & (mean.condition == c)]
                ax.plot(s["round"], 100 * s.inspection_recall_at_k, color=colors[c], linewidth=1.3, label=name)
            ax.axhline(100 * CEILING, color="gray", linestyle=":", linewidth=1)
            ax.set_title(f"{label(d)} / {ATTACKERS[a]}", fontsize=9)
            ax.set_ylim(-2, 75)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Recall@9 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(out / "fig5_recall_trajectories.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(RES / "paper_figures"))
    out = Path(ap.parse_args().out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    for make in (fig2, fig3, fig4, fig5):
        make(out)
    print(f"wrote Figs. 2-5 (PNG + CSV) to {out}")


if __name__ == "__main__":
    main()
