"""Validate matched adaptation controls and estimate paired seed-level effects."""

import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import argparse
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from omrq_evaluation import RANKING_KEYS, ranking_metrics
from run_adaptation_controls import CONDITIONS, implementation_hash, requested_run, completed_run


CONTRASTS = {
    "weights_with_fixed_generator": {"frozen_generator": 1, "frozen_both": -1},
    "weights_with_adaptive_generator": {"full": 1, "frozen_weights": -1},
    "generator_with_fixed_weights": {"frozen_weights": 1, "frozen_both": -1},
    "generator_with_adaptive_weights": {"full": 1, "frozen_generator": -1},
    "both_updates": {"full": 1, "frozen_both": -1},
    "similarity_total_effect": {"full": 1, "no_similarity": -1},
    "generator_weight_interaction": {"full": 1, "frozen_generator": -1, "frozen_weights": -1, "frozen_both": 1},
}
METRICS = [f"{stage}_{key}" for stage in ("inspection", "post_feedback") for key in RANKING_KEYS] + ["unrealism"]
LABELS = {"full": "Full", "frozen_generator": "Frozen generator", "frozen_weights": "Frozen weights",
          "frozen_both": "Both frozen", "no_similarity": "No similarity"}
DATA_LABELS = {"clearscope": "Clearscope", "apascal": "aPascal", "aid362": "AID362"}
ATTACKER_LABELS = {"candidate": "Candidate", "gan": "GAN-style", "diffusion": "Diffusion-style"}


def mean_interval(values):
    """A 95% Student-t interval across independent seed-level values."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Need finite seed-level values.")
    mean = float(values.mean())
    half = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan
    return mean, mean - half, mean + half


def paired_contrasts(run_summary, expected_seeds):
    """Pair whole-run/window means by seed, never treat rounds as replications."""
    effects, differences = [], []
    expected_seeds = sorted(expected_seeds)
    for (dataset, attacker, window), group in run_summary.groupby(["dataset", "attacker", "window"]):
        for metric in METRICS:
            wide = group.pivot(index="seed", columns="condition", values=metric)
            if set(wide.columns) != set(CONDITIONS) or sorted(wide.index.tolist()) != expected_seeds or wide.isna().any().any():
                raise ValueError("Unmatched/missing seed-level controls.")
            for name, coefficients in CONTRASTS.items():
                delta = sum(coefficient * wide[condition] for condition, coefficient in coefficients.items())
                estimate, low, high = mean_interval(delta)
                effects.append({"dataset": dataset, "attacker": attacker, "window": window,
                                "contrast": name, "metric": metric, "estimate": estimate,
                                "ci_low": low, "ci_high": high, "n_seeds": len(delta)})
                differences.extend({"dataset": dataset, "attacker": attacker, "window": window,
                                    "contrast": name, "metric": metric, "seed": seed, "difference": float(value)}
                                   for seed, value in delta.items())
    return pd.DataFrame(effects), pd.DataFrame(differences)


def load_and_validate(root, output, manifest, wait_for_runs=False):
    import torch
    import sklearn
    import scipy
    from omrq_loop import _array_fingerprint

    expected_hash = implementation_hash(root)
    if manifest["implementation_sha256"] != expected_hash:
        raise ValueError("Implementation changed since the study; analyze the matching implementation.")
    combinations = list(itertools.product(manifest["datasets"], manifest["attackers"], manifest["seeds"], manifest["conditions"]))
    frames = {}
    summaries = []
    checked_payloads = 0
    for i, (dataset, attacker, seed, condition) in enumerate(combinations, 1):
        destination, kwargs, provenance = requested_run(root, output, dataset, attacker, seed, condition)
        if wait_for_runs and not (destination / "run_summary.json").exists():
            print(f"Waiting for {dataset}/{attacker}/{seed}/{condition}", flush=True)
            deadline = time.monotonic() + 600
            while not (destination / "run_summary.json").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Run did not finish within 10 minutes: {destination}")
                time.sleep(1)
        if not completed_run(destination, provenance):
            raise ValueError(f"Missing run: {destination}")
        df = pd.read_csv(destination / "round_metrics.csv", float_precision="round_trip")
        cfg = json.loads((destination / "config.json").read_text())
        if not np.isfinite(df[METRICS].to_numpy()).all():
            raise ValueError(f"Non-finite study metrics in {destination}")
        np.testing.assert_allclose(df[[f"w_{n}" for n in ("ae", "if", "ocsvm", "rid")]].sum(axis=1), 1, atol=1e-12)
        assert (df[[f"w_{n}" for n in ("ae", "if", "ocsvm", "rid")]] >= 0).all().all()
        assert cfg["oracle_queries_per_round"] == 1
        if not kwargs["adapt_defender"]:
            np.testing.assert_allclose(df[[f"w_{n}" for n in ("ae", "if", "ocsvm", "rid")]], 0.25)
            assert not df.defender_weight_update_applied.any()
        if not kwargs["adapt_attacker"]:
            assert (df.generator_parameter_hash_before == cfg["initial_generator_parameter_hash"]).all()
            assert (df.generator_parameter_hash_after == cfg["initial_generator_parameter_hash"]).all()
            assert (df.generator_state_hash_after == cfg["initial_generator_state_hash"]).all()
            assert df.generator_summary_used_sha256.nunique() == 1
            assert not df.attacker_adaptation_enabled.any()
        elif attacker != "candidate":
            assert (df.generator_parameter_hash_before != df.generator_parameter_hash_after).any()
        np.testing.assert_array_equal(df.generator_parameter_hash_before.iloc[1:], df.generator_parameter_hash_after.iloc[:-1])
        if kwargs["lambda_sim"] == 0:
            for key in RANKING_KEYS:
                np.testing.assert_allclose(df[f"inspection_{key}"], df[f"post_feedback_{key}"], atol=1e-12)
        for _, row in df.iterrows():
            payload = pd.read_csv(destination / "payloads" / f"round_{int(row['round']):03d}.csv.gz", float_precision="round_trip")
            features = payload[[c for c in payload if c.startswith("X")]].to_numpy(dtype=np.float32)
            source = payload.source_generated.to_numpy()
            assert _array_fingerprint(features[source == 0]) == row.background_sha256
            assert _array_fingerprint(features[source == 1]) == row.generated_sha256
            scores = payload.base_score.to_numpy()
            assert _array_fingerprint(scores) == row.inspection_scores_sha256
            inspected = payload.inspected.to_numpy(dtype=bool)
            expected = np.zeros(len(payload), dtype=bool)
            expected[np.argsort(-scores)[:int(row['k'])]] = True
            np.testing.assert_array_equal(inspected, expected)
            assert payload.loc[inspected, "label"].sum() == row.inspection_top_k_tp == row.confirmed_tp_feedback
            assert inspected.sum() == row["k"]
            expected_update = bool(kwargs["adapt_defender"] and 0 < row.inspection_top_k_tp < row["k"])
            assert bool(row.defender_weight_update_applied) == expected_update
            components = payload[[f"component_score_{n}" for n in ("ae", "if", "ocsvm", "rid")]].to_numpy()
            weights = row[[f"scoring_w_{n}" for n in ("ae", "if", "ocsvm", "rid")]].to_numpy(dtype=float)
            np.testing.assert_allclose(components @ weights, scores, atol=1e-12)
            for stage, column in (("inspection", "base_score"), ("post_feedback", "post_feedback_score")):
                calculated = ranking_metrics(payload.label, source, payload[column], int(row["k"]), row.unrealism)
                for key in RANKING_KEYS:
                    np.testing.assert_allclose(row[f"{stage}_{key}"], calculated[key], atol=1e-12)
                    if stage == "post_feedback":
                        np.testing.assert_allclose(row[key], calculated[key], atol=1e-12)
            checked_payloads += 1
        frames[(dataset, attacker, seed, condition)] = df
        for window, selected in (("all", df), ("last10", df.tail(10))):
            summary = {"dataset": dataset, "attacker": attacker, "seed": seed, "condition": condition,
                       "window": window, "rounds": len(selected),
                       "mixed_feedback_rounds": int(((selected.inspection_top_k_tp > 0) & (selected.inspection_top_k_tp < selected.k)).sum()),
                       "weight_update_rounds": int(selected.defender_weight_update_applied.sum()),
                       "generator_parameter_change_rounds": int(((selected.generator_parameter_hash_before != selected.generator_parameter_hash_after) & (selected.generator_parameter_hash_before != "not_applicable")).sum())}
            summary.update({metric: selected[metric].mean() for metric in METRICS})
            summaries.append(summary)
        if i % 15 == 0:
            print(f"Validated {i}/{len(combinations)} runs, {checked_payloads} payloads", flush=True)

    matched_groups = 0
    for dataset, attacker, seed in itertools.product(manifest["datasets"], manifest["attackers"], manifest["seeds"]):
        group = {condition: frames[(dataset, attacker, seed, condition)] for condition in manifest["conditions"]}
        for df in group.values():
            np.testing.assert_array_equal(df.background_sha256, group["full"].background_sha256)
            for column in ("generated_sha256", "inspection_scores_sha256", "generator_parameter_hash_before"):
                assert df.iloc[0][column] == group["full"].iloc[0][column]
        np.testing.assert_array_equal(group["frozen_generator"].generated_sha256, group["frozen_both"].generated_sha256)
        matched_groups += 1
    validation = {
        "status": "passed", "runs": len(frames), "rounds": checked_payloads,
        "payloads_checked": checked_payloads, "matched_seed_groups": matched_groups,
        "implementation_sha256": expected_hash, "seed_replications": manifest["seeds"],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "torch": torch.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__},
        "checks": ["configuration/data/code hashes", "frozen generator parameters and buffers", "frozen weights",
                   "matched initial samples and scores", "matched benign backgrounds", "identical frozen-generator draws across weight controls",
                   "inspection membership", "saved scores and both metric stages", "no-similarity stage equality"],
    }
    return pd.DataFrame(summaries), frames, validation


def condition_summary(runs):
    rows = []
    for keys, group in runs.groupby(["dataset", "attacker", "condition", "window"]):
        row = dict(zip(("dataset", "attacker", "condition", "window"), keys))
        row["n_seeds"] = group.seed.nunique()
        row["mean_mixed_feedback_rounds"] = group.mixed_feedback_rounds.mean()
        row["mean_weight_update_rounds"] = group.weight_update_rounds.mean()
        row["mean_generator_parameter_change_rounds"] = group.generator_parameter_change_rounds.mean()
        for metric in METRICS:
            mean, low, high = mean_interval(group[metric])
            row.update({f"{metric}_mean": mean, f"{metric}_ci_low": low, f"{metric}_ci_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def write_plots(output, frames, effects, manifest):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = dict(zip(CONDITIONS, ("#2166ac", "#d6604d", "#4d9221", "#762a83", "#e6ab02")))
    trajectory_rows = []
    for (dataset, attacker, seed, condition), df in frames.items():
        piece = df[["round", "inspection_recall_at_k", "post_feedback_ndcg_at_k"]].copy()
        piece = piece.assign(dataset=dataset, attacker=attacker, seed=seed, condition=condition)
        trajectory_rows.append(piece)
    trajectories = pd.concat(trajectory_rows, ignore_index=True)
    average = trajectories.groupby(["dataset", "attacker", "condition", "round"], as_index=False)[["inspection_recall_at_k", "post_feedback_ndcg_at_k"]].mean()
    average.to_csv(output / "trajectory_seed_means.csv", index=False)
    for metric, label, ceiling in (("inspection_recall_at_k", "Original inspection recall@9", 0.72),
                                   ("post_feedback_ndcg_at_k", "Post-feedback nDCG@9", 1.03)):
        fig, axes = plt.subplots(len(manifest["datasets"]), len(manifest["attackers"]), figsize=(14, 9), squeeze=False, constrained_layout=True)
        for i, dataset in enumerate(manifest["datasets"]):
            for j, attacker in enumerate(manifest["attackers"]):
                ax = axes[i, j]
                for condition in manifest["conditions"]:
                    selected = average[(average.dataset == dataset) & (average.attacker == attacker) & (average.condition == condition)]
                    ax.plot(selected["round"], selected[metric], label=LABELS[condition], color=colors[condition], linewidth=1.6)
                ax.set_title(f"{DATA_LABELS[dataset]} / {ATTACKER_LABELS[attacker]}")
                ax.set_ylim(-0.01, ceiling)
                ax.grid(alpha=0.2)
                if i == len(manifest["datasets"]) - 1:
                    ax.set_xlabel("Round")
                if j == 0:
                    ax.set_ylabel(label)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
        fig.suptitle(f"{label}: mean of {len(manifest['seeds'])} matched seeds")
        fig.savefig(output / f"{metric}_trajectories.png", dpi=160)
        plt.close(fig)
    selections = [
        ("weights_with_fixed_generator", "inspection_recall_at_k", "Weight learning with fixed generator", "Change in inspection recall (pp)"),
        ("generator_with_fixed_weights", "inspection_fn_rate_at_k", "Generator adaptation with fixed weights", "Change in inspection escape rate (pp)"),
        ("similarity_total_effect", "post_feedback_ndcg_at_k", "Similarity: full minus no similarity", "Change in post-feedback nDCG (x100)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True, constrained_layout=True)
    pairs = list(itertools.product(manifest["datasets"], manifest["attackers"]))
    for ax, (contrast, metric, title, xlabel) in zip(axes, selections):
        selected = effects[(effects.window == "all") & (effects.contrast == contrast) & (effects.metric == metric)].set_index(["dataset", "attacker"]).loc[pairs]
        estimates = selected.estimate.to_numpy() * 100
        errors = np.vstack([estimates - selected.ci_low.to_numpy() * 100, selected.ci_high.to_numpy() * 100 - estimates])
        ax.errorbar(estimates, np.arange(len(pairs)), xerr=np.maximum(errors, 0), fmt="o", capsize=3, color="#2166ac")
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_yticks(np.arange(len(pairs)), [f"{DATA_LABELS[d]} / {ATTACKER_LABELS[a]}" for d, a in pairs])
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.suptitle("Paired seed-level effects: all-round means and 95% t intervals")
    fig.savefig(output / "paired_effects.png", dpi=160)
    plt.close(fig)


def write_report(output, effects, validation):
    lines = ["# Controlled adaptation comparisons", "", f"Completed **{validation['runs']} runs, {validation['rounds']:,} rounds, and {validation['matched_seed_groups']} matched dataset/generator/seed groups**. All saved payloads and control invariants passed validation.", "",
             "The study uses Clearscope, aPascal, and AID362; candidate, GAN-style, and diffusion-style generators; seeds 42–46; 30 rounds; inspection budget 9; and 13 generated positives against 512 benign rows per round. Every base detector is fitted once. Defender adaptation means ensemble-weight learning.", "",
             "## Controls", "", "| Condition | Generator feedback/adaptation | Ensemble weight learning | Similarity reranking |", "|---|---|---|---|",
             "| Full | Enabled | Enabled | Enabled |", "| Frozen generator | Disabled after identical initialization | Enabled | Enabled |",
             "| Frozen weights | Enabled | Disabled | Enabled |", "| Both frozen | Disabled after identical initialization | Disabled | Enabled |",
             "| No similarity | Enabled | Enabled | Disabled |", "",
             "Frozen generators continue drawing fresh samples from their initial distribution. For candidate sampling, freezing also disables summary-conditioned proposals and surrogate-guided selection. Current-round similarity remains active in both-frozen controls. The surrogate is fitted in every condition, but frozen generators do not consume it.", "",
             "Matched controls use identical initialization, benign batches, per-round generation randomness, and per-round adaptation randomness. Frozen-generator and both-frozen runs have identical generated rows throughout, allowing a direct weight-learning comparison on the same payloads. Updates omitted in one condition cannot shift another round's random draws.", "",
             "## Paired results", "", "The primary endpoint is original inspection recall averaged over all 30 rounds. Each interval uses five paired seed-level differences (Student-t, 95%); rounds are not treated as independent replications. Last-ten-round estimates are secondary and are supplied in the CSVs. Rates below are percentage-point differences; nDCG differences are multiplied by 100.", ""]
    condition_means = pd.read_csv(output / "condition_summary.csv")
    inspection = condition_means[condition_means.window == "all"].pivot(
        index=["dataset", "attacker"], columns="condition", values="inspection_recall_at_k_mean"
    )
    overview = ["## Observed inspection recall", "",
                "Mean original inspection recall across five seeds, in percent. The inspection ceiling is 9/13 = 69.23%.", "",
                "| Dataset | Generator | Full | Frozen generator | Frozen weights | Both frozen | No similarity |",
                "|---|---|---:|---:|---:|---:|---:|"]
    for (dataset, attacker), row in inspection.iterrows():
        overview.append(f"| {DATA_LABELS[dataset]} | {ATTACKER_LABELS[attacker]} | " + " | ".join(
            f"{row[condition]*100:.2f}" for condition in CONDITIONS
        ) + " |")
    overview.append("")
    index = lines.index("## Paired results")
    lines[index:index] = overview
    tables = [
        ("Weight learning on a fixed generator", "weights_with_fixed_generator", "inspection_recall_at_k", "Frozen-generator minus both-frozen inspection recall. Positive values favor weight learning."),
        ("Generator adaptation against fixed weights", "generator_with_fixed_weights", "inspection_fn_rate_at_k", "Frozen-weights minus both-frozen inspection escape rate. Positive values mean adaptive generation escaped inspection more often."),
        ("Similarity in the complete interaction", "similarity_total_effect", "post_feedback_ndcg_at_k", "Full minus no-similarity post-feedback nDCG. This includes downstream changes to the adaptive generator, as well as immediate reranking."),
        ("Weight learning with an adaptive generator", "weights_with_adaptive_generator", "inspection_recall_at_k", "Full minus frozen-weights inspection recall. Positive values favor weight learning when generator adaptation remains enabled."),
        ("Generator adaptation against adaptive weights", "generator_with_adaptive_weights", "inspection_fn_rate_at_k", "Full minus frozen-generator inspection escape rate. Positive values favor the generator; negative values favor the defender. Defender learning may respond to the changed generated samples."),
        ("Both updates over both-frozen control", "both_updates", "inspection_recall_at_k", "Full minus both-frozen inspection recall. Similarity feedback remains enabled in both conditions."),
        ("Generator and weight-learning interaction", "generator_weight_interaction", "inspection_recall_at_k", "Full minus frozen-generator minus frozen-weights plus both-frozen inspection recall. This difference of differences tests whether the effect of one update depends on the other."),
    ]
    for title, contrast, metric, explanation in tables:
        lines += [f"### {title}", "", explanation, "", "| Dataset | Generator | Paired difference | 95% interval |", "|---|---|---:|---:|"]
        selected = effects[(effects.window == "all") & (effects.contrast == contrast) & (effects.metric == metric)]
        for _, row in selected.iterrows():
            lines.append(f"| {DATA_LABELS[row.dataset]} | {ATTACKER_LABELS[row.attacker]} | {row.estimate*100:+.2f} | [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}] |")
        positive = int((selected.ci_low > 0).sum())
        negative = int((selected.ci_high < 0).sum())
        lines += ["", f"Intervals lie entirely above zero in {positive}/{len(selected)} settings, entirely below zero in {negative}/{len(selected)}, and include zero in {len(selected)-positive-negative}.", ""]
    lines += ["## Main findings", ""]
    for contrast, metric, description in (
        ("weights_with_adaptive_generator", "inspection_recall_at_k", "Enabling weight learning while generator adaptation remains active"),
        ("generator_with_fixed_weights", "inspection_fn_rate_at_k", "Enabling generator adaptation against fixed weights"),
        ("both_updates", "inspection_recall_at_k", "Enabling both updates over the both-frozen control"),
    ):
        selected = effects[(effects.window == "all") & (effects.contrast == contrast) & (effects.metric == metric)]
        up, down = int((selected.ci_low > 0).sum()), int((selected.ci_high < 0).sum())
        lines.append(f"- {description}: the paired interval is above zero in {up}/{len(selected)} settings, below zero in {down}/{len(selected)}, and includes zero in {len(selected)-up-down}.")
    lines += ["", "These controls support conditional benefits from defender weight learning. Generator adaptation can increase or decrease evasion, and the complete interaction does not improve defender recall in every dataset/generator setting.", "",
              "## Interpretation and limits", "",
              "Effects vary by dataset, generator, and which other mechanism is active. Inspect both weight-learning contrasts and both generator-adaptation contrasts in `paired_effects.csv`; `generator_weight_interaction` reports their factorial interaction. Positive defender recall and positive attacker escape have opposite interpretations.", "",
              "Generator evasion should be interpreted alongside the unrealism-proxy contrasts, which are also supplied. A rise in escape rate alone does not establish improved semantic attack validity. `condition_summary.csv` also reports how often mixed feedback permitted weight updates and how often neural parameters changed; the candidate sampler has no neural parameters.", "",
              "Post-feedback rankings use labels from the same round's initial inspection. They measure feedback-assisted prioritization, while original inspection metrics count what was actually inspected. The no-similarity contrast is a total closed-loop intervention; it does not isolate the immediate score bonus alone.", "",
              "Five seeds provide a small exploratory sample. Intervals assume independent seed-level replications and an approximately normal mean difference; no multiple-comparison adjustment is applied. The same fixed datasets are reused across seeds, and these experiments evaluate generated positives. They establish mechanism behavior in this simulation, not held-out real-attack generalization or end-to-end detector retraining.", "",
              "## Files and reproduction", "", "- `run_summary.csv`: each seed's all-round and last-ten-round means.",
              "- `condition_summary.csv`: condition means and seed-level intervals.", "- `paired_seed_differences.csv`: the actual matched differences used for inference.",
              "- `paired_effects.csv`: all seven contrasts, both windows, and both evaluation stages.", "- `validation.json`: configuration, payload, randomness, and frozen-state checks.",
              "- `paired_effects.png` and trajectory PNGs: effect intervals and seed-mean learning curves.", "",
              "```bash", "python -m unittest discover -s tests -v",
              "python experiments/run_adaptation_controls.py",
              "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python analysis/analyze_adaptation_controls.py", "```", "",
              "Existing historical and corrected-evaluation outputs are preserved. The study uses separately seeded random streams and single-worker IF execution; its matched contrasts compare fresh runs within this study. Full numerical inputs, settings, software versions, and hashes accompany the results.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", default="adaptation_controls")
    parser.add_argument("--wait-for-runs", action="store_true", help="Validate completed runs while the campaign is still running; wait up to ten minutes for each pending run.")
    args = parser.parse_args()
    output = Path(args.study_dir).resolve()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((output / "study_manifest.json").read_text())
    if set(manifest["conditions"]) != set(CONDITIONS):
        raise ValueError("Analysis requires all five matched controls.")
    runs, frames, validation = load_and_validate(root, output, manifest, wait_for_runs=args.wait_for_runs)
    effects, differences = paired_contrasts(runs, manifest["seeds"])
    runs.to_csv(output / "run_summary.csv", index=False)
    condition_summary(runs).to_csv(output / "condition_summary.csv", index=False)
    effects.to_csv(output / "paired_effects.csv", index=False)
    differences.to_csv(output / "paired_seed_differences.csv", index=False)
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    write_plots(output, frames, effects, manifest)
    write_report(output, effects, validation)
    print(f"Validated {validation['runs']} runs and {validation['rounds']} rounds; wrote {len(effects)} paired estimates and RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
