"""Regenerate every table and figure of the v2 preprint from the HPC study outputs (data/).

Studies: Study 1 controls (825 runs), Study 2 detectors/ablations (1,155 runs), Study 3 held-out
real-anomaly study (825 runs), and payload-level AUC. All inputs are the CSVs written
by analyze_controls_v2.py, analyze_extensions_v2.py, analyze_holdout_v2.py and
compute_auc_v2.py; nothing is recomputed from raw runs except generator pooling of
seed-level differences (mean over the three generators per seed, then a t-interval).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA, TAB, FIG = HERE / "data", HERE / "tables", HERE / "figures"
FAMILY = [("Provenance", ["clearscope", "streamspot"]),
          ("Network", ["ciciomt2024", "kdd_probe", "kdd_u2r"]),
          ("Tabular", ["apascal", "aid362", "reuters_corn", "monkeypox", "covertype", "celeba_bald"])]
DS = [d for _, ds in FAMILY for d in ds]
DSL = {"clearscope": "Clearscope", "streamspot": "StreamSpot", "ciciomt2024": "CICIoMT2024",
       "kdd_probe": "KDD-probe", "kdd_u2r": "KDD-U2R", "apascal": "aPascal", "aid362": "AID362",
       "reuters_corn": "Reuters-corn", "monkeypox": "Monkeypox", "covertype": "Covertype",
       "celeba_bald": "CelebA-bald"}
FAM = {d: f for f, ds in FAMILY for d in ds}
AT = ["candidate", "gan", "diffusion"]
ATL = {"candidate": "Cand.", "gan": "GAN-st.", "diffusion": "Diff.-st."}
ATLL = {"candidate": "Candidate", "gan": "GAN-style", "diffusion": "Diffusion-style"}
CONDS = ["full", "frozen_generator", "frozen_weights", "frozen_both", "no_similarity"]
CL = {"full": "Full", "frozen_generator": "Frozen gen.", "frozen_weights": "Frozen wts.",
      "frozen_both": "Both frozen", "no_similarity": "No sim."}
COLORS = {"full": "#2a78d6", "frozen_generator": "#eb6834", "frozen_weights": "#1baf7a",
          "frozen_both": "#eda100", "no_similarity": "#e87ba4"}
STYLES = {"full": ("-", "o"), "frozen_generator": ("--", "s"), "frozen_weights": ("-.", "^"),
          "frozen_both": (":", "D"), "no_similarity": ((0, (5, 1, 1, 1)), "v")}
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#7a7a75"

cs = pd.read_csv(DATA / "condition_summary.csv")
pe = pd.read_csv(DATA / "paired_effects.csv")
tr = pd.read_csv(DATA / "trajectory_seed_means.csv")
auc = pd.read_csv(DATA / "auc_paired_effects.csv")
aucrun = pd.read_csv(DATA / "auc_run_summary.csv")
xe = pd.read_csv(DATA / "ext_paired_effects.csv")
xd = pd.read_csv(DATA / "ext_paired_seed_differences.csv")
he = pd.read_csv(DATA / "heldout_paired_effects.csv")
hc = pd.read_csv(DATA / "heldout_condition_summary.csv")
hs = pd.read_csv(DATA / "heldout_splits.csv")
inv = pd.read_csv(DATA / "dataset_inventory.csv").set_index("dataset")
rep = pd.read_csv(DATA / "v1_v2_reproduction.csv")
NUM = {}   # every number quoted in the text, written to data/paper_numbers.json


def tint(x):
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2 or np.allclose(x, x[0]):
        return m, m, m
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def get(df, **kw):
    sel = df
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    assert len(sel) == 1, (kw, len(sel))
    return sel.iloc[0]


def eff(d, a, contrast, metric, window="all", scale=100.0, df=None):
    r = get(pe if df is None else df, dataset=d, attacker=a, contrast=contrast, metric=metric, window=window)
    return r.estimate * scale, r.ci_low * scale, r.ci_high * scale


def fmt_eff(e, lo, hi, nd=1, ci=True):
    if abs(e) < 1e-12 and abs(lo) < 1e-12 and abs(hi) < 1e-12:
        return r"0$^{\dagger}$"
    sig = r"$^{\uparrow}$" if lo > 0 else (r"$^{\downarrow}$" if hi < 0 else "")
    s = f"{e:+.{nd}f}{sig}"
    if ci:
        s += f" [{lo:+.{nd}f}, {hi:+.{nd}f}]"
    s = s.replace("+-", "-")
    return s.replace("-0.0 ", "0.0 ").replace("-0.0$", "0.0$").replace("[-0.0,", "[0.0,").replace(", -0.0]", ", 0.0]")


def counts(sub):
    return int((sub.ci_low > 0).sum()), int((sub.ci_high < 0).sum()), int(((sub.ci_low <= 0) & (sub.ci_high >= 0)).sum())


def cmean(d, a, c, col, window="all"):
    return get(cs, dataset=d, attacker=a, condition=c, window=window)[col]


def write(name, body):
    (TAB / name).write_text(body)


def famrule(d, last):
    return [] if d == last else ([r"\midrule"] if any(d == ds[-1] for _, ds in FAMILY) else [])


# ------------------------------------------------------------------ datasets
def dataset_table():
    rows = []
    for fam, ds in FAMILY:
        rows.append(rf"\multicolumn{{11}}{{l}}{{\emph{{{fam}}}}} \\")
        for d in ds:
            r = inv.loc[d]
            used = f"{int(r.benign_rows_used):,}"
            rows.append(f"{DSL[d]} & {int(r.rows):,} & {int(r.features)} & {int(r.positives):,} ({r.positive_pct:.2f}) & "
                        f"{int(r.unique_positive_vectors):,} & {int(r.positive_rows_sharing_benign_vector):,} & "
                        f"{int(r.duplicate_feature_rows):,} & {used} & "
                        f"{r.benign_median_active:.0f} / {r.positive_median_active:.0f} ({r.positive_min_active:.0f}--{r.positive_max_active:.0f}) & "
                        f"{int(r.target_density_rho)} & {r.benign_share_at_least_rho_pct:.1f} \\\\")
    write("datasets.tex", "\n".join([
        r"\begin{table*}[t]\centering\caption{The eleven datasets. ``Pos.\ = benign'' counts positive rows whose full feature vector also occurs among benign rows (no feature-based detector can separate them); ``Dup.\ rows'' counts rows whose vector appears more than once. ``Benign used'' is the benign pool after the seeded 20{,}000-row cap for large tables. Generated rows are binarized to the target density $\rho$ (rounded mean active count of the real positives); the last column is the share of benign rows with at least $\rho$ active features. On CICIoMT2024, KDD-probe, KDD-U2R and Covertype every benign row has at least $\rho$ active features, so the last column carries no information there.}\label{tab:datasets}",
        r"\footnotesize\setlength{\tabcolsep}{3.4pt}\begin{tabular}{lrrrrrrrcrr}\toprule",
        r"Dataset & Rows & Feat. & \shortstack{Positives\\(\%)} & \shortstack{Unique\\pos.\ vec.} & \shortstack{Pos.\ =\\benign} & \shortstack{Dup.\\rows} & \shortstack{Benign\\used} & \shortstack{Median active, benign / pos.\\(pos.\ range)} & $\rho$ & \shortstack{Benign\\$\geq\rho$ (\%)} \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", ""]))


# ------------------------------------------------------------------ main study summary
SUMMARY = [("weights_with_fixed_generator", "Weights $\\mid$ fixed generator", +1),
           ("weights_with_adaptive_generator", "Weights $\\mid$ adaptive generator", +1),
           ("generator_with_fixed_weights", "Generator $\\mid$ fixed weights", -1),
           ("generator_with_adaptive_weights", "Generator $\\mid$ adaptive weights", -1),
           ("both_updates", "Both updates vs.\\ both frozen", +1),
           ("generator_weight_interaction", "Interaction", +1),
           ("similarity_total_effect", "Similarity (full $-$ no sim.)", +1)]


def summary_table():
    rows = []
    for c, lab, _ in SUMMARY:
        cells = []
        for df, m, w in ((pe, "inspection_recall_at_k", "all"), (pe, "inspection_recall_at_k", "last10"),
                         (pe, "post_feedback_ndcg_at_k", "all"), (auc, "inspection_auc", "all")):
            sub = df[(df.contrast == c) & (df.metric == m) & (df.window == w)]
            assert len(sub) == 33
            p, n, z = counts(sub)
            cells.append(f"{p} / {n} / {z}")
        sub = pe[(pe.contrast == c) & (pe.metric == "inspection_recall_at_k") & (pe.window == "all")]
        med = 100 * sub.estimate.median()
        NUM[f"summary_{c}"] = dict(zip(("recall_all", "recall_last10", "ndcg", "auc"), cells), median_pp=round(med, 2))
        rows.append(f"{lab} & {' & '.join(cells)} & {med:+.1f} \\\\".replace("+-", "-"))
    write("summary_counts.tex", "\n".join([
        r"\begin{table*}[t]\centering\caption{Study~1: number of the 33 dataset/generator settings whose 95\% paired seed-level interval lies above / below / across zero, for each contrast. Inspection metrics use the scores that chose the inspected records; nDCG is post-feedback; AUC is computed over the whole payload from saved scores. The last column is the median effect on inspection recall over the 33 settings. For the two generator contrasts, a \emph{negative} effect means that generator adaptation lowered the defender's recall, i.e.\ increased evasion.}\label{tab:summary}",
        r"\footnotesize\setlength{\tabcolsep}{5pt}\begin{tabular}{lccccr}\toprule",
        r"Contrast & \shortstack{Inspection recall\\all rounds} & \shortstack{Inspection recall\\last 10 rounds} & \shortstack{Post-feedback\\nDCG@9} & \shortstack{Inspection\\AUC} & \shortstack{Median\\(pp)} \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", ""]))


def family_table():
    rows = []
    for c, lab, _ in SUMMARY[:5] + SUMMARY[6:]:
        cells = []
        for fam, ds in FAMILY:
            sub = pe[(pe.contrast == c) & (pe.metric == "inspection_recall_at_k") & (pe.window == "all") & pe.dataset.isin(ds)]
            p, n, z = counts(sub)
            cells.append(f"{p} / {n} / {z}")
        rows.append(f"{lab} & {' & '.join(cells)} \\\\")
    ns = [3 * len(ds) for _, ds in FAMILY]
    write("family_counts.tex", "\n".join([
        r"\begin{table}[t]\centering\caption{Inspection-recall contrasts by data family (intervals above / below / across zero; all rounds). Numbers of settings: " + ", ".join(f"{f} {n}" for (f, _), n in zip(FAMILY, ns)) + r".}\label{tab:family}",
        r"\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{lccc}\toprule",
        "Contrast & " + " & ".join(f for f, _ in FAMILY) + r" \\\midrule", *rows,
        r"\bottomrule\end{tabular}\end{table}", ""]))


# ------------------------------------------------------------------ appendix tables
def means_table():
    rows = []
    for d in DS:
        for i, a in enumerate(AT):
            vals = [100 * cmean(d, a, c, "inspection_recall_at_k_mean") for c in CONDS]
            mf = [cmean(d, a, c, "mean_mixed_feedback_rounds") for c in CONDS]
            first = rf"\multirow{{3}}{{*}}{{{DSL[d]}}}" if i == 0 else ""
            rows.append(f"{first} & {ATLL[a]} & " + " & ".join(f"{v:.2f}" for v in vals) + " & "
                        + " & ".join(f"{v:.1f}" for v in mf) + r" \\")
        rows += famrule(d, DS[-1])
    head = " & ".join(CL[c] for c in CONDS)
    write("condition_means.tex", "\n".join([
        r"\begin{table*}[p]\centering\caption{Seed-mean inspection recall@9 (\%) over all 30 rounds, and mean number of rounds (of 30) whose inspected set contained both a positive and a negative, the precondition for a weight update. The recall ceiling is $9/13=69.23\%$.}\label{tab:means}",
        r"\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{llrrrrr|rrrrr}\toprule",
        r" & & \multicolumn{5}{c|}{Inspection recall@9 (\%)} & \multicolumn{5}{c}{Mixed-feedback rounds} \\",
        rf"Dataset & Generator & {head} & {head} \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", ""]))


PRIMARY = [("weights_with_fixed_generator", "inspection_recall_at_k", r"$W\mid G_{\text{fixed}}$ (recall)"),
           ("weights_with_adaptive_generator", "inspection_recall_at_k", r"$W\mid G_{\text{adapt}}$ (recall)"),
           ("generator_with_fixed_weights", "inspection_fn_rate_at_k", r"$G\mid W_{\text{fixed}}$ (escape)"),
           ("generator_with_adaptive_weights", "inspection_fn_rate_at_k", r"$G\mid W_{\text{adapt}}$ (escape)")]
JOINT = [("both_updates", "inspection_recall_at_k", r"Both vs.\ frozen (recall)"),
         ("generator_weight_interaction", "inspection_recall_at_k", "Interaction (recall)"),
         ("similarity_total_effect", "post_feedback_ndcg_at_k", r"Similarity (nDCG$\times$100)"),
         ("similarity_total_effect", "inspection_recall_at_k", "Similarity (recall)")]


def effect_table(spec, name, caption, label):
    rows = []
    for d in DS:
        for i, a in enumerate(AT):
            first = rf"\multirow{{3}}{{*}}{{{DSL[d]}}}" if i == 0 else ""
            rows.append(f"{first} & {ATLL[a]} & " + " & ".join(fmt_eff(*eff(d, a, c, m)) for c, m, _ in spec) + r" \\")
        rows += famrule(d, DS[-1])
    cnt = []
    for c, m, _ in spec:
        p, n, z = counts(pe[(pe.contrast == c) & (pe.metric == m) & (pe.window == "all")])
        cnt.append(f"{p} / {n} / {z}")
    write(name, "\n".join([
        rf"\begin{{table*}}[p]\centering\caption{{{caption}}}\label{{{label}}}",
        r"\scriptsize\setlength{\tabcolsep}{2.6pt}\begin{tabular}{llcccc}\toprule",
        "Dataset & Generator & " + " & ".join(h for _, _, h in spec) + r" \\\midrule",
        *rows, r"\midrule", r"\multicolumn{2}{l}{Intervals $>0$ / $<0$ / incl.\ 0} & " + " & ".join(cnt) + r" \\",
        r"\bottomrule\end{tabular}\end{table*}", ""]))


def unrealism_table():
    rows = []
    for d in DS:
        for i, a in enumerate(AT):
            first = rf"\multirow{{3}}{{*}}{{{DSL[d]}}}" if i == 0 else ""
            u = [1000 * cmean(d, a, c, "unrealism_mean") for c in ("frozen_both", "frozen_weights", "full")]
            e = fmt_eff(*eff(d, a, "generator_with_fixed_weights", "unrealism", scale=1000.0), nd=2)
            rows.append(f"{first} & {ATLL[a]} & {u[0]:.1f} & {u[1]:.1f} & {u[2]:.1f} & {e} \\\\")
        rows += famrule(d, DS[-1])
    sub = pe[(pe.contrast == "generator_with_fixed_weights") & (pe.metric == "unrealism") & (pe.window == "all")]
    for a in AT:
        NUM[f"unrealism_gen_fixedW_{a}"] = counts(sub[sub.attacker == a])
    write("unrealism.tex", "\n".join([
        r"\begin{table}[p]\centering\caption{Statistical unrealism proxy ($\times10^{3}$). Init.: both frozen; Adapt: frozen weights; Full: both updates. Last column: paired frozen-weights $-$ both-frozen contrast (effect of generator adaptation).}\label{tab:unrealism}",
        r"\scriptsize\setlength{\tabcolsep}{2pt}\begin{tabular}{llrrrc}\toprule",
        r"Data & Gen. & Init. & Adapt & Full & Adaptation effect \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table}", ""]))


# ------------------------------------------------------------------ extension study
EXT = [("ae_only_vs_ensemble", "AE only"), ("if_only_vs_ensemble", "IF only"), ("rid_only_vs_ensemble", "RID only"),
       ("gae_only_vs_ensemble", "GAE only"), ("medoid_vs_mean_compressor", "Medoid compressor"),
       ("mask_vs_mean_compressor", "Mask compressor"), ("no_plausibility_vs_default", "No plausibility ($\\lambda_{\\text{real}}=0$)")]


def ext_tables():
    rows = []
    for c, lab in EXT:
        cells = []
        for m, df in (("inspection_recall_at_k", xe), ("post_feedback_ndcg_at_k", xe), ("unrealism", xe)):
            sub = df[(df.contrast == c) & (df.metric == m) & (df.window == "all")]
            assert len(sub) == 33, (c, m, len(sub))
            p, n, z = counts(sub)
            cells.append(f"{p} / {n} / {z}")
        sub = xe[(xe.contrast == c) & (xe.metric == "inspection_recall_at_k") & (xe.window == "all")]
        med = 100 * sub.estimate.median()
        ident = int((sub.estimate.abs() < 1e-12).sum())
        NUM[f"ext_{c}"] = dict(zip(("recall", "ndcg", "unrealism"), cells), median_pp=round(med, 2), identical=ident)
        rows.append(f"{lab} & {' & '.join(cells)} & {med:+.1f} \\\\".replace("+-", "-"))
        if c == "gae_only_vs_ensemble":
            rows.append(r"\midrule")
    write("ext_summary.tex", "\n".join([
        r"\begin{table}[t]\centering\caption{Study~2: each condition changes one setting of the full loop; effects are seed-paired differences condition $-$ full over the 33 settings (intervals above / below / across zero, all rounds). Single-detector rows replace the AE/IF/OC-SVM/RID ensemble; positive recall means the single detector beat the ensemble. Last column: median effect on inspection recall (pp).}\label{tab:ext}",
        r"\scriptsize\setlength{\tabcolsep}{2.4pt}\begin{tabular}{lcccr}\toprule",
        r"Condition & \shortstack{Insp.\\recall} & \shortstack{Post-fb.\\nDCG} & \shortstack{Unreal-\\ism} & \shortstack{Med.\\(pp)} \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table}", ""]))

    # generator-pooled single-detector comparison per dataset (seed-level pooling)
    sub = xd[(xd.window == "all") & (xd.metric == "inspection_recall_at_k")]
    rows = []
    for d in DS:
        cells = []
        for c, lab in EXT[:4]:
            s = sub[(sub.dataset == d) & (sub.contrast == c)].groupby("seed").difference.mean()
            e, lo, hi = (100 * v for v in tint(s))
            cells.append(fmt_eff(e, lo, hi, nd=1, ci=False))
            NUM[f"det_{d}_{c}"] = [round(e, 2), round(lo, 2), round(hi, 2)]
        full = 100 * np.mean([cmean(d, a, "full", "inspection_recall_at_k_mean") for a in AT])
        rows.append(f"{DSL[d]} & {full:.1f} & " + " & ".join(cells) + r" \\")
        rows += famrule(d, DS[-1])
    write("detectors.tex", "\n".join([
        r"\begin{table}[t]\centering\caption{Single detectors against the ensemble: inspection recall of the full loop with one detector minus the full loop with the ensemble (pp, all rounds), averaged over the three generators per seed; $\uparrow$/$\downarrow$: 95\% interval over the five seeds above/below zero. First column: ensemble recall (\%), generator-averaged.}\label{tab:detectors}",
        r"\scriptsize\setlength{\tabcolsep}{2.6pt}\begin{tabular}{lrcccc}\toprule",
        r"Dataset & Ens. & AE & IF & RID & GAE \\\midrule", *rows, r"\bottomrule\end{tabular}\end{table}", ""]))

    rows = []
    for d in DS:
        for i, a in enumerate(AT):
            first = rf"\multirow{{3}}{{*}}{{{DSL[d]}}}" if i == 0 else ""
            cells = [fmt_eff(*eff(d, a, c, "inspection_recall_at_k", df=xe), ci=False) for c, _ in EXT]
            rows.append(f"{first} & {ATLL[a]} & " + " & ".join(cells) + r" \\")
        rows += famrule(d, DS[-1])
    write("ext_full.tex", "\n".join([
        r"\begin{table*}[p]\centering\caption{Study~2, per setting: condition $-$ full on inspection recall (pp, all rounds, $n=5$ seeds). $\uparrow$/$\downarrow$: interval above/below zero; $^{\dagger}$: identical runs (the candidate sampler does not use $\lambda_{\text{real}}$).}\label{tab:extfull}",
        r"\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{llccccccc}\toprule",
        "Dataset & Generator & " + " & ".join(l.replace(" ($\\lambda_{\\text{real}}=0$)", "") for _, l in EXT) + r" \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", ""]))


# ------------------------------------------------------------------ held-out study
def heldout_table():
    rows = []
    for d in DS:
        sp = hs[hs.dataset == d]
        g = lambda cond, point, col: get(hc, dataset=d, attacker="all", condition=cond, stage="feedback", point=point)[col]
        a0, af, ab = g("full", "round0", "auc_mean"), g("full", "final", "auc_mean"), g("frozen_both", "final", "auc_mean")

        def he_(contrast, metric, point="final"):
            r = get(he, dataset=d, attacker="all", stage="feedback", point=point, contrast=contrast, metric=metric)
            return r.estimate, r.ci_low, r.ci_high
        both_auc = he_("both_updates", "auc")
        both_ap = he_("both_updates", "ap")
        both_rp = he_("both_updates", "r_precision")
        gain = he_("learning_gain_full", "auc", "final_minus_round0")
        twins = sp.heldout_positives_identical_to_some_benign / sp.heldout_positives
        npos = f"{int(sp.heldout_positives.min())}" + ("" if sp.heldout_positives.nunique() == 1 else f"--{int(sp.heldout_positives.max())}")
        NUM[f"heldout_{d}"] = dict(auc_r0=round(a0, 3), auc_full=round(af, 3), auc_frozen=round(ab, 3),
                                   both_auc=[round(v, 3) for v in both_auc], both_ap=[round(v, 3) for v in both_ap],
                                   both_rp=[round(v, 3) for v in both_rp], gain_auc=[round(v, 3) for v in gain],
                                   twins_pct=round(100 * twins.mean(), 1))
        f = lambda t: fmt_eff(*(100 * v for v in t), nd=1)
        prev = 100 * sp.eval_prevalence
        prevs = f"{prev.min():.1f}" if prev.max() - prev.min() < 0.05 else f"{prev.min():.1f}--{prev.max():.1f}"
        rows.append(f"{DSL[d]} & {npos} & {prevs} & {100 * twins.mean():.0f} & {a0:.3f} & {ab:.3f} & {af:.3f} & {f(both_auc)} & {f(both_ap)} & {f(both_rp)} & {f(gain)} \\\\")
        rows += famrule(d, DS[-1])
    for m in ("auc", "ap", "r_precision"):
        sub = he[(he.attacker == "all") & (he.stage == "feedback") & (he.point == "final") & (he.contrast == "both_updates") & (he.metric == m)]
        NUM[f"heldout_counts_both_{m}"] = counts(sub)
        sub = he[(he.attacker != "all") & (he.stage == "feedback") & (he.point == "final") & (he.contrast == "both_updates") & (he.metric == m)]
        NUM[f"heldout_counts_both_{m}_per_setting"] = counts(sub)
    write("heldout.tex", "\n".join([
        r"\begin{table*}[t]\centering\caption{Held-out real anomalies. Before any fitting, half of the distinct positive vectors (at most 500 rows) and 20\% of benign rows (at most 5{,}000) are withheld; the loop never sees them. Values are generator-averaged, feedback stage (base score plus similarity to all generated attacks confirmed so far). ``Prevalence'' is the share of real anomalies in the held-out set (held-out positives over held-out positives plus held-out benign rows); AP depends on it. ``Twin'' is the share of held-out positives with an identical benign vector. AUC columns: full loop at round 0 (fitted detectors, uniform weights, before any interaction), both-frozen and full loop after round 30. Contrasts in AUC/AP/R-precision points ($\times100$), 95\% interval over 5 seeds; ``Gain'' is full-loop AUC after round 30 minus round 0. $^{\dagger}$: identical in every seed and condition (StreamSpot is separated perfectly from round 0).}\label{tab:heldout}",
        r"\scriptsize\setlength{\tabcolsep}{2.2pt}\begin{tabular}{lrrrrrrcccc}\toprule",
        r" & & & & \multicolumn{3}{c}{Held-out AUC} & \multicolumn{3}{c}{Full $-$ both frozen (round 30)} & \\\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Dataset & \shortstack{Held-out\\pos.} & \shortstack{Preval-\\ence (\%)} & \shortstack{Twin\\(\%)} & Round 0 & \shortstack{Both\\frozen} & Full & AUC & AP & R-precision & Gain (AUC) \\\midrule",
        *rows, r"\bottomrule\end{tabular}\end{table*}", ""]))


# ------------------------------------------------------------------ figures
def forest_figure():
    spec = [("weights_with_fixed_generator", "inspection_recall_at_k", "Weights | fixed gen.\n(recall, pp)"),
            ("weights_with_adaptive_generator", "inspection_recall_at_k", "Weights | adaptive gen.\n(recall, pp)"),
            ("generator_with_fixed_weights", "inspection_fn_rate_at_k", "Generator | fixed wts.\n(escape, pp)"),
            ("generator_with_adaptive_weights", "inspection_fn_rate_at_k", "Generator | adaptive wts.\n(escape, pp)"),
            ("both_updates", "inspection_recall_at_k", "Both vs. both frozen\n(recall, pp)")]
    settings = [(d, a) for d in DS for a in AT]
    labels = [f"{DSL[d]} / {ATLL[a]}" for d, a in settings]
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 7.4), sharey=True)
    for ax, (c, m, title) in zip(axes, spec):
        for y, (d, a) in enumerate(settings):
            e, lo, hi = eff(d, a, c, m)
            col = BLUE if lo > 0 else (ORANGE if hi < 0 else GRAY)
            ax.plot([lo, hi], [y, y], color=col, lw=1.3, solid_capstyle="round")
            ax.plot(e, y, "o", color=col, markersize=3.2, markeredgecolor="white", markeredgewidth=0.5)
        for b in (6, 15):
            ax.axhline(b - 0.5, color="#c9c9c4", lw=0.6)
        ax.axvline(0, color="#3d3d3a", lw=0.7)
        ax.set_title(title, fontsize=6.6)
        ax.tick_params(labelsize=5.8, length=2)
        ax.grid(axis="x", color="#ececea", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(settings)))
    axes[0].set_yticklabels(labels, fontsize=5.6)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.5)
    fig.savefig(FIG / "paired_effects_forest.pdf")
    plt.close(fig)


def trajectory_figure():
    fig, axes = plt.subplots(11, 3, figsize=(7.16, 9.3), sharex=True)
    for i, d in enumerate(DS):
        for j, a in enumerate(AT):
            ax = axes[i, j]
            for c in CONDS:
                s = tr[(tr.dataset == d) & (tr.attacker == a) & (tr.condition == c)].sort_values("round")
                ls, mk = STYLES[c]
                ax.plot(s["round"], 100 * s.inspection_recall_at_k, color=COLORS[c], lw=0.9, ls=ls,
                        marker=mk, markersize=1.8, markevery=6, label=CL[c])
            ax.axhline(100 * 9 / 13, color=GRAY, lw=0.5, ls=(0, (2, 2)))
            ax.set_ylim(-3, 73)
            ax.set_yticks([0, 35, 70])
            ax.set_xlim(0.5, 30.5)
            ax.tick_params(labelsize=5.8, length=1.5, pad=1)
            ax.set_title(f"{DSL[d]} / {ATLL[a]}", fontsize=6.6, pad=1.5, loc="left")
            ax.grid(axis="y", color="#ececea", lw=0.4)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if j == 0:
                ax.set_ylabel("Recall (%)", fontsize=6)
            if i == 10:
                ax.set_xlabel("Round", fontsize=6.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.55, w_pad=0.8)
    fig.savefig(FIG / "trajectories_inspection_recall.pdf")
    plt.close(fig)


def heldout_figure():
    """Held-out AUC: round 0 vs. round 30 (frozen and full), generator-averaged, with seed intervals."""
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    ys = np.arange(len(DS))
    for y, d in enumerate(DS):
        r0 = get(hc, dataset=d, attacker="all", condition="full", stage="feedback", point="round0")
        fb = get(hc, dataset=d, attacker="all", condition="frozen_both", stage="feedback", point="final")
        fu = get(hc, dataset=d, attacker="all", condition="full", stage="feedback", point="final")
        ax.plot([r0.auc_mean, fu.auc_mean], [y, y], color="#d0d0cc", lw=1.0, zorder=1)
        ax.plot(r0.auc_mean, y, "o", ms=3.6, mfc="white", mec="#3d3d3a", mew=0.8, zorder=3, label="Round 0" if y == 0 else None)
        ax.errorbar(fb.auc_mean, y + 0.18, xerr=[[fb.auc_mean - fb.auc_ci_low], [fb.auc_ci_high - fb.auc_mean]], fmt="D",
                    ms=3, color="#eda100", elinewidth=0.8, capsize=0, zorder=2, label="Both frozen, round 30" if y == 0 else None)
        ax.errorbar(fu.auc_mean, y - 0.18, xerr=[[fu.auc_mean - fu.auc_ci_low], [fu.auc_ci_high - fu.auc_mean]], fmt="o",
                    ms=3.2, color=BLUE, elinewidth=0.8, capsize=0, zorder=2, label="Full loop, round 30" if y == 0 else None)
    for b in (2, 5):
        ax.axhline(b - 0.5, color="#e2e2df", lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([DSL[d] for d in DS], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Held-out AUC (real anomalies never seen by the loop)", fontsize=6.5)
    ax.tick_params(labelsize=6, length=2)
    ax.grid(axis="x", color="#ececea", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5.6, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "heldout_auc.pdf")
    plt.close(fig)


def detector_heatmap():
    """Capstone-style heatmap: mean inspection recall (%) per generator x defender, one panel per dataset."""
    xc = pd.read_csv(DATA / "ext_condition_summary.csv")
    xc = xc[xc.window == "all"]
    dets = [("full", "Ens."), ("ae_only", "AE"), ("if_only", "IF"), ("rid_only", "RID"), ("gae_only", "GAE")]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f3f7fc", "#b9d3f0", "#5f9be0", "#1f5fb0", "#0b2f63"])
    fig, axes = plt.subplots(4, 3, figsize=(7.16, 6.9))
    for ax, d in zip(axes.flat, DS):
        M = np.array([[100 * get(xc, dataset=d, attacker=a, condition=c)["inspection_recall_at_k_mean"] for c, _ in dets] for a in AT])
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100 * 9 / 13, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.4,
                        color="white" if M[i, j] > 38 else "#1a1a19")
        best = M.max(axis=1)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] >= best[i] - 1e-9 and best[i] > 0.5:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#eb6834", lw=1.1))
        ax.set_xticks(range(len(dets)))
        ax.set_xticklabels([l for _, l in dets], fontsize=6)
        ax.set_yticks(range(3))
        ax.set_yticklabels([ATLL[a] for a in AT], fontsize=6)
        ax.tick_params(length=0, pad=1.5)
        ax.set_title(f"{DSL[d]} ({FAM[d].lower()})", fontsize=7, pad=2.5)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    cax_ax = axes.flat[-1]
    cax_ax.axis("off")
    cb = fig.colorbar(im, ax=cax_ax, orientation="horizontal", fraction=0.35, pad=0.0, aspect=14)
    cb.set_label("Inspection recall@9 (%), ceiling 69.2", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    cax_ax.text(0.5, 0.95, "Orange box: best defender\nfor that generator", ha="center", va="top",
                fontsize=6.3, transform=cax_ax.transAxes, color="#3d3d3a")
    fig.tight_layout(h_pad=0.9, w_pad=0.9)
    fig.savefig(FIG / "detector_heatmap.pdf")
    plt.close(fig)


def reproduction_numbers():
    cols = [c for c in rep.columns if c.startswith("absdiff")]
    NUM["repro_rows"] = len(rep)
    NUM["repro_identical_rows"] = int((rep[cols] == 0).all(axis=1).sum())
    frozen = rep[rep.condition.isin(["frozen_both", "frozen_generator"])]
    NUM["repro_max_absdiff_recall_frozen"] = round(float(frozen.absdiff_inspection_recall_at_k.max()), 4)
    NUM["repro_max_absdiff_recall"] = round(float(rep.absdiff_inspection_recall_at_k.max()), 4)
    old = pd.read_csv(HERE.parent / "paper" / "data" / "paired_effects.csv")
    m = old.merge(pe[pe.dataset.isin(old.dataset.unique())], on=["dataset", "attacker", "window", "contrast", "metric"], suffixes=("_1", "_2"))
    cls = lambda r, s: 1 if r["ci_low" + s] > 0 else (-1 if r["ci_high" + s] < 0 else 0)
    for met in ("inspection_recall_at_k", "post_feedback_ndcg_at_k"):
        x = m[(m.metric == met) & (m.window == "all")]
        same = np.mean([cls(r, "_1") == cls(r, "_2") for _, r in x.iterrows()])
        NUM[f"repro_{met}"] = dict(n=len(x), corr=round(float(x.estimate_1.corr(x.estimate_2)), 4), same_class=round(float(same), 3),
                                   flips_opposite=int(sum(cls(r, "_1") * cls(r, "_2") < 0 for _, r in x.iterrows())))


def misc_numbers():
    # inspection AUC of generated attacks below 0.5 (evasion) under the full loop
    r = aucrun[(aucrun.window == "all")].groupby(["dataset", "attacker", "condition"]).inspection_auc.mean().reset_index()
    full = r[r.condition == "full"]
    NUM["auc_full_below_half"] = [f"{DSL[d]}/{ATLL[a]}:{v:.3f}" for d, a, v in full[full.inspection_auc < 0.5][["dataset", "attacker", "inspection_auc"]].itertuples(index=False)]
    fb = r[r.condition == "frozen_both"]
    NUM["auc_frozen_below_half"] = [f"{DSL[d]}/{ATLL[a]}:{v:.3f}" for d, a, v in fb[fb.inspection_auc < 0.5][["dataset", "attacker", "inspection_auc"]].itertuples(index=False)]
    by = r.groupby(["dataset", "condition"]).inspection_auc.mean().unstack()
    NUM["auc_by_dataset"] = by.round(3).to_dict(orient="index")
    # generator contrast by generator type
    sub = pe[(pe.contrast == "generator_with_fixed_weights") & (pe.metric == "inspection_recall_at_k") & (pe.window == "all")]
    NUM["gen_fixedW_by_attacker"] = {a: counts(sub[sub.attacker == a]) for a in AT}
    sub = pe[(pe.contrast == "generator_with_adaptive_weights") & (pe.metric == "inspection_recall_at_k") & (pe.window == "all")]
    NUM["gen_adaptW_by_attacker"] = {a: counts(sub[sub.attacker == a]) for a in AT}
    sub = pe[(pe.contrast == "both_updates") & (pe.metric == "inspection_recall_at_k") & (pe.window == "all")]
    NUM["both_by_attacker"] = {a: counts(sub[sub.attacker == a]) for a in AT}
    # mixed feedback
    m = cs[(cs.window == "all")]
    NUM["mixed_rounds_full_mean"] = round(float(m[m.condition == "full"].mean_mixed_feedback_rounds.mean()), 2)
    NUM["mixed_zero_settings_full"] = int((m[m.condition == "full"].mean_mixed_feedback_rounds < 0.5).sum())
    NUM["ceiling_settings_full"] = int((m[m.condition == "full"].inspection_recall_at_k_mean > 0.66).sum())
    # held-out: similarity bank effect (feedback - base) for full, generator-averaged final
    hr = pd.read_csv(DATA / "heldout_run_summary.csv")
    hr = hr[(hr.attacker == "all") & (hr.point == "final")]
    w = hr.pivot_table(index=["dataset", "seed", "condition"], columns="stage", values="auc")
    d = (w["feedback"] - w["base"]).groupby(["dataset", "condition"]).mean().unstack()
    NUM["heldout_bank_auc_gain"] = d[["full", "frozen_both"]].round(3).to_dict(orient="index")


if __name__ == "__main__":
    TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    dataset_table(); summary_table(); family_table(); means_table()
    effect_table(PRIMARY, "primary_effects.tex",
                 r"Paired seed-level contrasts, all 33 settings (percentage points, mean [95\% Student-$t$ interval], $n=5$ seeds, all 30 rounds). $W\mid G$: enabling weight learning given the generator condition (positive favours the defender). $G\mid W$: enabling generator adaptation given the weight condition, measured as inspection escape rate (positive favours the generator). $\uparrow$/$\downarrow$: interval above/below zero; $^{\dagger}$: identical runs.",
                 "tab:primary")
    effect_table(JOINT, "joint_effects.tex",
                 r"Joint, interaction, and similarity contrasts, all 33 settings (same conventions as Table~\ref{tab:primary}). Interaction is full $-$ frozen generator $-$ frozen weights $+$ both frozen.",
                 "tab:joint")
    unrealism_table(); ext_tables(); heldout_table()
    forest_figure(); trajectory_figure(); heldout_figure(); detector_heatmap()
    reproduction_numbers(); misc_numbers()
    (DATA / "paper_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
    print("done")
