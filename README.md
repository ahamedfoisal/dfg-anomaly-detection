# Dynamic Feedback-Guided Anomaly Detection under Adaptive Threats

Code, run configurations and result tables for the paper

> A. Foisal, M. Altrabulsi, A. Tauhid, S. Benabderrahmane, P. Valtchev and T. Rahwan.
> *Dynamic Feedback-Guided Anomaly Detection under Adaptive Threats.*
> arXiv:2612.11099, 2026. <https://arxiv.org/abs/2612.11099>

## Summary

Rare attacks hide among large volumes of benign activity, and analysts can inspect only a
short queue of alerts. The paper studies an **oracle-mediated Red Queen loop**: an oracle
mixes generated anomalies into benign batches and reveals labels only for the defender's
top-k records. The generator never sees labels; it receives a compressed summary of missed
positives and a surrogate of the defender's post-feedback scores. The defender learns
ensemble weights over fixed detectors (autoencoder, isolation forest, one-class SVM,
rare-item detector) and reranks by similarity to confirmed threats.

Across eleven provenance, network and tabular datasets, three generators (candidate
sampler, GAN-style, diffusion-style) and five seeds, the paper runs **2,805 matched runs in
three studies**:

1. **Matched adaptation controls**: five conditions that switch generator adaptation, weight
   learning and similarity reranking on and off (825 runs).
2. **Extensions**: single detectors (AE, IF, RID, graph autoencoder), alternative miss
   compressors and no plausibility term, each paired with Study 1 `full` (1,155 runs).
3. **Held-out real anomalies** the loop never sees, scored before and after the loop (825 runs).

Generator adaptation evades fixed defenders (lower inspection recall in 19 of 33
dataset/generator settings); ensemble-weight learning never reduces recall; similarity
reranking helps modestly; and transfer from simulated to real attacks is dataset-dependent.

## Repository layout

```
src/              library code: the loop, oracle, ensemble defender, generators, metrics
  omrq_loop.py      loop, oracle, ensemble defender, surrogate, candidate/GAN/diffusion generators
  omrq_evaluation.py  ranking metrics (recall@k, nDCG@k, escape rate, ...)
  ae_helper.py, gae_helper.py  autoencoder and graph-autoencoder detectors
  holdout_loop.py   Study 3 loop with held-out scoring
  vendor/           graph-autoencoder code (see src/vendor/LICENSE)
experiments/      run scripts: Study 1, 2, 3, AUC recomputation, appending a dataset
analysis/         validation and statistics per study; paper tables and figures
paper/            the script, inputs and outputs behind the paper's printed tables and figures
data/             converters, dataset registry, checksums, download instructions
scripts/          smoke test
tests/            unit tests
results/          compact result tables of all three studies (26 MB)
```

## Setup

```bash
conda env create -f environment.yml      # CPU only; Python 3.12.2, PyTorch 2.4.1, torch-geometric 2.6.1
conda activate dfg
```

or, with pip: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`.

Then obtain the datasets (they are not redistributed) as described in
[`data/README.md`](data/README.md), and check them with `sha256sum -c data/SHA256SUMS`.

## Paper tables and figures

Neither needs the datasets or any reruns.

* `paper/` holds the script that produced the tables and figures printed in the paper,
  with its inputs (copies of the result tables) and its outputs (LaTeX tables, PDF figures):

  ```bash
  cd paper && python make_tables_figures.py
  ```

* `analysis/` holds an independent rebuild from `results/` (Tables III, IV, IX, X, XI and
  Figs. 2-5), checked against the published PDF:

  ```bash
  python analysis/make_paper_tables.py --check && python analysis/make_paper_figures.py
  ```

Both give the same numbers. Figure PDFs can shift by a few points of layout on another
machine (font rendering); the plotted values do not change.

## Smoke test

```bash
scripts/smoke_test.sh                       # unit tests + first matched group of each study on StreamSpot
scripts/smoke_test.sh streamspot kdd_probe  # any registered datasets that are in data/processed/
```

This writes throwaway outputs to `outputs/smoke/`. With StreamSpot alone it takes a few
minutes on one CPU core; adding a 20,000-row table such as KDD-probe adds about 10 minutes
(mostly the graph-autoencoder condition).

## Run the studies

Every study is planned once, then run as independent groups (one dataset x generator x
seed, with all its conditions back to back so matched runs share a machine). Group runs
are resumable: finished runs are verified and skipped. Omit `--datasets` to use all eleven.

### Locally

```bash
DS="clearscope streamspot ciciomt2024 kdd_probe kdd_u2r apascal aid362 reuters_corn monkeypox covertype celeba_bald"

# Study 1: matched adaptation controls
python experiments/run_controls_v2.py plan --output-dir outputs/study1_main --datasets $DS
for i in $(seq 0 164); do python experiments/run_controls_v2.py group --index $i --output-dir outputs/study1_main; done
python analysis/analyze_controls_v2.py --study-dir outputs/study1_main
python analysis/compare_v1_v2.py --v1 results/original_225run --v2 outputs/study1_main

# Study 2: extensions (paired with Study 1 `full`)
python experiments/run_extensions_v2.py plan --output-dir outputs/study2_extensions --datasets $DS
for i in $(seq 0 164); do python experiments/run_extensions_v2.py group --index $i --output-dir outputs/study2_extensions; done
python analysis/analyze_extensions_v2.py --ext-dir outputs/study2_extensions --main-dir outputs/study1_main

# Study 3: held-out real anomalies
python experiments/run_holdout_v2.py plan --output-dir outputs/study3_holdout --datasets $DS
for i in $(seq 0 164); do python experiments/run_holdout_v2.py group --index $i --output-dir outputs/study3_holdout; done
python analysis/analyze_holdout_v2.py --study-dir outputs/study3_holdout

# Round-by-round AUC/AP from the saved payloads
python experiments/compute_auc_v2.py --study-dir outputs/study1_main --jobs 8
python experiments/compute_auc_v2.py --study-dir outputs/study2_extensions --reference-dir outputs/study1_main --jobs 8
python experiments/compute_auc_v2.py --study-dir outputs/study3_holdout --jobs 8
```

## Caveats

* **Reproduction is statistical, not bit-exact, across machines.** Runs are fully seeded
  and single-threaded, so the same machine and environment reproduce them exactly. On
  different hardware, floating-point differences in the linear-algebra libraries change
  low-order digits; adaptive conditions feed each round's outcome into the next, so those
  differences can grow over 30 rounds. Rerunning the earlier 225-run study (same code and
  package versions, different machine), only 142 of 450 run-windows were bit-identical:
  frozen conditions agreed to within 0.005 in mean recall, individual adaptive runs
  differed by up to 0.15, and there was no systematic shift
  (`results/study1_main/v1_v2_reproduction.csv`). Compare paired effects and interval
  counts, not individual runs.
* Inference uses five seeds per setting with Student-t intervals and no
  multiple-comparison adjustment; the same fixed datasets are reused across seeds.
* In several datasets many real anomalies are identical to some benign row (all of them
  in Covertype, KDD-U2R's held-out set and Monkeypox), which no feature-based detector can
  separate. Monkeypox is synthetic, and its "anomaly" label is the source's majority class.
* StreamSpot uses our own graph-level encoding and is easy under it (held-out AUC 1.0).
* Implementation hashes: a study planned from this repository gets a different hash than
  the shipped manifests because the runner scripts moved; `results/code_provenance.json`
  records the original files' hashes, and `src/` is byte-identical to the code that ran.

## Citation

See [`CITATION.cff`](CITATION.cff), or:

```bibtex
@misc{foisal2026dynamic,
  title         = {Dynamic Feedback-Guided Anomaly Detection under Adaptive Threats},
  author        = {Foisal, Ahamed and Altrabulsi, Mohamad and Tauhid, Asif and
                   Benabderrahmane, Sidahmed and Valtchev, Petko and Rahwan, Talal},
  year          = {2026},
  eprint        = {2612.11099},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.11099}
}
```

## License

Code: MIT (see [`LICENSE`](LICENSE)); the vendored graph-autoencoder code is covered by
[`src/vendor/LICENSE`](src/vendor/LICENSE). The paper is distributed by arXiv under
CC BY-NC-ND 4.0. Datasets keep their original licenses and are not redistributed.
