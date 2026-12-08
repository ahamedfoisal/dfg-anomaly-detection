# Data

The datasets are **not redistributed** here. Obtain each one from its source, convert or
place it in `data/processed/`, and check it against `data/SHA256SUMS`:

```bash
sha256sum -c data/SHA256SUMS          # every file should report OK
```

A matching checksum means your file is byte-identical to the one used in the paper's
runs. The code runs on non-matching files too, but the numbers will then differ.

## Input format

Every dataset is two CSV files in `data/processed/`, registered in `data/datasets_v2.json`:

| File | Contents |
|---|---|
| `<name>_processes.csv` | one row per item: an id column `UUID`, then binary (0/1) feature columns whose names start with `X` |
| `<name>_labels.csv` | header `uuid,label`, one row per **anomalous** item; ids are matched case-insensitively and the label text is not used |

Rows whose id is not in the labels file are benign. For the five largest tables
(`max_benign` in the registry) a seeded subsample of 20,000 benign rows is drawn inside
each run, identically across the conditions of a matched group.

## The eleven datasets

| Name (registry key) | Family | Rows | Features | Anomalies | Source |
|---|---|---|---|---|---|
| Clearscope (`clearscope`) | provenance | 12,106 | 295 | 13 | DARPA TC Engagement 3, ProcessAll view (Berrada et al., 2020) |
| StreamSpot (`streamspot`) | provenance | 600 | 193 | 100 | StreamSpot (Manzoor et al., 2016); our graph-level encoding |
| CICIoMT2024 (`ciciomt2024`) | network | 55,000 | 80 | 5,000 | CIC IoMT 2024 (Dadkhah et al., 2024), WiFi/MQTT flows |
| KDD-probe (`kdd_probe`) | network | 64,759 | 82 | 4,166 | KDD Cup '99, probe class |
| KDD-U2R (`kdd_u2r`) | network | 60,821 | 82 | 228 | KDD Cup '99, user-to-root class |
| aPascal (`apascal`) | tabular | 12,695 | 64 | 176 | aPascal object attributes |
| AID362 (`aid362`) | tabular | 4,279 | 117 | 60 | PubChem bioassay AID362 |
| Reuters-corn (`reuters_corn`) | tabular | 12,897 | 100 | 237 | Reuters-21578, corn category |
| Monkeypox (`monkeypox`) | tabular | 25,000 | 11 | 15,909 | **synthetic** patient-symptom table (Kaggle) |
| Covertype (`covertype`) | tabular | 581,012 | 44 | 2,747 | UCI Covertype |
| CelebA-bald (`celeba_bald`) | tabular | 202,599 | 39 | 4,547 | CelebA face attributes, "bald" |

`results/datasets/dataset_inventory.csv` lists further diagnostics (duplicate rows,
positives identical to a benign row, feature density). Licenses are those of the original
sources; check each source's terms before use, and cite the original authors.

### StreamSpot (converter included)

Source: <https://github.com/sbustreamspot/sbustreamspot-data> (`all.tar.gz`, one edge list
for 600 graphs). Cite Manzoor, Milajerdi and Akoglu, "Fast memory-efficient anomaly
detection in streaming heterogeneous graphs", KDD 2016.

This is **our own graph-level encoding**, not a representation from the StreamSpot paper:
one row per graph; for each (source type, edge type, destination type) triple, whether it
occurs and whether its share of the graph's edges reaches the benign median and 90th
percentile; plus one-hot benign quartiles of the edge count. Thresholds use benign graphs
only. Graphs 300-399 (drive-by download) are the anomalies.

```bash
mkdir -p data/raw/streamspot
# download all.tar.gz from the repository above into data/raw/streamspot/
python data/convert_streamspot.py --tar data/raw/streamspot/all.tar.gz --out-dir data/processed
```

### CICIoMT2024 (converter included)

Source: <https://www.unb.ca/cic/datasets/iomt-dataset-2024.html> (registration form; use
the CSV feature files under `WiFi_and_MQTT/attacks/csv/`). Distributed by the Canadian
Institute for Cybersecurity; cite Dadkhah et al., "CICIoMT2024: A benchmark dataset for
multi-protocol security assessment in IoMT", Internet of Things 28 (2024).

The anomalies are the four **reconnaissance (Recon)** classes. Numeric features are cut at
benign quartiles and one-hot encoded; the **inter-arrival-time column (`IAT`) is dropped**
because its values track capture time. 50,000 benign and 5,000 Recon rows are kept
(seed 0).

```bash
mkdir -p data/raw/CICIoMT2024     # unpack the CSV folders here
python data/convert_ciciomt2024.py --list-classes --csv-dir data/raw/CICIoMT2024/WiFi_and_MQTT
python data/convert_ciciomt2024.py --csv-dir data/raw/CICIoMT2024/WiFi_and_MQTT \
    --positive Recon-Port_Scan Recon-OS_Scan Recon-VulScan Recon-Ping_Sweep \
    --name ciciomt2024 --out-dir data/processed \
    --max-benign 50000 --max-positive 5000 --bins 4 --seed 0     # IAT is dropped by default
```

The converter writes `ciciomt2024_meta.json`; compare its `source_sha256` with
`results/datasets/ciciomt2024_meta.json` to confirm you started from the same CSVs.

### Clearscope (no converter; place the files)

DARPA Transparent Computing Engagement 3, ClearScope (Android) host, **ProcessAll**
context, as released with Berrada et al., "A baseline for unsupervised advanced persistent
threat detection in system-level provenance", Future Generation Computer Systems 108
(2020). The released ProcessAll CSV is already in the input format (a `UUID` column plus
`X...` binary features), and the ground-truth file lists the 13 attack processes. Save
them as `data/processed/clearscope_processes.csv` and
`data/processed/clearscope_labels.csv` and check the checksums. Follow the DARPA TC and
the release's terms of use.

### Categorical outlier collections (no converter; place the files)

aPascal, AID362, Reuters-corn, Monkeypox, Covertype, CelebA-bald, KDD-probe and KDD-U2R
come from the categorical outlier-detection collections of Pang, Cao and Chen (IJCAI 2016)
as distributed in <https://github.com/Felippe-Pires/CategoricalDatasets>, one-hot encoded
into the input format above (`Xatt1, Xatt2, ...`). Cite the collections and the original
sources:

* aPascal: Farhadi et al., CVPR 2009
* AID362: Schierz, Journal of Cheminformatics 1 (2009), PubChem bioassay AID362
* Reuters-corn: Lewis, Reuters-21578, UCI Machine Learning Repository
* Covertype: Blackard and Dean (1999), UCI Machine Learning Repository
* CelebA-bald: Liu et al., CelebA face attributes (non-commercial research use only)
* KDD-probe, KDD-U2R: KDD Cup 1999; see also Tavallaee et al., CISDA 2009
* Monkeypox: a **synthetic** table of 25,000 patient records with 11 symptom features,
  distributed publicly on Kaggle. Its "anomaly" label is the majority class of the source
  data (15,909 of 25,000 rows); inside the loop, prevalence is fixed by construction.

```bash
git clone https://github.com/Felippe-Pires/CategoricalDatasets data/raw/CategoricalDatasets
```

Convert each table to `<name>_processes.csv` / `<name>_labels.csv` (one-hot features
named `Xatt<i>`, anomalous ids in the labels file) and verify with `sha256sum -c
data/SHA256SUMS`. The conversion script used for the paper is not part of this release;
the checksums are the reference.

## Adding a dataset

A registered dataset can be appended to an already-planned study without re-running
anything, as CICIoMT2024 was in the paper (its groups get indices 150-164):

```bash
python experiments/add_dataset_v2.py --study-dir outputs/study1_main --dataset ciciomt2024
for i in $(seq 150 164); do python experiments/run_controls_v2.py group --index $i --output-dir outputs/study1_main; done
```

A new dataset needs an entry in `data/datasets_v2.json`. That file is part of each study's
code hash, so plan a fresh output directory after adding it.
