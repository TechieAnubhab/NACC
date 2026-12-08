# Datasets & Zero-Leakage Preprocessing

NACC enforces **strict unsupervised zero-label-leakage**: ground-truth labels (`y.csv` or `labels.csv`) are excluded from preprocessing (`preprocess_dataset`, `preprocess_matrix_unsupervised`), feature selection, sample reliability estimation, $K$ estimation (`unknown_k`), and clustering. Labels are read solely post-hoc to compute `ARI` and `NMI`.

## 1. Core 5 Cancer Gene-Expression Cohorts

Downloaded and extracted in pure Python via [`scripts/download_datasets.py`](../scripts/download_datasets.py) (`src/nacc/data/download.py`) and standardized via [`src/nacc/data/preprocess.py`](../src/nacc/data/preprocess.py):

| Dataset | Samples ($n$) | Raw Features ($p_0$) | Deduplicated Features ($p$) | Upstream Source |
| :--- | :---: | :---: | :---: | :--- |
| `prostate` | 102 | 6,033 | 6,033 | `singh2002` (CRAN `sda`) |
| `leukemia` | 72 | 7,129 | 7,129 | `Golub_Merge` (Bioconductor `golubEsets`) |
| `colon` | 62 | 2,000 | 1,991 | `Colon` (CRAN `plsgenomics`) |
| `srbct` | 83 | 2,308 | 2,308 | `SRBCT` (CRAN `plsgenomics`) |
| `lung` | 203 | 12,600 | 12,600 | `lung.tab` (BioLab) |

### Storage Layout (`data/`, git-ignored)

```text
data/
├── raw/<dataset>/
│   ├── X.csv          # sample_id + raw feature columns
│   ├── y.csv          # sample_id, label
│   └── metadata.txt   # shape & class counts
└── processed/<dataset>/
    ├── X_scaled.csv   # duplicate features dropped, zero-mean unit-variance standardized
    └── y.csv          # aligned sample_id, label
```

### Preprocessing Rules
- **Auditing (`audit_raw_datasets`):** Verifies sample ID alignment (`X.csv` vs. `y.csv`), `NaN`/`Inf` counts, duplicate columns, and constant columns.
- **Standardization (`preprocess_dataset`):** Drops exact byte-identical duplicate columns unsupervised (`_duplicate_column_mask`), then applies population $z$-score standardization (`ddof=0`, guarding zero variance).
- **General Matrix Sanitizer (`preprocess_matrix_unsupervised`):** Replaces `Inf` with `NaN`, imputes `NaN` with column medians (default `0.0`), drops constant columns (`std <= 1e-12`), and applies $z$-score standardization.

---

## 2. External 60-Dataset Benchmark Suite

[`scripts/benchmark_60cohorts.py`](../scripts/benchmark_60cohorts.py) expects extracted datasets under `external_datasets/` (`DMSC_GLS_Datasets.zip` is git-ignored) using a uniform schema loaded via `external_datasets/data/loader.py` and `external_datasets/data/manifest.json`:

- **47 Real Cohorts + 13 Synthetic Benchmarks = 60 Datasets Total:**
  - **Small / High-D Omics ($p > n$, 30 cohorts):** e.g., `ap_*` pairs, `arcene`, `cns_pomeroy`, `colon_alon`, `dlbcl_shipp`, `gcm_ramaswamy`, `gli`, `leukemia_golub`, `lung_*`, `lymphoma*`, `mll_armstrong`, `ovarian`, `prostate_singh`, `smk`, `srbct_khan`, `tcga_pancan_uci401`.
  - **Clinical / UCI Tabular (12 cohorts):** `arrhythmia`, `bladderbatch`, `breast_cancer_wdbc`, `dermatology`, `digits_10c`, `ecoli`, `ionosphere`, `mice_protein`, `mol_promoters`, `parkinsons`, `qsar_biodeg`, `wine`.
  - **Large-$N$ ($N \ge 10{,}000$, 5 cohorts):** `dry_bean` (13.6k), `har` (10.3k), `cifar10` (60k), `covertype` (581k), and `unsw_nb15` (2.28M rows).
  - **Synthetic Validation (13 datasets):** `synth_*` and `synth_v3_*` stress suites covering batch shifts, block noise, heterogeneous reliability, heavy-tailed noise, imbalance, non-linear manifolds, and high-dimensional sparsity.

Each cohort folder stores `<cohort>/features.parquet` and `<cohort>/labels.csv`.
