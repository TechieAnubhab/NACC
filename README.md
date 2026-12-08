# NACC — Noise-Aware Consensus Clustering

A modular Python pipeline and benchmark suite for high-dimensional gene-expression and general tabular clustering featuring **NACC 2.0 (`nacc_v2`: Dual-Manifold Diffused ESS Graph Consensus)** alongside NACC 1.0 (GA/BPSO evolutionary feature selection and perturbation stability) and 9 peer comparators.

## Overview

- **Core 5 Cancer Expression Cohorts:** `prostate`, `leukemia`, `colon`, `srbct`, and `lung` (pure-Python downloader + zero-leakage preprocessing).
- **Extended 60-Dataset Benchmark Suite:** `47` real cohorts (`30` High-D Omics, `12` Clinical/UCI Tabular, `5` Large-N up to `2.28M` rows) and `13` synthetic benchmarks across `5` seeds (`42–46`, `6,000` runs total) under both `fixed_k` (`n_clusters = k_true`) and `unknown_k` (`n_clusters = None`).

### 60-Dataset 5-Seed Summary (`nacc_v2` vs. 9 Comparators)

| Regime | #1 Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | Completed Cohorts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`fixed_k`** | `nacc_v2` | **3.87** | **0.3812** | **0.3349** | **0.4309** | **60/60** |
| **`unknown_k`** | `nacc_v2` | **3.78** | **0.3697** | **0.3004** | **0.4394** | **60/60** |

### Five Gene-Expression Benchmarks

| Dataset | Samples | Raw Features | Processed Features | Source |
| :--- | :---: | :---: | :---: | :--- |
| `prostate` | 102 | 6,033 | 6,033 | `singh2002` (CRAN `sda`) |
| `leukemia` | 72 | 7,129 | 7,129 | `Golub_Merge` (Bioconductor `golubEsets`) |
| `colon` | 62 | 2,000 | 1,991 | `Colon` (CRAN `plsgenomics`) |
| `srbct` | 83 | 2,308 | 2,308 | `SRBCT` (CRAN `plsgenomics`) |
| `lung` | 203 | 12,600 | 12,600 | `lung.tab` (BioLab) |

## Project Structure

```text
NACC/
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions CI running pytest across Python 3.10–3.12
├── pyproject.toml                  # Package metadata and pytest configuration
├── requirements.txt                # Python dependencies
├── README.md
├── LICENSE
├── .gitignore
├── .gitattributes
├── src/
│   └── nacc/
│       ├── __init__.py
│       ├── config.py               # Paths, dataset list, GA/BPSO/noise hyperparameters
│       ├── data/
│       │   ├── download.py         # Pure-Python dataset downloader (CRAN, Bioconductor, BioLab)
│       │   └── preprocess.py       # Auditing, duplicate-feature removal, z-score scaling
│       ├── feature_selection/
│       │   ├── ga.py               # Genetic Algorithm unsupervised feature selection
│       │   └── bpso.py             # Binary Particle Swarm Optimization feature selection
│       ├── clustering/
│       │   ├── baseline.py         # KMeans, PCA-KMeans, and Agglomerative baselines
│       │   ├── methods.py          # All 10 fast clustering methods (9 comparators + nacc_v2)
│       │   ├── nacc_v2.py          # NACC 2.0: Dual-Manifold Diffused ESS Graph Consensus
│       │   ├── stability.py        # NACC 1.0 Gaussian-noise sample stability & categorization
│       │   └── consensus.py        # NACC 1.0 ordinary & reliability-weighted co-association consensus
│       └── evaluation/
│           ├── metrics.py          # ARI, NMI, Silhouette, Davies-Bouldin
│           └── statistics.py       # Paired Wilcoxon signed-rank with Holm-Bonferroni correction
├── scripts/
│   ├── download_datasets.py        # CLI: download, audit, and preprocess all datasets
│   ├── run_pipeline.py             # CLI: run all clustering methods across datasets
│   ├── run_multiseed_benchmark.py  # CLI: 5-seed benchmark across all 5 cohorts
│   ├── run_external_60ds_benchmark.py # CLI: 60-dataset fixed_k & unknown_k benchmark
│   ├── generate_report.py          # CLI: generate 5-cohort figures and PDF report
│   └── generate_60ds_report.py     # CLI: generate 60-dataset 5-seed PDF report
├── tests/
│   ├── test_methods.py             # Unit tests for all clustering methods
│   ├── test_nacc_v2.py             # Unit tests for NACC 2.0 and outlier scoring
│   └── test_preprocess.py          # Unit tests for auditing and preprocessing
├── data/                           # Downloaded raw & preprocessed datasets (git-ignored)
└── results/                        # Generated experiment outputs (git-ignored)
```

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -e ".[dev]"
```

### 2. Download & Preprocess Datasets

```bash
python scripts/download_datasets.py
```

This downloads all five datasets into `data/raw/<dataset>/` (`X.csv`, `y.csv`, `metadata.txt`) and writes deduplicated, z-score standardized matrices to `data/processed/<dataset>/` (`X_scaled.csv`, `y.csv`).

### 3. Run Clustering Methods

Run all 10 fast methods (`sc3_bulk`, `gmm`, `agglomerative`, `kmeans`, `monti_cc`, `safe_hc`, `spectral`, `cohirf`, `hdbscan`, `nacc_v2`) across all five datasets:

```bash
python scripts/run_pipeline.py
```

Or run the 5-seed benchmark (250 evaluations across `seeds = 42..46`):

```bash
python scripts/run_multiseed_benchmark.py
```

Add `--include-nacc` to `scripts/run_pipeline.py` to also include the slower NACC 1.0 GA/BPSO wrapper.

Results are saved to `results/methods_evaluation_summary.csv`, `results/multiseed_summary.csv`, `results/predictions/<dataset>_predictions.csv`, and `results/sample_stability/`.

### 4. Generate Technical Report (Figures + PDF)

```bash
python scripts/generate_report.py
python scripts/generate_60ds_report.py
```

Outputs `results/report/NACC_Technical_Report.pdf` (5-cohort report), `results/report/NACC_60Dataset_Technical_Report.pdf` (60-dataset 5-seed benchmark report), their HTML sources, and 300-DPI figures in `results/report/`.

### 5. Run Tests

```bash
python -m pytest -v
```

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.
