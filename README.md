# NACC — Noise-Aware Consensus Clustering

[![CI](https://github.com/TechieAnubhab/NACC/actions/workflows/ci.yml/badge.svg)](https://github.com/TechieAnubhab/NACC/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular Python package and benchmark suite for high-dimensional gene-expression and general tabular clustering featuring **NACC 2.0 (`nacc_v2`: Dual-Manifold Diffused ESS Graph Consensus)** alongside NACC 1.0 evolutionary feature selection (`GA` / `BPSO`) and 9 comparator baselines.

## Highlights

- **#1 Across 60 Diverse Benchmarks:** Evaluated across **47 real cohorts + 13 synthetic datasets** (`5` seeds each, `6,000` runs) in both `fixed_k` (`n_clusters = k_true`) and `unknown_k` (`n_clusters = None`) regimes, with strict zero-label-leakage enforcement.
- **Full Large-$N$ Scalability (`60/60` Completed):** Handles up to `2.28M` rows (`unsw_nb15`, `covertype` `581k`, `cifar10` `60k`) via landmark medoid contraction while $O(N^2)$ consensus comparators require TB-scale memory.
- **Sample Reliability & Outlier Scoring:** Quantifies per-sample structural reliability (`Core`, `Borderline`, `Uncertain`) and structural outlier scores without label supervision.

| Regime | #1 Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | Completed Cohorts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`fixed_k`** | `nacc_v2` | **3.87** | **0.3812** | **0.3349** | **0.4309** | **60/60** |
| **`unknown_k`** | `nacc_v2` | **3.78** | **0.3697** | **0.3004** | **0.4394** | **60/60** |

## Repository Structure

```text
NACC/
├── .github/workflows/ci.yml            # GitHub Actions CI (Python 3.10–3.12)
├── docs/
│   ├── architecture.md                 # NACC 2.0 algorithm & NACC 1.0 / baseline design
│   ├── benchmarks.md                   # 60-dataset x 5-seed rankings & Wilcoxon-Holm tests
│   └── datasets.md                     # Cohort schemas & zero-leakage preprocessing rules
├── scripts/
│   ├── download_datasets.py            # Download, audit, and preprocess the 5 core cohorts
│   ├── run_5cohort_pipeline.py         # Run 10 fast methods (+ optional NACC 1.0) on 5 cohorts
│   ├── benchmark_5cohorts.py           # 5-seed benchmark across the 5 cancer cohorts
│   ├── benchmark_60cohorts.py          # Parallel 60-dataset (fixed_k & unknown_k) benchmark
│   ├── generate_5cohort_report.py      # Build figures, HTML, and PDF report (5 cohorts)
│   └── generate_60cohort_report.py     # Build figures, HTML, and PDF report (60 datasets)
├── src/nacc/
│   ├── __init__.py                     # Package exports (`run_nacc_v2`, `ALL_METHODS`, ...)
│   ├── config.py                       # Paths, cohort list, and default hyperparameters
│   ├── clustering/
│   │   ├── nacc_v2.py                  # NACC 2.0: Dual-Manifold Diffused ESS Graph Consensus
│   │   ├── methods.py                  # 10-method registry & Large-N OOM/scale guards
│   │   ├── stability.py                # NACC 1.0 noise-stability & silhouette k selection
│   │   └── consensus.py                # NACC 1.0 weighted co-association consensus
│   ├── data/
│   │   ├── download.py                 # Pure-Python downloader (CRAN, Bioconductor, BioLab)
│   │   └── preprocess.py               # Auditing, duplicate removal, and z-score scaling
│   ├── evaluation/
│   │   ├── metrics.py                  # ARI, NMI, Silhouette, Davies-Bouldin
│   │   └── statistics.py               # Paired Wilcoxon signed-rank with Holm-Bonferroni
│   └── feature_selection/
│       ├── ga.py                       # Unsupervised Genetic Algorithm feature selection
│       └── bpso.py                     # Unsupervised Binary Particle Swarm Optimization
├── tests/
│   ├── test_methods.py                 # Fixed-K and Unknown-K suite across all 10 methods
│   ├── test_metrics.py                 # Evaluation metric tests
│   ├── test_nacc_v2.py                 # High-D cluster recovery & outlier scoring tests
│   └── test_preprocess.py              # Auditing & unsupervised preprocessing tests
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Python API

```python
from nacc import fit_predict_nacc_v2, run_nacc_v2
from nacc.data import preprocess_matrix_unsupervised

X_clean = preprocess_matrix_unsupervised(X_raw)
labels, info = run_nacc_v2(X_clean, n_clusters=None, random_state=42)
print(f"Estimated K={info['k_hat']}, ESS views={info['ess_views']:.2f}")
```

### 3. CLI Workflows

```bash
# Download and preprocess the 5 core cancer cohorts (prostate, leukemia, colon, srbct, lung)
python scripts/download_datasets.py

# Evaluate all 10 fast methods on the 5 cohorts (add --include-nacc for NACC 1.0 GA/BPSO)
python scripts/run_5cohort_pipeline.py
python scripts/benchmark_5cohorts.py

# Run the 60-dataset fixed_k & unknown_k benchmark (requires extracted external_datasets/)
python scripts/benchmark_60cohorts.py

# Generate publication figures and PDF technical reports
python scripts/generate_5cohort_report.py
python scripts/generate_60cohort_report.py
```

### 4. Run Tests

```bash
python -m pytest -v
```

## Documentation

- [Architecture & Algorithm Design](docs/architecture.md)
- [60-Dataset Benchmark Results & Statistics](docs/benchmarks.md)
- [Dataset Schemas & Zero-Leakage Preprocessing](docs/datasets.md)
- [Contributing Guide](CONTRIBUTING.md)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
