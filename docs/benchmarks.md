# Benchmark Results & Statistical Evaluation

This document summarizes the verified **60-dataset × 5-seed** evaluation comparing **`nacc_v2`** against all **9 comparators** (`kmeans`, `agglomerative`, `gmm`, `spectral`, `hdbscan`, `monti_cc`, `sc3_bulk`, `safe_hc`, `cohirf`).

To reproduce the benchmark and regenerate PDF figures on local extracted datasets:

```bash
python scripts/benchmark_60cohorts.py
python scripts/generate_60cohort_report.py
```

---

## 1. Execution Scope & Telemetry

- **Datasets:** `60` total (`30` High-D Omics $p > n$, `12` Clinical/UCI Tabular, `5` Large-$N$ $\ge 10{,}000$ up to `2.28M` rows, `13` Synthetic)
- **Regimes & Seeds:** `fixed_k` (`n_clusters = k_true`) and `unknown_k` (`n_clusters = None`) across **5 random seeds (`42–46`)**
- **Logged Runs:** `6,000` total (`5,479` `SUCCESS`, `300` `INCOMPATIBLE_FIXED_K` for `hdbscan`, `220` `SKIPPED_OOM_GUARD` for $O(N^2)$/Large-$N$ guards, `1` `ERROR` for `gmm` `unknown_k` seed `42` on `unsw_nb15` where seeds `43–46` succeeded)
- **Hardware & Thread Pinning:** `14P / 14L` CPU cores, `15.44 GB` total RAM (`4.56 GB` available at start), `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `2` workers for $N < 10{,}000$ and `1` sequential worker for Large-$N$.

---

## 2. Overall 60-Dataset Rankings (5-Seed Averages)

### `fixed_k` (`n_clusters = k_true`)

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | \|K - K_hat\| MAE | Mean Time (s) | Completed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nacc_v2`** | **3.87** | **0.3812** | **0.3349** | **0.4309** | 0.00 | 5.66 | **60/60** |
| `spectral` | 4.40 | 0.3608 | 0.2967 | 0.4049 | 0.00 | 0.19 | 57/60 |
| `safe_hc` | 4.43 | 0.3571 | 0.1755 | 0.3895 | 0.00 | 0.23 | 55/60 |
| `gmm` | 4.62 | 0.3370 | 0.2108 | 0.3717 | 0.00 | 0.93 | 60/60 |
| `kmeans` | 4.76 | 0.3531 | 0.2153 | 0.3885 | 0.00 | 0.17 | 60/60 |
| `monti_cc` | 4.76 | 0.3525 | 0.1747 | 0.3832 | 0.00 | 0.75 | 55/60 |
| `agglomerative` | 5.04 | 0.3492 | 0.1985 | 0.3844 | 0.00 | 0.22 | 57/60 |
| `sc3_bulk` | 5.09 | 0.3570 | 0.1753 | 0.3969 | 0.00 | 5.81 | 55/60 |
| `cohirf` | 7.15 | 0.0586 | 0.0043 | 0.1089 | 0.00 | 0.95 | 60/60 |
| `hdbscan` | — | — | — | — | — | — | 0/60 (incompatible) |

### `unknown_k` (`n_clusters = None`)

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | \|K - K_hat\| MAE | Mean Time (s) | Completed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nacc_v2`** | **3.78** | **0.3697** | **0.3004** | **0.4394** | 2.69 | 4.45 | **60/60** |
| `spectral` | 4.51 | 0.3630 | 0.2266 | 0.4037 | 2.07 | 1.55 | 57/60 |
| `gmm` | 4.75 | 0.2511 | 0.1350 | 0.3521 | 4.70 | 11.81 | 60/60 |
| `agglomerative` | 5.04 | 0.3250 | 0.2498 | 0.3723 | 2.70 | 0.35 | 57/60 |
| `monti_cc` | 5.07 | 0.3388 | 0.2160 | 0.3728 | 2.38 | 3.53 | 55/60 |
| `kmeans` | 5.11 | 0.3223 | 0.2023 | 0.3678 | 2.66 | 0.91 | 60/60 |
| `safe_hc` | 5.12 | 0.3001 | 0.1103 | 0.3366 | 1.90 | 2.08 | 55/60 |
| `sc3_bulk` | 5.51 | 0.2974 | 0.1542 | 0.3247 | 1.65 | 30.99 | 55/60 |
| `hdbscan` | 6.87 | 0.1538 | 0.0675 | 0.2347 | 2.93 | 1.41 | 58/60 |
| `cohirf` | 8.18 | 0.0289 | 0.0008 | 0.0588 | 2.09 | 0.95 | 60/60 |

---

## 3. Subgroup Mean ARI Comparison

### `fixed_k`

| Method | Omics High-D (30) | Clinical/UCI (12) | Large-N (5) | Synthetic (13) |
| :--- | :---: | :---: | :---: | :---: |
| **`nacc_v2`** | **0.3800** | 0.3058 | 0.3702 | 0.4578 |
| `spectral` | 0.3237 | 0.3439 | **0.5583** | 0.4317 |
| `safe_hc` | 0.3412 | 0.3346 | OOM | 0.4144 |
| `sc3_bulk` | 0.2905 | 0.2844 | OOM | **0.5776** |
| `kmeans` | 0.3426 | 0.3100 | 0.4261 | 0.3893 |
| `monti_cc` | 0.3549 | 0.3157 | OOM | 0.3811 |
| `agglomerative` | 0.3372 | 0.3348 | 0.5291 | 0.3626 |
| `gmm` | 0.3134 | **0.3743** | 0.4568 | 0.3108 |
| `cohirf` | 0.0286 | 0.1303 | 0.1987 | 0.0076 |

### `unknown_k`

| Method | Omics High-D (30) | Clinical/UCI (12) | Large-N (5) | Synthetic (13) |
| :--- | :---: | :---: | :---: | :---: |
| **`nacc_v2`** | **0.3594** | 0.2677 | 0.2207 | **0.5452** |
| `spectral` | 0.3180 | **0.3587** | 0.1824 | 0.4987 |
| `monti_cc` | 0.3365 | 0.3285 | OOM | 0.3534 |
| `agglomerative` | 0.3280 | 0.3406 | 0.3325 | 0.3025 |
| `kmeans` | 0.2973 | 0.3419 | 0.3233 | 0.3614 |
| `safe_hc` | 0.2672 | 0.3096 | OOM | 0.3673 |
| `sc3_bulk` | 0.2966 | 0.2292 | OOM | 0.3621 |
| `gmm` | 0.2311 | 0.3534 | **0.3494** | 0.1650 |
| `hdbscan` | 0.1670 | 0.1566 | 0.1703 | 0.1169 |
| `cohirf` | 0.0166 | 0.0747 | 0.0562 | 0.0046 |

---

## 4. Pairwise Wilcoxon Signed-Rank Tests (Holm-Bonferroni vs. `nacc_v2`)

| Regime | Comparator | $N_{\text{common}}$ | W/T/L (`nacc_v2`) | Mean $\Delta$ ARI | Raw $p$ | Holm $p$ | Significant ($\alpha = 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_k` | `kmeans` | 60 | 36/3/21 | +0.0280 | 7.71e-02 | 3.96e-01 | False |
| `fixed_k` | `agglomerative` | 57 | 33/3/21 | +0.0376 | 6.60e-02 | 3.96e-01 | False |
| `fixed_k` | `gmm` | 60 | 31/2/27 | +0.0442 | 1.24e-01 | 3.96e-01 | False |
| `fixed_k` | `spectral` | 57 | 32/1/24 | +0.0260 | 7.14e-01 | 7.14e-01 | False |
| `fixed_k` | `monti_cc` | 55 | 30/3/22 | +0.0297 | 1.17e-01 | 3.96e-01 | False |
| `fixed_k` | `sc3_bulk` | 55 | 34/3/18 | +0.0252 | 5.32e-03 | **3.73e-02** | **True** |
| `fixed_k` | `safe_hc` | 55 | 33/3/19 | +0.0251 | 9.03e-02 | 3.96e-01 | False |
| `fixed_k` | `cohirf` | 60 | 49/0/11 | +0.3226 | 1.21e-08 | **9.70e-08** | **True** |
| `unknown_k` | `kmeans` | 60 | 36/2/22 | +0.0475 | 9.83e-02 | 2.58e-01 | False |
| `unknown_k` | `agglomerative` | 57 | 36/1/20 | +0.0551 | 1.38e-02 | 8.26e-02 | False |
| `unknown_k` | `gmm` | 60 | 34/0/26 | +0.1186 | 3.72e-02 | 1.49e-01 | False |
| `unknown_k` | `spectral` | 57 | 34/3/20 | +0.0171 | 3.77e-01 | 3.77e-01 | False |
| `unknown_k` | `hdbscan` | 58 | 46/0/12 | +0.2270 | 4.74e-07 | **3.80e-06** | **True** |
| `unknown_k` | `monti_cc` | 55 | 35/0/20 | +0.0445 | 8.59e-02 | 2.58e-01 | False |
| `unknown_k` | `sc3_bulk` | 55 | 37/2/16 | +0.0859 | 3.15e-03 | **2.21e-02** | **True** |
| `unknown_k` | `safe_hc` | 55 | 34/2/19 | +0.0832 | 2.21e-02 | 1.11e-01 | False |
| `unknown_k` | `cohirf` | 60 | 53/0/7 | +0.3408 | 9.51e-10 | **8.56e-09** | **True** |
