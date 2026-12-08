# Architecture & Algorithm Design

NACC (**Noise-Aware Consensus Clustering**) includes two generations of unsupervised consensus clustering algorithms (`nacc_v2` as the primary method and NACC 1.0 as an optional reference baseline) alongside 9 comparators in [`src/nacc/clustering/methods.py`](../src/nacc/clustering/methods.py).

## 1. NACC 2.0 (`nacc_v2`) — Dual-Manifold Diffused ESS Graph Consensus

Implemented in [`src/nacc/clustering/nacc_v2.py`](../src/nacc/clustering/nacc_v2.py) (`run_nacc_v2`, `fit_predict_nacc_v2`), `nacc_v2` supports both `fixed_k` (`n_clusters` specified) and `unknown_k` (`n_clusters=None`), plus sublinear Large-$N$ scaling ($N > 2{,}500$).

### Core Pipeline ($N \le 2{,}500$)

1. **Dual-Manifold Normalization (`_run_core_nacc_v2`)**
   - **Manifold A (Winsorized $z$-score):** Clips standardized columns at `[-3.5, 3.5]` and re-standardizes (`_standardize_cols`), preserving parametric signal while capping extreme outliers.
   - **Manifold B (Rank-Gaussian):** Applies row-wise sample rank normalization followed by an inverse normal (`scipy.stats.norm.ppf`) transform and column standardization, stabilizing monotone non-linear geometry.

2. **Unsupervised Cosine-$k$-NN Laplacian Feature Smoothness (`compute_laplacian_feature_scores`)**
   - Embeds samples via PCA (capped at $\min(20, n - 1)$ components) and $\ell_2$-normalizes rows.
   - Builds a self-tuning symmetric $k$-NN RBF affinity graph ($k_{nn} = \max(3, \min(10, \lfloor\sqrt{n}\rfloor))$ with local scale $\sigma_i = d_{i, k_{nn}}$) and its symmetric normalized Laplacian $L_{\mathrm{sym}}$.
   - Scores each feature by graph smoothness $1 - \mathrm{clip}(\tfrac{1}{2} x_j^T L_{\mathrm{sym}} x_j, 0, 1)$, ranked into uniform percentiles without any label access.
   - Merges Manifold A and B affinities into the prior affinity matrix $W_{\mathrm{prior}} = \tfrac{1}{2}(W_A + W_B)$ and computes sample structural outlier scores $u_{\mathrm{struct}}$ from mean top-$k_{\mathrm{loc}}$ ($k_{\mathrm{loc}} = \min(8, \max(2, n - 2))$) neighbor similarities.

3. **Multi-Geometry Base Clustering Pool**
   - Iterates over both manifolds `(Xa, sc_a)` and `(Xb, sc_b)` and feature-weight exponents `gamma` $\in \{0.0, 0.5\}$ ($w_f = \mathrm{clip}(s_f, 0.05, 1.0)^\gamma$).
   - Estimates intrinsic signal rank $r_{\mathrm{MP}}$ via an eigenvalue ratio threshold ($> 1.5 \times$ tail median variance ratio in `_estimate_mp_rank_and_pca`), forming projection dimensions `sorted({r_mp, 8, 15, 25})`.
   - For each PCA subspace $Z_d$ and $\ell_2$-normalized embedding $Z_c$, runs `SpectralClustering(Z)`, `SpectralClustering(Zc)`, `AgglomerativeClustering(linkage="ward")`, and (when well-conditioned) full-covariance `GaussianMixture(reg_covar=1e-4)`.
   - In `unknown_k` mode, sweeps multi-resolution candidate $K \in \{2, 3, 4, 5, 6, 8, 10, 12, 15\}$ bounded by $\min(15, \max(6, \lceil 1.2\sqrt{n} \rceil), n - 2)$.

4. **Non-Circular Sample Reliability ($R_m$) & Kish ESS View Weighting**
   - For each base partition $m$, scores every sample $i$ by neighbor label coherence $q_{\mathrm{loc}, i}$ on the prior affinity graph (with singleton cluster penalty `0.10`):
     $$R_{m,i} = \mathrm{clip}\bigl(0.65\, q_{\mathrm{loc}, i} + 0.35\,(1 - u_{\mathrm{struct}, i}),\, 0.05,\, 1.0\bigr)$$
   - Computes pairwise Pearson correlation among flattened co-association matrices; down-weights correlated duplicate views by inverse sum of positive similarities ($w_m = 1 / \mathrm{red}_m$) and tracks Kish Effective Sample Size ($\mathrm{ESS} = (\sum w_m)^2 / \sum w_m^2$).

5. **Regularized & Markov-Diffused Consensus + MST Graph Extraction**
   - Aggregates weighted co-association with prior shrinkage ($\tau_{\mathrm{supp}} = \max(10^{-4}, 0.05 \cdot \mathrm{median}(\mathrm{den}_{\text{off-diag}}))$):
     $$H_{\mathrm{reg}} = \frac{\sum_m w_m (R_m R_m^T) \odot S_m + \tau_{\mathrm{supp}} W_{\mathrm{prior}}}{\sum_m w_m (R_m R_m^T) + \tau_{\mathrm{supp}}}$$
   - Applies one-step symmetric Markov diffusion $H_{\mathrm{diff}} = 0.5 H_{\mathrm{reg}} + 0.5 P H_{\mathrm{reg}} P^T$ and prunes edges to a Mutual-$k$-NN + Minimum Spanning Tree (`_build_mst_graph`) graph $W_{\mathrm{graph}}$.
   - **Final Extraction (`_spectral_extract_or_select_k`):**
     - *`fixed_k`*: runs `SpectralClustering(n_clusters=k, affinity="precomputed", n_init=30)`.
     - *`unknown_k`*: computes normalized Laplacian eigenvectors once and selects $k \in [2, k_{\max}]$ maximizing $0.40 \cdot \text{min\_bridge\_contrast} + 0.35 \cdot \mathrm{sil}_H + 0.25 \cdot \mathrm{sil}_U - 0.25 \cdot \tfrac{n_{\text{tiny}}}{k}$.

6. **Per-Sample Reliability Audit (`reliability_df`)**
   - Averages $R_m$ across views (`Reliability_Score`) and assigns confidence tiers: `Core` ($\ge 0.75$), `Borderline` ($[0.50, 0.75)$), and `Uncertain` ($< 0.50$).

### Large-$N$ Scaling ($N > 2{,}500$)

When $n > \text{large\_n\_threshold}$ (default `2500`), `run_nacc_v2` computes a 30-D PCA embedding in `float32`, extracts up to `n_landmarks = 1200` representative **medoid** samples (closest actual point to each `MiniBatchKMeans` centroid), executes `_run_core_nacc_v2` on the medoids, and propagates labels in `50,000`-row chunks via nearest landmark in PCA space.

---

## 2. NACC 1.0 Reference & Comparator Methods

- **NACC 1.0 ([`stability.py`](../src/nacc/clustering/stability.py), [`consensus.py`](../src/nacc/clustering/consensus.py), [`feature_selection/`](../src/nacc/feature_selection/)):** GA/BPSO wrapper feature selection, Hungarian-aligned Gaussian noise perturbation stability, and weighted hierarchical consensus (`--include-nacc` in [`scripts/run_5cohort_pipeline.py`](../scripts/run_5cohort_pipeline.py)).
- **10-Method Benchmark Registry ([`methods.py`](../src/nacc/clustering/methods.py)):**
  - Single-view baselines: `kmeans` (`KMeans` / `MiniBatchKMeans`), `agglomerative` (Ward linkage), `gmm` (`GaussianMixture`), `spectral` (`SpectralClustering`), `hdbscan` (`sklearn.cluster.HDBSCAN`, `unknown_k` only).
  - Consensus & hierarchical baselines: `monti_cc`, `sc3_bulk`, `safe_hc`, `cohirf`, and `nacc_v2`.
  - Large-$N$ safety (`check_method_feasibility`): enforces a configurable `2.5 GB` O($N^2$) matrix RAM cap and scale guards (`spectral` $N > 20{,}000$; `hdbscan` $N > 65{,}000$), logging explicit skip statuses rather than crashing.
