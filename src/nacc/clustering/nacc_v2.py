"""NACC 2.0: Dual-Manifold Diffused ESS Graph Consensus Clustering (fixed_k, unknown_k, Large-N)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import norm, rankdata
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize


def _fast_pca(X: np.ndarray, max_components: int = 30, random_state: int = 42) -> np.ndarray:
    n_comp = min(max_components, X.shape[0] - 1, X.shape[1])
    if n_comp < 1:
        return X
    solver = "randomized" if (X.shape[1] > 200 and n_comp < min(X.shape)) else "auto"
    return PCA(n_components=n_comp, svd_solver=solver, random_state=random_state).fit_transform(X)


def _estimate_mp_rank_and_pca(
    X: np.ndarray,
    min_rank: int = 4,
    max_rank: int = 30,
    random_state: int = 42,
) -> Tuple[int, np.ndarray]:
    """Estimate intrinsic signal rank via broken-stick/tail-eigenvalue ratio and return PCA projection."""
    n, p = X.shape
    nc = min(max_rank, n - 1, p)
    if nc < 2:
        return max(1, nc), X[:, :max(1, nc)]
    solver = "randomized" if (p > 200 and nc < min(n, p)) else "auto"
    pca = PCA(n_components=nc, svd_solver=solver, random_state=random_state).fit(X)
    ev = pca.explained_variance_ratio_
    med_tail = max(float(np.median(ev[max(1, nc // 2) :])), 1e-8)
    sig = int(np.sum(ev > 1.5 * med_tail))
    return max(min(min_rank, nc), min(sig, max_rank, nc)), pca.transform(X)


def compute_laplacian_feature_scores(
    X: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unsupervised Cosine-k-NN Laplacian feature smoothness scores and prior sample affinity."""
    n, p = X.shape
    k_nn = max(3, min(10, int(np.sqrt(n))))
    Z = _fast_pca(X, max_components=min(20, n - 1), random_state=random_state)
    Zc = normalize(Z, norm="l2", axis=1)

    dists = pairwise_distances(Zc, metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    sorted_d = np.sort(dists, axis=1)
    sigma = np.maximum(sorted_d[:, min(k_nn - 1, n - 2)], 1e-8)

    nn_idx = np.argsort(dists, axis=1)[:, :k_nn]
    mask = np.zeros((n, n), dtype=bool)
    mask[np.arange(n)[:, None], nn_idx] = True
    mask = mask | mask.T

    np.fill_diagonal(dists, 0.0)
    W = np.where(mask, np.exp(-(dists ** 2) / np.maximum(np.outer(sigma, sigma), 1e-12)), 0.0)
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)

    deg = W.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (inv_sqrt[:, None] * W * inv_sqrt[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)

    col_norms = np.linalg.norm(X, axis=0)
    valid = col_norms > 1e-12
    Xn = np.zeros_like(X, dtype=float)
    Xn[:, valid] = X[:, valid] / col_norms[valid]

    quad = np.sum(Xn * (L_sym @ Xn), axis=0)
    lap_smooth = np.where(valid, 1.0 - np.clip(0.5 * quad, 0.0, 1.0), 0.0)
    np.fill_diagonal(W, 1.0)
    return rankdata(lap_smooth, method="average") / p, W


def _standardize_cols(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    return (X - mean) / np.where(std == 0, 1.0, std)


def _build_mst_graph(sim_matrix: np.ndarray) -> np.ndarray:
    """Prune consensus matrix to Mutual-k-NN + Minimum Spanning Tree."""
    n = sim_matrix.shape[0]
    S = np.clip(0.5 * (sim_matrix + sim_matrix.T), 0.0, 1.0)
    np.fill_diagonal(S, 0.0)

    k_graph = min(max(5, int(round(np.sqrt(n))) + 2), n - 1)
    nn_idx = np.argsort(-S, axis=1)[:, :k_graph]
    knn_mask = np.zeros((n, n), dtype=bool)
    knn_mask[np.arange(n)[:, None], nn_idx] = True
    mutual_mask = knn_mask & knn_mask.T

    dist = np.clip(1.0 - S, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    mst = minimum_spanning_tree(dist).toarray()
    graph_mask = mutual_mask | (mst > 0) | (mst.T > 0)

    W_graph = np.where(graph_mask, np.maximum(S, 1e-4), 0.0)
    np.fill_diagonal(W_graph, 1.0)
    return W_graph


def _spectral_extract_or_select_k(
    W_graph: np.ndarray,
    H_eval: np.ndarray,
    n_clusters: int | None,
    random_state: int = 42,
) -> Tuple[np.ndarray, int]:
    """Extract clusters at fixed_k, or select optimal K in unknown_k via normalized Laplacian + consensus contrast."""
    n = W_graph.shape[0]
    if n_clusters is not None:
        k_eff = min(n_clusters, n - 1)
        labels = SpectralClustering(
            n_clusters=k_eff,
            affinity="precomputed",
            assign_labels="kmeans",
            n_init=30,
            random_state=random_state,
        ).fit_predict(W_graph)
        return labels, k_eff

    # Unknown-K: compute normalized Laplacian spectrum once
    k_max = min(18, max(8, int(np.ceil(1.5 * np.sqrt(n)))), n - 2)
    deg = np.sum(W_graph, axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (inv_sqrt[:, None] * W_graph * inv_sqrt[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, eigvecs = np.linalg.eigh(L_sym)

    D_cons = np.clip(1.0 - H_eval, 0.0, 1.0)
    np.fill_diagonal(D_cons, 0.0)

    min_cluster_sz = max(2, int(0.015 * n))
    best_score = -np.inf
    best_labels = np.zeros(n, dtype=int)
    best_k = 2

    for k in range(2, k_max + 1):
        U = normalize(eigvecs[:, :k], norm="l2", axis=1)
        lbls = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(U)
        uniq, counts = np.unique(lbls, return_counts=True)
        if len(uniq) < 2:
            continue
        sil_u = float(silhouette_score(U, lbls))
        sil_h = float(silhouette_score(D_cons, lbls, metric="precomputed"))
        # Worst-case bridge contrast on H_eval: penalizes splitting a coherent cluster
        contrasts = []
        for c in uniq:
            in_mask = lbls == c
            in_sub = H_eval[np.ix_(in_mask, in_mask)]
            if in_sub.shape[0] > 1:
                mu_in = float((in_sub.sum() - np.trace(in_sub)) / (in_sub.shape[0] * (in_sub.shape[0] - 1)))
            else:
                mu_in = 0.0
            max_bridge = max(
                (float(H_eval[np.ix_(in_mask, lbls == c2)].mean()) for c2 in uniq if c2 != c),
                default=0.0,
            )
            contrasts.append(mu_in - max_bridge)
        min_bridge_contrast = float(np.min(contrasts))
        n_tiny = int(np.sum(counts < min_cluster_sz))
        tiny_penalty = 0.25 * (n_tiny / k)
        score = 0.40 * min_bridge_contrast + 0.35 * sil_h + 0.25 * sil_u - tiny_penalty
        if score > best_score:
            best_score = score
            best_labels = lbls
            best_k = int(len(uniq))

    return best_labels, best_k


def _run_core_nacc_v2(
    X_arr: np.ndarray,
    n_clusters: int | None,
    sample_ids: list[str] | pd.Series | None,
    random_state: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    n, p = X_arr.shape

    # Dual-manifold normalization
    Xa = _standardize_cols(np.clip(X_arr, -3.5, 3.5))
    ranks = rankdata(X_arr, axis=1, method="average")
    Xb = _standardize_cols(norm.ppf(np.clip((ranks - 0.5) / p, 1e-6, 1.0 - 1e-6)))

    # Stage 0: Laplacian feature smoothness + prior sample affinity
    sc_a, W_a = compute_laplacian_feature_scores(Xa, random_state=random_state)
    sc_b, W_b = compute_laplacian_feature_scores(Xb, random_state=random_state + 1)
    W_prior = 0.5 * (W_a + W_b)
    np.fill_diagonal(W_prior, 1.0)

    k_loc = min(8, max(2, n - 2))
    S_nd = W_prior.copy()
    np.fill_diagonal(S_nd, -1.0)
    loc_nbrs = np.argsort(-S_nd, axis=1)[:, :k_loc]
    loc_w = np.maximum(np.take_along_axis(S_nd, loc_nbrs, axis=1), 1e-6)
    loc_w /= loc_w.sum(axis=1, keepdims=True)
    mean_sim = np.mean(np.sort(S_nd, axis=1)[:, -k_loc:], axis=1)
    u_struct = 1.0 - np.clip(mean_sim / max(float(np.max(mean_sim)), 1e-8), 0.0, 1.0)

    # Multi-resolution candidate K schedule in unknown_k mode
    k_max_view = min(15, max(6, int(np.ceil(1.2 * np.sqrt(n)))), n - 2)
    multi_res_ks = [k for k in (2, 3, 4, 5, 6, 8, 10, 12, 15) if 2 <= k <= k_max_view]
    if not multi_res_ks:
        multi_res_ks = [2]

    partitions: list[np.ndarray] = []
    co_mats: list[np.ndarray] = []
    reliabilities: list[np.ndarray] = []
    view_idx = 0

    for fam_X, fam_sc in ((Xa, sc_a), (Xb, sc_b)):
        for gamma in (0.0, 0.5):
            wf = np.power(np.clip(fam_sc, 0.05, 1.0), gamma)
            Xw = fam_X * wf[None, :]
            min_r = 4 if n_clusters is None else max(4, min(n_clusters + 1, n - 1))
            r_mp, Z_full = _estimate_mp_rank_and_pca(
                Xw, min_rank=min_r, max_rank=30, random_state=random_state + view_idx
            )
            dim_list = sorted({d for d in (r_mp, 8, 15, 25) if 1 <= d <= Z_full.shape[1]})
            if not dim_list:
                dim_list = [Z_full.shape[1]]

            for d in dim_list:
                Z = Z_full[:, :d]
                Zc = normalize(Z, norm="l2", axis=1)
                nb = min(10, max(2, n - 1))
                k_eff = (
                    min(n_clusters, n - 1)
                    if n_clusters is not None
                    else multi_res_ks[view_idx % len(multi_res_ks)]
                )
                cands = [
                    SpectralClustering(
                        n_clusters=k_eff,
                        affinity="nearest_neighbors",
                        n_neighbors=nb,
                        assign_labels="kmeans",
                        random_state=random_state + view_idx,
                    ).fit_predict(Z),
                    SpectralClustering(
                        n_clusters=k_eff,
                        affinity="nearest_neighbors",
                        n_neighbors=nb,
                        assign_labels="kmeans",
                        random_state=random_state + view_idx,
                    ).fit_predict(Zc),
                    AgglomerativeClustering(n_clusters=k_eff, linkage="ward").fit_predict(Z),
                ]
                if Z.shape[0] > k_eff * (Z.shape[1] + 1) or Z.shape[1] <= 25:
                    cands.append(
                        GaussianMixture(
                            n_components=k_eff,
                            covariance_type="full",
                            reg_covar=1e-4,
                            n_init=3,
                            random_state=random_state + view_idx,
                        ).fit_predict(Z)
                    )

                for lbl in cands:
                    if len(np.unique(lbl)) < 2:
                        continue
                    nbr_lbl = lbl[loc_nbrs]
                    q_loc = np.sum(loc_w * (nbr_lbl == lbl[:, None]).astype(float), axis=1)
                    counts = np.bincount(lbl, minlength=int(lbl.max()) + 1)
                    q_loc = np.where(counts[lbl] <= 1, 0.10, q_loc)
                    R_m = np.clip(0.65 * q_loc + 0.35 * (1.0 - u_struct), 0.05, 1.0)
                    partitions.append(lbl)
                    co_mats.append((lbl[:, None] == lbl[None, :]).astype(float))
                    reliabilities.append(R_m)
                view_idx += 1

    if not partitions:
        k_fb = 2 if n_clusters is None else n_clusters
        fallback = KMeans(n_clusters=k_fb, random_state=random_state, n_init=10).fit_predict(
            _fast_pca(X_arr, random_state=random_state)
        )
        return fallback, {"views_used": 0, "k_hat": k_fb, "mean_sample_reliability": 1.0, "core_pct": 100.0}

    M = len(partitions)
    if M > 2:
        flat = np.array([c.ravel() for c in co_mats])
        sim_v = np.nan_to_num(np.corrcoef(flat), nan=0.0)
        red = np.maximum(np.sum(np.clip(sim_v, 0.0, 1.0), axis=1), 1.0)
        w_views = 1.0 / red
        w_views /= np.mean(w_views)
    else:
        w_views = np.ones(M, dtype=float)
    ess = float((np.sum(w_views) ** 2) / np.sum(w_views ** 2))

    num = np.zeros((n, n), dtype=float)
    den = np.zeros((n, n), dtype=float)
    for same, w_m, R_m in zip(co_mats, w_views, reliabilities):
        omega = w_m * np.outer(R_m, R_m)
        num += omega * same
        den += omega

    off_diag = den[~np.eye(n, dtype=bool)]
    tau_supp = max(1e-4, 0.05 * float(np.median(off_diag)))
    H_reg = (num + tau_supp * W_prior) / (den + tau_supp)
    H_reg = 0.5 * (H_reg + H_reg.T)
    np.fill_diagonal(H_reg, 1.0)

    S0 = H_reg.copy()
    np.fill_diagonal(S0, 0.0)
    deg = np.maximum(S0.sum(axis=1), 1e-8)
    P = S0 / deg[:, None]
    H_diff = 0.5 * H_reg + 0.5 * (P @ H_reg @ P.T)
    H_diff = 0.5 * (H_diff + H_diff.T)
    np.fill_diagonal(H_diff, 1.0)

    W_graph = _build_mst_graph(H_diff)
    final_labels, k_hat = _spectral_extract_or_select_k(W_graph, H_reg, n_clusters=n_clusters, random_state=random_state)

    avg_rel = np.mean(np.vstack(reliabilities), axis=0)
    tiers = np.where(avg_rel >= 0.75, "Core", np.where(avg_rel >= 0.50, "Borderline", "Uncertain"))
    sids = [str(s) for s in sample_ids] if sample_ids is not None else [f"sample_{i+1}" for i in range(n)]
    rel_df = pd.DataFrame({
        "Sample_ID": sids,
        "Reliability_Score": avg_rel,
        "Structural_Outlier_Score": u_struct,
        "Category": tiers,
    })

    return final_labels, {
        "views_used": M,
        "ess_views": ess,
        "k_hat": k_hat,
        "mean_sample_reliability": float(np.mean(avg_rel)),
        "core_pct": float(np.mean(avg_rel >= 0.75) * 100.0),
        "reliability_df": rel_df,
    }


def run_nacc_v2(
    X: np.ndarray,
    n_clusters: int | None = None,
    sample_ids: list[str] | pd.Series | None = None,
    random_state: int = 42,
    large_n_threshold: int = 2500,
    n_landmarks: int = 1200,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Run NACC 2.0 (supports fixed_k, unknown_k when n_clusters=None, and Large-N landmark contraction)."""
    X_arr = np.asarray(X, dtype=float)
    n, _ = X_arr.shape

    if n <= large_n_threshold:
        return _run_core_nacc_v2(X_arr, n_clusters=n_clusters, sample_ids=sample_ids, random_state=random_state)

    # Large-N mode: deterministic landmark medoids in PCA space -> core NACC 2.0 -> chunked nearest-landmark assignment
    Z_pca = _fast_pca(X_arr, max_components=30, random_state=random_state).astype(np.float32)
    L = min(n_landmarks, n)
    mbk = MiniBatchKMeans(n_clusters=L, batch_size=min(4096, n), random_state=random_state, n_init=3)
    proto_assign = mbk.fit_predict(Z_pca)
    centers = mbk.cluster_centers_

    # Select actual representative sample closest to each active centroid
    active_protos = np.unique(proto_assign)
    medoid_idx = np.empty(len(active_protos), dtype=int)
    for idx_p, pid in enumerate(active_protos):
        members = np.flatnonzero(proto_assign == pid)
        d2 = np.sum((Z_pca[members] - centers[pid]) ** 2, axis=1)
        medoid_idx[idx_p] = members[int(np.argmin(d2))]

    landmark_labels, info = _run_core_nacc_v2(
        X_arr[medoid_idx],
        n_clusters=n_clusters,
        sample_ids=None,
        random_state=random_state,
    )

    # Assign every sample in chunks to its nearest landmark medoid in Z_pca
    Z_med = Z_pca[medoid_idx]
    full_labels = np.empty(n, dtype=int)
    chunk = 50000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dists = pairwise_distances(Z_pca[start:end], Z_med, metric="euclidean")
        full_labels[start:end] = landmark_labels[np.argmin(dists, axis=1)]

    info["large_n_landmarks"] = len(medoid_idx)
    info.pop("reliability_df", None)
    return full_labels, info


def fit_predict_nacc_v2(
    X: np.ndarray,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Sklearn-style wrapper for NACC 2.0 (supports both fixed_k and unknown_k)."""
    labels, _ = run_nacc_v2(X, n_clusters=n_clusters, random_state=random_state)
    return labels
