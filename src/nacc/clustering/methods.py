"""Suite of 10 clustering methods supporting fixed_k, unknown_k, and Large-N safety."""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import (
    HDBSCAN,
    AgglomerativeClustering,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from nacc.clustering.consensus import (
    build_coassociation_matrix,
    consensus_cluster_from_matrix,
)
from nacc.clustering.nacc_v2 import fit_predict_nacc_v2
from nacc.evaluation.metrics import compute_clustering_metrics

ALL_METHODS = [
    "kmeans",
    "agglomerative",
    "gmm",
    "spectral",
    "hdbscan",
    "monti_cc",
    "sc3_bulk",
    "safe_hc",
    "cohirf",
    "nacc_v2",
]


def _pca_embed(X: np.ndarray, max_components: int = 30, random_state: int = 42) -> np.ndarray:
    n_comp = min(max_components, X.shape[0] - 1, X.shape[1])
    if n_comp < 1:
        return X
    solver = "randomized" if (X.shape[1] > 200 and n_comp < min(X.shape)) else "auto"
    return PCA(n_components=n_comp, svd_solver=solver, random_state=random_state).fit_transform(X)


def _k_range(n_samples: int, max_cap: int = 16) -> range:
    k_max = min(max_cap, max(6, int(np.ceil(1.5 * np.sqrt(n_samples)))), n_samples - 2)
    return range(2, max(3, k_max + 1))


def _safe_silhouette(Z: np.ndarray, labels: np.ndarray, sample_cap: int = 3000, random_state: int = 42) -> float:
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return -1.0
    if len(labels) > sample_cap:
        return float(silhouette_score(Z, labels, sample_size=sample_cap, random_state=random_state))
    return float(silhouette_score(Z, labels))


def fit_predict_kmeans(X: np.ndarray, n_clusters: Optional[int], random_state: int = 42) -> np.ndarray:
    X_pca = _pca_embed(X, random_state=random_state)
    n = X_pca.shape[0]
    if n_clusters is not None:
        if n > 50000:
            return MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, n_init=5, random_state=random_state).fit_predict(X_pca)
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20).fit_predict(X_pca)

    best_score, best_lbl = -np.inf, None
    for k in _k_range(n, max_cap=16):
        if n > 50000:
            lbl = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=random_state).fit_predict(X_pca)
        else:
            lbl = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(X_pca)
        sc = _safe_silhouette(X_pca, lbl, random_state=random_state)
        if sc > best_score:
            best_score, best_lbl = sc, lbl
    return best_lbl if best_lbl is not None else np.zeros(n, dtype=int)


def fit_predict_agglomerative(X: np.ndarray, n_clusters: Optional[int], random_state: int = 42) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage

    X_pca = _pca_embed(X, random_state=random_state)
    n = X_pca.shape[0]
    if n_clusters is not None:
        return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_pca)

    Z_link = linkage(X_pca, method="ward")
    best_score, best_lbl = -np.inf, None
    for k in _k_range(n, max_cap=16):
        lbl = fcluster(Z_link, t=k, criterion="maxclust") - 1
        sc = _safe_silhouette(X_pca, lbl, random_state=random_state)
        if sc > best_score:
            best_score, best_lbl = sc, lbl
    return best_lbl if best_lbl is not None else np.zeros(n, dtype=int)


def fit_predict_gmm(X: np.ndarray, n_clusters: Optional[int], random_state: int = 42) -> np.ndarray:
    X_pca = _pca_embed(X, random_state=random_state)
    n = X_pca.shape[0]
    n_init = 1 if n > 50000 else 5
    max_iter = 50 if n > 50000 else 100
    if n_clusters is not None:
        return GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            reg_covar=1e-4,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        ).fit_predict(X_pca)

    # For Large-N (>50k) unknown_k BIC sweep, fit on deterministic 50k float64 subsample to select k_hat
    if n > 50000:
        rng = np.random.default_rng(random_state)
        sub_idx = rng.choice(n, size=50000, replace=False)
        X_bic = np.asarray(X_pca[sub_idx], dtype=np.float64)
    else:
        X_bic = np.asarray(X_pca, dtype=np.float64)

    best_bic, best_k = np.inf, 2
    for k in _k_range(n, max_cap=16):
        gm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-3 if n > 50000 else 1e-4,
            n_init=1 if n > 50000 else 3,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(X_bic)
        bic = float(gm.bic(X_bic))
        if bic < best_bic:
            best_bic = bic
            best_k = k

    return GaussianMixture(
        n_components=best_k,
        covariance_type="full",
        reg_covar=1e-3 if n > 50000 else 1e-4,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    ).fit_predict(X_pca)


def fit_predict_spectral(X: np.ndarray, n_clusters: Optional[int], random_state: int = 42) -> np.ndarray:
    X_pca = _pca_embed(X, random_state=random_state)
    n = X_pca.shape[0]
    n_neighbors = min(10, max(2, n - 1))
    if n_clusters is not None:
        return SpectralClustering(
            n_clusters=n_clusters,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="kmeans",
            random_state=random_state,
        ).fit_predict(X_pca)

    best_score, best_lbl = -np.inf, None
    for k in _k_range(n, max_cap=15):
        lbl = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="kmeans",
            random_state=random_state,
        ).fit_predict(X_pca)
        sc = _safe_silhouette(X_pca, lbl, random_state=random_state)
        if sc > best_score:
            best_score, best_lbl = sc, lbl
    return best_lbl if best_lbl is not None else np.zeros(n, dtype=int)


def fit_predict_hdbscan(X: np.ndarray, n_clusters: Optional[int], random_state: int = 42) -> np.ndarray:
    if n_clusters is not None:
        raise ValueError("INCOMPATIBLE_FIXED_K: HDBSCAN does not accept a target n_clusters.")
    del random_state
    X_pca = _pca_embed(X, random_state=42)
    min_cluster_size = max(5, min(15, max(5, X_pca.shape[0] // 25)))
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=3, copy=True).fit_predict(X_pca)


def fit_predict_monti_cc(
    X: np.ndarray,
    n_clusters: Optional[int],
    random_state: int = 42,
    n_resamples: int = 50,
    subsample_ratio: float = 0.8,
) -> np.ndarray:
    """Monti Consensus Clustering via repeated subsampling and co-association linkage."""
    X_pca = _pca_embed(X, random_state=random_state)
    n_samples = X_pca.shape[0]

    def _run_for_k(k: int, resamples: int) -> tuple[np.ndarray, np.ndarray]:
        sub_size = min(n_samples, max(k + 1, int(round(n_samples * subsample_ratio))))
        rng = np.random.default_rng(random_state)
        co_cluster = np.zeros((n_samples, n_samples), dtype=float)
        co_sample = np.zeros((n_samples, n_samples), dtype=float)
        for b in range(resamples):
            idx = np.sort(rng.choice(n_samples, size=sub_size, replace=False))
            sub_labels = KMeans(n_clusters=k, random_state=random_state + b, n_init=10).fit_predict(X_pca[idx])
            same = (sub_labels[:, None] == sub_labels[None, :]).astype(float)
            co_cluster[np.ix_(idx, idx)] += same
            co_sample[np.ix_(idx, idx)] += 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            consensus = np.where(co_sample > 0, co_cluster / co_sample, 0.0)
        consensus = 0.5 * (consensus + consensus.T)
        np.fill_diagonal(consensus, 1.0)
        return consensus_cluster_from_matrix(consensus, n_clusters=k), consensus

    if n_clusters is not None:
        lbl, _ = _run_for_k(n_clusters, n_resamples)
        return lbl

    best_score, best_lbl = -np.inf, None
    for k in _k_range(n_samples, max_cap=12):
        lbl, cons = _run_for_k(k, resamples=20)
        # Monti PAC sharpness + Silhouette
        off = cons[~np.eye(n_samples, dtype=bool)]
        pac = float(np.mean((off > 0.1) & (off < 0.9)))
        sil = _safe_silhouette(X_pca, lbl, random_state=random_state)
        score = 0.7 * sil + 0.3 * (1.0 - pac)
        if score > best_score:
            best_score, best_lbl = score, lbl
    return best_lbl if best_lbl is not None else np.zeros(n_samples, dtype=int)


def _laplacian_eigenvectors(dist_matrix: np.ndarray, n_dims: int) -> np.ndarray:
    max_d = float(np.max(dist_matrix))
    sim = np.exp(-dist_matrix / max(max_d, 1e-8))
    np.fill_diagonal(sim, 0.0)
    deg = np.sum(sim, axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(len(dist_matrix)) - (inv_sqrt[:, None] * sim * inv_sqrt[None, :])
    lap = 0.5 * (lap + lap.T)
    _, eigvecs = np.linalg.eigh(lap)
    end = min(n_dims + 1, eigvecs.shape[1])
    return eigvecs[:, 1:end] if end > 1 else eigvecs[:, :1]


def fit_predict_sc3_bulk(
    X: np.ndarray,
    n_clusters: Optional[int],
    random_state: int = 42,
) -> np.ndarray:
    """SC3 adapted for bulk gene expression (Euclidean/Pearson/Spearman + PCA/Laplacian consensus)."""
    col_std = np.std(X, axis=0)
    X_valid = X[:, col_std > 0] if np.any(col_std > 0) else X
    n_samples = X_valid.shape[0]

    dist_euclid = pairwise_distances(X_valid, metric="euclidean")
    pearson_corr = np.corrcoef(X_valid)
    dist_pearson = np.clip(1.0 - np.nan_to_num(pearson_corr, nan=0.0), 0.0, 2.0)

    spear_res = spearmanr(X_valid, axis=1)
    spear_corr = np.asarray(spear_res.statistic, dtype=float)
    if spear_corr.ndim == 0:
        spear_corr = np.ones((n_samples, n_samples), dtype=float)
    dist_spearman = np.clip(1.0 - np.nan_to_num(spear_corr, nan=0.0), 0.0, 2.0)

    d_min = max(2, int(round(0.04 * n_samples)))
    d_max = min(n_samples - 1, max(d_min + 2, int(round(0.07 * n_samples))))
    d_values = list(range(d_min, d_max + 1))
    max_d = max(d_values)

    embeddings: list[np.ndarray] = []
    for dist_mat in (dist_euclid, dist_pearson, dist_spearman):
        np.fill_diagonal(dist_mat, 0.0)
        pca_emb = PCA(n_components=min(max_d, n_samples - 1), random_state=random_state).fit_transform(dist_mat)
        lap_emb = _laplacian_eigenvectors(dist_mat, n_dims=max_d)
        embeddings.extend([pca_emb, lap_emb])

    def _sc3_for_k(k: int, n_init_k: int = 10) -> np.ndarray:
        partitions: list[np.ndarray] = []
        for emb in embeddings:
            for d in d_values:
                d_eff = min(d, emb.shape[1])
                if d_eff < 1:
                    continue
                partitions.append(
                    KMeans(n_clusters=k, random_state=random_state + d, n_init=n_init_k).fit_predict(emb[:, :d_eff])
                )
        consensus = build_coassociation_matrix(partitions)
        dist = np.clip(1.0 - consensus, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="complete").fit_predict(dist)

    if n_clusters is not None:
        return _sc3_for_k(n_clusters, n_init_k=10)

    X_pca = _pca_embed(X_valid, random_state=random_state)
    best_score, best_lbl = -np.inf, None
    for k in _k_range(n_samples, max_cap=12):
        lbl = _sc3_for_k(k, n_init_k=3)
        sc = _safe_silhouette(X_pca, lbl, random_state=random_state)
        if sc > best_score:
            best_score, best_lbl = sc, lbl
    return best_lbl if best_lbl is not None else np.zeros(n_samples, dtype=int)


def fit_predict_safe_hc(
    X: np.ndarray,
    n_clusters: Optional[int],
    random_state: int = 42,
) -> np.ndarray:
    """SAFE-clustering with hierarchical consensus over diverse base learners."""
    X_pca = _pca_embed(X, random_state=random_state)
    n = X_pca.shape[0]
    n_neighbors = min(10, max(2, n - 1))

    if n_clusters is not None:
        base_partitions = [
            KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20).fit_predict(X_pca),
            KMeans(n_clusters=n_clusters, random_state=random_state + 1, n_init=20).fit_predict(X_pca),
            AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_pca),
            GaussianMixture(
                n_components=n_clusters, covariance_type="full", reg_covar=1e-4, n_init=5, random_state=random_state
            ).fit_predict(X_pca),
            SpectralClustering(
                n_clusters=n_clusters,
                affinity="nearest_neighbors",
                n_neighbors=n_neighbors,
                assign_labels="kmeans",
                random_state=random_state,
            ).fit_predict(X_pca),
        ]
        consensus = build_coassociation_matrix(base_partitions)
        return consensus_cluster_from_matrix(consensus, n_clusters=n_clusters)

    # Unknown-K: each learner selects its own K or multi-K ensemble, then cut consensus tree maximizing Silhouette
    base_partitions = [
        fit_predict_kmeans(X, None, random_state=random_state),
        fit_predict_agglomerative(X, None, random_state=random_state),
        fit_predict_gmm(X, None, random_state=random_state),
        fit_predict_spectral(X, None, random_state=random_state),
    ]
    consensus = build_coassociation_matrix(base_partitions)
    best_score, best_lbl = -np.inf, None
    for k in _k_range(n, max_cap=15):
        lbl = consensus_cluster_from_matrix(consensus, n_clusters=k)
        sc = _safe_silhouette(X_pca, lbl, random_state=random_state)
        if sc > best_score:
            best_score, best_lbl = sc, lbl
    return best_lbl if best_lbl is not None else np.zeros(n, dtype=int)


def fit_predict_cohirf(
    X: np.ndarray,
    n_clusters: Optional[int],
    random_state: int = 42,
    n_views: int = 10,
    max_levels: int = 4,
) -> np.ndarray:
    """CoHiRF: Consensus Hierarchical Random Features with Large-N batched contraction."""
    rng = np.random.default_rng(random_state)
    current_X = np.asarray(X, dtype=float)
    n_orig, n_features = current_X.shape

    # Batched prototype contraction when N > 2500 (CoHiRF-B)
    large_assign = None
    if n_orig > 2500:
        L = 1500
        Z_pca = _pca_embed(current_X, max_components=30, random_state=random_state).astype(np.float32)
        mbk = MiniBatchKMeans(n_clusters=L, batch_size=min(4096, n_orig), random_state=random_state, n_init=3)
        large_assign = mbk.fit_predict(Z_pca)
        active = np.unique(large_assign)
        remap_l = {old: new for new, old in enumerate(active)}
        large_assign = np.array([remap_l[a] for a in large_assign], dtype=int)
        current_X = np.vstack([current_X[large_assign == idx].mean(axis=0) for idx in range(len(active))])

    view_dim = max(2, min(n_features, int(np.sqrt(n_features))))
    hierarchy: list[np.ndarray] = []
    k_ref = 4 if n_clusters is None else n_clusters
    min_stop = max(k_ref * 2, 12)

    for level in range(max_levels):
        n_curr = current_X.shape[0]
        if n_curr <= min_stop:
            break
        target_m = max(k_ref, n_curr // 2)
        if target_m >= n_curr:
            break

        proto_k = min(max(k_ref * 2, 4), n_curr - 1)
        view_partitions: list[np.ndarray] = []
        for v in range(n_views):
            feat_idx = rng.choice(n_features, size=view_dim, replace=False)
            X_view = _pca_embed(current_X[:, feat_idx], max_components=15, random_state=random_state + v)
            labels_v = KMeans(
                n_clusters=proto_k,
                random_state=random_state + level * 100 + v,
                n_init=5,
            ).fit_predict(X_view)
            view_partitions.append(labels_v)

        consensus = build_coassociation_matrix(view_partitions)
        proto_labels = consensus_cluster_from_matrix(consensus, n_clusters=target_m)
        unique_protos = np.unique(proto_labels)
        remap = {old: new for new, old in enumerate(unique_protos)}
        mapped = np.array([remap[lbl] for lbl in proto_labels], dtype=int)
        hierarchy.append(mapped)
        current_X = np.vstack([current_X[mapped == m].mean(axis=0) for m in range(len(unique_protos))])

    Z_top = _pca_embed(current_X, random_state=random_state)
    if n_clusters is not None:
        top_labels = AgglomerativeClustering(
            n_clusters=min(n_clusters, current_X.shape[0]),
            linkage="ward",
        ).fit_predict(Z_top)
    else:
        best_sc, top_labels = -np.inf, None
        max_k_top = min(15, current_X.shape[0] - 1)
        for k in range(2, max(3, max_k_top + 1)):
            lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_top)
            sc = _safe_silhouette(Z_top, lbl, random_state=random_state)
            if sc > best_sc:
                best_sc, top_labels = sc, lbl
        if top_labels is None:
            top_labels = np.zeros(current_X.shape[0], dtype=int)

    final_labels = top_labels
    for level_map in reversed(hierarchy):
        final_labels = final_labels[level_map]
    if large_assign is not None:
        final_labels = final_labels[large_assign]
    return final_labels


METHOD_REGISTRY: Dict[str, Callable[[np.ndarray, Optional[int], int], np.ndarray]] = {
    "kmeans": fit_predict_kmeans,
    "agglomerative": fit_predict_agglomerative,
    "gmm": fit_predict_gmm,
    "spectral": fit_predict_spectral,
    "hdbscan": fit_predict_hdbscan,
    "monti_cc": fit_predict_monti_cc,
    "sc3_bulk": fit_predict_sc3_bulk,
    "safe_hc": fit_predict_safe_hc,
    "cohirf": fit_predict_cohirf,
    "nacc_v2": fit_predict_nacc_v2,
}


def check_method_feasibility(
    method: str,
    n_samples: int,
    regime: str,
    max_ram_gb: float = 2.5,
) -> tuple[bool, str]:
    """Verify whether a method can run safely within RAM/regime bounds."""
    if method == "hdbscan" and regime == "fixed_k":
        return False, "INCOMPATIBLE_FIXED_K: HDBSCAN does not accept target n_clusters"
    if method in ("monti_cc", "sc3_bulk", "safe_hc"):
        est_gb = (4.0 * (n_samples ** 2) * 8.0) / (1024 ** 3)
        if est_gb > max_ram_gb:
            return False, f"SKIPPED_OOM_GUARD: O(N^2) consensus needs ~{est_gb:.2f} GB > {max_ram_gb:.2f} GB limit"
    if method == "agglomerative":
        est_gb = ((n_samples * (n_samples - 1) / 2.0) * 8.0) / (1024 ** 3)
        if est_gb > max_ram_gb:
            return False, f"SKIPPED_OOM_GUARD: Ward distance matrix needs ~{est_gb:.2f} GB > {max_ram_gb:.2f} GB limit"
    if method == "spectral" and n_samples > 20000:
        return False, f"SKIPPED_SCALE_GUARD: Spectral k-NN eigensolver exceeds Large-N scale cap at N={n_samples}"
    if method == "hdbscan" and n_samples > 65000:
        return False, f"SKIPPED_SCALE_GUARD: HDBSCAN KDTree/MST exceeds safe runtime/RAM cap at N={n_samples}"
    return True, "OK"


def evaluate_methods_on_dataset(
    X: np.ndarray,
    y_true: np.ndarray,
    methods: list[str] | None = None,
    n_clusters: Optional[int] = None,
    random_state: int = 42,
) -> tuple[list[Dict[str, object]], Dict[str, np.ndarray]]:
    """Run selected clustering methods on a dataset and return (metrics_rows, predictions_by_method)."""
    selected = methods or ALL_METHODS
    k_arg = n_clusters
    X_eval = _pca_embed(X, random_state=random_state)

    rows: list[Dict[str, object]] = []
    predictions: Dict[str, np.ndarray] = {}

    for method in selected:
        if method not in METHOD_REGISTRY:
            raise ValueError(f"Unknown method '{method}'. Available: {ALL_METHODS}")
        t0 = time.perf_counter()
        y_pred = METHOD_REGISTRY[method](X, k_arg, random_state)
        elapsed = time.perf_counter() - t0
        predictions[method] = y_pred

        non_noise = y_pred != -1
        if np.any(non_noise) and not np.all(non_noise):
            ext = compute_clustering_metrics(X_eval, y_true, y_pred)
            intr = compute_clustering_metrics(X_eval[non_noise], y_true[non_noise], y_pred[non_noise])
            metrics = {
                "ARI": ext["ARI"],
                "NMI": ext["NMI"],
                "Silhouette": intr["Silhouette"],
                "Davies_Bouldin": intr["Davies_Bouldin"],
            }
        else:
            metrics = compute_clustering_metrics(X_eval, y_true, y_pred)

        n_found = int(len(np.unique(y_pred[non_noise]))) if np.any(non_noise) else 0
        n_noise = int(np.sum(~non_noise))
        rows.append({
            "Method": method,
            "Clusters_Found": n_found,
            "Noise_Points": n_noise,
            "Runtime_s": round(elapsed, 4),
            **metrics,
        })

    return rows, predictions
