"""Ordinary, reliability-weighted, and perturbation-aware consensus clustering."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA


def build_coassociation_matrix(
    partitions: list[np.ndarray],
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build an (N x N) co-association matrix, optionally weighted by sample reliability."""
    n_samples = len(partitions[0])
    num = np.zeros((n_samples, n_samples), dtype=float)
    den = np.zeros((n_samples, n_samples), dtype=float)

    if sample_weights is None:
        for labels in partitions:
            same = (labels[:, None] == labels[None, :]).astype(float)
            num += same
            den += 1.0
    else:
        w = np.asarray(sample_weights, dtype=float)
        pair_w = np.outer(w, w)
        for labels in partitions:
            same = (labels[:, None] == labels[None, :]).astype(float)
            num += pair_w * same
            den += pair_w

    with np.errstate(divide="ignore", invalid="ignore"):
        mat = np.where(den > 0, num / den, 0.0)
    np.fill_diagonal(mat, 1.0)
    return mat


def consensus_cluster_from_matrix(
    coassoc: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Derive final consensus labels from a co-association matrix via average-linkage clustering."""
    distance = np.clip(1.0 - coassoc, 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    )
    return model.fit_predict(distance)


def generate_base_partitions(
    X_selected: np.ndarray,
    n_clusters: int,
    n_repeats: int = 10,
    pca_components: int = 30,
    base_seed: int = 42,
    noise_levels: list[float] | None = None,
) -> list[np.ndarray]:
    """Generate KMeans partitions across seeds and optional Gaussian perturbations."""
    n_comp = min(pca_components, X_selected.shape[0] - 1, X_selected.shape[1])
    solver = "randomized" if (X_selected.shape[1] > 200 and n_comp < min(X_selected.shape)) else "auto"
    pca = PCA(n_components=n_comp, svd_solver=solver, random_state=base_seed)
    X_pca = pca.fit_transform(X_selected)

    partitions: list[np.ndarray] = []
    if not noise_levels:
        for seed in range(base_seed, base_seed + n_repeats):
            partitions.append(
                KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(X_pca)
            )
    else:
        rng = np.random.default_rng(base_seed)
        for noise in noise_levels:
            for rep in range(n_repeats):
                pert = X_selected + rng.normal(0.0, noise, size=X_selected.shape)
                X_pert_pca = pca.transform(pert)
                partitions.append(
                    KMeans(n_clusters=n_clusters, random_state=base_seed + rep, n_init=10).fit_predict(X_pert_pca)
                )
    return partitions
