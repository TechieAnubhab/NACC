"""Baseline clustering benchmarks (KMeans, PCA-KMeans, Agglomerative)."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from nacc.evaluation.metrics import compute_clustering_metrics


def run_baseline_clustering(
    X: np.ndarray,
    y_true: np.ndarray,
    n_clusters: int,
    pca_components: int = 30,
    random_state: int = 42,
) -> list[Dict[str, object]]:
    """Evaluate baseline clustering algorithms on full and PCA-reduced representations."""
    n_comp = min(pca_components, X.shape[0] - 1, X.shape[1])
    X_pca = PCA(n_components=n_comp, random_state=random_state).fit_transform(X)

    configs = [
        ("KMeans_Full", X, lambda: KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
        ("KMeans_PCA", X_pca, lambda: KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
        ("Agglomerative_PCA", X_pca, lambda: AgglomerativeClustering(n_clusters=n_clusters)),
    ]

    results: list[Dict[str, object]] = []
    for name, X_repr, builder in configs:
        t0 = time.perf_counter()
        labels = builder().fit_predict(X_repr)
        elapsed = time.perf_counter() - t0
        metrics = compute_clustering_metrics(X_repr, y_true, labels)
        results.append({"Algorithm": name, "Runtime_s": round(elapsed, 4), **metrics})
    return results
