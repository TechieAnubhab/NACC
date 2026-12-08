"""Unit tests for external and internal clustering evaluation metrics."""

import numpy as np

from nacc.evaluation.metrics import compute_clustering_metrics


def test_compute_clustering_metrics_perfect_and_degenerate() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]])
    y_true = np.array([0, 0, 1, 1])

    perfect = compute_clustering_metrics(X, y_true, np.array([1, 1, 0, 0]))
    assert perfect["ARI"] == 1.0
    assert perfect["NMI"] == 1.0
    assert np.isfinite(perfect["Silhouette"])
    assert np.isfinite(perfect["Davies_Bouldin"])

    single_cluster = compute_clustering_metrics(X, y_true, np.zeros(4, dtype=int))
    assert single_cluster["ARI"] == 0.0
    assert np.isnan(single_cluster["Silhouette"])
    assert np.isnan(single_cluster["Davies_Bouldin"])
