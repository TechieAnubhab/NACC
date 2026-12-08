"""Unit tests for all clustering methods in fixed_k and unknown_k modes."""

import numpy as np
from sklearn.datasets import make_blobs

from nacc.clustering.methods import ALL_METHODS, evaluate_methods_on_dataset


def test_all_methods_fixed_k() -> None:
    X, y = make_blobs(n_samples=60, n_features=40, centers=3, cluster_std=0.8, random_state=42)
    fixed_methods = [m for m in ALL_METHODS if m != "hdbscan"]
    rows, preds = evaluate_methods_on_dataset(X, y, methods=fixed_methods, n_clusters=3, random_state=42)

    assert len(rows) == len(fixed_methods)
    assert set(preds.keys()) == set(fixed_methods)

    for row in rows:
        method = row["Method"]
        labels = preds[method]
        assert len(labels) == 60
        assert -1.0 <= row["ARI"] <= 1.0
        assert 0.0 <= row["NMI"] <= 1.0
        assert len(np.unique(labels)) == 3


def test_all_methods_unknown_k() -> None:
    X, y = make_blobs(n_samples=60, n_features=40, centers=3, cluster_std=0.6, random_state=42)
    rows, preds = evaluate_methods_on_dataset(X, y, methods=ALL_METHODS, n_clusters=None, random_state=42)

    assert len(rows) == len(ALL_METHODS)
    assert set(preds.keys()) == set(ALL_METHODS)
    for row in rows:
        assert len(preds[row["Method"]]) == 60
        assert -1.0 <= row["ARI"] <= 1.0
