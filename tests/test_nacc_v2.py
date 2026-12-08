"""Unit tests for NACC 2.0 (Dual-Manifold Diffused ESS Graph Consensus)."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from nacc.clustering.nacc_v2 import compute_laplacian_feature_scores, run_nacc_v2


def test_nacc_v2_recovers_high_dim_synthetic_clusters() -> None:
    rng = np.random.default_rng(42)
    X_sig, y = make_blobs(n_samples=90, n_features=20, centers=3, cluster_std=0.8, random_state=42)
    X_noise = rng.normal(0.0, 1.0, size=(90, 280))
    X = np.hstack([X_sig, X_noise])
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))

    # Signal features should receive higher Laplacian smoothness scores than random noise
    scores, _ = compute_laplacian_feature_scores(X, random_state=42)
    assert scores[:20].mean() > scores[20:].mean()

    labels, info = run_nacc_v2(X, n_clusters=3, random_state=42)
    assert len(labels) == 90
    assert len(np.unique(labels)) == 3
    assert adjusted_rand_score(y, labels) > 0.90
    assert info["views_used"] > 0
    assert 0.0 <= info["mean_sample_reliability"] <= 1.0

    # Verify unknown_k (n_clusters=None) recovers k_hat=3 cleanly
    labels_unk, info_unk = run_nacc_v2(X, n_clusters=None, random_state=42)
    assert len(labels_unk) == 90
    assert info_unk["k_hat"] == 3
    assert adjusted_rand_score(y, labels_unk) > 0.90


def test_nacc_v2_outlier_scoring_flags_corrupted_samples() -> None:
    X, _ = make_blobs(n_samples=60, n_features=50, centers=2, cluster_std=0.7, random_state=7)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    # Inject 3 gross outlier samples
    X[:3] += 8.0
    _, info = run_nacc_v2(X, n_clusters=2, random_state=7)
    rel_df = info["reliability_df"]
    outlier_scores = rel_df["Structural_Outlier_Score"].to_numpy()
    assert outlier_scores[:3].mean() > outlier_scores[3:].mean()
