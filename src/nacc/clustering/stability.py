"""Sample-level noise-stability estimation and reliability categorization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from nacc.config import NOISE_LEVELS


def select_optimal_k(
    X_selected: np.ndarray,
    min_k: int = 2,
    max_k: int = 6,
    pca_components: int = 30,
    random_state: int = 42,
) -> int:
    """Select cluster count k maximizing silhouette score without using labels."""
    n_comp = min(pca_components, X_selected.shape[0] - 1, X_selected.shape[1])
    solver = "randomized" if (X_selected.shape[1] > 200 and n_comp < min(X_selected.shape)) else "auto"
    X_red = PCA(n_components=n_comp, svd_solver=solver, random_state=random_state).fit_transform(X_selected)
    upper_k = min(max_k, len(X_red) - 1)
    best_k, best_score = min_k, -1.0
    for k in range(min_k, upper_k + 1):
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(X_red)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(X_red, labels))
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def _align_labels(ref_labels: np.ndarray, target_labels: np.ndarray) -> np.ndarray:
    """Align target cluster IDs to reference cluster IDs via Hungarian matching."""
    ref_unique = np.unique(ref_labels)
    tgt_unique = np.unique(target_labels)
    cost = np.zeros((len(ref_unique), len(tgt_unique)), dtype=int)
    for i, r in enumerate(ref_unique):
        for j, t in enumerate(tgt_unique):
            cost[i, j] = -int(np.sum((ref_labels == r) & (target_labels == t)))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {tgt_unique[c]: ref_unique[r] for r, c in zip(row_ind, col_ind)}
    return np.array([mapping.get(lbl, lbl) for lbl in target_labels])


def estimate_sample_stability(
    X_selected: np.ndarray,
    sample_ids: list[str] | pd.Series,
    n_clusters: int,
    noise_levels: list[float] = NOISE_LEVELS,
    n_repeats: int = 10,
    pca_components: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Estimate per-sample clustering stability across Gaussian noise perturbations."""
    n_samples = X_selected.shape[0]
    n_comp = min(pca_components, n_samples - 1, X_selected.shape[1])
    solver = "randomized" if (X_selected.shape[1] > 200 and n_comp < min(X_selected.shape)) else "auto"
    pca = PCA(n_components=n_comp, svd_solver=solver, random_state=random_state)
    X_base_pca = pca.fit_transform(X_selected)
    base_labels = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit_predict(X_base_pca)

    rng = np.random.default_rng(random_state)
    agreement_counts = np.zeros(n_samples, dtype=float)
    total_runs = len(noise_levels) * n_repeats

    for noise in noise_levels:
        for rep in range(n_repeats):
            perturbed = X_selected + rng.normal(0.0, noise, size=X_selected.shape)
            X_pert_pca = pca.transform(perturbed)
            pert_labels = KMeans(
                n_clusters=n_clusters,
                random_state=random_state + rep,
                n_init=10,
            ).fit_predict(X_pert_pca)
            aligned = _align_labels(base_labels, pert_labels)
            agreement_counts += (aligned == base_labels).astype(float)

    reliability = agreement_counts / max(total_runs, 1)
    categories = np.where(
        reliability >= 0.85,
        "Core",
        np.where(reliability >= 0.60, "Borderline", "Uncertain"),
    )

    return pd.DataFrame({
        "Sample_ID": [str(s) for s in sample_ids],
        "Stability_Score": reliability,
        "Category": categories,
    })
