"""External and internal clustering evaluation metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_clustering_metrics(
    X_repr: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute ARI, NMI, Silhouette, and Davies-Bouldin scores."""
    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))

    n_unique = len(np.unique(y_pred))
    if 1 < n_unique < len(y_pred):
        sil = float(silhouette_score(X_repr, y_pred))
        db = float(davies_bouldin_score(X_repr, y_pred))
    else:
        sil = float("nan")
        db = float("nan")

    return {
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
        "Silhouette": round(sil, 4) if np.isfinite(sil) else np.nan,
        "Davies_Bouldin": round(db, 4) if np.isfinite(db) else np.nan,
    }
