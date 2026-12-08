"""Clustering algorithms: NACC 2.0, NACC 1.0 stability/consensus, and comparator registry."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ALL_METHODS",
    "METHOD_REGISTRY",
    "build_coassociation_matrix",
    "check_method_feasibility",
    "compute_laplacian_feature_scores",
    "consensus_cluster_from_matrix",
    "estimate_sample_stability",
    "evaluate_methods_on_dataset",
    "fit_predict_nacc_v2",
    "generate_base_partitions",
    "run_nacc_v2",
    "select_optimal_k",
]


def __getattr__(name: str) -> Any:
    if name in ("run_nacc_v2", "fit_predict_nacc_v2", "compute_laplacian_feature_scores"):
        from nacc.clustering import nacc_v2

        return getattr(nacc_v2, name)
    if name in ("ALL_METHODS", "METHOD_REGISTRY", "check_method_feasibility", "evaluate_methods_on_dataset"):
        from nacc.clustering import methods

        return getattr(methods, name)
    if name in ("build_coassociation_matrix", "consensus_cluster_from_matrix", "generate_base_partitions"):
        from nacc.clustering import consensus

        return getattr(consensus, name)
    if name in ("estimate_sample_stability", "select_optimal_k"):
        from nacc.clustering import stability

        return getattr(stability, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
