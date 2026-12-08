"""Clustering evaluation metrics and statistical hypothesis testing."""

from __future__ import annotations

from typing import Any

from nacc.evaluation.metrics import compute_clustering_metrics

__all__ = ["compute_clustering_metrics", "paired_wilcoxon_holm"]


def __getattr__(name: str) -> Any:
    if name == "paired_wilcoxon_holm":
        from nacc.evaluation import statistics

        return statistics.paired_wilcoxon_holm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
