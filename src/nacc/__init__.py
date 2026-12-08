"""NACC — Noise-Aware Consensus Clustering package."""

from __future__ import annotations

from typing import Any

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "ALL_METHODS",
    "METHOD_REGISTRY",
    "check_method_feasibility",
    "evaluate_methods_on_dataset",
    "fit_predict_nacc_v2",
    "run_nacc_v2",
]


def __getattr__(name: str) -> Any:
    if name in ("run_nacc_v2", "fit_predict_nacc_v2"):
        from nacc.clustering import nacc_v2

        return getattr(nacc_v2, name)
    if name in ("ALL_METHODS", "METHOD_REGISTRY", "check_method_feasibility", "evaluate_methods_on_dataset"):
        from nacc.clustering import methods

        return getattr(methods, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
