"""Dataset acquisition, auditing, and unsupervised preprocessing utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "audit_raw_datasets",
    "download_all",
    "load_processed_dataset",
    "preprocess_all",
    "preprocess_dataset",
    "preprocess_matrix_unsupervised",
]


def __getattr__(name: str) -> Any:
    if name == "download_all":
        from nacc.data import download

        return download.download_all
    if name in (
        "audit_raw_datasets",
        "load_processed_dataset",
        "preprocess_all",
        "preprocess_dataset",
        "preprocess_matrix_unsupervised",
    ):
        from nacc.data import preprocess

        return getattr(preprocess, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
