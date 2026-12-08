"""Dataset auditing and preprocessing (duplicate removal + z-score standardization)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np

from nacc.config import DATASETS, PROCESSED_DATA_DIR, RAW_DATA_DIR


def _read_xy_csv(folder: Path, x_filename: str = "X.csv") -> tuple[list[str], list[str], np.ndarray, list[str], list[str]]:
    with open(folder / x_filename, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        feature_names = header[1:]
        sample_ids_x = []
        rows = []
        for row in reader:
            sample_ids_x.append(row[0])
            rows.append([float(v) for v in row[1:]])

    with open(folder / "y.csv", "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        sample_ids_y = []
        labels = []
        for row in reader:
            sample_ids_y.append(row[0])
            labels.append(row[1])

    return sample_ids_x, feature_names, np.asarray(rows, dtype=float), sample_ids_y, labels


def _duplicate_column_mask(X: np.ndarray) -> np.ndarray:
    """Return boolean mask of columns that are duplicates of an earlier column."""
    seen: set[bytes] = set()
    dup_mask = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        key = np.ascontiguousarray(X[:, j]).tobytes()
        if key in seen:
            dup_mask[j] = True
        else:
            seen.add(key)
    return dup_mask


def audit_raw_datasets(
    datasets: list[str] = DATASETS,
    raw_dir: Path = RAW_DATA_DIR,
) -> list[dict[str, object]]:
    """Audit raw datasets for shape, missing/infinite values, duplicates, and ID alignment."""
    records = []
    for name in datasets:
        sids_x, _, X, sids_y, _ = _read_xy_csv(raw_dir / name, "X.csv")
        dup_cols = int(_duplicate_column_mask(X).sum())
        const_cols = int(np.sum(np.nanstd(X, axis=0) == 0))
        records.append({
            "Dataset": name,
            "Samples": X.shape[0],
            "Features": X.shape[1],
            "Missing_Values": int(np.isnan(X).sum()),
            "Infinite_Values": int(np.isinf(X).sum()),
            "Duplicate_Features": dup_cols,
            "Constant_Features": const_cols,
            "Sample_IDs_Match": sids_x == sids_y,
        })
    return records


def preprocess_dataset(
    name: str,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, object]:
    """Remove duplicate features (unsupervised) and apply z-score standardization."""
    in_folder = raw_dir / name
    sids_x, feature_names, X, sids_y, labels = _read_xy_csv(in_folder, "X.csv")
    if sids_x != sids_y:
        raise ValueError(f"Sample ID mismatch in {name}")

    dup_mask = _duplicate_column_mask(X)
    keep_idx = np.flatnonzero(~dup_mask)
    X_clean = X[:, keep_idx]
    kept_names = [feature_names[i] for i in keep_idx]

    mean = X_clean.mean(axis=0)
    std = X_clean.std(axis=0, ddof=0)
    std_safe = np.where(std == 0, 1.0, std)
    X_scaled = (X_clean - mean) / std_safe

    out_folder = processed_dir / name
    out_folder.mkdir(parents=True, exist_ok=True)

    with open(out_folder / "X_scaled.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id"] + kept_names)
        for sid, row in zip(sids_x, X_scaled):
            writer.writerow([sid] + row.tolist())

    with open(out_folder / "y.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "label"])
        for sid, lbl in zip(sids_y, labels):
            writer.writerow([sid, lbl])

    return {
        "dataset": name,
        "samples": X_clean.shape[0],
        "original_features": X.shape[1],
        "duplicates_removed": int(dup_mask.sum()),
        "remaining_features": X_clean.shape[1],
        "output_dir": out_folder,
    }


def preprocess_all(
    datasets: list[str] = DATASETS,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> list[Dict[str, object]]:
    """Preprocess all configured datasets and return summary metadata."""
    return [preprocess_dataset(name, raw_dir, processed_dir) for name in datasets]


def load_processed_dataset(
    name: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
):
    """Load (X_features_df, y_series, sample_ids_series) for a processed dataset."""
    import pandas as pd

    folder = processed_dir / name
    X_df = pd.read_csv(folder / "X_scaled.csv")
    y_df = pd.read_csv(folder / "y.csv")
    sample_ids = X_df["sample_id"].astype(str)
    X = X_df.drop(columns=["sample_id"]).apply(pd.to_numeric, errors="raise")
    y = y_df["label"].astype(str)
    return X, y, sample_ids


def preprocess_matrix_unsupervised(X: np.ndarray) -> np.ndarray:
    """Impute NaN/Inf via column medians, drop constant columns, and z-score standardize (zero label access)."""
    arr = np.asarray(X, dtype=np.float64)
    if np.isinf(arr).any():
        arr = np.where(np.isinf(arr), np.nan, arr)

    if np.isnan(arr).any():
        col_meds = np.nanmedian(arr, axis=0)
        col_meds = np.where(np.isnan(col_meds), 0.0, col_meds)
        nan_rows, nan_cols = np.where(np.isnan(arr))
        arr = arr.copy()
        arr[nan_rows, nan_cols] = col_meds[nan_cols]

    std = arr.std(axis=0, ddof=0)
    non_const = std > 1e-12
    if np.any(non_const) and not np.all(non_const):
        arr = arr[:, non_const]
        std = std[non_const]

    mean = arr.mean(axis=0)
    return (arr - mean) / np.where(std == 0, 1.0, std)
