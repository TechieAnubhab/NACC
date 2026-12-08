"""Unit tests for dataset preprocessing and auditing."""

import csv
from pathlib import Path

import numpy as np

from nacc.data.preprocess import audit_raw_datasets, preprocess_dataset


def test_preprocess_removes_duplicate_features_and_scales(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "toy"
    raw_dir.mkdir(parents=True)
    proc_dir = tmp_path / "processed"

    # f1 and f2 are identical (duplicate), f3 is distinct
    with open(raw_dir / "X.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "f1", "f2", "f3"])
        w.writerow(["s1", 1.0, 1.0, 10.0])
        w.writerow(["s2", 2.0, 2.0, 20.0])
        w.writerow(["s3", 3.0, 3.0, 30.0])

    with open(raw_dir / "y.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label"])
        w.writerow(["s1", "A"])
        w.writerow(["s2", "B"])
        w.writerow(["s3", "A"])

    audit = audit_raw_datasets(datasets=["toy"], raw_dir=tmp_path / "raw")
    assert len(audit) == 1
    assert audit[0]["Duplicate_Features"] == 1
    assert audit[0]["Sample_IDs_Match"] is True

    summary = preprocess_dataset("toy", raw_dir=tmp_path / "raw", processed_dir=proc_dir)
    assert summary["original_features"] == 3
    assert summary["duplicates_removed"] == 1
    assert summary["remaining_features"] == 2

    with open(proc_dir / "toy" / "X_scaled.csv", "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["sample_id", "f1", "f3"]
    vals = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    assert np.allclose(vals.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(vals.std(axis=0, ddof=0), 1.0, atol=1e-7)
