"""CLI script to download, audit, and preprocess all NACC benchmark datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nacc.config import DATASETS, PROCESSED_DATA_DIR, RAW_DATA_DIR
from nacc.data.download import download_all
from nacc.data.preprocess import audit_raw_datasets, preprocess_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess NACC datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
        help="Subset of datasets to download and preprocess.",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()

    print(f"Downloading datasets: {args.datasets}")
    paths = download_all(datasets=args.datasets, output_root=args.raw_dir)
    for name, path in paths.items():
        print(f"  [OK] {name} -> {path}")

    print("\nAuditing raw datasets...")
    for row in audit_raw_datasets(datasets=args.datasets, raw_dir=args.raw_dir):
        print(f"  {row}")

    print("\nPreprocessing datasets...")
    summaries = preprocess_all(
        datasets=args.datasets,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
    )
    for s in summaries:
        print(
            f"  [OK] {s['dataset']}: {s['samples']} samples, "
            f"{s['original_features']} -> {s['remaining_features']} features "
            f"({s['duplicates_removed']} duplicates removed)"
        )


if __name__ == "__main__":
    main()
