"""Run a 5-seed benchmark across all 5 cohorts for all 10 fast clustering methods (including NACC 2.0)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nacc.clustering.methods import ALL_METHODS, evaluate_methods_on_dataset
from nacc.config import DATASETS, PROCESSED_DATA_DIR, RESULTS_DIR
from nacc.data.preprocess import load_processed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed benchmark across NACC cohorts.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    rows: list[dict] = []
    for ds in args.datasets:
        print(f"Benchmarking {ds} across {len(args.seeds)} seeds...", flush=True)
        X_df, y, _ = load_processed_dataset(ds, processed_dir=args.processed_dir)
        X_np = X_df.to_numpy(dtype=float)
        y_np = y.to_numpy()
        k = int(y.nunique())
        for seed in args.seeds:
            seed_rows, _ = evaluate_methods_on_dataset(X_np, y_np, methods=ALL_METHODS, n_clusters=k, random_state=seed)
            for r in seed_rows:
                r["Dataset"] = ds
                r["Seed"] = seed
            rows.extend(seed_rows)

    full_df = pd.DataFrame(rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    full_path = args.results_dir / "multiseed_runs.csv"
    full_df.to_csv(full_path, index=False)

    # Aggregate per dataset-method mean over seeds, then cross-dataset median/mean
    ds_agg = (
        full_df.groupby(["Dataset", "Method"], as_index=False)
        .agg(
            Mean_ARI=("ARI", "mean"),
            SD_ARI=("ARI", "std"),
            Mean_NMI=("NMI", "mean"),
            Mean_Sil=("Silhouette", "mean"),
            Mean_Time=("Runtime_s", "mean"),
        )
    )
    ds_agg.to_csv(args.results_dir / "multiseed_per_dataset.csv", index=False)

    summary = (
        ds_agg.groupby("Method")
        .agg(
            Med_ARI=("Mean_ARI", "median"),
            Mean_ARI=("Mean_ARI", "mean"),
            Med_NMI=("Mean_NMI", "median"),
            Mean_NMI=("Mean_NMI", "mean"),
            Med_Time=("Mean_Time", "median"),
        )
        .sort_values("Med_ARI", ascending=False)
    )
    summary.to_csv(args.results_dir / "multiseed_summary.csv")
    print("\n=== 5-SEED CROSS-COHORT RANKING ===")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
