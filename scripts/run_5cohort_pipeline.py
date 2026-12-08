"""End-to-end CLI runner for NACC and benchmark clustering methods."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nacc.clustering.consensus import (
    build_coassociation_matrix,
    consensus_cluster_from_matrix,
    generate_base_partitions,
)
from nacc.clustering.methods import ALL_METHODS, evaluate_methods_on_dataset
from nacc.clustering.nacc_v2 import run_nacc_v2
from nacc.clustering.stability import estimate_sample_stability, select_optimal_k
from nacc.config import (
    DATASETS,
    NOISE_LEVELS,
    N_REPEATS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
)
from nacc.data.preprocess import load_processed_dataset
from nacc.evaluation.metrics import compute_clustering_metrics
from nacc.feature_selection.bpso import run_bpso_feature_selection
from nacc.feature_selection.ga import run_ga_feature_selection


def _parse_methods(raw_methods: list[str]) -> list[str]:
    parsed: list[str] = []
    for item in raw_methods:
        for part in item.split(","):
            name = part.strip()
            if name:
                parsed.append(name)
    invalid = [m for m in parsed if m not in ALL_METHODS]
    if invalid:
        raise ValueError(f"Unknown method(s): {invalid}. Valid choices: {ALL_METHODS}")
    return parsed


def run_nacc_for_dataset(
    dataset: str,
    X_df: pd.DataFrame,
    y: pd.Series,
    sample_ids: pd.Series,
    results_dir: Path,
    n_repeats: int,
    seed: int,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    import time

    t0 = time.perf_counter()
    X_np = X_df.to_numpy(dtype=float)
    y_np = y.to_numpy()
    feature_names = X_df.columns.tolist()
    true_k = int(y.nunique())

    ga_feats, _ = run_ga_feature_selection(X_np, feature_names, random_state=seed)
    bpso_feats, _ = run_bpso_feature_selection(X_np, feature_names, random_state=seed)

    feat_dir = results_dir / "selected_features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Selected_Feature": ga_feats}).to_csv(feat_dir / f"{dataset}_ga.csv", index=False)
    pd.DataFrame({"Selected_Feature": bpso_feats}).to_csv(feat_dir / f"{dataset}_bpso.csv", index=False)

    all_partitions: list[np.ndarray] = []
    stability_scores: list[np.ndarray] = []
    stab_dir = results_dir / "sample_stability"
    stab_dir.mkdir(parents=True, exist_ok=True)

    for method_name, feats in (("GA", ga_feats), ("BPSO", bpso_feats)):
        X_sel = X_df[feats].to_numpy(dtype=float)
        k_opt = select_optimal_k(X_sel, random_state=seed)
        stab_df = estimate_sample_stability(
            X_sel,
            sample_ids,
            n_clusters=k_opt,
            noise_levels=NOISE_LEVELS,
            n_repeats=n_repeats,
            random_state=seed,
        )
        stab_df.to_csv(stab_dir / f"{dataset}_{method_name.lower()}_stability.csv", index=False)
        stability_scores.append(stab_df["Stability_Score"].to_numpy(dtype=float))
        all_partitions.extend(
            generate_base_partitions(
                X_sel,
                n_clusters=k_opt,
                n_repeats=n_repeats,
                base_seed=seed,
                noise_levels=NOISE_LEVELS,
            )
        )

    avg_stability = np.mean(stability_scores, axis=0)
    n_comp = min(30, X_np.shape[0] - 1, X_np.shape[1])
    solver = "randomized" if (X_np.shape[1] > 200 and n_comp < min(X_np.shape)) else "auto"
    X_eval = PCA(n_components=n_comp, svd_solver=solver, random_state=seed).fit_transform(X_np)

    ordinary_labels = consensus_cluster_from_matrix(
        build_coassociation_matrix(all_partitions, sample_weights=None),
        n_clusters=true_k,
    )
    weighted_labels = consensus_cluster_from_matrix(
        build_coassociation_matrix(all_partitions, sample_weights=avg_stability),
        n_clusters=true_k,
    )
    elapsed = round(time.perf_counter() - t0, 4)

    rows = [
        {
            "Dataset": dataset,
            "Method": "ordinary_consensus",
            "Clusters_Found": int(len(np.unique(ordinary_labels))),
            "Noise_Points": 0,
            "Runtime_s": elapsed,
            **compute_clustering_metrics(X_eval, y_np, ordinary_labels),
        },
        {
            "Dataset": dataset,
            "Method": "nacc_weighted_consensus",
            "Clusters_Found": int(len(np.unique(weighted_labels))),
            "Noise_Points": 0,
            "Runtime_s": elapsed,
            **compute_clustering_metrics(X_eval, y_np, weighted_labels),
        },
    ]
    preds = {
        "ordinary_consensus": ordinary_labels,
        "nacc_weighted_consensus": weighted_labels,
    }
    return rows, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clustering methods across NACC datasets.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=ALL_METHODS,
        help=f"Methods to run (space or comma separated). Choices: {ALL_METHODS}",
    )
    parser.add_argument("--include-nacc", action="store_true", help="Also run GA/BPSO + NACC consensus.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    methods = _parse_methods(args.methods)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for ds in args.datasets:
        print(f"Running {len(methods)} methods on {ds}...", flush=True)
        X_df, y, sample_ids = load_processed_dataset(ds, processed_dir=args.processed_dir)
        X_np = X_df.to_numpy(dtype=float)
        y_np = y.to_numpy()

        rows, preds = evaluate_methods_on_dataset(
            X_np,
            y_np,
            methods=methods,
            n_clusters=int(y.nunique()),
            random_state=args.seed,
        )
        for r in rows:
            r["Dataset"] = ds
        all_rows.extend(rows)

        if "nacc_v2" in methods:
            _, v2_info = run_nacc_v2(X_np, n_clusters=int(y.nunique()), sample_ids=sample_ids, random_state=args.seed)
            stab_dir = args.results_dir / "sample_stability"
            stab_dir.mkdir(parents=True, exist_ok=True)
            if "reliability_df" in v2_info:
                v2_info["reliability_df"].to_csv(stab_dir / f"{ds}_v2_reliability.csv", index=False)

        if args.include_nacc:
            print(f"  Running GA/BPSO + NACC 1.0 consensus on {ds}...", flush=True)
            nacc_rows, nacc_preds = run_nacc_for_dataset(
                ds, X_df, y, sample_ids, args.results_dir, args.repeats, args.seed
            )
            all_rows.extend(nacc_rows)
            preds.update(nacc_preds)

        pred_df = pd.DataFrame({"sample_id": sample_ids, "true_label": y, **preds})
        pred_df.to_csv(pred_dir / f"{ds}_predictions.csv", index=False)

    summary_df = pd.DataFrame(all_rows)[
        ["Dataset", "Method", "Clusters_Found", "Noise_Points", "ARI", "NMI", "Silhouette", "Davies_Bouldin", "Runtime_s"]
    ]
    out_csv = args.results_dir / "methods_evaluation_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved evaluation summary -> {out_csv}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
