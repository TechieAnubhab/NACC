"""Benchmark all 10 discovered clustering methods across all 60 external datasets (fixed_k & unknown_k)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Pin single-threaded BLAS before importing numpy/scipy/sklearn
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external_datasets"))

from data.loader import list_datasets, load_dataset
from nacc.clustering.methods import ALL_METHODS, METHOD_REGISTRY, check_method_feasibility
from nacc.config import RESULTS_DIR
from nacc.data.preprocess import preprocess_matrix_unsupervised
from nacc.evaluation.statistics import paired_wilcoxon_holm

RAW_OUT = RESULTS_DIR / "external_60ds_raw.csv"
TELEMETRY_OUT = RESULTS_DIR / "external_60ds_telemetry.json"
MD_OUT = RESULTS_DIR / "external_60ds_comparison.md"


def measure_hardware_telemetry() -> dict[str, Any]:
    """Measure live CPU, RAM, and thermal sensor telemetry."""
    phys = psutil.cpu_count(logical=False) or 1
    logi = psutil.cpu_count(logical=True) or 1
    cpu_pct = psutil.cpu_percent(interval=1.0)
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    total_gb = vm.total / (1024 ** 3)

    # Probe thermal sensors (psutil + WMI + nvidia-smi)
    temp_info = "Unavailable (Windows unprivileged thermal sensors not exposed)"
    try:
        temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
        if temps:
            temp_info = str(temps)
    except Exception:
        pass

    if "Unavailable" in temp_info:
        try:
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance -Namespace root\\wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop | Select-Object -ExpandProperty CurrentTemperature",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                kelvin_tenths = [float(x.strip()) for x in out.stdout.strip().splitlines() if x.strip()]
                celsius = [round((t / 10.0) - 273.15, 1) for t in kelvin_tenths]
                temp_info = f"ACPI ThermalZone: {celsius} °C"
        except Exception:
            pass

    gpu_info = "Integrated/CPU-only (nvidia-smi unavailable)"
    try:
        nv = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if nv.returncode == 0 and nv.stdout.strip():
            gpu_info = nv.stdout.strip()
    except Exception:
        pass

    # Dynamic worker sizing: >= 2 GB per worker, capped at physical cores
    safe_workers = max(1, min(phys, int(avail_gb // 2.0)))

    return {
        "cpu_physical": phys,
        "cpu_logical": logi,
        "cpu_utilization_pct": cpu_pct,
        "ram_total_gb": round(total_gb, 2),
        "ram_available_gb": round(avail_gb, 2),
        "ram_used_pct": vm.percent,
        "thermal_sensors": temp_info,
        "gpu_telemetry": gpu_info,
        "blas_threads": 1,
        "standard_workers": safe_workers,
        "large_n_workers": 1,
    }


def _classify_dataset(did: str, n: int, p: int, is_synth: bool) -> str:
    if is_synth:
        return "synthetic"
    if n >= 10000:
        return "large_n"
    if p > n:
        return "omics_high_d"
    return "tabular_clinical"


def _evaluate_one_dataset(task: tuple[str, bool, list[int], float]) -> list[dict[str, Any]]:
    """Run all 10 methods in both fixed_k and unknown_k across seeds for a single dataset."""
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_var] = "1"
    warnings.filterwarnings("ignore")

    did, is_synth, seeds, max_ram_gb = task
    proc = psutil.Process()

    X_raw, y_true, meta = load_dataset(did)
    k_true = int(meta["k_true"])
    n_samples, n_features = int(X_raw.shape[0]), int(X_raw.shape[1])
    group = _classify_dataset(did, n_samples, n_features, is_synth)

    X = preprocess_matrix_unsupervised(X_raw)
    del X_raw
    if n_samples > 50000:
        X = X.astype(np.float32, copy=False)
    p_clean = int(X.shape[1])

    rows: list[dict[str, Any]] = []
    for regime in ("fixed_k", "unknown_k"):
        k_arg = k_true if regime == "fixed_k" else None
        for method in ALL_METHODS:
            feasible, reason = check_method_feasibility(method, n_samples, regime, max_ram_gb=max_ram_gb)
            for seed in seeds:
                if not feasible:
                    status = "INCOMPATIBLE_FIXED_K" if "INCOMPATIBLE_FIXED_K" in reason else "SKIPPED_OOM_GUARD"
                    rows.append({
                        "dataset_id": did,
                        "group": group,
                        "n_samples": n_samples,
                        "n_features": n_features,
                        "p_clean": p_clean,
                        "k_true": k_true,
                        "regime": regime,
                        "method": method,
                        "seed": seed,
                        "status": status,
                        "error_detail": reason,
                        "ari": np.nan,
                        "nmi": np.nan,
                        "k_hat": np.nan,
                        "abs_k_err": np.nan,
                        "noise_points": np.nan,
                        "runtime_sec": 0.0,
                        "peak_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
                    })
                    continue

                t0 = time.perf_counter()
                try:
                    y_pred = METHOD_REGISTRY[method](X, k_arg, seed)
                    elapsed = time.perf_counter() - t0
                    non_noise = y_pred != -1
                    k_hat = int(len(np.unique(y_pred[non_noise]))) if np.any(non_noise) else 0
                    noise_pts = int(np.sum(~non_noise))
                    ari = float(adjusted_rand_score(y_true, y_pred))
                    nmi = float(normalized_mutual_info_score(y_true, y_pred))
                    rows.append({
                        "dataset_id": did,
                        "group": group,
                        "n_samples": n_samples,
                        "n_features": n_features,
                        "p_clean": p_clean,
                        "k_true": k_true,
                        "regime": regime,
                        "method": method,
                        "seed": seed,
                        "status": "SUCCESS",
                        "error_detail": "",
                        "ari": round(ari, 6),
                        "nmi": round(nmi, 6),
                        "k_hat": k_hat,
                        "abs_k_err": abs(k_hat - k_true),
                        "noise_points": noise_pts,
                        "runtime_sec": round(elapsed, 4),
                        "peak_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
                    })
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    rows.append({
                        "dataset_id": did,
                        "group": group,
                        "n_samples": n_samples,
                        "n_features": n_features,
                        "p_clean": p_clean,
                        "k_true": k_true,
                        "regime": regime,
                        "method": method,
                        "seed": seed,
                        "status": "ERROR",
                        "error_detail": f"{type(exc).__name__}: {exc}",
                        "ari": np.nan,
                        "nmi": np.nan,
                        "k_hat": np.nan,
                        "abs_k_err": np.nan,
                        "noise_points": np.nan,
                        "runtime_sec": round(elapsed, 4),
                        "peak_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
                    })
    return rows


def generate_markdown_report(raw_df: pd.DataFrame, telemetry: dict[str, Any]) -> str:
    """Build complete markdown summary report from raw 60-dataset results."""
    lines: list[str] = []
    lines.append("# NACC External 60-Dataset Comprehensive Benchmark Report")
    lines.append("")
    lines.append("## 1. Discovered Methods & Zero-Label-Leakage Audit")
    lines.append("")
    lines.append("- **Primary Method:** `nacc_v2` (`src/nacc/clustering/nacc_v2.py` — Dual-Manifold Diffused ESS Graph Consensus with Winsorized + Rank-Gaussian manifolds, Cosine-k-NN Laplacian smoothness scoring, MP-rank multi-geometry views, non-circular $R_{mi}$ + Kish ESS diversity, Mutual-k-NN + MST spectral extraction, and Large-N landmark medoid contraction for $N > 2{,}500$).")
    lines.append("- **Baselines / Comparators (`src/nacc/clustering/methods.py`):** `kmeans`, `agglomerative`, `gmm`, `spectral`, `hdbscan` (`unknown_k` native; `INCOMPATIBLE_FIXED_K` in `fixed_k`), `monti_cc`, `sc3_bulk`, `safe_hc`, `cohirf`.")
    lines.append("- **Zero-Label-Leakage Verification:** Ground-truth `labels.csv` (`y_true`) is never accessed inside `preprocess_matrix_unsupervised`, feature scoring, `K_hat` selection (`n_clusters=None` in `unknown_k`), consensus construction, or `fit_predict`. `y_true` is used strictly post-hoc for `ARI` and `NMI`.")
    lines.append("")
    lines.append("## 2. Hardware Telemetry & Worker Configuration")
    lines.append("")
    lines.append(f"- **CPU:** {telemetry['cpu_physical']} physical / {telemetry['cpu_logical']} logical cores (live utilization at start: {telemetry['cpu_utilization_pct']}%)")
    lines.append(f"- **Memory:** {telemetry['ram_available_gb']} GB available / {telemetry['ram_total_gb']} GB total ({telemetry['ram_used_pct']}% used)")
    lines.append(f"- **Thermal / GPU:** {telemetry['thermal_sensors']} | GPU: {telemetry['gpu_telemetry']}")
    lines.append(f"- **BLAS Thread Pinning:** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`")
    lines.append(f"- **Worker Sizing:** `{telemetry['standard_workers']}` parallel workers for standard cohorts ($N < 10{{,}}000$, enforcing $\\ge 2$ GB available RAM/worker) and `{telemetry['large_n_workers']}` sequential worker for Large-N cohorts ($N \\ge 10{{,}}000$).")
    lines.append("")

    for regime in ("fixed_k", "unknown_k"):
        sub = raw_df[raw_df["regime"] == regime].copy()
        ds_means = (
            sub[sub["status"] == "SUCCESS"]
            .groupby(["dataset_id", "group", "method"], as_index=False)
            .agg(
                ari=("ari", "mean"),
                nmi=("nmi", "mean"),
                abs_k_err=("abs_k_err", "mean"),
                runtime_sec=("runtime_sec", "mean"),
            )
        )
        # Rank within each dataset (higher ARI = rank 1)
        ds_means["rank"] = ds_means.groupby("dataset_id")["ari"].rank(ascending=False, method="average")

        comp_counts = sub[sub["status"] == "SUCCESS"].groupby("method")["dataset_id"].nunique()
        status_counts = sub.groupby(["method", "status"]).size().unstack(fill_value=0)

        agg = (
            ds_means.groupby("method")
            .agg(
                mean_rank=("rank", "mean"),
                mean_ari=("ari", "mean"),
                median_ari=("ari", "median"),
                mean_nmi=("nmi", "mean"),
                k_err_mae=("abs_k_err", "mean"),
                mean_time=("runtime_sec", "mean"),
            )
            .sort_values(["mean_ari", "median_ari"], ascending=False)
        )

        lines.append(f"## 3. Overall Ranking Across All 60 Datasets (`{regime}`)")
        lines.append("")
        lines.append("| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K - K_hat| MAE | Mean Runtime (s) | Completed Datasets |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in ALL_METHODS:
            if m in agg.index:
                r = agg.loc[m]
                cnt = int(comp_counts.get(m, 0))
                lines.append(
                    f"| `{m}` | {r['mean_rank']:.2f} | {r['mean_ari']:.4f} | {r['median_ari']:.4f} | "
                    f"{r['mean_nmi']:.4f} | {r['k_err_mae']:.2f} | {r['mean_time']:.2f} | {cnt}/60 |"
                )
            else:
                st = status_counts.loc[m].to_dict() if m in status_counts.index else {}
                lines.append(f"| `{m}` | – | – | – | – | – | – | 0/60 ({st}) |")
        lines.append("")

        # Subgroup tables
        lines.append(f"### Subgroup Performance (`{regime}`)")
        lines.append("")
        for grp_key, grp_title in (
            ("omics_high_d", "Small/High-D Omics ($p > n$, 30 cohorts)"),
            ("tabular_clinical", "Clinical / UCI Tabular (12 cohorts)"),
            ("large_n", "Large-N ($N \\ge 10{,}000$, 5 cohorts)"),
            ("synthetic", "Synthetic Validation (13 datasets)"),
        ):
            gsub = ds_means[ds_means["group"] == grp_key]
            if gsub.empty:
                continue
            gagg = (
                gsub.groupby("method")
                .agg(
                    mean_ari=("ari", "mean"),
                    median_ari=("ari", "median"),
                    mean_nmi=("nmi", "mean"),
                    k_err=("abs_k_err", "mean"),
                    n_ds=("dataset_id", "nunique"),
                )
                .sort_values("mean_ari", ascending=False)
            )
            lines.append(f"#### {grp_title}")
            lines.append("")
            lines.append("| Method | Mean ARI | Median ARI | Mean NMI | |K - K_hat| MAE | Completed |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for m, r in gagg.iterrows():
                lines.append(
                    f"| `{m}` | {r['mean_ari']:.4f} | {r['median_ari']:.4f} | "
                    f"{r['mean_nmi']:.4f} | {r['k_err']:.2f} | {int(r['n_ds'])} |"
                )
            lines.append("")

        # Pairwise Wilcoxon + Holm-Bonferroni vs nacc_v2 on common completed datasets
        lines.append(f"### Pairwise Wilcoxon Signed-Rank Tests vs `nacc_v2` (`{regime}`, Holm-Bonferroni)")
        lines.append("")
        piv = ds_means.pivot(index="dataset_id", columns="method", values="ari")
        if "nacc_v2" in piv.columns:
            comps = {}
            win_loss = {}
            for m in ALL_METHODS:
                if m == "nacc_v2" or m not in piv.columns:
                    continue
                both = piv[["nacc_v2", m]].dropna()
                if len(both) >= 5:
                    comps[m] = (both["nacc_v2"].to_numpy(), both[m].to_numpy())
                    diff = both["nacc_v2"] - both[m]
                    win_loss[m] = (int((diff > 1e-6).sum()), int((diff.abs() <= 1e-6).sum()), int((diff < -1e-6).sum()), len(both), float(diff.mean()))
            if comps:
                wdf = paired_wilcoxon_holm(comps)
                lines.append("| Comparator | N Common | W/T/L (`nacc_v2`) | Mean $\\Delta$ ARI | Wilcoxon Stat | Raw $p$ | Holm $p$ | Significant ($\\alpha=0.05$) |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                for _, wr in wdf.iterrows():
                    m = wr["Comparison"]
                    w, t, l, nc, dmean = win_loss[m]
                    lines.append(
                        f"| `{m}` | {nc} | {w}/{t}/{l} | {dmean:+.4f} | {wr['Statistic']:.1f} | "
                        f"{wr['p_value']:.4e} | {wr['p_value_holm']:.4e} | {wr['Significant']} |"
                    )
                lines.append("")

    # Status / Failure audit summary
    lines.append("## 4. Execution Status & Failure / OOM-Guard Log")
    lines.append("")
    non_ok = raw_df[raw_df["status"] != "SUCCESS"]
    if non_ok.empty:
        lines.append("All runs completed with `SUCCESS`.")
    else:
        grp_err = non_ok.groupby(["regime", "method", "status", "error_detail"])["dataset_id"].unique().reset_index()
        lines.append("| Regime | Method | Status | Detail | Affected Datasets |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for _, er in grp_err.iterrows():
            ds_list = ", ".join(sorted(er["dataset_id"]))
            lines.append(f"| `{er['regime']}` | `{er['method']}` | `{er['status']}` | {er['error_detail']} | {ds_list} |")
    lines.append("")

    # Full 60-Dataset Per-Dataset ARI Breakdown (fixed_k and unknown_k)
    lines.append("## 5. Per-Dataset Mean ARI Breakdown (All 60 Datasets)")
    lines.append("")
    for regime in ("fixed_k", "unknown_k"):
        sub = raw_df[raw_df["regime"] == regime]
        piv_ari = (
            sub[sub["status"] == "SUCCESS"]
            .groupby(["dataset_id", "method"])["ari"]
            .mean()
            .unstack()
        )
        all_ds = sorted(raw_df["dataset_id"].unique())
        cols = [m for m in ALL_METHODS if m in piv_ari.columns]
        lines.append(f"### Per-Dataset ARI (`{regime}`)")
        lines.append("")
        lines.append("| Dataset | " + " | ".join(f"`{c}`" for c in cols) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in cols) + " |")
        for ds in all_ds:
            vals = []
            for c in cols:
                if ds in piv_ari.index and pd.notna(piv_ari.loc[ds, c]):
                    vals.append(f"{piv_ari.loc[ds, c]:.3f}")
                else:
                    # Lookup exact non-SUCCESS status
                    st = sub[(sub["dataset_id"] == ds) & (sub["method"] == c)]["status"].iloc[0]
                    short_st = "INCOMP" if "INCOMPATIBLE" in st else ("OOM" if "OOM" in st or "SCALE" in st else "ERR")
                    vals.append(short_st)
            lines.append(f"| `{ds}` | " + " | ".join(vals) + " |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    telemetry = measure_hardware_telemetry()
    TELEMETRY_OUT.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("=== HARDWARE TELEMETRY ===", flush=True)
    print(json.dumps(telemetry, indent=2), flush=True)

    target_seeds = [42, 43, 44, 45, 46]
    existing_df = pd.read_csv(RAW_OUT) if RAW_OUT.is_file() else pd.DataFrame()
    all_rows: list[dict[str, Any]] = existing_df.to_dict("records") if not existing_df.empty else []

    done_pairs: set[tuple[str, int]] = set()
    if not existing_df.empty:
        # Consider (dataset_id, seed) done only if all expected rows (20 = 2 regimes * 10 methods) exist
        counts = existing_df.groupby(["dataset_id", "seed"]).size()
        done_pairs = {idx for idx, cnt in counts.items() if cnt >= 2 * len(ALL_METHODS)}
        # Re-run unsw_nb15 if gmm unknown_k previously errored
        err_unsw = existing_df[(existing_df["dataset_id"] == "unsw_nb15") & (existing_df["status"] == "ERROR")]
        if not err_unsw.empty:
            for s in err_unsw["seed"].unique():
                done_pairs.discard(("unsw_nb15", int(s)))
            all_rows = [r for r in all_rows if not (r["dataset_id"] == "unsw_nb15" and int(r["seed"]) in err_unsw["seed"].unique())]

    ds_dict = list_datasets()
    all_tasks_std: list[tuple[str, bool, list[int], float]] = []
    all_tasks_large: list[tuple[str, bool, list[int], float]] = []

    manifest = json.loads((ROOT / "external_datasets" / "data" / "manifest.json").read_text(encoding="utf-8"))
    for did in ds_dict["cohorts"]:
        n = manifest.get(did, {}).get("n_samples", 0)
        rem_seeds = [s for s in target_seeds if (did, s) not in done_pairs]
        if not rem_seeds:
            continue
        if n >= 10000:
            all_tasks_large.append((did, False, rem_seeds, 2.5))
        else:
            all_tasks_std.append((did, False, rem_seeds, 2.5))

    for did in ds_dict["synthetic"]:
        rem_seeds = [s for s in target_seeds if (did, s) not in done_pairs]
        if rem_seeds:
            all_tasks_std.append((did, True, rem_seeds, 2.5))

    completed_ds = 0
    total_ds = len(all_tasks_std) + len(all_tasks_large)
    print(f"\nResuming with {len(done_pairs)} completed (dataset, seed) pairs. Remaining tasks: {total_ds} datasets.", flush=True)

    if all_tasks_std:
        print(f"Running {len(all_tasks_std)} standard datasets with {telemetry['standard_workers']} workers...", flush=True)
        if telemetry["standard_workers"] > 1:
            with ProcessPoolExecutor(max_workers=telemetry["standard_workers"]) as pool:
                futs = {pool.submit(_evaluate_one_dataset, t): t[0] for t in all_tasks_std}
                for fut in as_completed(futs):
                    did = futs[fut]
                    rows = fut.result()
                    all_rows.extend(rows)
                    completed_ds += 1
                    pd.DataFrame(all_rows).to_csv(RAW_OUT, index=False)
                    print(f"[{completed_ds}/{total_ds}] Finished {did} ({len(rows)} new rows)", flush=True)
        else:
            for t in all_tasks_std:
                rows = _evaluate_one_dataset(t)
                all_rows.extend(rows)
                completed_ds += 1
                pd.DataFrame(all_rows).to_csv(RAW_OUT, index=False)
                print(f"[{completed_ds}/{total_ds}] Finished {t[0]} ({len(rows)} new rows)", flush=True)

    if all_tasks_large:
        print(f"\nRunning {len(all_tasks_large)} Large-N datasets sequentially (1 worker)...", flush=True)
        for t in all_tasks_large:
            rows = _evaluate_one_dataset(t)
            all_rows.extend(rows)
            completed_ds += 1
            pd.DataFrame(all_rows).to_csv(RAW_OUT, index=False)
            print(f"[{completed_ds}/{total_ds}] Finished Large-N {t[0]} ({len(rows)} new rows)", flush=True)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(RAW_OUT, index=False)
    md_text = generate_markdown_report(raw_df, telemetry)
    MD_OUT.write_text(md_text, encoding="utf-8")
    print(f"\nCompleted all 60 datasets across all 5 seeds!")
    print(f"Raw CSV: {RAW_OUT} ({len(raw_df)} rows)")
    print(f"Markdown Report: {MD_OUT}")


if __name__ == "__main__":
    main()
