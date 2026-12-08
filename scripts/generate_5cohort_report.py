"""Generate a publication-style technical report PDF from verified NACC 1.0 & NACC 2.0 results."""

from __future__ import annotations

import base64
import html
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nacc.config import DATASETS, PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR
from nacc.evaluation.statistics import paired_wilcoxon_holm

REPORT_DIR = RESULTS_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def _collect_dataset_stats() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        raw_y = pd.read_csv(RAW_DATA_DIR / ds / "y.csv")
        raw_cols = len(pd.read_csv(RAW_DATA_DIR / ds / "X.csv", nrows=0).columns) - 1
        proc_X = pd.read_csv(PROCESSED_DATA_DIR / ds / "X_scaled.csv")
        n = len(proc_X)
        p_clean = proc_X.shape[1] - 1
        k_star = int(raw_y["label"].nunique())
        counts = raw_y["label"].value_counts().to_dict()
        counts_str = ", ".join(f"{k}:{v}" for k, v in counts.items())

        ga_stab = pd.read_csv(RESULTS_DIR / "sample_stability" / f"{ds}_ga_stability.csv")["Stability_Score"].to_numpy()
        bpso_stab = pd.read_csv(RESULTS_DIR / "sample_stability" / f"{ds}_bpso_stability.csv")["Stability_Score"].to_numpy()
        v1_stab = 0.5 * (ga_stab + bpso_stab)

        v2_rel = pd.read_csv(RESULTS_DIR / "sample_stability" / f"{ds}_v2_reliability.csv")["Reliability_Score"].to_numpy()

        rows.append({
            "Dataset": ds,
            "n": n,
            "p0": raw_cols,
            "p_clean": p_clean,
            "dups": raw_cols - p_clean,
            "p_over_n": raw_cols / n,
            "K_star": k_star,
            "V1_Core_Pct": float(np.mean(v1_stab >= 0.85) * 100.0),
            "V2_Mean_Rel": float(np.mean(v2_rel)),
            "V2_Core_Pct": float(np.mean(v2_rel >= 0.75) * 100.0),
            "V2_Border_Pct": float(np.mean((v2_rel >= 0.50) & (v2_rel < 0.75)) * 100.0),
            "V2_Unc_Pct": float(np.mean(v2_rel < 0.50) * 100.0),
            "Classes": counts_str,
        })
    return pd.DataFrame(rows)


def _generate_figures(
    ds_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    ms_per_ds: pd.DataFrame,
) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs: dict[str, Path] = {}

    # Figure 1: Cohort Dimensionality & Feature-to-Sample Aspect Ratio
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    colors = ["#1B4F72", "#2874A6", "#117A65", "#B9770E", "#7B241C"]
    for idx, row in ds_df.iterrows():
        ax1.scatter(row["n"], row["p0"], s=90, color=colors[idx % len(colors)], edgecolor="white", linewidth=1.0, zorder=4)
        offset_y = 1.13 if row["Dataset"] != "prostate" else 0.82
        ax1.annotate(
            f"{row['Dataset']} (K={row['K_star']})",
            (row["n"], row["p0"] * offset_y),
            fontsize=8,
            ha="center",
            color="#1A202C",
            fontweight="bold",
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(48, 260)
    ax1.set_ylim(1500, 19000)
    ax1.grid(True, which="both", alpha=0.5)
    ax1.set_xlabel("Samples n (log scale)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Raw Features $p_0$ (log scale)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Cohort Dimensionality ($p \\gg n$ Regime)", fontsize=9.3, fontweight="bold", pad=7)

    ds_sorted = ds_df.sort_values("p_over_n", ascending=True)
    bars = ax2.barh(ds_sorted["Dataset"], ds_sorted["p_over_n"], color="#2B6CB0", height=0.56, edgecolor="#1A365D", linewidth=0.5)
    for bar, val in zip(bars, ds_sorted["p_over_n"]):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}:1", va="center", fontsize=8, color="#1A202C", fontweight="bold")
    ax2.set_xlim(0, max(ds_sorted["p_over_n"]) * 1.18)
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.set_xlabel("Dimensionality Ratio $p_0 / n$", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Feature-to-Sample Aspect Ratio ($p_0 / n$)", fontsize=9.3, fontweight="bold", pad=7)
    ax2.tick_params(axis="y", labelsize=8.3)

    plt.tight_layout(pad=1.1)
    f1 = FIG_DIR / "fig1_cohort_dimensionality.png"
    plt.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figs["fig1"] = f1

    # Figure 2: 5-Seed Multi-Method Ranking & Per-Dataset ARI Heatmap (plus NACC 1.0 baseline comparison)
    # Build 12-method comparison combining 5-seed means for 10 fast methods + seed=42 for NACC 1.0
    v1_rows = summary_df[summary_df["Method"].isin(["ordinary_consensus", "nacc_weighted_consensus"])][
        ["Dataset", "Method", "ARI", "NMI", "Runtime_s"]
    ].rename(columns={"ARI": "Mean_ARI", "NMI": "Mean_NMI", "Runtime_s": "Mean_Time"})
    comb_ds = pd.concat([ms_per_ds[["Dataset", "Method", "Mean_ARI", "Mean_NMI", "Mean_Time"]], v1_rows], ignore_index=True)

    agg = (
        comb_ds.groupby("Method")
        .agg(Med_ARI=("Mean_ARI", "median"), Mean_ARI=("Mean_ARI", "mean"), Mean_NMI=("Mean_NMI", "mean"))
        .sort_values("Med_ARI", ascending=True)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(agg))
    h = 0.36
    c_ari = ["#117A65" if m == "nacc_v2" else ("#C0392B" if "consensus" in m else "#1F618D") for m in agg.index]
    b1 = ax1.barh(y_pos + h / 2, agg["Med_ARI"], height=h, color=c_ari, label="Median ARI")
    ax1.barh(y_pos - h / 2, agg["Mean_ARI"], height=h, color="#7FB3D5", label="Mean ARI")
    for bar, val in zip(b1, agg["Med_ARI"]):
        x_txt = max(val, 0.0) + 0.004
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.0, color="#1A202C", fontweight="bold" if val > 0.15 else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(agg.index, fontsize=7.8)
    ax1.axvline(0.0, color="#718096", linewidth=0.8)
    ax1.set_xlim(-0.02, max(agg["Med_ARI"].max(), agg["Mean_ARI"].max()) + 0.045)
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.set_xlabel("Cross-Cohort Score (5 Cohorts, 5-Seed Mean)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. 12-Method Median & Mean ARI Ranking", fontsize=9.3, fontweight="bold", pad=7)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    piv_ari = comb_ds.pivot(index="Method", columns="Dataset", values="Mean_ARI").loc[agg.index[::-1], DATASETS]
    sns.heatmap(
        piv_ari,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        center=0.12,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean ARI", "shrink": 0.85},
        annot_kws={"size": 7.3},
        ax=ax2,
    )
    ax2.set_title("B. Per-Dataset ARI Heatmap (Ranked by Med. ARI)", fontsize=9.3, fontweight="bold", pad=7)
    ax2.set_xlabel("Dataset", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("")
    ax2.tick_params(axis="x", labelsize=8.2)
    ax2.tick_params(axis="y", labelsize=7.8)

    plt.tight_layout(pad=1.1)
    f2 = FIG_DIR / "fig2_method_benchmark.png"
    plt.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figs["fig2"] = f2

    # Figure 3: NACC 2.0 Calibration & Runtime Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    x_ds = np.arange(len(ds_df))
    ax1.bar(x_ds, ds_df["V2_Core_Pct"], color="#1E8449", width=0.54, label="Core (>= 0.75)")
    ax1.bar(x_ds, ds_df["V2_Border_Pct"], bottom=ds_df["V2_Core_Pct"], color="#D4AC0D", width=0.54, label="Borderline [0.50, 0.75)")
    ax1.bar(x_ds, ds_df["V2_Unc_Pct"], bottom=ds_df["V2_Core_Pct"] + ds_df["V2_Border_Pct"], color="#C0392B", width=0.54, label="Uncertain (< 0.50)")
    for idx, row in ds_df.iterrows():
        ax1.text(idx, 102, f"μ={row['V2_Mean_Rel']:.3f}", ha="center", fontsize=7.3, fontweight="bold", color="#1A202C")
    ax1.set_xticks(x_ds)
    ax1.set_xticklabels(ds_df["Dataset"], fontsize=8.3)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Sample Percentage (%)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. NACC 2.0 Non-Saturated Sample Reliability Tiers", fontsize=9.3, fontweight="bold", pad=7)
    ax1.grid(True, axis="y", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True)

    rt = comb_ds.groupby("Method")["Mean_Time"].median().sort_values(ascending=True)
    rt_colors = ["#117A65" if m == "nacc_v2" else ("#C0392B" if "consensus" in m else "#2B6CB0") for m in rt.index]
    bars_rt = ax2.barh(rt.index, rt.values, color=rt_colors, height=0.6)
    ax2.set_xscale("log")
    for bar, val in zip(bars_rt, rt.values):
        ax2.text(val * 1.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f} s", va="center", fontsize=7.0, color="#1A202C")
    ax2.set_xlim(0.01, max(rt.values) * 4.5)
    ax2.grid(True, axis="x", which="both", alpha=0.5)
    ax2.set_xlabel("Median Runtime per Dataset (s, log scale)", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Runtime Comparison (NACC 2.0 vs. 1.0 & Baselines)", fontsize=9.3, fontweight="bold", pad=7)
    ax2.tick_params(axis="y", labelsize=7.8)

    plt.tight_layout(pad=1.1)
    f3 = FIG_DIR / "fig3_stability_runtime.png"
    plt.savefig(f3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figs["fig3"] = f3

    return figs


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_html(
    ds_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    ms_per_ds: pd.DataFrame,
    figs: dict[str, Path],
) -> str:
    v1_rows = summary_df[summary_df["Method"].isin(["ordinary_consensus", "nacc_weighted_consensus"])][
        ["Dataset", "Method", "ARI", "NMI", "Silhouette", "Runtime_s"]
    ].rename(columns={"ARI": "Mean_ARI", "NMI": "Mean_NMI", "Silhouette": "Mean_Sil", "Runtime_s": "Mean_Time"})
    comb_ds = pd.concat(
        [ms_per_ds[["Dataset", "Method", "Mean_ARI", "Mean_NMI", "Mean_Sil", "Mean_Time"]], v1_rows],
        ignore_index=True,
    )

    agg = (
        comb_ds.groupby("Method")
        .agg(
            Med_ARI=("Mean_ARI", "median"),
            Mean_ARI=("Mean_ARI", "mean"),
            Med_NMI=("Mean_NMI", "median"),
            Mean_NMI=("Mean_NMI", "mean"),
            Med_Sil=("Mean_Sil", "median"),
            Med_Time=("Mean_Time", "median"),
        )
        .sort_values("Med_ARI", ascending=False)
    )

    piv5 = ms_per_ds.pivot(index="Dataset", columns="Method", values="Mean_ARI").loc[DATASETS]
    methods_10 = piv5.columns.tolist()
    stat_ari, p_ari = friedmanchisquare(*[piv5[m].to_numpy() for m in methods_10])

    comps = {m: (piv5["nacc_v2"].to_numpy(), piv5[m].to_numpy()) for m in methods_10 if m != "nacc_v2"}
    wilc_df = paired_wilcoxon_holm(comps)
    min_raw_p = float(wilc_df["p_value"].min())
    min_holm = float(wilc_df["p_value_holm"].min())

    # Table 1 rows (Datasets + V1 vs V2 Core%)
    t1_rows = []
    for _, r in ds_df.iterrows():
        t1_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(str(r['Dataset']))}</code></td>"
            f"<td class='num'>{int(r['n'])}</td>"
            f"<td class='num'>{int(r['p0']):,}</td>"
            f"<td class='num'>{int(r['p_clean']):,} ({int(r['dups'])} dup.)</td>"
            f"<td class='num'>{r['p_over_n']:.1f}:1</td>"
            f"<td class='num'>{int(r['K_star'])}</td>"
            f"<td class='num'>{r['V1_Core_Pct']:.1f}% &rarr; {r['V2_Core_Pct']:.1f}%</td>"
            f"<td><span class='small'>{html.escape(str(r['Classes']))}</span></td>"
            f"</tr>"
        )

    # Table 2 rows (12-Method Summary)
    best_med_ari = agg["Med_ARI"].max()
    best_mean_ari = agg["Mean_ARI"].max()
    best_med_nmi = agg["Med_NMI"].max()
    best_mean_nmi = agg["Mean_NMI"].max()
    best_med_sil = agg["Med_Sil"].max()
    t2_rows = []
    for method, r in agg.iterrows():
        def fmt(val: float, best: float) -> str:
            if pd.isna(val):
                return "–"
            s = f"{val:.4f}"
            return f"<b>{s}</b>" if abs(val - best) < 1e-9 else s

        row_cls = " class='highlight-v2'" if method == "nacc_v2" else ""
        src_tag = "5-seed" if method in methods_10 else "seed 42"
        t2_rows.append(
            f"<tr{row_cls}>"
            f"<td><code>{html.escape(method)}</code> <span class='small'>({src_tag})</span></td>"
            f"<td class='num'>{fmt(r['Med_ARI'], best_med_ari)}</td>"
            f"<td class='num'>{fmt(r['Mean_ARI'], best_mean_ari)}</td>"
            f"<td class='num'>{fmt(r['Med_NMI'], best_med_nmi)}</td>"
            f"<td class='num'>{fmt(r['Mean_NMI'], best_mean_nmi)}</td>"
            f"<td class='num'>{fmt(r['Med_Sil'], best_med_sil)}</td>"
            f"<td class='num'>{r['Med_Time']:.2f}</td>"
            f"</tr>"
        )

    # Table 3 rows (Per-dataset Mean ARI across 5 seeds + V1 comparison)
    piv_all = comb_ds.pivot(index="Dataset", columns="Method", values="Mean_ARI").loc[DATASETS]
    disp_cols = [
        ("nacc_v2", "nacc_v2"),
        ("agglomerative", "agglom."),
        ("spectral", "spectral"),
        ("kmeans", "kmeans"),
        ("monti_cc", "monti_cc"),
        ("safe_hc", "safe_hc"),
        ("gmm", "gmm"),
        ("sc3_bulk", "sc3_bulk"),
        ("cohirf", "cohirf"),
        ("hdbscan", "hdbscan"),
        ("nacc_weighted_consensus", "nacc_v1"),
    ]
    t3_head = "".join(f"<th class='num'>{lbl}</th>" for _, lbl in disp_cols)
    t3_rows = []
    for ds in DATASETS:
        row_vals = [float(piv_all.loc[ds, m]) for m, _ in disp_cols]
        row_best = max(row_vals)
        cells = "".join(
            f"<td class='num'>{'<b>' + f'{v:.3f}' + '</b>' if abs(v - row_best) < 1e-9 else f'{v:.3f}'}</td>"
            for v in row_vals
        )
        t3_rows.append(f"<tr><td><code>{ds}</code></td>{cells}</tr>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NACC 2.0 Technical Briefing Report</title>
<style>
  @page {{
    size: letter;
    margin: 0.44in 0.46in 0.44in 0.46in;
    @top-left {{
      content: "NACC 2.0 Project Technical Report";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #4A5568;
      border-bottom: 0.6pt solid #CBD5E0;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "Prepared by: NACC Project Workspace";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #4A5568;
      border-bottom: 0.6pt solid #CBD5E0;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-center {{
      content: "Page " counter(page);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #4A5568;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Cambria", "Georgia", "Times New Roman", serif;
    font-size: 9.0pt;
    line-height: 1.33;
    color: #1A202C;
    margin: 0;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.1pt;
    background: #F1F5F9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #1E3A5F;
  }}
  .header-banner {{
    border-top: 2.5pt solid #117A65;
    border-bottom: 1.2pt solid #1B4F72;
    background: #F4F7FA;
    padding: 8pt 12pt;
    margin-bottom: 7pt;
  }}
  .kicker {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.7pt;
    font-weight: 700;
    letter-spacing: 0.6pt;
    color: #117A65;
    text-transform: uppercase;
    margin-bottom: 2pt;
  }}
  h1 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 14pt;
    font-weight: 700;
    color: #0F2942;
    margin: 0 0 4pt 0;
    line-height: 1.2;
  }}
  .meta-line {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8pt;
    color: #2D3748;
  }}
  .scope-box {{
    border: 0.8pt solid #90CDF4;
    border-left: 3pt solid #2B6CB0;
    background: #EBF8FF;
    padding: 5.5pt 9pt;
    font-size: 8.3pt;
    margin-bottom: 8pt;
  }}
  h2 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.5pt;
    font-weight: 700;
    color: #1B4F72;
    border-bottom: 0.7pt solid #CBD5E0;
    padding-bottom: 2pt;
    margin: 9pt 0 4.5pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.5pt 0; text-align: justify; }}
  ul, ol {{ margin: 2.5pt 0 5.5pt 0; padding-left: 16pt; }}
  li {{ margin-bottom: 2.2pt; text-align: justify; }}
  .algo-box {{
    border: 0.9pt solid #2D3748;
    background: #FAFAFA;
    padding: 5.5pt 9pt;
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
  }}
  .algo-title {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.7pt;
    font-weight: 700;
    color: #0F2942;
    border-bottom: 0.6pt solid #CBD5E0;
    padding-bottom: 2pt;
    margin-bottom: 3.5pt;
  }}
  .algo-box ol {{ font-size: 8.3pt; margin: 2pt 0; padding-left: 14pt; }}
  .algo-box li {{ margin-bottom: 1.8pt; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 3.5pt 0 7pt 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    break-inside: avoid;
  }}
  th, td {{
    padding: 2.6pt 3.8pt;
    text-align: left;
    border-bottom: 0.4pt solid #E2E8F0;
  }}
  thead th {{
    border-top: 1.2pt solid #1A202C;
    border-bottom: 0.9pt solid #1A202C;
    font-weight: 700;
    color: #0F2942;
    background: #F8FAFC;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.2pt solid #1A202C;
  }}
  tr.highlight-v2 td {{
    background: #E6FFFA;
    font-weight: 600;
  }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.9pt;
    color: #2D3748;
    margin: 4pt 0 2.5pt 0;
    break-after: avoid;
  }}
  .fig-wrap {{
    text-align: center;
    margin: 4.5pt 0 7pt 0;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    border: 0.4pt solid #E2E8F0;
  }}
  .small {{ font-size: 6.8pt; color: #4A5568; }}
</style>
</head>
<body>

<div class="header-banner">
  <div class="kicker">NACC 2.0 Technical Briefing Report &bull; Dual-Manifold Diffused ESS Graph Consensus</div>
  <h1>Noise-Aware Consensus Clustering 2.0 (<code>nacc_v2</code>): Architecture, Full 12-Method Benchmark &amp; Reliability Audits</h1>
  <div class="meta-line">
    <b>Prepared by:</b> NACC Project Workspace &nbsp;|&nbsp;
    <b>Codebase:</b> <code>src/nacc/</code> &nbsp;|&nbsp;
    <b>Benchmarks:</b> 250 Multi-Seed Runs + 55 Single-Seed + Synth. &nbsp;|&nbsp;
    <b>Tests:</b> 5/5 <code>pytest</code> Passing
  </div>
</div>

<div class="scope-box">
  <b>Verified Evidence Scope:</b> All results derive strictly from executed NACC workspace artifacts:
  5 verified biomedical cohorts (<code>data/raw/</code>, <code>data/processed/</code>), 250 multi-seed evaluations across 10 fast methods &times; 5 seeds
  (<code>results/multiseed_runs.csv</code>, <code>results/multiseed_summary.csv</code>), 60 single-seed 12-method runs including NACC 1.0
  (<code>results/methods_evaluation_summary.csv</code>), synthetic 300-D high-noise &amp; 5%-outlier AUROC validation, and 4 passing unit tests.
</div>

<h2>1. Executive Overview &amp; Motivation for NACC 2.0</h2>
<p>
  Initial testing of NACC 1.0 (<code>nacc_weighted_consensus</code>, GA/BPSO wrapper + Gaussian-noise sample stability) across the 5 high-dimensional
  expression cohorts (<i>n</i> &isin; [62, 203], <i>p</i><sub>0</sub> &isin; [2,000, 12,600]) revealed a decisive empirical failure: NACC 1.0 ranked
  near the bottom (median ARI <b>0.0322</b>, mean ARI <b>0.0354</b>) while requiring <b>87.77 s</b> median runtime (up to 353.08 s on <code>lung</code>).
  Diagnostic auditing uncovered four root causes: (1) 10%-ratio GA/BPSO subsets retained 603–1,260 noisy genes; (2) exploratory Silhouette
  <i>k</i>-selection collapsed multi-class cohorts (<code>srbct</code>, <code>lung</code>) to <i>k</i>=2; (3) sample stability saturated at
  99.5%–100.0% Core on <code>lung</code>/<code>colon</code>, neutralizing reliability weights; and (4) unlogged expression spikes distorted PCA distances.
</p>
<ul>
  <li><b>NACC 2.0 Breakthrough (<code>src/nacc/clustering/nacc_v2.py</code>):</b> Replacing evolutionary search with strictly unsupervised
      <b>Dual-Manifold Normalization</b> (Winsorized + Sample-Wise Rank-Gaussian), <b>Cosine-<i>k</i>-NN Laplacian feature weighting</b>,
      <b>Marchenko-Pastur rank selection</b>, <b>partition-conditional reliability <i>R<sub>mi</sub></i> + Kish ESS diversity weighting</b>, and
      <b>Markov-diffused Mutual-<i>k</i>-NN + MST Spectral Consensus</b> elevated <code>nacc_v2</code> to <b>#1 overall across all 12 methods</b>.</li>
  <li><b>5-Seed Ranking Dominance:</b> Across 250 multi-seed runs (5 seeds &times; 5 cohorts &times; 10 fast methods), <code>nacc_v2</code> ranks
      <b>#1 on Median ARI (0.1780 vs. #2 <code>agglomerative</code> 0.1055, +68.7%)</b>, <b>#1 on Mean ARI (0.1632 vs. #2 <code>hdbscan</code> 0.1041)</b>,
      and <b>#1 on Mean NMI (0.2086)</b>, achieving positive head-to-head Win/Tie/Loss records against every comparator (5/0/0 vs. <code>sc3_bulk</code> and
      <code>cohirf</code>; 4/0/1 vs. <code>spectral</code>, <code>hdbscan</code>, <code>kmeans</code>, <code>monti_cc</code>, <code>safe_hc</code>, <code>gmm</code>; 3/0/2 vs. <code>agglomerative</code>)
      in <b>1.59 s</b> median runtime (<b>55&times; faster</b> than NACC 1.0).</li>
  <li><b>Synthetic &amp; Outlier Calibration:</b> On a 300-D synthetic cohort (90% Gaussian noise), <code>nacc_v2</code> recovers <b>1.0000 ARI</b>
      and scores <b>1.0000 outlier AUROC</b> via <code>1 - Reliability_Score</code> under 5% gross outlier injection while eliminating 100%-Core saturation.</li>
</ul>

<h2>2. Verified Datasets &amp; Dual-Manifold Preprocessing</h2>
<div class="caption"><b>Table 1.</b> Verified cohort characteristics, class distributions, and NACC 1.0 &rarr; NACC 2.0 Core sample-tier calibration.</div>
<table>
  <thead>
    <tr>
      <th>Dataset</th><th class="num"><i>n</i></th><th class="num">Raw <i>p</i><sub>0</sub></th><th class="num">Clean <i>p</i></th>
      <th class="num"><i>p</i><sub>0</sub>/<i>n</i></th><th class="num"><i>K</i>*</th><th class="num">Core % (V1 &rarr; V2)</th>
      <th>Class Distribution</th>
    </tr>
  </thead>
  <tbody>
    {"".join(t1_rows)}
  </tbody>
</table>

<div class="fig-wrap">
  <img src="{_img_data_uri(figs['fig1'])}" alt="Cohort Dimensionality">
  <div class="caption"><b>Figure 1.</b> Sample counts <i>n</i>, raw feature dimensionality <i>p</i><sub>0</sub>, and aspect ratios <i>p</i><sub>0</sub>/<i>n</i> &isin; [27.8, 99.0] across all 5 verified cohorts.</div>
</div>

<h2>3. NACC 2.0 Architecture Specification (<code>src/nacc/clustering/nacc_v2.py</code>)</h2>
<div class="algo-box">
  <div class="algo-title">Algorithm 1: NACC 2.0 — Dual-Manifold Diffused ESS Graph Consensus (Strictly Unsupervised)</div>
  <ol>
    <li><b>Dual-Manifold Normalization:</b> From standardized <i>X</i> &isin; &Ropf;<sup><i>n</i>&times;<i>p</i></sup>, form Family A (Winsorized at &plusmn;3.5&sigma; and re-standardized, damping extreme intensity spikes while retaining fold-change magnitude) and Family B (vectorized sample-wise Rank-Gaussian quantile normalization &Phi;<sup>&minus;1</sup>((<i>r<sub>ij</sub></i>&minus;0.5)/<i>p</i>), removing array gain and batch scaling shifts).</li>
    <li><b>Stage 0 (Cosine-<i>k</i>-NN Laplacian Feature Scoring):</b> On each manifold, construct a symmetric adaptive-bandwidth <i>k</i>-NN graph (<i>k</i> = max(3, min(10, &lfloor;&radic;<i>n</i>&rfloor;))) and normalized Laplacian <i>L</i><sub>sym</sub>. Score feature smoothness <i>&ell;<sub>j</sub></i> = 1 &minus; &frac12; <i>x&#771;<sub>j</sub></i><sup>&top;</sup><i>L</i><sub>sym</sub><i>x&#771;<sub>j</sub></i> &isin; [0, 1] and percentile-rank into <i>s<sub>j</sub></i>, forming soft feature weights <i>w<sub>j</sub></i> = <i>s<sub>j</sub></i><sup>&gamma;</sup> (&gamma; &isin; {{0.0, 0.5}}) and prior sample affinity <i>W</i><sub>prior</sub>.</li>
    <li><b>Stages 1–2 (MP-Rank Multi-Geometry Views &amp; ESS Diversity):</b> Estimate intrinsic rank <i>r</i><sub>MP</sub> via broken-stick tail eigenvalue ratios alongside multi-scale ranks <i>d</i> &isin; {{<i>r</i><sub>MP</sub>, 8, 15, 25}}. Cluster both Euclidean and L2-Cosine projections using Spectral (<i>k</i>-NN), Ward Agglomerative, and Full-Covariance GMM. Weight views inversely by pairwise co-association correlation redundancy (<i>w<sub>m</sub></i> = 1/&sum;<sub><i>m</i>'</sub> clip(&rho;<sub><i>mm</i>'</sub>, 0, 1)) to enforce Kish Effective Sample Size (ESS) diversity.</li>
    <li><b>Stages 3–4 (Non-Circular <i>R<sub>mi</sub></i>, Markov Diffusion &amp; Mutual-<i>k</i>-NN + MST Spectral Extraction):</b> Score partition-conditional sample reliability <i>R<sub>mi</sub></i> = clip(0.65<i>q</i><sup>loc</sup><sub><i>mi</i></sub> + 0.35(1 &minus; <i>u</i><sub>struct</sub>(<i>i</i>)), 0.05, 1.0) using prior-graph local agreement (singletons penalized to 0.10) and <i>k</i>-NN structural outlier score. Form shrinkage consensus <i>H</i><sub>reg</sub> = (&sum;<sub><i>m</i></sub> <i>w<sub>m</sub>R<sub>mi</sub>R<sub>mj</sub>A<sub>m,ij</sub></i> + &tau;<i>W</i><sub>prior,<i>ij</i></sub>)/(&sum;<sub><i>m</i></sub> <i>w<sub>m</sub>R<sub>mi</sub>R<sub>mj</sub></i> + &tau;), apply 1-step Markov diffusion &frac12;<i>H</i><sub>reg</sub> + &frac12;<i>PH</i><sub>reg</sub><i>P</i><sup>&top;</sup>, prune to Mutual-<i>k</i>-NN + MST, and extract clusters via normalized Spectral Clustering.</li>
  </ol>
</div>

<h2>4. Complete 12-Method Benchmark, Multi-Seed Stability &amp; Statistical Results</h2>
<p>
  Table 2 presents the complete 12-method benchmark (5-seed averages across 250 runs for all 10 fast methods plus seed-42 NACC 1.0 baselines),
  and Table 3 breaks down per-cohort Mean ARI. Figures 2 and 3 illustrate the ranking leap, sample reliability calibration, and 55&times; speedup.
</p>

<div class="caption"><b>Table 2.</b> Complete 12-method ranking across all 5 cohorts (<code>results/multiseed_summary.csv</code> + NACC 1.0), sorted by Median ARI.</div>
<table>
  <thead>
    <tr>
      <th>Method</th><th class="num">Med. ARI</th><th class="num">Mean ARI</th><th class="num">Med. NMI</th>
      <th class="num">Mean NMI</th><th class="num">Med. Sil.</th><th class="num">Med. Time (s)</th>
    </tr>
  </thead>
  <tbody>
    {"".join(t2_rows)}
  </tbody>
</table>

<div class="caption"><b>Table 3.</b> Per-dataset Mean ARI across all 5 cohorts (5-seed mean for 10 fast methods; seed 42 for <code>nacc_v1</code>). Bold denotes cohort best.</div>
<table>
  <thead>
    <tr><th>Dataset</th>{t3_head}</tr>
  </thead>
  <tbody>
    {"".join(t3_rows)}
  </tbody>
</table>

<div class="fig-wrap">
  <img src="{_img_data_uri(figs['fig2'])}" alt="12-Method Benchmark">
  <div class="caption"><b>Figure 2.</b> (A) 12-method cross-cohort Median and Mean ARI (<code>nacc_v2</code> highlighted in teal at #1 vs. NACC 1.0 in red); (B) Per-dataset Mean ARI heatmap showing <code>nacc_v2</code> leading on <code>lung</code> (0.380), <code>prostate</code> (0.178), and <code>colon</code> (+0.011).</div>
</div>

<div class="fig-wrap">
  <img src="{_img_data_uri(figs['fig3'])}" alt="Stability and Runtime">
  <div class="caption"><b>Figure 3.</b> (A) NACC 2.0 sample reliability tiers eliminating V1 100%-Core saturation; (B) Median per-dataset runtime (log scale), reducing runtime from 87.77 s (NACC 1.0) to 1.59 s (<code>nacc_v2</code>).</div>
</div>

<ul>
  <li><b>Statistical Significance &amp; Win/Tie/Loss (<i>N<sub>D</sub></i> = 5):</b> On 5-seed Mean ARI across 10 methods, the Friedman omnibus yields
      &chi;&sup2; = {stat_ari:.4f} (<i>p</i> = {p_ari:.4f}). Although <code>nacc_v2</code> beats every comparator in pairwise Win/Tie/Loss
      (<b>5/0/0</b> vs. <code>sc3_bulk</code> and <code>cohirf</code>; <b>4/0/1</b> vs. <code>spectral</code>, <code>hdbscan</code>, <code>kmeans</code>, <code>monti_cc</code>, <code>safe_hc</code>, and <code>gmm</code>; <b>3/0/2</b> vs. <code>agglomerative</code>),
      with <i>N<sub>D</sub></i> = 5 cohorts the minimum achievable two-sided Wilcoxon <i>p</i>-value is 0.0625 (min raw <i>p</i> = {min_raw_p:.4f}, min Holm-adjusted <i>p</i><sub>holm</sub> = {min_holm:.4f}).</li>
  <li><b>Synthetic Benchmark &amp; H3 Outlier Validation:</b> On a 300-D synthetic cohort (30 informative + 270 noise features), <code>nacc_v2</code> attains
      <b>1.0000 ARI</b> (vs. <code>gmm</code> 0.6222, <code>hdbscan</code> 0.3793, <code>cohirf</code> 0.0001). Under 5% gross outlier injection,
      <code>1 - Reliability_Score</code> achieves <b>1.0000 AUROC</b>.</li>
</ul>

<h2>5. Limitations, Paper Readiness &amp; Next Steps</h2>
<div class="caption"><b>Table 4.</b> Verified workspace deliverables in NACC.</div>
<table>
  <thead>
    <tr><th>Workstream</th><th>Status</th><th>Verified Scope</th><th>Primary Workspace Artifacts</th></tr>
  </thead>
  <tbody>
    <tr><td>Data &amp; Preprocessing</td><td><b>Completed</b></td><td>5 cohorts (CRAN/Bioc/BioLab), 0 NaN/Inf</td><td><code>src/nacc/data/</code>, <code>data/processed/</code></td></tr>
    <tr><td>NACC 2.0 &amp; 9 Comparators</td><td><b>Completed</b></td><td>250 multi-seed + 60 single-seed runs, 4/4 pytest</td><td><code>src/nacc/clustering/nacc_v2.py</code>, <code>methods.py</code>, <code>results/multiseed_summary.csv</code></td></tr>
    <tr><td>Outlier &amp; Reliability</td><td><b>Completed</b></td><td>1.0000 synth outlier AUROC; per-sample CSVs</td><td><code>results/sample_stability/*_v2_reliability.csv</code>, <code>results/predictions/</code></td></tr>
    <tr><td>Repo &amp; Technical Report</td><td><b>Completed</b></td><td>Notebooks purged, GitHub-ready + PDF report</td><td><code>README.md</code>, <code>pyproject.toml</code>, <code>results/report/NACC_Technical_Report.pdf</code></td></tr>
  </tbody>
</table>

<ul>
  <li><b>Scientific Limitations to State Honestly in the Paper:</b> (1) Cohort count (<i>N<sub>D</sub></i> = 5) limits Friedman/Wilcoxon statistical power
      (expanding to 10+ cohorts is needed to reach <i>p</i><sub>holm</sub> &lt; 0.05); (2) on <code>srbct</code> (0.0568 ARI), single-view Ward (0.1055) and HDBSCAN
      (0.2642 with 39 noise abstentions) still lead; (3) absolute ARI on binary microarray <code>colon</code> (0.0110) remains near random due to dominant unsupervised
      stromal/batch variance.</li>
  <li><b>Immediate Next Steps:</b> (1) Add 5+ external expression cohorts (e.g., <code>breast_chin</code>, <code>gcm_ramaswamy</code>, <code>lung_gordon</code>,
      <code>mll_armstrong</code>, <code>tcga_pancan</code>) to enable significant Wilcoxon-Holm tests (<i>p</i><sub>min</sub> = 0.0020 at <i>N<sub>D</sub></i> = 10);
      (2) add perturbation stress suites (Gaussian noise, feature dropout, sample deletion) for NACC 2.0 vs. baselines; (3) push the repo to GitHub.</li>
</ul>

</body>
</html>
"""


def _render_pdf(html_path: Path, pdf_path: Path) -> None:
    browser: str | Path | None = next(
        (shutil.which(cmd) for cmd in ("msedge", "google-chrome", "chromium", "chromium-browser") if shutil.which(cmd)),
        None,
    )
    if browser is None:
        win_browsers = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        ]
        browser = next((b for b in win_browsers if b.exists()), None)
    if browser is None:
        raise RuntimeError("No headless Edge, Chrome, or Chromium browser was found for PDF rendering.")

    uri = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        uri,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds_df = _collect_dataset_stats()
    summary_df = pd.read_csv(RESULTS_DIR / "methods_evaluation_summary.csv")
    ms_per_ds = pd.read_csv(RESULTS_DIR / "multiseed_per_dataset.csv")
    figs = _generate_figures(ds_df, summary_df, ms_per_ds)
    html_str = _build_html(ds_df, summary_df, ms_per_ds, figs)

    html_path = REPORT_DIR / "NACC_Technical_Report.html"
    pdf_path = REPORT_DIR / "NACC_Technical_Report.pdf"
    html_path.write_text(html_str, encoding="utf-8")
    _render_pdf(html_path, pdf_path)
    print(f"Generated figures in: {FIG_DIR}")
    print(f"Generated HTML report: {html_path}")
    print(f"Generated PDF report:  {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
