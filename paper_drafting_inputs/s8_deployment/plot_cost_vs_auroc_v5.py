"""
plot_cost_vs_auroc_v5.py — Requirement (5): Cost vs AUROC from controlled latencies.

Generates TWO figures + one JSON data table:
  1. Primary: evaluation/figures/cost_vs_auroc_v5.png
     - Uses controlled interleaved RTX 2050 latency (latency_summary_controlled_v4.json)
       and K1-position-corrected, feature_cap=8, 12-token AUROC (same pipeline).
     - Baseline 12-token generation (no detector) plotted as dashed vertical reference line.
     - Points strictly match AUROC and latency from the same pipeline/hardware:
         * Deployed Probe (12-tok, cap=8, K1-pos) [RTX 2050]
         * SciQ OOD Probe (12-tok, cap=8, K1-pos) [RTX 2050]
         * Sampling Baseline (k=5, 8-tok, strict clustering) [Kaggle T4]
  2. Appendix: evaluation/figures/cost_vs_auroc_v5_appendix_with_rtx_sampling.png
     - Identical primary points PLUS the RTX 2050 sampling calibration point
       (k7_sensitivity.json: 100q 8-tok latency on RTX 2050 paired with T4 8-tok AUROC),
       explicitly labeled by hardware ("Sampling Baseline [RTX 2050 8-tok lat; T4 AUROC]").

Outputs:
  evaluation/figures/cost_vs_auroc_v5.png
  evaluation/figures/cost_vs_auroc_v5_appendix_with_rtx_sampling.png
  evaluation/results/cost_vs_auroc_data_v5.json
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
FIGURES_DIR = PROJECT_ROOT / "evaluation" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HW_COLORS = {"RTX 2050": "#1f77b4", "Kaggle T4": "#ff7f0e"}
MARKERS = {"probe": "o", "sciq": "s", "sampling": "^", "sampling_rtx_app": "D"}


def latency_stats_from_array(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return {
        "n": int(len(a)),
        "latency_median_s": float(med),
        "latency_q25_s": float(q25),
        "latency_q75_s": float(q75),
        "latency_iqr_s": float(q75 - q25),
        "latency_mean_s": float(np.mean(a)),
        "latency_sd_s": float(np.std(a, ddof=1)),
    }


def load_data():
    ctrl = json.loads((RESULTS_DIR / "latency_summary_controlled_v4.json").read_bytes())
    modes = {m["mode"]: m for m in ctrl["modes"]}
    base = modes["baseline"]
    det = modes["detector"]

    vb = json.loads((RESULTS_DIR / "reproduce_auroc_12tok_cap8_posfixed.json").read_bytes())["variant_b_fresh_generation"]
    sciq_sum = json.loads((RESULTS_DIR / "ood_sciq_12tok_cap8_posfixed.json").read_bytes())
    sciq_ckpt = json.loads((RESULTS_DIR / "ood_sciq_12tok_cap8_posfixed_checkpoint.json").read_bytes())["results"]
    sciq_lat = latency_stats_from_array([r["latency_s"] for r in sciq_ckpt])

    k7_res = json.loads((PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_results.json").read_bytes())
    k7_ckpt = json.loads((PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_checkpoint.json").read_bytes())["results"]
    k7_t4_lat = latency_stats_from_array([r["latency_s"] for r in k7_ckpt])

    k7_sens = json.loads((RESULTS_DIR / "k7_sensitivity.json").read_bytes())
    k7_rtx_lat = latency_stats_from_array([r["latency_s"] for r in k7_sens["k7_latency_100q"]["per_example"]])

    baseline_ref = {
        "hardware": "RTX 2050",
        "max_new_tokens": 12,
        "conditions": ctrl.get("conditions_before", {}),
        "n": base["n"],
        "latency_median_s": base["latency_median_s"],
        "latency_q25_s": base["latency_q25_s"],
        "latency_q75_s": base["latency_q75_s"],
        "latency_iqr_s": base["latency_iqr_s"],
        "latency_mean_s": base["latency_mean_s"],
        "latency_sd_s": base["latency_sd_s"],
    }

    primary_points = {
        "probe_12tok_cap8_posfixed_RTX": {
            "label": "Deployed Probe (12-tok, cap=8, K1-pos)\n[RTX 2050, Controlled]",
            "category": "probe",
            "hardware": "RTX 2050",
            "auroc": float(vb["auroc"]),
            "auroc_ci_lo": float(vb["auroc_ci_lo"]),
            "auroc_ci_hi": float(vb["auroc_ci_hi"]),
            "latency_median_s": det["latency_median_s"],
            "latency_q25_s": det["latency_q25_s"],
            "latency_q75_s": det["latency_q75_s"],
            "latency_iqr_s": det["latency_iqr_s"],
            "latency_mean_s": det["latency_mean_s"],
            "latency_sd_s": det["latency_sd_s"],
            "pipeline": "measure_latency_controlled.py (n=150) + reproduce_auroc.py --tag 12tok_cap8_posfixed (n=1185)",
            "xytext": (14, -10),
        },
        "sciq_ood_12tok_cap8_posfixed_RTX": {
            "label": "SciQ OOD Probe (12-tok, cap=8, K1-pos)\n[RTX 2050]",
            "category": "sciq",
            "hardware": "RTX 2050",
            "auroc": float(sciq_sum["auroc"]),
            "auroc_ci_lo": float(sciq_sum["auroc_ci_lo"]),
            "auroc_ci_hi": float(sciq_sum["auroc_ci_hi"]),
            **sciq_lat,
            "pipeline": "ood_eval.py --tag 12tok_cap8_posfixed (n=1000, same run)",
            "xytext": (12, 12),
        },
        "sampling_T4_8tok": {
            "label": "Sampling Baseline (k=5, 8-tok)\n[Kaggle T4, n=1185]",
            "category": "sampling",
            "hardware": "Kaggle T4",
            "auroc": float(k7_res["auroc_cluster_entropy"]),
            "auroc_ci_lo": float(k7_res["auroc_ci_lo"]),
            "auroc_ci_hi": float(k7_res["auroc_ci_hi"]),
            **k7_t4_lat,
            "pipeline": "k7_runner.py (n=1185 Kaggle T4, same run)",
            "xytext": (-155, -36),
        },
    }

    rtx_sampling_appendix = {
        "sampling_RTX_8tok_appendix": {
            "label": "Sampling Baseline (8-tok)\n[RTX 2050 lat (n=100); Kaggle T4 AUROC]",
            "category": "sampling_rtx_app",
            "hardware": "RTX 2050",
            "auroc": float(k7_res["auroc_cluster_entropy"]),
            "auroc_ci_lo": float(k7_res["auroc_ci_lo"]),
            "auroc_ci_hi": float(k7_res["auroc_ci_hi"]),
            **k7_rtx_lat,
            "pipeline": "k7_sensitivity.py 100q RTX 2050 latency paired with k7_results.json Kaggle T4 AUROC",
            "xytext": (-195, 38),
        }
    }

    return baseline_ref, primary_points, rtx_sampling_appendix


def render_figure(baseline_ref, points_dict, out_path, title, footnote, include_rtx_app=False):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)

    b_med = baseline_ref["latency_median_s"]
    b_iqr = baseline_ref["latency_iqr_s"]
    ax.axvline(b_med, color="#666666", linestyle="--", linewidth=1.3, alpha=0.8, zorder=1)
    ax.text(
        b_med * 0.96, 0.565,
        f"Baseline gen (12-tok, no detector):\nmedian {b_med:.3f} s (IQR {b_iqr:.3f} s) [RTX 2050]",
        color="#444444", fontsize=8.5, style="italic", ha="right", va="bottom",
    )

    for key, p in points_dict.items():
        med = p["latency_median_s"]
        xerr_lo = max(0.0, med - p["latency_q25_s"])
        xerr_hi = max(0.0, p["latency_q75_s"] - med)
        auc = p["auroc"]
        yerr_lo = max(0.0, auc - p["auroc_ci_lo"])
        yerr_hi = max(0.0, p["auroc_ci_hi"] - auc)
        hw = p["hardware"]
        cat = p["category"]
        color = HW_COLORS[hw]
        marker = MARKERS[cat]

        ax.errorbar(
            med, auc,
            yerr=[[yerr_lo], [yerr_hi]],
            xerr=[[xerr_lo], [xerr_hi]],
            fmt=marker, color=color, ecolor=color,
            elinewidth=1.4, capsize=4, capthick=1.3,
            markersize=9, markeredgewidth=1.2, markeredgecolor="#222222",
            alpha=0.92 if cat != "sampling_rtx_app" else 0.78, zorder=4,
        )
        ax.annotate(
            p["label"], xy=(med, auc),
            xytext=p.get("xytext", (12, 8)), textcoords="offset points",
            fontsize=8.2, fontweight="medium", color="#111111",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.93, lw=0.6),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.45, 5.8 if include_rtx_app else 4.5)
    ax.set_ylim(0.55, 0.90)
    ax.set_xlabel("Median Latency per Query (seconds, log scale; error bars = IQR [Q25, Q75])", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_ylabel("Held-Out / OOD AUROC (error bars = 95% bootstrap CI)", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.4, color="#cccccc")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25, color="#dddddd")

    hw_handles = [mpatches.Patch(facecolor=c, edgecolor="#333333", label=hw, lw=0.6) for hw, c in HW_COLORS.items()]
    method_handles = [
        Line2D([0], [0], marker=MARKERS["probe"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8.5, label="Deployed Probe (ID, 12-tok cap=8 K1-pos)"),
        Line2D([0], [0], marker=MARKERS["sciq"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="SciQ OOD Probe (12-tok cap=8 K1-pos)"),
        Line2D([0], [0], marker=MARKERS["sampling"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8.5, label="Sampling Baseline (k=5, 8-tok, T4)"),
        Line2D([0], [0], linestyle="--", color="#666666", label="Baseline Gen Reference (12-tok, RTX 2050)"),
    ]
    if include_rtx_app:
        method_handles.append(
            Line2D([0], [0], marker=MARKERS["sampling_rtx_app"], color="w", markerfacecolor="#1f77b4", markeredgecolor="#222222", markersize=8, label="Sampling Appendix (RTX 2050 lat / T4 AUROC)")
        )

    leg1 = ax.legend(handles=hw_handles, title="Hardware Platform", loc="lower right", fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, title="Pipeline", loc="upper right", fontsize=8.2, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(0.02, 0.012, footnote, fontsize=8, color="#555555", style="italic")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def main():
    baseline_ref, primary_pts, rtx_app = load_data()
    all_pts = {**primary_pts, **rtx_app}

    out_primary = FIGURES_DIR / "cost_vs_auroc_v5.png"
    out_app = FIGURES_DIR / "cost_vs_auroc_v5_appendix_with_rtx_sampling.png"
    out_json = RESULTS_DIR / "cost_vs_auroc_data_v5.json"

    render_figure(
        baseline_ref, primary_pts, out_primary,
        title="Cost vs. AUROC (Controlled Latency, 12-Token K1-Position Probe)",
        footnote="RTX 2050 probe latencies measured under plugged-in controlled interleaved protocol (n=150, 10 warm-up). Each point pairs AUROC and latency from the same hardware/pipeline.",
        include_rtx_app=False,
    )
    rtx_med = rtx_app["sampling_RTX_8tok_appendix"]["latency_median_s"]
    render_figure(
        baseline_ref, all_pts, out_app,
        title="Cost vs. AUROC — Appendix Version Including Hardware-Labeled RTX 2050 Sampling Point",
        footnote=f"Appendix extends primary figure with RTX 2050 8-tok sampling calibration latency ({rtx_med:.3f} s median, n=100; paired with T4 8-tok AUROC 0.6619), explicitly labeled by hardware.",
        include_rtx_app=True,
    )

    out_json.write_text(json.dumps({
        "baseline_reference_controlled_12tok": baseline_ref,
        "primary_points": primary_pts,
        "appendix_rtx_sampling_point": rtx_app,
    }, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
