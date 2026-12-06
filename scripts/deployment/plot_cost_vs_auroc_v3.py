"""
plot_cost_vs_auroc_v3.py — Item 7: Cost-vs-AUROC figure at Stage-2 12-token deployment setting.

Uses ONLY measured latencies:
  - Baseline generation reference line: RTX 2050 12-token baseline (`latency_summary_v2_12tok.json`)
  - RTA Probe (Fresh-Gen, 12-tok, RTX 2050): latency from `latency_summary_v2_12tok.json`, AUROC from `reproduce_auroc_v3.json`
  - Full RTA Path (12-tok latency on RTX 2050, K6 TF AUROC): latency from `latency_summary_v2_12tok.json`, AUROC from K6 metrics
  - RTA Probe SciQ OOD (12-tok, RTX 2050): `ood_sciq_v2.json`
  - Sampling Baseline (8-tok, Kaggle T4): `k7_results.json`
  - Sampling Baseline (8-tok latency n=100, RTX 2050; T4 AUROC): `k7_sensitivity.json` + `k7_results.json`

Outputs:
  evaluation/figures/cost_vs_auroc_v3.png
  evaluation/results/cost_vs_auroc_data_v3.json
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
FIGURES_DIR = PROJECT_ROOT / "evaluation" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HW_COLORS = {
    "RTX 2050": "#1f77b4",
    "Kaggle T4": "#ff7f0e",
}
MARKERS = {
    "probe": "o",
    "rta": "s",
    "sampling": "^",
}


def load_points():
    points = {}
    lat_path = RESULTS_DIR / "latency_summary_v2_12tok.json"
    baseline_lat = baseline_sd = None
    if lat_path.exists():
        lat_data = json.loads(lat_path.read_bytes())
        for m in lat_data.get("modes", []):
            mode = m["mode"]
            lat = float(m["latency_mean_s"])
            sd = float(m["latency_sd_s"])
            if mode == "baseline":
                baseline_lat, baseline_sd = lat, sd
            elif mode == "detector":
                points["probe_freshgen_12tok_RTX"] = {
                    "label": "RTA Probe (12-tok Fresh-Gen)\n[RTX 2050]",
                    "category": "probe",
                    "latency_s": lat,
                    "latency_sd": sd,
                    "hardware": "RTX 2050",
                    "max_new_tokens": 12,
                    "note": "Greedy 12-token gen + single cached probe pass, n=100 measured",
                    "xytext": (-175, -18),
                }
            elif mode == "rta":
                points["full_rta_path_12tok_RTX"] = {
                    "label": "Full RTA Path (12-tok Lens+MLP)\n[RTX 2050]",
                    "category": "rta",
                    "latency_s": lat,
                    "latency_sd": sd,
                    "hardware": "RTX 2050",
                    "max_new_tokens": 12,
                    "note": "12-token TunedLens trajectory latency n=100 measured; AUROC from K6 union (TF)",
                    "xytext": (12, 8),
                }

    v3_path = RESULTS_DIR / "reproduce_auroc_v3.json"
    if v3_path.exists() and "probe_freshgen_12tok_RTX" in points:
        vb = json.loads(v3_path.read_bytes()).get("variant_b_fresh_generation", {})
        if vb.get("auroc") is not None:
            points["probe_freshgen_12tok_RTX"]["auroc"] = float(vb["auroc"])
            points["probe_freshgen_12tok_RTX"]["auroc_ci_lo"] = float(vb["auroc_ci_lo"])
            points["probe_freshgen_12tok_RTX"]["auroc_ci_hi"] = float(vb["auroc_ci_hi"])

    metrics_path = RESULTS_DIR / "all_models_fold_and_rank_norm_metrics_v3.json"
    if not metrics_path.exists():
        metrics_path = RESULTS_DIR / "metrics_summary_v3.json"
    if metrics_path.exists() and "full_rta_path_12tok_RTX" in points:
        models_dict = json.loads(metrics_path.read_bytes()).get("models", {})
        if "rta_128feat__K6_union" in models_dict:
            m128 = models_dict["rta_128feat__K6_union"]
            points["full_rta_path_12tok_RTX"]["auroc"] = float(m128["heldout_auroc"])
            points["full_rta_path_12tok_RTX"]["auroc_ci_lo"] = float(m128["heldout_ci_95"][0])
            points["full_rta_path_12tok_RTX"]["auroc_ci_hi"] = float(m128["heldout_ci_95"][1])

    ood_path = RESULTS_DIR / "ood_sciq_v2.json"
    if ood_path.exists():
        ood = json.loads(ood_path.read_bytes())
        points["probe_sciq_12tok_RTX"] = {
            "label": "RTA Probe SciQ OOD (12-tok)\n[RTX 2050]",
            "category": "probe",
            "auroc": float(ood["auroc"]),
            "auroc_ci_lo": float(ood["auroc_ci_lo"]),
            "auroc_ci_hi": float(ood["auroc_ci_hi"]),
            "latency_s": float(ood["mean_latency_s"]),
            "latency_sd": float(ood["sd_latency_s"]),
            "hardware": "RTX 2050",
            "max_new_tokens": 12,
            "note": "SciQ OOD at Stage-2 12 tokens, RTX 2050, n=1000 measured",
            "xytext": (12, 10),
        }

    k7_path = PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_results.json"
    k7 = json.loads(k7_path.read_bytes()) if k7_path.exists() else None
    if k7 is not None:
        points["sampling_T4_8tok"] = {
            "label": "Sampling Baseline (8-tok, n=1185)\n[Kaggle T4]",
            "category": "sampling",
            "auroc": float(k7["auroc_cluster_entropy"]),
            "auroc_ci_lo": float(k7["auroc_ci_lo"]),
            "auroc_ci_hi": float(k7["auroc_ci_hi"]),
            "latency_s": float(k7["mean_latency_s"]),
            "latency_sd": float(k7["sd_latency_s"]),
            "hardware": "Kaggle T4",
            "max_new_tokens": 8,
            "note": "Cluster entropy, k=5, T=0.8, max_new_tokens=8, Kaggle T4; n=1185",
            "xytext": (-150, 22),
        }

    k7_sens = RESULTS_DIR / "k7_sensitivity.json"
    if k7_sens.exists() and k7 is not None:
        kr = json.loads(k7_sens.read_bytes()).get("k7_latency_100q")
        if kr:
            points["sampling_RTX_8tok"] = {
                "label": f"Sampling Baseline (8-tok, n={kr['n_examples']})\n[RTX 2050]",
                "category": "sampling",
                "auroc": float(k7["auroc_cluster_entropy"]),
                "auroc_ci_lo": float(k7["auroc_ci_lo"]),
                "auroc_ci_hi": float(k7["auroc_ci_hi"]),
                "latency_s": float(kr["latency_per_example_s"]),
                "latency_sd": float(kr["latency_sd"]),
                "hardware": "RTX 2050",
                "max_new_tokens": 8,
                "note": "Latency measured locally (8-tok, n=100); AUROC from Kaggle T4 K7 run",
                "xytext": (-15, -46),
            }

    return points, baseline_lat, baseline_sd


def make_figure(points, baseline_lat, baseline_sd, out_path):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

    valid = {k: p for k, p in points.items() if p.get("auroc") is not None and p.get("latency_s") is not None}

    if baseline_lat is not None:
        ax.axvline(baseline_lat, color="#888888", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
        ax.text(
            baseline_lat * 1.03,
            0.555,
            f"Baseline gen (12-tok): {baseline_lat:.3f} s\n(no detector, RTX 2050, n=100 measured)",
            color="#555555",
            fontsize=8.5,
            style="italic",
            va="bottom",
        )

    for key, p in valid.items():
        auroc = p["auroc"]
        lat = p["latency_s"]
        hw = p.get("hardware", "unknown")
        cat = p.get("category", "probe")
        color = HW_COLORS.get(hw, "#333333")
        marker = MARKERS.get(cat, "o")
        yerr_lo = max(0, auroc - p["auroc_ci_lo"]) if p.get("auroc_ci_lo") is not None else 0
        yerr_hi = max(0, p["auroc_ci_hi"] - auroc) if p.get("auroc_ci_hi") is not None else 0
        xerr = p["latency_sd"] if (p.get("latency_sd") and p["latency_sd"] > 0) else None

        ax.errorbar(
            lat, auroc,
            yerr=[[yerr_lo], [yerr_hi]],
            xerr=[[xerr], [xerr]] if xerr is not None else None,
            fmt=marker, color=color, ecolor=color,
            elinewidth=1.3, capsize=4, capthick=1.3,
            markersize=9, markeredgewidth=1.2, markeredgecolor="#222222",
            alpha=0.92, zorder=4,
        )
        ax.annotate(
            p["label"],
            xy=(lat, auroc),
            xytext=p.get("xytext", (10, 6)),
            textcoords="offset points",
            fontsize=8,
            fontweight="medium",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9, lw=0.6),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.35, 10.0)
    ax.set_ylim(0.54, 0.90)
    ax.set_xlabel("Mean Latency per Example (seconds, log scale)\n[Stage-2 12-token deployment setting; measured latencies only]", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_ylabel("Held-Out / OOD AUROC", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_title("Cost vs. AUROC at Stage-2 Setting (MAX_NEW_TOKENS = 12)\n(Measured latencies only; baseline generation drawn as reference line)", fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.4, color="#cccccc")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25, color="#dddddd")

    hw_handles = [mpatches.Patch(facecolor=c, edgecolor="#333333", label=hw, lw=0.6) for hw, c in HW_COLORS.items() if any(p.get("hardware") == hw for p in valid.values())]
    method_handles = [
        Line2D([0], [0], marker=MARKERS["probe"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="Linear Probe (Single Pass)"),
        Line2D([0], [0], marker=MARKERS["rta"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="Full RTA Trajectory + MLP"),
        Line2D([0], [0], marker=MARKERS["sampling"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="Sampling Baseline (5 samples, 8-tok)"),
        Line2D([0], [0], linestyle="--", color="#888888", label="Baseline Gen (12-tok, no detector)"),
    ]
    leg1 = ax.legend(handles=hw_handles, title="Hardware Platform", loc="lower right", fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, title="Method", loc="upper right", fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(0.02, 0.012, "Error bars: 95% bootstrap CI (AUROC), +/-1 SD (latency). Baseline gen=0.899 s (12-tok RTX 2050). Hardware and token cap labeled.", fontsize=8, color="#555555", style="italic")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[saved] {out_path}")
    plt.close(fig)


def main():
    print("=" * 65)
    print("Item 7: Rebuild Cost vs. AUROC figure at 12-token setting")
    print("=" * 65)
    points, baseline_lat, baseline_sd = load_points()
    for k, p in points.items():
        auc_s = f"{p['auroc']:.4f}" if p.get("auroc") is not None else "None"
        print(f"  {k:<30} AUROC={auc_s}  lat={p['latency_s']:.3f}s  hw={p.get('hardware')}")
    out_png = FIGURES_DIR / "cost_vs_auroc_v3.png"
    out_json = RESULTS_DIR / "cost_vs_auroc_data_v3.json"
    make_figure(points, baseline_lat, baseline_sd, out_png)
    out_json.write_text(json.dumps({"baseline_reference_12tok": {"latency_s": baseline_lat, "latency_sd": baseline_sd, "hardware": "RTX 2050"}, "points": points}, indent=2, default=str), encoding="utf-8")
    print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
