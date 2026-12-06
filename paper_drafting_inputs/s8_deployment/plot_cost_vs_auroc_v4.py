"""
plot_cost_vs_auroc_v4.py — Item 3: Cost vs AUROC with strict same-pipeline matching.

Every plotted point uses latency and AUROC measured in the EXACT SAME pipeline:
  1. Deployed Probe (12-tok gen, feature_cap=8, RTX 2050) [PRIMARY]:
     - Latency: latency_summary_v3_12tok_cap8.json (mode='detector', n=100)
     - AUROC:   reproduce_auroc_v4_12tok_cap8.json (Variant B exact same pipeline, n=1185)
  2. Deployed Probe (12-tok gen, uncapped, RTX 2050) [Appendix]:
     - Latency: latency_summary_v2_12tok.json (mode='detector', n=100)
     - AUROC:   reproduce_auroc_v3.json (exact same uncapped pipeline, n=1185)
  3. Deployed Probe — SciQ OOD (12-tok gen, feature_cap=8, RTX 2050) [PRIMARY SciQ]:
     - Latency & AUROC both from ood_sciq_v3_12tok_cap8.json (same run, n=1000)
  4. Deployed Probe — SciQ OOD (12-tok gen, uncapped, RTX 2050) [Appendix]:
     - Latency & AUROC both from ood_sciq_v2.json (same run, n=1000)
  5. Sampling Baseline (k=5, T=0.8, 8-tok, Kaggle T4):
     - Latency & AUROC both from k7_results.json (same run, n=1185)

Reference line:
  - Baseline Gen (12-tok, no detector, RTX 2050): latency_summary_v3_12tok_cap8.json (mode='baseline', n=100)

Removed mismatched points (compared to v3):
  - full_rta_path_12tok_RTX (previously paired 6-feat fresh-gen latency with 128-feat K6 TF AUROC)
  - sampling_RTX_8tok (previously paired RTX 2050 latency with Kaggle T4 AUROC; recorded as latency-only note)

Outputs:
  evaluation/figures/cost_vs_auroc_v4.png
  evaluation/results/cost_vs_auroc_data_v4.json
"""

import csv
import json
import statistics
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

HW_COLORS = {"RTX 2050": "#1f77b4", "Kaggle T4": "#ff7f0e"}
MARKERS = {"probe_primary": "o", "probe_appendix": "D", "sampling": "^"}


def load_points():
    points = {}
    baseline_lat = baseline_sd = None

    lat_cap8 = RESULTS_DIR / "latency_summary_v3_12tok_cap8.json"
    lat_cap8_csv = RESULTS_DIR / "latency_v3_12tok_cap8.csv"
    mode_lats = {}
    if lat_cap8_csv.exists():
        with open(lat_cap8_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mode_lats.setdefault(row["mode"], []).append(float(row["latency_s"]))

    def _med(mode_name):
        vals = mode_lats.get(mode_name, [])
        return round(statistics.median(vals), 6) if vals else None

    baseline_median = _med("baseline")
    if lat_cap8.exists():
        for m in json.loads(lat_cap8.read_bytes()).get("modes", []):
            if m["mode"] == "baseline":
                baseline_lat, baseline_sd = float(m["latency_mean_s"]), float(m["latency_sd_s"])
            elif m["mode"] == "detector":
                det_med = _med("detector")
                points["probe_12tok_cap8_RTX"] = {
                    "label": "Deployed Probe (12-tok, cap=8)\n[RTX 2050, PRIMARY]",
                    "category": "probe_primary",
                    "latency_s": float(m["latency_mean_s"]),
                    "latency_sd": float(m["latency_sd_s"]),
                    "latency_median_s": det_med,
                    "latency_note": f"Mean inflated relative to median ({det_med:.3f}s) by transient tail spikes (max {float(m['latency_max_s']):.3f}s) in that 100q run." if det_med else None,
                    "hardware": "RTX 2050",
                    "max_new_tokens": 12,
                    "feature_cap": 8,
                    "pipeline_match": "measure_latency(--feature-cap 8) + reproduce_auroc(--variant b --feature-cap 8)",
                    "xytext": (12, 10),
                }

    v4_path = RESULTS_DIR / "reproduce_auroc_v4_12tok_cap8.json"
    if v4_path.exists() and "probe_12tok_cap8_RTX" in points:
        vb = json.loads(v4_path.read_bytes()).get("variant_b_fresh_generation", {})
        points["probe_12tok_cap8_RTX"]["auroc"] = float(vb["auroc"])
        points["probe_12tok_cap8_RTX"]["auroc_ci_lo"] = float(vb["auroc_ci_lo"])
        points["probe_12tok_cap8_RTX"]["auroc_ci_hi"] = float(vb["auroc_ci_hi"])

    lat_uncap = RESULTS_DIR / "latency_summary_v2_12tok.json"
    v3_path = RESULTS_DIR / "reproduce_auroc_v3.json"
    if lat_uncap.exists() and v3_path.exists():
        for m in json.loads(lat_uncap.read_bytes()).get("modes", []):
            if m["mode"] == "detector":
                vb = json.loads(v3_path.read_bytes()).get("variant_b_fresh_generation", {})
                points["probe_12tok_uncapped_RTX"] = {
                    "label": "Deployed Probe (12-tok, uncapped)\n[RTX 2050, Appendix]",
                    "category": "probe_appendix",
                    "auroc": float(vb["auroc"]),
                    "auroc_ci_lo": float(vb["auroc_ci_lo"]),
                    "auroc_ci_hi": float(vb["auroc_ci_hi"]),
                    "latency_s": float(m["latency_mean_s"]),
                    "latency_sd": float(m["latency_sd_s"]),
                    "hardware": "RTX 2050",
                    "max_new_tokens": 12,
                    "feature_cap": None,
                    "pipeline_match": "measure_latency(uncapped) + reproduce_auroc(--variant b --feature-cap 0)",
                    "xytext": (-175, -26),
                }

    ood_cap8 = RESULTS_DIR / "ood_sciq_v3_12tok_cap8.json"
    if ood_cap8.exists():
        o = json.loads(ood_cap8.read_bytes())
        points["probe_sciq_12tok_cap8_RTX"] = {
            "label": "SciQ OOD Probe (12-tok, cap=8)\n[RTX 2050, PRIMARY]",
            "category": "probe_primary",
            "auroc": float(o["auroc"]),
            "auroc_ci_lo": float(o["auroc_ci_lo"]),
            "auroc_ci_hi": float(o["auroc_ci_hi"]),
            "latency_s": float(o["mean_latency_s"]),
            "latency_sd": float(o["sd_latency_s"]),
            "hardware": "RTX 2050",
            "max_new_tokens": 12,
            "feature_cap": 8,
            "pipeline_match": "ood_eval.py --tag 12tok_cap8 (AUROC and latency from same n=1000 run)",
            "xytext": (12, 34),
        }

    ood_uncap = RESULTS_DIR / "ood_sciq_v2.json"
    if ood_uncap.exists():
        o2 = json.loads(ood_uncap.read_bytes())
        points["probe_sciq_12tok_uncapped_RTX"] = {
            "label": "SciQ OOD Probe (12-tok, uncapped)\n[RTX 2050, Appendix]",
            "category": "probe_appendix",
            "auroc": float(o2["auroc"]),
            "auroc_ci_lo": float(o2["auroc_ci_lo"]),
            "auroc_ci_hi": float(o2["auroc_ci_hi"]),
            "latency_s": float(o2["mean_latency_s"]),
            "latency_sd": float(o2["sd_latency_s"]),
            "hardware": "RTX 2050",
            "max_new_tokens": 12,
            "feature_cap": None,
            "pipeline_match": "ood_eval.py --tag 12tok (AUROC and latency from same n=1000 run)",
            "xytext": (-170, -32),
        }

    k7_path = PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_results.json"
    if k7_path.exists():
        k7 = json.loads(k7_path.read_bytes())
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
            "feature_cap": None,
            "pipeline_match": "k7_runner.py (AUROC and latency from same Kaggle T4 n=1185 run)",
            "xytext": (-145, -36),
        }

    return points, baseline_lat, baseline_sd, baseline_median


def make_figure(points, baseline_lat, baseline_sd, out_path):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

    valid = {k: p for k, p in points.items() if p.get("auroc") is not None and p.get("latency_s") is not None}

    if baseline_lat is not None:
        ax.axvline(baseline_lat, color="#888888", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
        ax.text(
            baseline_lat * 1.03, 0.555,
            f"Baseline gen (12-tok): {baseline_lat:.3f} s\n(no detector, RTX 2050, n=100)",
            color="#555555", fontsize=8.5, style="italic", va="bottom",
        )

    for key, p in valid.items():
        auroc, lat = p["auroc"], p["latency_s"]
        hw, cat = p["hardware"], p["category"]
        color = HW_COLORS.get(hw, "#333333")
        marker = MARKERS.get(cat, "o")
        alpha = 0.95 if "appendix" not in cat else 0.70
        yerr_lo = max(0, auroc - p["auroc_ci_lo"]) if p.get("auroc_ci_lo") is not None else 0
        yerr_hi = max(0, p["auroc_ci_hi"] - auroc) if p.get("auroc_ci_hi") is not None else 0
        xerr = p["latency_sd"] if (p.get("latency_sd") and p["latency_sd"] > 0) else None

        ax.errorbar(
            lat, auroc,
            yerr=[[yerr_lo], [yerr_hi]],
            xerr=[[xerr], [xerr]] if xerr is not None else None,
            fmt=marker, color=color, ecolor=color,
            elinewidth=1.3, capsize=4, capthick=1.3,
            markersize=9 if "appendix" not in cat else 7,
            markeredgewidth=1.2, markeredgecolor="#222222",
            alpha=alpha, zorder=4 if "appendix" not in cat else 3,
        )
        ax.annotate(
            p["label"], xy=(lat, auroc),
            xytext=p.get("xytext", (10, 6)), textcoords="offset points",
            fontsize=8, fontweight="medium", color="#111111",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92, lw=0.6),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.35, 6.0)
    ax.set_ylim(0.54, 0.90)
    ax.set_xlabel("Mean Latency per Example (seconds, log scale)\n[Strict same-pipeline AUROC and latency only]", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_ylabel("Held-Out / OOD AUROC", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_title("Cost vs. AUROC (Same-Pipeline Matched Metrics)\n(12-token generation; cap=8 primary vs uncapped appendix)", fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.4, color="#cccccc")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25, color="#dddddd")

    hw_handles = [mpatches.Patch(facecolor=c, edgecolor="#333333", label=hw, lw=0.6) for hw, c in HW_COLORS.items() if any(p.get("hardware") == hw for p in valid.values())]
    method_handles = [
        Line2D([0], [0], marker=MARKERS["probe_primary"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="Deployed Probe (cap=8, Primary)"),
        Line2D([0], [0], marker=MARKERS["probe_appendix"], color="w", markerfacecolor="#777777", markeredgecolor="#222222", markersize=7, label="Deployed Probe (uncapped, Appendix)"),
        Line2D([0], [0], marker=MARKERS["sampling"], color="w", markerfacecolor="#555555", markeredgecolor="#222222", markersize=8, label="Sampling Baseline (k=5, 8-tok)"),
        Line2D([0], [0], linestyle="--", color="#888888", label="Baseline Gen (12-tok, no detector)"),
    ]
    leg1 = ax.legend(handles=hw_handles, title="Hardware Platform", loc="lower right", fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, title="Pipeline", loc="upper right", fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(0.02, 0.012, "Every point pairs AUROC and latency from the same pipeline. K7 RTX 2050 8-tok calibration latency (3.995 s, n=100) omitted as separate point because K7 AUROC is from Kaggle T4.", fontsize=8, color="#555555", style="italic")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[saved] {out_path}")
    plt.close(fig)


def main():
    print("=" * 65)
    print("Item 3: Cost vs AUROC v4 (Strict Same-Pipeline Matched)")
    print("=" * 65)
    points, baseline_lat, baseline_sd, baseline_median = load_points()
    for k, p in points.items():
        auc_s = f"{p['auroc']:.4f}" if p.get("auroc") is not None else "None"
        print(f"  {k:<32} AUROC={auc_s}  lat={p['latency_s']:.3f}s  hw={p.get('hardware')}")
    out_png = FIGURES_DIR / "cost_vs_auroc_v4.png"
    out_json = RESULTS_DIR / "cost_vs_auroc_data_v4.json"
    make_figure(points, baseline_lat, baseline_sd, out_png)
    b_note = f"Mean inflated relative to median ({baseline_median:.3f}s) by transient tail spikes in that 100q run." if baseline_median else None
    out_json.write_text(json.dumps({"baseline_reference_12tok": {"latency_s": baseline_lat, "latency_sd": baseline_sd, "latency_median_s": baseline_median, "note": b_note, "hardware": "RTX 2050"}, "points": points}, indent=2, default=str), encoding="utf-8")
    print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
