"""
plot_cost_vs_auroc_v2.py — Task 3: Rebuild cost figure with only measured latencies.

Changes vs v1 (plot_cost_vs_auroc.py):
  1. Remove unmeasured points:
       - m14_full_40k_T4  (latency 0.068 s — estimated from K1 log, not measured)
       - m14_full_40k_RTX_tf  (latency 0.238 s — derived as 3.5× the 0.068 estimate)
       - phi2_baseline AUROC=0.5 — Phi-2 has no detector; 0.5 is assumption, not measured
  2. Draw baseline generation latency as a vertical reference line (not a point)
     using the measured baseline latency from latency_summary_v1.json.
  3. Label hardware explicitly for every plotted point.
  4. Use corrected Variant B AUROC from reproduce_auroc_v2.json if present,
     else fall back to v1.

Outputs:
  evaluation/figures/cost_vs_auroc_v2.png
  evaluation/results/cost_vs_auroc_data_v2.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR  = PROJECT_ROOT / "evaluation" / "results"
FIGURES_DIR  = PROJECT_ROOT / "evaluation" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HW_COLORS = {
    "RTX 2050": "#1f77b4",
    "Kaggle T4": "#ff7f0e",
    "CPU":       "#2ca02c",
}
MARKERS = {
    "probe":    "o",
    "rta":      "s",
    "sampling": "^",
}


def load_points():
    points = {}

    # --- Step 2 latency (measured) ---
    lat_path = RESULTS_DIR / "latency_summary_v1.json"
    baseline_lat = None
    baseline_sd = None
    if lat_path.exists():
        lat_data = json.loads(lat_path.read_bytes())
        for m in lat_data.get("modes", []):
            mode = m["mode"]
            lat = float(m["latency_mean_s"])
            sd  = float(m["latency_sd_s"])
            if mode == "baseline":
                baseline_lat = lat
                baseline_sd  = sd
            elif mode == "detector":
                # fresh-gen + probe: measured
                points["probe_freshgen_RTX"] = {
                    "label": "RTA Probe\n(Fresh-Gen, n=1185)",
                    "category": "probe",
                    "latency_s":  lat,
                    "latency_sd": sd,
                    "hardware": "RTX 2050",
                    "note": "Greedy 8-token gen + single probe forward pass, n=100 measured",
                    "xytext": (12, -32),
                }
            elif mode == "rta":
                points["full_rta_path_RTX"] = {
                    "label": "Full RTA Path\n(Lens + 128-feat MLP)",
                    "category": "rta",
                    "latency_s":  lat,
                    "latency_sd": sd,
                    "hardware": "RTX 2050",
                    "note": "Full trajectory extraction + Tuned Lens + MLP latency n=100 measured; AUROC from K6 union (TF)",
                    "xytext": (12, 10),
                }
    else:
        print("[skip] latency_summary_v1.json not found")

    # Populate full_rta_path AUROC from K6 metrics if available
    metrics_path = RESULTS_DIR / "all_models_fold_and_rank_norm_metrics_v3.json"
    if not metrics_path.exists():
        metrics_path = RESULTS_DIR / "metrics_summary_v3.json"
    if metrics_path.exists() and "full_rta_path_RTX" in points:
        mdata = json.loads(metrics_path.read_bytes())
        models_dict = mdata.get("models", mdata)
        if "rta_128feat__K6_union" in models_dict:
            m128 = models_dict["rta_128feat__K6_union"]
            points["full_rta_path_RTX"]["auroc"] = float(m128["heldout_auroc"])
            points["full_rta_path_RTX"]["auroc_ci_lo"] = float(m128["heldout_ci_95"][0])
            points["full_rta_path_RTX"]["auroc_ci_hi"] = float(m128["heldout_ci_95"][1])

    # --- Step 3B: Variant B AUROC (corrected) ---
    v2_path = RESULTS_DIR / "reproduce_auroc_v2.json"
    v1_path = RESULTS_DIR / "reproduce_auroc_v1.json"
    auroc_b = ci_lo_b = ci_hi_b = None
    auroc_source = None
    for path, label in [(v2_path, "v2"), (v1_path, "v1")]:
        if path.exists():
            data = json.loads(path.read_bytes())
            vb = data.get("variant_b_fresh_generation", {})
            if vb and vb.get("auroc") is not None:
                auroc_b   = float(vb["auroc"])
                ci_lo_b   = float(vb["auroc_ci_lo"])
                ci_hi_b   = float(vb["auroc_ci_hi"])
                auroc_source = label
                break

    if auroc_b is not None and "probe_freshgen_RTX" in points:
        points["probe_freshgen_RTX"]["auroc"]       = auroc_b
        points["probe_freshgen_RTX"]["auroc_ci_lo"] = ci_lo_b
        points["probe_freshgen_RTX"]["auroc_ci_hi"] = ci_hi_b
        points["probe_freshgen_RTX"]["auroc_source"] = auroc_source
        print(f"Variant B AUROC ({auroc_source}): {auroc_b:.4f} [{ci_lo_b:.4f}, {ci_hi_b:.4f}]")

    # --- K7: Sampling baseline (Kaggle T4, measured) ---
    k7_path = PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_results.json"
    if k7_path.exists():
        k7 = json.loads(k7_path.read_bytes())
        points["sampling_T4"] = {
            "label": "Sampling Baseline\n(5 samples, n=1185)",
            "category": "sampling",
            "auroc":       float(k7["auroc_cluster_entropy"]),
            "auroc_ci_lo": float(k7["auroc_ci_lo"]),
            "auroc_ci_hi": float(k7["auroc_ci_hi"]),
            "latency_s":   float(k7["mean_latency_s"]),
            "latency_sd":  float(k7["sd_latency_s"]),
            "hardware": "Kaggle T4",
            "note": "Cluster entropy, k=5, T=0.8, Kaggle T4; n=1185 measured",
            "xytext": (-135, 22),
        }
        print(f"K7 T4: AUROC={k7['auroc_cluster_entropy']:.4f}, lat={k7['mean_latency_s']:.2f}s")

    # --- K7 RTX 2050 local sampling latency (measured; prefer 100-query k7_sensitivity.json) ---
    k7_sens = RESULTS_DIR / "k7_sensitivity.json"
    k7_rtx = RESULTS_DIR / "k7_rtx2050_latency.json"
    kr = None
    if k7_sens.exists():
        ks = json.loads(k7_sens.read_bytes())
        if ks.get("k7_latency_100q"):
            kr = ks["k7_latency_100q"]
    if kr is None and k7_rtx.exists():
        kr = json.loads(k7_rtx.read_bytes())
    if kr is not None:
        # Use Kaggle T4 AUROC (best available; local measurement is for latency only)
        kaggle_auroc = k7["auroc_cluster_entropy"] if k7_path.exists() else None
        kaggle_ci_lo = k7["auroc_ci_lo"] if k7_path.exists() else None
        kaggle_ci_hi = k7["auroc_ci_hi"] if k7_path.exists() else None
        points["sampling_RTX"] = {
            "label": f"Sampling Baseline\n(5 samples, n={kr['n_examples']})",
            "category": "sampling",
            "auroc":       float(kaggle_auroc) if kaggle_auroc is not None else None,
            "auroc_ci_lo": float(kaggle_ci_lo) if kaggle_ci_lo is not None else None,
            "auroc_ci_hi": float(kaggle_ci_hi) if kaggle_ci_hi is not None else None,
            "latency_s":   float(kr["latency_per_example_s"]),
            "latency_sd":  float(kr["latency_sd"]),
            "hardware": "RTX 2050",
            "note": f"Latency measured locally (n={kr['n_examples']}); AUROC from Kaggle T4 run",
            "xytext": (-10, -48),
        }
        print(f"K7 RTX: lat={kr['latency_per_example_s']:.2f}s (n={kr['n_examples']})")

    # --- OOD SciQ RTX 2050 (primary) — no AUROC on cost figure directly ---
    ood_path = RESULTS_DIR / "ood_sciq_v1.json"
    if ood_path.exists():
        ood = json.loads(ood_path.read_bytes())
        # Include on figure: probe latency on SciQ
        points["probe_sciq_RTX"] = {
            "label": "RTA Probe – SciQ OOD\n(Primary, n=1000)",
            "category": "probe",
            "auroc":       float(ood["auroc"]),
            "auroc_ci_lo": float(ood["auroc_ci_lo"]),
            "auroc_ci_hi": float(ood["auroc_ci_hi"]),
            "latency_s":   float(ood["mean_latency_s"]),
            "latency_sd":  float(ood["sd_latency_s"]),
            "hardware": "RTX 2050",
            "note": "SciQ OOD, RTX 2050 (primary local run), n=1000",
            "xytext": (12, 10),
        }
        print(f"OOD RTX: AUROC={ood['auroc']:.4f}, lat={ood['mean_latency_s']:.2f}s")

    return points, baseline_lat, baseline_sd


def make_figure(points, baseline_lat, baseline_sd, out_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

    # Filter to plottable points (have AUROC and latency)
    valid = {
        k: p for k, p in points.items()
        if p.get("auroc") is not None and p.get("latency_s") is not None
    }

    # --- Baseline generation reference line ---
    if baseline_lat is not None:
        ax.axvline(
            baseline_lat,
            color="#888888", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1,
        )
        ax.text(
            baseline_lat * 1.04, 0.56,
            f"Baseline gen: {baseline_lat:.3f} s\n(no detector, RTX 2050, n=100 measured)",
            color="#555555", fontsize=8.5, style="italic", va="bottom",
        )

    # --- Plot points ---
    for key, p in valid.items():
        auroc = p["auroc"]
        lat   = p["latency_s"]
        hw    = p.get("hardware", "unknown")
        cat   = p.get("category", "probe")
        color  = HW_COLORS.get(hw, "#333333")
        marker = MARKERS.get(cat, "o")

        yerr_lo = max(0, auroc - p["auroc_ci_lo"]) if p.get("auroc_ci_lo") is not None else 0
        yerr_hi = max(0, p["auroc_ci_hi"] - auroc)  if p.get("auroc_ci_hi") is not None else 0
        xerr    = p["latency_sd"] if (p.get("latency_sd") and p["latency_sd"] > 0) else None

        ax.errorbar(
            lat, auroc,
            yerr=[[yerr_lo], [yerr_hi]],
            xerr=[[xerr], [xerr]] if xerr is not None else None,
            fmt=marker,
            color=color, ecolor=color,
            elinewidth=1.3, capsize=4, capthick=1.3,
            markersize=9, markeredgewidth=1.2,
            markeredgecolor="#222222",
            alpha=0.92, zorder=4,
        )

        # Hardware label suffix in annotation
        hw_suffix = f"\n[{hw}]"
        xytext = p.get("xytext", (8, 4))
        ax.annotate(
            p["label"] + hw_suffix,
            xy=(lat, auroc),
            xytext=xytext,
            textcoords="offset points",
            fontsize=8,
            fontweight="medium",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9, lw=0.6),
            zorder=5,
        )

    # --- Axes ---
    ax.set_xscale("log")
    ax.set_xlim(0.3, 12.0)
    ax.set_ylim(0.55, 0.90)
    ax.set_xlabel("Mean Latency per Example (seconds, log scale)\n"
                  "[All latencies measured; baseline generation shown as reference line]",
                  fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_ylabel("Held-Out AUROC", fontsize=10.5, fontweight="semibold", labelpad=8)
    ax.set_title(
        "Cost vs. AUROC: Measured Latencies Only\n"
        "(Unmeasured 0.068 s and 0.238 s points removed; AUROC 0.5 baseline replaced by reference line)",
        fontsize=12, fontweight="bold", pad=10,
    )

    # --- Grid ---
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.4, color="#cccccc")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25, color="#dddddd")

    # --- Legends ---
    hw_handles = [
        mpatches.Patch(facecolor=c, edgecolor="#333333", label=hw, lw=0.6)
        for hw, c in HW_COLORS.items() if any(p.get("hardware") == hw for p in valid.values())
    ]
    method_handles = [
        Line2D([0], [0], marker=MARKERS["probe"], color="w", markerfacecolor="#555555",
               markeredgecolor="#222222", markersize=8, label="Linear Probe (Single Pass)"),
        Line2D([0], [0], marker=MARKERS["rta"], color="w", markerfacecolor="#555555",
               markeredgecolor="#222222", markersize=8, label="Full RTA Trajectory + MLP"),
        Line2D([0], [0], marker=MARKERS["sampling"], color="w", markerfacecolor="#555555",
               markeredgecolor="#222222", markersize=8, label="Sampling Baseline (5 samples)"),
        Line2D([0], [0], linestyle="--", color="#888888", label="Baseline Gen (no detector)"),
    ]
    leg1 = ax.legend(handles=hw_handles, title="Hardware Platform",
                     loc="lower right", fontsize=8.5, title_fontsize=9,
                     framealpha=0.92, edgecolor="#cccccc")
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, title="Method", loc="upper right",
              fontsize=8.5, title_fontsize=9, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(
        0.02, 0.012,
        "Error bars: 95% bootstrap CI (AUROC), ±1 SD (latency). "
        "All latency values measured; no extrapolated points included. "
        "Hardware labeled on every point.",
        fontsize=8, color="#555555", style="italic",
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[saved] {out_path}")
    plt.close(fig)


def main():
    print("=" * 65)
    print("Task 3: Rebuild cost figure (measured latencies only)")
    print("=" * 65)

    points, baseline_lat, baseline_sd = load_points()

    print("\nPoints to plot:")
    for k, p in points.items():
        auroc_s = f"{p['auroc']:.4f}" if p.get("auroc") else "None"
        lat_s   = f"{p['latency_s']:.3f}s" if p.get("latency_s") else "None"
        print(f"  {k:<30} AUROC={auroc_s}  lat={lat_s}  hw={p.get('hardware')}")

    out_png  = FIGURES_DIR / "cost_vs_auroc_v2.png"
    out_json = RESULTS_DIR / "cost_vs_auroc_data_v2.json"

    make_figure(points, baseline_lat, baseline_sd, out_png)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=2, default=str)
    print(f"[saved] {out_json}")
    print("=" * 65)


if __name__ == "__main__":
    main()
