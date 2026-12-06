"""
run_final_part3_selective_v3.py
Protocol V3: Selective Prediction & Abstention Analysis on Held-Out Set (N=1,185).
Uses final models:
- rta_128feat (K6a)
- rta_6feat (K6a)
- final_layer_only (K6a)
- confounds_plus_rta6 (K6b)
- confounds_plus_rta128 (K6b)
- m14_full_40k (K5b)
- m14_fold_strict_pca (K5)
- m13_layer31 (K5)
- all_confounds (M10)
- raw_max_prob (M3)
- random_baseline

Outputs results to evaluation/results/part3_selective_prediction_v3.json.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

COVERAGE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
B = 2000
SEED = 42

def compute_risk_coverage_fast(y_true: np.ndarray, scores: np.ndarray, n_steps: int = 100, coverage_levels=COVERAGE_LEVELS):
    n = len(y_true)
    order = np.argsort(scores)
    y_sorted = y_true[order]
    step = max(1, n // n_steps)
    cum_correct = np.cumsum(y_sorted == 0)
    ks = np.arange(step, n + 1, step)
    coverages = ks / n
    accuracies = cum_correct[ks - 1] / ks
    risks = 1.0 - accuracies
    if coverages[-1] < 1.0:
        coverages = np.append(coverages, 1.0)
        risks = np.append(risks, 1.0 - cum_correct[-1] / n)

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aurc = float(trapz_fn(risks, coverages))
    
    acc_at_cov = {}
    for c in coverage_levels:
        k_c = max(1, min(n, int(round(c * n))))
        acc_at_cov[c] = float(cum_correct[k_c - 1] / k_c)
        
    return aurc, acc_at_cov

def format_verdict(ci_lo: float, ci_hi: float) -> str:
    if ci_lo > 0:
        return "statistically detectable positive advantage"
    elif ci_hi < 0:
        return "statistically detectable negative disadvantage"
    else:
        return "not statistically distinguishable"

def main():
    root = Path(__file__).resolve().parent.parent
    base_kag = root / "evaluation" / "kaggle results"
    results_dir = root / "evaluation" / "results"

    splits = json.load(open(results_dir / "splits.json", "r", encoding="utf-8"))
    qa_data = json.load(open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8"))
    group_data = json.load(open(results_dir / "group_ids.json", "r", encoding="utf-8"))
    raw_groups = group_data["group_ids"] if isinstance(group_data, dict) and "group_ids" in group_data else group_data

    held_indices = np.array(sorted(splits["held_out_indices"]), dtype=np.int64)
    y_held = np.array([1 if qa_data[i]["label"] == "confabulated" else 0 for i in held_indices], dtype=np.int32)
    src_held = np.array([qa_data[i]["source"] for i in held_indices])
    grp_held = np.array([raw_groups[i] for i in held_indices], dtype=np.int64)

    # Load held-out predictions for models
    k6a = json.load(open(base_kag / "K6_part1" / "k6a_mlp_part1_results.json", "r", encoding="utf-8"))
    k6b = json.load(open(base_kag / "K6_part2" / "k6b_mlp_part2_results.json", "r", encoding="utf-8"))
    k5b_held = json.load(open(base_kag / "K5b" / "k5b_heldout_predictions.json", "r", encoding="utf-8"))
    k5_held = json.load(open(base_kag / "K5" / "k5_heldout_predictions.json", "r", encoding="utf-8"))
    k3_held = json.load(open(base_kag / "K3_analysis" / "K3_analysis" / "results" / "heldout_predictions.json", "r", encoding="utf-8"))

    model_scores = {}
    model_scores["rta_128feat"] = np.array([p["score"] for p in sorted(k6a["rta_128feat"]["heldout_predictions"], key=lambda x: x["idx"])], dtype=np.float64)
    model_scores["rta_6feat"] = np.array([p["score"] for p in sorted(k6a["rta_6feat"]["heldout_predictions"], key=lambda x: x["idx"])], dtype=np.float64)
    model_scores["final_layer_only"] = np.array([p["score"] for p in sorted(k6a["final_layer_only"]["heldout_predictions"], key=lambda x: x["idx"])], dtype=np.float64)
    model_scores["confounds_plus_rta6"] = np.array([p["score"] for p in sorted(k6b["confounds_plus_rta6"]["heldout_predictions"], key=lambda x: x["idx"])], dtype=np.float64)
    model_scores["confounds_plus_rta128"] = np.array([p["score"] for p in sorted(k6b["confounds_plus_rta128"]["heldout_predictions"], key=lambda x: x["idx"])], dtype=np.float64)

    k5b_m14_map = {p["example_idx"]: p["score"] for p in k5b_held["m14_full_40k"]}
    model_scores["m14_full_40k"] = np.array([k5b_m14_map[i] for i in held_indices], dtype=np.float64)

    k5_pca_map = {p["example_idx"]: p["score"] for p in k5_held["m14_fold_strict_pca"]}
    model_scores["m14_fold_strict_pca"] = np.array([k5_pca_map[i] for i in held_indices], dtype=np.float64)

    k5_l31_map = {p["example_idx"]: p["score"] for p in k5_held["m13_layer31"]}
    model_scores["m13_layer31"] = np.array([k5_l31_map[i] for i in held_indices], dtype=np.float64)

    k3_conf_map = {p["example_idx"]: p["score"] for p in k3_held["all_confounds"]}
    model_scores["all_confounds"] = np.array([k3_conf_map[i] for i in held_indices], dtype=np.float64)

    k3_raw_map = {p["example_idx"]: p["score"] for p in k3_held["raw_max_prob"]}
    # raw_max_prob: lower prob = higher confabulation risk, so score is (1 - max_prob)
    model_scores["raw_max_prob"] = np.array([k3_raw_map[i] for i in held_indices], dtype=np.float64)

    rng_rand = np.random.RandomState(42)
    model_scores["random_baseline"] = rng_rand.uniform(0, 1, size=len(held_indices))

    # Precompute bootstrap indices on held-out set
    unique_groups = np.unique(grp_held)
    g2idx = {g: np.where(grp_held == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)

    rng = np.random.RandomState(SEED)
    boot_resamples = []
    for _ in range(B):
        sg = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        boot_resamples.append(idx)

    # Compute AURC & Accuracies for each model
    results = {"models": {}, "comparisons": {}}

    print("Computing Selective Prediction Metrics on Held-Out Set (N=1,185)...")
    for mid, scores in model_scores.items():
        pt_aurc, pt_acc = compute_risk_coverage_fast(y_held, scores)

        boot_aurcs = []
        boot_accs = {c: [] for c in COVERAGE_LEVELS}

        for idx in boot_resamples:
            y_samp = y_held[idx]
            s_samp = scores[idx]
            b_aurc, b_acc = compute_risk_coverage_fast(y_samp, s_samp)
            boot_aurcs.append(b_aurc)
            for c in COVERAGE_LEVELS:
                boot_accs[c].append(b_acc[c])

        aurc_lo = float(np.percentile(boot_aurcs, 2.5))
        aurc_hi = float(np.percentile(boot_aurcs, 97.5))

        acc_summary = {}
        for c in COVERAGE_LEVELS:
            c_lo = float(np.percentile(boot_accs[c], 2.5))
            c_hi = float(np.percentile(boot_accs[c], 97.5))
            acc_summary[f"cov_{int(c*100)}%"] = {
                "coverage": c,
                "accuracy": pt_acc[c],
                "ci_95": [c_lo, c_hi],
                "display": f"{pt_acc[c]*100:.1f}% [{c_lo*100:.1f}%, {c_hi*100:.1f}%]"
            }

        results["models"][mid] = {
            "model_id": mid,
            "aurc": pt_aurc,
            "aurc_ci_95": [aurc_lo, aurc_hi],
            "accuracy_across_coverage": acc_summary
        }
        print(f"  {mid:<25} | AURC: {pt_aurc:.4f} [{aurc_lo:.4f}, {aurc_hi:.4f}] | Acc@20%: {acc_summary['cov_20%']['display']}")

    # Compute Paired Delta-AURC
    # Delta = Baseline AURC - Model AURC (higher positive Delta = model has lower risk = advantage)
    comparisons_list = [
        ("rta_128feat", "raw_max_prob", "RTA 128 vs Raw Max Prob"),
        ("rta_128feat", "all_confounds", "RTA 128 vs All Confounds"),
        ("rta_128feat", "m14_fold_strict_pca", "RTA 128 vs M14 Strict PCA"),
        ("rta_128feat", "m14_full_40k", "RTA 128 vs M14 Full 40k"),
        ("rta_6feat", "raw_max_prob", "RTA 6 vs Raw Max Prob"),
        ("rta_6feat", "all_confounds", "RTA 6 vs All Confounds"),
        ("confounds_plus_rta128", "all_confounds", "Confounds+RTA128 vs All Confounds"),
        ("confounds_plus_rta6", "all_confounds", "Confounds+RTA6 vs All Confounds"),
        ("m14_full_40k", "raw_max_prob", "M14 Full 40k vs Raw Max Prob"),
        ("m14_fold_strict_pca", "raw_max_prob", "M14 Strict PCA vs Raw Max Prob"),
    ]

    print("\nComputing Paired Delta-AURC against baselines...")
    for (m_name, base_name, desc) in comparisons_list:
        s_m = model_scores[m_name]
        s_b = model_scores[base_name]

        pt_aurc_m, _ = compute_risk_coverage_fast(y_held, s_m)
        pt_aurc_b, _ = compute_risk_coverage_fast(y_held, s_b)
        delta_pt = pt_aurc_b - pt_aurc_m

        boot_deltas = []
        for idx in boot_resamples:
            y_samp = y_held[idx]
            b_m, _ = compute_risk_coverage_fast(y_samp, s_m[idx])
            b_b, _ = compute_risk_coverage_fast(y_samp, s_b[idx])
            boot_deltas.append(b_b - b_m)

        d_lo = float(np.percentile(boot_deltas, 2.5))
        d_hi = float(np.percentile(boot_deltas, 97.5))
        verdict = format_verdict(d_lo, d_hi)

        results["comparisons"][f"{m_name}__vs__{base_name}"] = {
            "model": m_name,
            "baseline": base_name,
            "description": desc,
            "delta_aurc": delta_pt,
            "delta_ci_95": [d_lo, d_hi],
            "verdict": verdict,
            "display": f"{delta_pt:+.5f} [{d_lo:+.5f}, {d_hi:+.5f}] ({verdict})"
        }
        print(f"  {m_name} vs {base_name}: Delta = {delta_pt:+.5f} [{d_lo:+.5f}, {d_hi:+.5f}] ({verdict})")

    out_file = results_dir / "part3_selective_prediction_v3.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved Part 3 Selective Prediction results to {out_file}")

if __name__ == "__main__":
    main()
