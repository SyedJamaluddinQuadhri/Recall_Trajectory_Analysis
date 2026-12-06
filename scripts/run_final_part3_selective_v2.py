"""
run_final_part3_selective_v2.py
Protocol V2: Selective Prediction Analysis on Held-Out Set (N=1,185).
Includes M11, M12, and all M14 variants (m14_full_40k, m14_fold_strict_pca, m14_k3_baseline).
Computes:
- Accurate AURC with trapezoidal integration.
- Coverage grid from 10% to 100% with group-bootstrap 95% CIs for accuracy.
- Paired Delta-AURC against all_confounds, hidden_probe_best_layer, m14_full_40k, random_baseline.
- Strictly marks Balanced Accuracy and ECE as N/A for raw continuous confidence scores.
- By-source breakdown (TriviaQA N=582, PopQA N=603).
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import balanced_accuracy_score

COVERAGE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def build_group_map(groups: np.ndarray):
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_g = len(unique_groups)
    g2idx = [[] for _ in range(n_g)]
    for i, gi in enumerate(inv):
        g2idx[gi].append(i)
    g2idx = [np.array(idx, dtype=np.int64) for idx in g2idx]
    return np.arange(n_g), g2idx

def compute_risk_coverage(y_true: np.ndarray, scores: np.ndarray, n_steps: int = 100):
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
        accuracies = np.append(accuracies, cum_correct[-1] / n)

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aurc = float(trapz_fn(risks, coverages))
    return aurc, list(coverages), list(risks), list(accuracies)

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

def compute_accuracy_at_coverage(y_true: np.ndarray, scores: np.ndarray, coverage: float):
    n = len(y_true)
    k = max(1, int(round(coverage * n)))
    order = np.argsort(scores)
    sub = y_true[order][:k]
    return float(np.mean(sub == 0))

def main():
    root = Path(__file__).resolve().parent.parent

    # Load splits, groups, qa
    with open(root / "evaluation" / "results" / "splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)
    with open(root / "evaluation" / "results" / "group_ids.json", "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups_all = np.array(group_ids_list, dtype=np.int64)

    with open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    held_out_idx = np.array(sp["held_out_indices"])
    y_held = np.array([1 if qa_data[i]["label"] == "confabulated" else 0 for i in held_out_idx])
    g_held = groups_all[held_out_idx]
    s_held = np.array([qa_data[i]["source"] for i in held_out_idx])

    # Load held-out predictions from K3
    k3_held_file = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results" / "heldout_predictions.json"
    with open(k3_held_file, "r", encoding="utf-8") as f:
        held_preds_raw = json.load(f)

    score_dicts = {m: {p["example_idx"]: p["score"] for p in held_preds_raw[m]} for m in held_preds_raw}

    # Add K3 baseline alias
    if "hidden_probe_concat" in score_dicts:
        score_dicts["m14_k3_baseline"] = score_dicts["hidden_probe_concat"]

    # Load K4 held-out predictions
    k4_held_file = root / "evaluation" / "kaggle results" / "K4" / "m14_k4_heldout_predictions.json"
    if k4_held_file.exists():
        with open(k4_held_file, "r", encoding="utf-8") as f:
            k4_held = json.load(f)
        for k in ["m14_full_40k", "m14_fold_strict_pca"]:
            if k in k4_held:
                score_dicts[k] = {p["example_idx"]: p["score"] for p in k4_held[k]}
        print(f"Loaded K4 heldout models: {list(k4_held.keys())}")

    # Add Random Baseline (seed 42)
    rng = np.random.RandomState(42)
    score_dicts["random_baseline"] = {idx: rng.uniform(0, 1) for idx in held_out_idx}

    # Check alignment
    for m in score_dicts:
        assert len(score_dicts[m]) == len(held_out_idx), f"Mismatch in count for {m}"

    # Prepare numpy score arrays
    scores_by_model = {m: np.array([score_dicts[m][i] for i in held_out_idx]) for m in score_dicts}

    # Models to analyze in order
    model_order = [
        "random_baseline",
        "raw_max_prob",
        "raw_entropy",
        "raw_mean_logprob",
        "final_layer_only",
        "all_confounds",
        "rta_6feat",
        "rta_128feat",
        "confounds_plus_rta6",
        "confounds_plus_rta128",
        "hidden_probe_best_layer",
        "m14_k3_baseline",
        "m14_full_40k",
        "m14_fold_strict_pca"
    ]
    model_order = [m for m in model_order if m in scores_by_model]

    print("\n" + "=" * 90)
    print("COMPUTING SELECTIVE PREDICTION METRICS (HELD-OUT N=1,185, B=2000)")
    print("=" * 90)

    u_idx, g2idx = build_group_map(g_held)
    n_u = len(u_idx)
    B = 2000

    results = {
        "metadata": {
            "dataset": "Held-Out Set (N=1,185: TriviaQA N=582, PopQA N=603)",
            "coverage_levels": COVERAGE_LEVELS,
            "n_bootstraps": B,
            "reference_baselines": ["all_confounds", "hidden_probe_best_layer", "m14_full_40k", "random_baseline"]
        },
        "models": {},
        "comparisons": {}
    }

    # 1. Point metrics and bootstrap CIs for each model
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))

    for mid in model_order:
        sc = scores_by_model[mid]
        aurc_pt, covs, risks, accs = compute_risk_coverage(y_held, sc)

        # Accuracies at the standard grid
        acc_at_cov_pt = {c: compute_accuracy_at_coverage(y_held, sc, c) for c in COVERAGE_LEVELS}

        # Bootstrap for AURC and Acc@Cov
        rng_b = np.random.RandomState(42)
        boot_aurcs = []
        boot_acc_cov = {c: [] for c in COVERAGE_LEVELS}

        for _ in range(B):
            sg = rng_b.choice(u_idx, n_u, replace=True)
            idx = np.concatenate([g2idx[g] for g in sg])
            y_b = y_held[idx]
            sc_b = sc[idx]

            aurc_b, accs_b = compute_risk_coverage_fast(y_b, sc_b)
            boot_aurcs.append(aurc_b)
            for c in COVERAGE_LEVELS:
                boot_acc_cov[c].append(accs_b[c])

        aurc_lo = float(np.percentile(boot_aurcs, 2.5))
        aurc_hi = float(np.percentile(boot_aurcs, 97.5))

        acc_ci = {}
        for c in COVERAGE_LEVELS:
            lo = float(np.percentile(boot_acc_cov[c], 2.5))
            hi = float(np.percentile(boot_acc_cov[c], 97.5))
            acc_ci[f"cov_{int(c*100)}%"] = {
                "accuracy": acc_at_cov_pt[c],
                "ci_95": [lo, hi],
                "display": f"{acc_at_cov_pt[c]*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%]"
            }

        # Source breakdown
        by_source = {}
        for src in ["triviaqa", "popqa"]:
            mask = (s_held == src)
            y_src = y_held[mask]
            sc_src = sc[mask]
            src_aurc, _, _, _ = compute_risk_coverage(y_src, sc_src)
            src_acc_20 = compute_accuracy_at_coverage(y_src, sc_src, 0.2)
            src_acc_100 = compute_accuracy_at_coverage(y_src, sc_src, 1.0)
            by_source[src] = {
                "n": int(np.sum(mask)),
                "aurc": float(src_aurc),
                "acc_at_20%": float(src_acc_20),
                "acc_at_100%": float(src_acc_100)
            }

        is_raw = mid in ["raw_max_prob", "raw_entropy", "raw_mean_logprob"]
        results["models"][mid] = {
            "is_raw_baseline": is_raw,
            "aurc": float(aurc_pt),
            "aurc_ci_95": [aurc_lo, aurc_hi],
            "balanced_accuracy": "N/A" if is_raw else None, # populated from report if needed
            "ece": "N/A" if is_raw else None,
            "accuracy_across_coverage": acc_ci,
            "by_source": by_source
        }

        print(f"[{mid:<22}] AURC: {aurc_pt:.4f} [{aurc_lo:.4f}, {aurc_hi:.4f}] | "
              f"Acc@20%: {acc_ci['cov_20%']['display']} | Acc@100%: {acc_ci['cov_100%']['display']}")

    # 2. Paired Delta-AURC Comparisons (B=2000)
    # Advantage = AURC(baseline) - AURC(model). Positive = model has lower risk (better).
    comparisons_to_run = [
        ("rta_128feat", "all_confounds"),
        ("rta_128feat", "hidden_probe_best_layer"),
        ("rta_128feat", "m14_full_40k"),
        ("rta_128feat", "m14_fold_strict_pca"),
        ("rta_6feat", "all_confounds"),
        ("confounds_plus_rta128", "all_confounds"),
        ("confounds_plus_rta6", "all_confounds"),
        ("m14_full_40k", "all_confounds"),
        ("m14_fold_strict_pca", "all_confounds"),
        ("rta_128feat", "random_baseline")
    ]

    print("\n--- Paired Delta-AURC Advantages (AURC_baseline - AURC_model) ---")
    for model_m, base_m in comparisons_to_run:
        if model_m not in scores_by_model or base_m not in scores_by_model:
            continue

        sc_m = scores_by_model[model_m]
        sc_b = scores_by_model[base_m]

        aurc_m_pt, _, _, _ = compute_risk_coverage(y_held, sc_m)
        aurc_b_pt, _, _, _ = compute_risk_coverage(y_held, sc_b)
        delta_pt = aurc_b_pt - aurc_m_pt

        rng_d = np.random.RandomState(42)
        boot_deltas = []
        for _ in range(B):
            sg = rng_d.choice(u_idx, n_u, replace=True)
            idx = np.concatenate([g2idx[g] for g in sg])
            y_b = y_held[idx]
            a_m, _ = compute_risk_coverage_fast(y_b, sc_m[idx], coverage_levels=[])
            a_b, _ = compute_risk_coverage_fast(y_b, sc_b[idx], coverage_levels=[])
            boot_deltas.append(a_b - a_m)

        d_lo = float(np.percentile(boot_deltas, 2.5))
        d_hi = float(np.percentile(boot_deltas, 97.5))
        excl_zero = bool(d_lo > 0 or d_hi < 0)

        if d_lo > 0:
            verdict = "statistically detectable positive advantage"
        elif d_hi < 0:
            verdict = "statistically detectable underperformance / disadvantage"
        else:
            verdict = "not statistically distinguishable"

        comp_key = f"{model_m}__vs__{base_m}"
        results["comparisons"][comp_key] = {
            "model": model_m,
            "baseline": base_m,
            "delta_aurc": float(delta_pt),
            "delta_ci_95": [d_lo, d_hi],
            "excludes_zero": excl_zero,
            "verdict": verdict,
            "display": f"{delta_pt:+.5f} [{d_lo:+.5f}, {d_hi:+.5f}] ({verdict})"
        }
        print(f"  {model_m:<22} vs {base_m:<22}: Delta={results['comparisons'][comp_key]['display']}")

    out_file = root / "evaluation" / "results" / "part3_selective_prediction_v2.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved Part 3 Selective Prediction results to: {out_file}")

if __name__ == "__main__":
    main()
