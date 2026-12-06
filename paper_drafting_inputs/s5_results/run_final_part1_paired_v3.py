"""
run_final_part1_paired_v3.py
Paired comparisons between models in Protocol V3 using final K6 union-grid MLPs,
K5b full-40k probe, and K5 probes:
1. rta_128feat vs m14_full_40k (K5b)
2. rta_128feat vs m13_layer31 (K5)
3. rta_128feat vs m14_fold_strict_pca (K5)
4. rta_128feat vs all_confounds (M10)
5. rta_128feat vs final_layer_only (M7)
6. rta_6feat vs all_confounds (M10)
7. rta_6feat vs final_layer_only (M7)
8. rta_128feat vs rta_6feat (M1)
9. confounds_plus_rta6 vs all_confounds (M10)
10. confounds_plus_rta128 vs all_confounds (M10)
11. first_difference vs raw

Outputs to evaluation/results/part1_paired_comparisons_v3.json.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from scipy.stats import rankdata, t
from typing import Dict, List, Tuple
from collections import defaultdict

def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def rank_normalize_by_fold(example_indices, scores, example_to_fold):
    rank_scores = np.zeros(len(scores), dtype=np.float64)
    for f in range(5):
        fold_mask = np.array([example_to_fold[idx] == f for idx in example_indices])
        if not np.any(fold_mask):
            continue
        f_scores = scores[fold_mask]
        n_f = len(f_scores)
        ranks = (rankdata(f_scores) - 1.0) / (n_f - 1.0)
        rank_scores[fold_mask] = ranks
    return rank_scores

def bootstrap_paired_diff(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
                          groups: np.ndarray, B: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    unique_groups = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in unique_groups}

    delta_pt = fast_auc(y_true, scores_a) - fast_auc(y_true, scores_b)
    boot_deltas = []
    for _ in range(B):
        sg = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        y_samp = y_true[idx]
        if len(np.unique(y_samp)) < 2:
            continue
        d_b = fast_auc(y_samp, scores_a[idx]) - fast_auc(y_samp, scores_b[idx])
        boot_deltas.append(d_b)

    ci_lo = float(np.percentile(boot_deltas, 2.5))
    ci_hi = float(np.percentile(boot_deltas, 97.5))
    return float(delta_pt), ci_lo, ci_hi

def format_verdict(ci_lo: float, ci_hi: float) -> str:
    if ci_lo > 0:
        return "statistically detectable positive advantage"
    elif ci_hi < 0:
        return "statistically detectable negative disadvantage"
    else:
        return "not statistically distinguishable"

def compute_paired_comparison(model_a_name: str, model_b_name: str,
                              dev_preds_a: Dict[int, float], dev_preds_b: Dict[int, float],
                              held_preds_a: Dict[int, float], held_preds_b: Dict[int, float],
                              qa_metadata: Dict[int, Dict], dev_folds: List[Dict],
                              held_out_indices: List[int]) -> Dict:
    
    example_to_fold = {}
    for fold_id, fold_data in enumerate(dev_folds):
        for idx in fold_data["test_indices"]:
            example_to_fold[idx] = fold_id

    dev_indices = np.array(list(example_to_fold.keys()), dtype=np.int64)
    held_indices = np.array(held_out_indices, dtype=np.int64)

    y_dev = np.array([qa_metadata[i]["label"] for i in dev_indices], dtype=np.int32)
    src_dev = np.array([qa_metadata[i]["source"] for i in dev_indices])
    grp_dev = np.array([qa_metadata[i]["group_id"] for i in dev_indices], dtype=np.int64)

    s_a_dev_raw = np.array([dev_preds_a[i] for i in dev_indices], dtype=np.float64)
    s_b_dev_raw = np.array([dev_preds_b[i] for i in dev_indices], dtype=np.float64)

    s_a_dev_rank = rank_normalize_by_fold(dev_indices, s_a_dev_raw, example_to_fold)
    s_b_dev_rank = rank_normalize_by_fold(dev_indices, s_b_dev_raw, example_to_fold)

    y_held = np.array([qa_metadata[i]["label"] for i in held_indices], dtype=np.int32)
    src_held = np.array([qa_metadata[i]["source"] for i in held_indices])
    grp_held = np.array([qa_metadata[i]["group_id"] for i in held_indices], dtype=np.int64)

    s_a_held = np.array([held_preds_a[i] for i in held_indices], dtype=np.float64)
    s_b_held = np.array([held_preds_b[i] for i in held_indices], dtype=np.float64)

    subsets = ["pooled", "triviaqa", "popqa"]
    res = {"model_a": model_a_name, "model_b": model_b_name, "dev": {}, "held_out": {}}

    for sub in subsets:
        if sub == "pooled":
            mask_dev = np.ones(len(dev_indices), dtype=bool)
            mask_held = np.ones(len(held_indices), dtype=bool)
        else:
            mask_dev = (src_dev == sub)
            mask_held = (src_held == sub)

        # Dev Fold-Level Paired Differences
        fold_deltas = []
        fold_auc_a = []
        fold_auc_b = []
        for f in range(5):
            f_mask = mask_dev & np.array([example_to_fold[idx] == f for idx in dev_indices])
            if np.sum(f_mask) > 10 and len(np.unique(y_dev[f_mask])) > 1:
                auc_a_f = fast_auc(y_dev[f_mask], s_a_dev_raw[f_mask])
                auc_b_f = fast_auc(y_dev[f_mask], s_b_dev_raw[f_mask])
                fold_auc_a.append(auc_a_f)
                fold_auc_b.append(auc_b_f)
                fold_deltas.append(auc_a_f - auc_b_f)

        mean_delta_f = float(np.mean(fold_deltas))
        std_delta_f = float(np.std(fold_deltas, ddof=1))
        # 95% t-interval across 5 folds (df=4)
        t_crit = float(t.ppf(0.975, df=4))
        ci_lo_t = mean_delta_f - t_crit * (std_delta_f / np.sqrt(5))
        ci_hi_t = mean_delta_f + t_crit * (std_delta_f / np.sqrt(5))

        # Rank-norm pooled group bootstrap on dev
        rn_pt, rn_lo, rn_hi = bootstrap_paired_diff(y_dev[mask_dev], s_a_dev_rank[mask_dev], s_b_dev_rank[mask_dev], grp_dev[mask_dev])

        res["dev"][sub] = {
            "n": int(np.sum(mask_dev)),
            "fold_auc_a": fold_auc_a,
            "fold_auc_b": fold_auc_b,
            "fold_deltas": fold_deltas,
            "mean_fold_delta": mean_delta_f,
            "std_fold_delta": std_delta_f,
            "fold_delta_95_t_ci": [ci_lo_t, ci_hi_t],
            "rank_norm_pooled_delta": rn_pt,
            "rank_norm_pooled_95_ci": [rn_lo, rn_hi],
            "verdict": format_verdict(rn_lo, rn_hi)
        }

        # Held-Out Group-Bootstrap Paired Differences
        h_pt, h_lo, h_hi = bootstrap_paired_diff(y_held[mask_held], s_a_held[mask_held], s_b_held[mask_held], grp_held[mask_held])
        res["held_out"][sub] = {
            "n": int(np.sum(mask_held)),
            "auc_a": float(fast_auc(y_held[mask_held], s_a_held[mask_held])),
            "auc_b": float(fast_auc(y_held[mask_held], s_b_held[mask_held])),
            "delta": h_pt,
            "ci_95": [h_lo, h_hi],
            "excludes_zero": bool(h_lo > 0 or h_hi < 0),
            "verdict": format_verdict(h_lo, h_hi)
        }

    return res

def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "evaluation" / "results"
    base_kag = root / "evaluation" / "kaggle results"

    splits = json.load(open(results_dir / "splits.json", "r", encoding="utf-8"))
    qa_data = json.load(open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8"))
    group_data = json.load(open(results_dir / "group_ids.json", "r", encoding="utf-8"))
    raw_groups = group_data["group_ids"] if isinstance(group_data, dict) and "group_ids" in group_data else group_data

    qa_metadata = {}
    for idx, item in enumerate(qa_data):
        qa_metadata[idx] = {
            "label": 1 if item["label"] == "confabulated" else 0,
            "source": item["source"],
            "group_id": raw_groups[idx]
        }

    # Load prediction sources:
    # 1. K6a Part 1: rta_6feat, rta_128feat, final_layer_only
    k6a = json.load(open(base_kag / "K6_part1" / "k6a_mlp_part1_results.json", "r", encoding="utf-8"))
    dev_rta128 = {p["idx"]: p["score"] for p in k6a["rta_128feat"]["oof_predictions"]}
    held_rta128 = {p["idx"]: p["score"] for p in k6a["rta_128feat"]["heldout_predictions"]}

    dev_rta6 = {p["idx"]: p["score"] for p in k6a["rta_6feat"]["oof_predictions"]}
    held_rta6 = {p["idx"]: p["score"] for p in k6a["rta_6feat"]["heldout_predictions"]}

    dev_final = {p["idx"]: p["score"] for p in k6a["final_layer_only"]["oof_predictions"]}
    held_final = {p["idx"]: p["score"] for p in k6a["final_layer_only"]["heldout_predictions"]}

    # 2. K6b Part 2: confounds_plus_rta6, confounds_plus_rta128
    k6b = json.load(open(base_kag / "K6_part2" / "k6b_mlp_part2_results.json", "r", encoding="utf-8"))
    dev_cp6 = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta6"]["oof_predictions"]}
    held_cp6 = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta6"]["heldout_predictions"]}

    dev_cp128 = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta128"]["oof_predictions"]}
    held_cp128 = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta128"]["heldout_predictions"]}

    # 3. K5b: m14_full_40k
    k5b_oof = json.load(open(base_kag / "K5b" / "k5b_oof_predictions.json", "r", encoding="utf-8"))
    k5b_held = json.load(open(base_kag / "K5b" / "k5b_heldout_predictions.json", "r", encoding="utf-8"))
    dev_full40k = {p["example_idx"]: p["score"] for p in k5b_oof["m14_full_40k"]}
    held_full40k = {p["example_idx"]: p["score"] for p in k5b_held["m14_full_40k"]}

    # 4. K5: m13_layer31, m14_fold_strict_pca
    k5_oof = json.load(open(base_kag / "K5" / "k5_oof_predictions.json", "r", encoding="utf-8"))
    k5_held = json.load(open(base_kag / "K5" / "k5_heldout_predictions.json", "r", encoding="utf-8"))
    dev_l31 = {p["example_idx"]: p["score"] for p in k5_oof["m13_layer31"]}
    held_l31 = {p["example_idx"]: p["score"] for p in k5_held["m13_layer31"]}

    dev_pca = {p["example_idx"]: p["score"] for p in k5_oof["m14_fold_strict_pca"]}
    held_pca = {p["example_idx"]: p["score"] for p in k5_held["m14_fold_strict_pca"]}

    # 5. K3 baselines: all_confounds
    k3_oof = json.load(open(base_kag / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json", "r", encoding="utf-8"))
    k3_held = json.load(open(base_kag / "K3_analysis" / "K3_analysis" / "results" / "heldout_predictions.json", "r", encoding="utf-8"))
    dev_allconf = {p["example_idx"]: p["score"] for p in k3_oof["all_confounds"]}
    held_allconf = {p["example_idx"]: p["score"] for p in k3_held["all_confounds"]}

    # Defined pair list
    pair_specs = [
        ("rta_128feat", "m14_full_40k", dev_rta128, dev_full40k, held_rta128, held_full40k, "RTA 128-feat vs M14 Full-40k Probe (K5b)"),
        ("rta_128feat", "m13_layer31", dev_rta128, dev_l31, held_rta128, held_l31, "RTA 128-feat vs M13 Layer-31 Probe (K5)"),
        ("rta_128feat", "m14_fold_strict_pca", dev_rta128, dev_pca, held_rta128, held_pca, "RTA 128-feat vs M14 Fold-Strict PCA (K5)"),
        ("rta_128feat", "all_confounds", dev_rta128, dev_allconf, held_rta128, held_allconf, "RTA 128-feat vs All Surface Confounds (M10)"),
        ("rta_128feat", "final_layer_only", dev_rta128, dev_final, held_rta128, held_final, "RTA 128-feat vs Final Layer Only (M7)"),
        ("rta_6feat", "all_confounds", dev_rta6, dev_allconf, held_rta6, held_allconf, "RTA 6-feat vs All Surface Confounds (M10)"),
        ("rta_6feat", "final_layer_only", dev_rta6, dev_final, held_rta6, held_final, "RTA 6-feat vs Final Layer Only (M7)"),
        ("rta_128feat", "rta_6feat", dev_rta128, dev_rta6, held_rta128, held_rta6, "RTA 128-feat vs RTA 6-feat (M2 vs M1)"),
        ("confounds_plus_rta6", "all_confounds", dev_cp6, dev_allconf, held_cp6, held_allconf, "Confounds+RTA6 vs All Surface Confounds"),
        ("confounds_plus_rta128", "all_confounds", dev_cp128, dev_allconf, held_cp128, held_allconf, "Confounds+RTA128 vs All Surface Confounds"),
        ("confounds_plus_rta128", "rta_128feat", dev_cp128, dev_rta128, held_cp128, held_rta128, "Confounds+RTA128 vs RTA 128-feat (Incremental Gain of Confounds over RTA128)"),
        ("confounds_plus_rta6", "rta_6feat", dev_cp6, dev_rta6, held_cp6, held_rta6, "Confounds+RTA6 vs RTA 6-feat (Incremental Gain of Confounds over RTA6)"),
    ]

    all_comparisons = {}

    print("=" * 110)
    print("RUNNING PROTOCOL V3 PAIRED COMPARISONS")
    print("=" * 110)

    for (name_a, name_b, d_a, d_b, h_a, h_b, desc) in pair_specs:
        key = f"{name_a}__vs__{name_b}"
        print(f"\nEvaluating: {desc} ({key})")
        comp = compute_paired_comparison(
            name_a, name_b,
            d_a, d_b,
            h_a, h_b,
            qa_metadata, splits["dev_folds"], splits["held_out_indices"]
        )
        comp["description"] = desc
        all_comparisons[key] = comp

        for sub in ["pooled", "triviaqa", "popqa"]:
            d_res = comp["dev"][sub]
            h_res = comp["held_out"][sub]
            print(f"  {sub.upper():<8} | Dev Delta: {d_res['rank_norm_pooled_delta']:+.4f} [{d_res['rank_norm_pooled_95_ci'][0]:+.4f}, {d_res['rank_norm_pooled_95_ci'][1]:+.4f}] ({d_res['verdict']}) | Held Delta: {h_res['delta']:+.4f} [{h_res['ci_95'][0]:+.4f}, {h_res['ci_95'][1]:+.4f}] ({h_res['verdict']})")

    # Include first-difference vs raw (from diff_vs_raw_paired.json)
    diff_file = results_dir / "diff_vs_raw_paired.json"
    if diff_file.exists():
        diff_data = json.load(open(diff_file, "r", encoding="utf-8"))
        all_comparisons["first_difference__vs__raw"] = {
            "model_a": "first_difference_124feat",
            "model_b": "raw_trajectory_128feat",
            "description": "First-Difference (124-feat) vs Raw Per-Layer Trajectory (128-feat) on Dev OOF",
            "dev": {
                "pooled": {
                    "delta": diff_data["paired_diff"]["delta"],
                    "ci_95": diff_data["paired_diff"]["ci_95"],
                    "verdict": format_verdict(diff_data["paired_diff"]["ci_95"][0], diff_data["paired_diff"]["ci_95"][1]),
                    "auc_a": diff_data["auc_diff"],
                    "auc_b": diff_data["auc_raw"]
                }
            }
        }
        print("\nLoaded first_difference vs raw comparison.")

    out_file = results_dir / "part1_paired_comparisons_v3.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_comparisons, f, indent=2)

    print(f"\n[COMPLETE] Successfully saved all V3 paired comparisons to {out_file}")

if __name__ == "__main__":
    main()
