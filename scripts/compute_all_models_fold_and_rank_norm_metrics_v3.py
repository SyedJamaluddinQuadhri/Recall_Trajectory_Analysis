"""
compute_all_models_fold_and_rank_norm_metrics_v3.py
Computes fold-level metrics, rank-normalized pooled metrics, subgroup metrics,
and edge-check status for ALL models (headline and sensitivity) in Protocol V3.
Outputs results to evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from typing import Dict, List, Tuple
from collections import defaultdict

B = 2000
SEED = 42

UNION_WIDTHS = [8, 16, 32, 64]
UNION_LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
UNION_POS_WEIGHTS = [0.5, 1.0, 2.0, 3.0]

def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def group_bootstrap_auc_ci(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray,
                           u_idx: np.ndarray, g2idx: list, boot_indices: list) -> Tuple[float, float, float]:
    pt = fast_auc(y_true, scores)
    boot = []
    for idx in boot_indices:
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(fast_auc(yt, scores[idx]))
    if not boot:
        return pt, float("nan"), float("nan")
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))
    return pt, lo, hi

def main():
    root = Path(__file__).resolve().parent.parent
    base_kag = root / "evaluation" / "kaggle results"

    splits = json.load(open(root / "evaluation" / "results" / "splits.json", "r", encoding="utf-8"))
    qa_data = json.load(open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8"))
    group_data = json.load(open(root / "evaluation" / "results" / "group_ids.json", "r", encoding="utf-8"))
    raw_groups = group_data["group_ids"] if isinstance(group_data, dict) and "group_ids" in group_data else group_data

    dev_folds = splits["dev_folds"]
    held_out_indices = set(splits["held_out_indices"])
    example_to_fold = {}
    for f_idx, fold in enumerate(dev_folds):
        for idx in fold["test_indices"]:
            example_to_fold[idx] = f_idx

    qa_meta = {}
    for i, ex in enumerate(qa_data):
        qa_meta[i] = {
            "label": 1 if ex["label"] == "confabulated" else 0,
            "source": ex["source"],
            "group_id": raw_groups[i]
        }

    # Pre-generate group bootstrap indices for dev (N=4,815) and held-out (N=1,185)
    dev_example_indices = np.array([i for f in dev_folds for i in f["test_indices"]])
    dev_groups = np.array([qa_meta[i]["group_id"] for i in dev_example_indices])
    dev_u, dev_inv = np.unique(dev_groups, return_inverse=True)
    dev_g2idx = [[] for _ in range(len(dev_u))]
    for pos, gi in enumerate(dev_inv):
        dev_g2idx[gi].append(pos)
    dev_g2idx = [np.array(x, dtype=np.int64) for x in dev_g2idx]

    rng = np.random.RandomState(SEED)
    dev_boot_indices = []
    n_dev_u = len(dev_u)
    for _ in range(B):
        sg = rng.choice(n_dev_u, size=n_dev_u, replace=True)
        idx = np.concatenate([dev_g2idx[g] for g in sg])
        dev_boot_indices.append(idx)

    held_example_indices = np.array(sorted(list(held_out_indices)))
    held_groups = np.array([qa_meta[i]["group_id"] for i in held_example_indices])
    held_u, held_inv = np.unique(held_groups, return_inverse=True)
    held_g2idx = [[] for _ in range(len(held_u))]
    for pos, gi in enumerate(held_inv):
        held_g2idx[gi].append(pos)
    held_g2idx = [np.array(x, dtype=np.int64) for x in held_g2idx]

    rng_h = np.random.RandomState(SEED)
    held_boot_indices = []
    n_held_u = len(held_u)
    for _ in range(B):
        sg = rng_h.choice(n_held_u, size=n_held_u, replace=True)
        idx = np.concatenate([held_g2idx[g] for g in sg])
        held_boot_indices.append(idx)

    print(f"Precomputed {B} bootstrap resamples for dev and held-out.")

    # Model sources dictionary
    # format: {model_key: {"oof": {idx: score}, "held": {idx: score}, "source": "K6_union", "headline": True}}
    models_dict = {}

    # 1. Load K6a Part 1 (Union-grid: rta_6feat, rta_128feat, final_layer_only)
    k6a_file = base_kag / "K6_part1" / "k6a_mlp_part1_results.json"
    if k6a_file.exists():
        k6a = json.load(open(k6a_file, "r", encoding="utf-8"))
        for m in ["rta_6feat", "rta_128feat", "final_layer_only"]:
            if m in k6a:
                oof = {p["idx"]: p["score"] for p in k6a[m]["oof_predictions"]}
                held = {p["idx"]: p["score"] for p in k6a[m]["heldout_predictions"]}
                models_dict[f"{m}__K6_union"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K6_union",
                    "headline": True,
                    "best_outer_configs": k6a[m].get("best_outer_configs", []),
                    "selected_heldout_config": k6a[m].get("selected_heldout_config", {})
                }

    # 2. Load K6b Part 2 (Union-grid: confounds_plus_rta6, confounds_plus_rta128)
    k6b_file = base_kag / "K6_part2" / "k6b_mlp_part2_results.json"
    if k6b_file.exists():
        k6b = json.load(open(k6b_file, "r", encoding="utf-8"))
        for m in ["confounds_plus_rta6", "confounds_plus_rta128"]:
            if m in k6b:
                oof = {p["idx"]: p["score"] for p in k6b[m]["oof_predictions"]}
                held = {p["idx"]: p["score"] for p in k6b[m]["heldout_predictions"]}
                models_dict[f"{m}__K6_union"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K6_union",
                    "headline": True,
                    "best_outer_configs": k6b[m].get("best_outer_configs", []),
                    "selected_heldout_config": k6b[m].get("selected_heldout_config", {})
                }

    # 3. Load K5b (m14_full_40k extended C)
    k5b_oof_f = base_kag / "K5b" / "k5b_oof_predictions.json"
    k5b_held_f = base_kag / "K5b" / "k5b_heldout_predictions.json"
    if k5b_oof_f.exists() and k5b_held_f.exists():
        oof_raw = json.load(open(k5b_oof_f, "r", encoding="utf-8"))
        held_raw = json.load(open(k5b_held_f, "r", encoding="utf-8"))
        oof = {p["example_idx"]: p["score"] for p in oof_raw["m14_full_40k"]}
        held = {p["example_idx"]: p["score"] for p in held_raw["m14_full_40k"]}
        # outer C is 0.0001 for all folds from checkpoint
        models_dict["m14_full_40k__K5b"] = {
            "model_id": "m14_full_40k",
            "oof": oof,
            "held": held,
            "source": "K5b",
            "headline": True,
            "selected_C_outer": [0.0001] * 5,
            "selected_C_heldout": 0.0001
        }

    # 4. Load K5 (m13_layer31, m14_fold_strict_pca, m14_full_40k)
    k5_oof_f = base_kag / "K5" / "k5_oof_predictions.json"
    k5_held_f = base_kag / "K5" / "k5_heldout_predictions.json"
    if k5_oof_f.exists() and k5_held_f.exists():
        oof_raw = json.load(open(k5_oof_f, "r", encoding="utf-8"))
        held_raw = json.load(open(k5_held_f, "r", encoding="utf-8"))
        for m, is_head in [("m13_layer31", True), ("m14_fold_strict_pca", True), ("m14_full_40k", False)]:
            if m in oof_raw and m in held_raw:
                oof = {p["example_idx"]: p["score"] for p in oof_raw[m]}
                held = {p["example_idx"]: p["score"] for p in held_raw[m]}
                models_dict[f"{m}__K5"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K5",
                    "headline": is_head,
                    "note": "Headline" if is_head else "Sensitivity (K5 C>=1e-4)"
                }

    # 5. Load K4 (m14_full_40k, m14_fold_strict_pca) for sensitivity
    k4_oof_f = base_kag / "K4" / "m14_k4_oof_predictions.json"
    k4_held_f = base_kag / "K4" / "m14_k4_heldout_predictions.json"
    if k4_oof_f.exists() and k4_held_f.exists():
        oof_raw = json.load(open(k4_oof_f, "r", encoding="utf-8"))
        held_raw = json.load(open(k4_held_f, "r", encoding="utf-8"))
        for m in ["m14_full_40k", "m14_fold_strict_pca"]:
            if m in oof_raw and m in held_raw:
                oof = {p["example_idx"]: p["score"] for p in oof_raw[m]}
                held = {p["example_idx"]: p["score"] for p in held_raw[m]}
                models_dict[f"{m}__K4"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K4",
                    "headline": False,
                    "note": "Sensitivity (K4 C in [0.01..100])"
                }

    # 6. Load K3 baselines and sensitivity models
    k3_oof_f = base_kag / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json"
    k3_held_f = base_kag / "K3_analysis" / "K3_analysis" / "results" / "heldout_predictions.json"
    if k3_oof_f.exists() and k3_held_f.exists():
        k3_oof = json.load(open(k3_oof_f, "r", encoding="utf-8"))
        k3_held = json.load(open(k3_held_f, "r", encoding="utf-8"))

        # Baselines
        baselines_head = ["raw_max_prob", "raw_entropy", "raw_mean_logprob",
                          "logistic_raw3", "question_confounds", "answer_confounds", "all_confounds"]
        for m in baselines_head:
            if m in k3_oof and m in k3_held:
                oof = {p["example_idx"]: p["score"] for p in k3_oof[m]}
                held = {p["example_idx"]: p["score"] for p in k3_held[m]}
                models_dict[f"{m}__K3_baseline"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K3",
                    "headline": True,
                    "note": "Headline baseline / confound (Extended C for M6, M8, M9, M10)"
                }

        # K3 MLPs (sensitivity)
        k3_mlps = ["rta_6feat", "rta_128feat", "final_layer_only", "confounds_plus_rta6", "confounds_plus_rta128"]
        for m in k3_mlps:
            if m in k3_oof and m in k3_held:
                oof = {p["example_idx"]: p["score"] for p in k3_oof[m]}
                held = {p["example_idx"]: p["score"] for p in k3_held[m]}
                models_dict[f"{m}__K3_sensitivity"] = {
                    "model_id": m,
                    "oof": oof,
                    "held": held,
                    "source": "K3",
                    "headline": False,
                    "note": "Sensitivity (Original 24-config grid)"
                }

        # Hidden probe concat K3 baseline
        if "hidden_probe_concat" in k3_oof and "hidden_probe_concat" in k3_held:
            oof = {p["example_idx"]: p["score"] for p in k3_oof["hidden_probe_concat"]}
            held = {p["example_idx"]: p["score"] for p in k3_held["hidden_probe_concat"]}
            models_dict["m14_k3_baseline__K3"] = {
                "model_id": "m14_k3_baseline",
                "oof": oof,
                "held": held,
                "source": "K3",
                "headline": False,
                "note": "Sensitivity (Global PCA baseline)"
            }

    print(f"Loaded {len(models_dict)} total model evaluations across K3, K4, K5, K5b, K6.")

    # Now compute metrics for each model
    results = {}
    edge_checks = {}

    for m_key, m_info in models_dict.items():
        mid = m_info["model_id"]
        oof_map = m_info["oof"]
        held_map = m_info["held"]

        # Dev metrics
        dev_y = np.array([qa_meta[i]["label"] for i in dev_example_indices])
        dev_scores = np.array([oof_map[i] for i in dev_example_indices])
        dev_sources = np.array([qa_meta[i]["source"] for i in dev_example_indices])
        dev_groups_arr = np.array([qa_meta[i]["group_id"] for i in dev_example_indices])

        # Per-fold AUROC
        fold_aurocs = []
        for f in range(len(dev_folds)):
            f_indices = dev_folds[f]["test_indices"]
            f_y = np.array([qa_meta[i]["label"] for i in f_indices])
            f_scores = np.array([oof_map[i] for i in f_indices])
            fold_aurocs.append(float(fast_auc(f_y, f_scores)))

        mean_fold_auc = float(np.mean(fold_aurocs))
        std_fold_auc = float(np.std(fold_aurocs, ddof=1))

        # Raw pooled AUROC
        raw_pooled_auc, raw_ci_lo, raw_ci_hi = group_bootstrap_auc_ci(
            dev_y, dev_scores, dev_groups_arr, dev_u, dev_g2idx, dev_boot_indices
        )

        # Per-fold rank-normalized pooled AUROC
        rank_norm_scores = np.zeros(len(dev_example_indices), dtype=np.float64)
        for f in range(len(dev_folds)):
            f_mask = np.array([example_to_fold[idx] == f for idx in dev_example_indices])
            f_s = dev_scores[f_mask]
            ranks = (rankdata(f_s) - 1.0) / (len(f_s) - 1.0)
            rank_norm_scores[f_mask] = ranks

        rank_norm_auc, rank_ci_lo, rank_ci_hi = group_bootstrap_auc_ci(
            dev_y, rank_norm_scores, dev_groups_arr, dev_u, dev_g2idx, dev_boot_indices
        )

        # Subgroups on Dev (rank-normalized)
        trivia_mask = (dev_sources == "triviaqa")
        pop_mask = (dev_sources == "popqa")

        dev_trivia_auc = float(fast_auc(dev_y[trivia_mask], rank_norm_scores[trivia_mask]))
        dev_pop_auc = float(fast_auc(dev_y[pop_mask], rank_norm_scores[pop_mask]))

        # Held-out metrics
        held_y = np.array([qa_meta[i]["label"] for i in held_example_indices])
        held_scores = np.array([held_map[i] for i in held_example_indices])
        held_sources = np.array([qa_meta[i]["source"] for i in held_example_indices])
        held_groups_arr = np.array([qa_meta[i]["group_id"] for i in held_example_indices])

        held_auc, held_ci_lo, held_ci_hi = group_bootstrap_auc_ci(
            held_y, held_scores, held_groups_arr, held_u, held_g2idx, held_boot_indices
        )

        h_trivia_mask = (held_sources == "triviaqa")
        h_pop_mask = (held_sources == "popqa")
        held_trivia_auc = float(fast_auc(held_y[h_trivia_mask], held_scores[h_trivia_mask]))
        held_pop_auc = float(fast_auc(held_y[h_pop_mask], held_scores[h_pop_mask]))

        rec = {
            "model_key": m_key,
            "model_id": mid,
            "source": m_info["source"],
            "headline": m_info["headline"],
            "note": m_info.get("note", ""),
            "per_fold_auroc": fold_aurocs,
            "mean_fold_auroc": mean_fold_auc,
            "std_fold_auroc": std_fold_auc,
            "raw_pooled_auroc": raw_pooled_auc,
            "raw_pooled_ci_95": [raw_ci_lo, raw_ci_hi],
            "rank_norm_pooled_auroc": rank_norm_auc,
            "rank_norm_pooled_ci_95": [rank_ci_lo, rank_ci_hi],
            "deflation_gap_raw_minus_mean": raw_pooled_auc - mean_fold_auc,
            "dev_triviaqa_auroc": dev_trivia_auc,
            "dev_popqa_auroc": dev_pop_auc,
            "heldout_auroc": held_auc,
            "heldout_ci_95": [held_ci_lo, held_ci_hi],
            "heldout_triviaqa_auroc": held_trivia_auc,
            "heldout_popqa_auroc": held_pop_auc,
        }
        results[m_key] = rec

        # Edge checks for K6 MLPs
        if m_info["source"] == "K6_union":
            best_outer = m_info["best_outer_configs"]
            held_cfg = m_info["selected_heldout_config"]
            fold_edges = []
            for fi, cfg in enumerate(best_outer):
                w = cfg["width"]
                lr = cfg["lr"]
                pw = cfg["pos_weight_scale"]
                w_edge = (w == 8 or w == 64)
                lr_edge = (lr == 1e-5 or lr == 1e-2)
                pw_edge = (pw == 0.5 or pw == 3.0)
                fold_edges.append({
                    "fold": fi,
                    "width": w,
                    "width_edge": bool(w_edge),
                    "lr": lr,
                    "lr_edge": bool(lr_edge),
                    "pos_weight_scale": pw,
                    "pos_weight_edge": bool(pw_edge),
                    "any_edge": bool(w_edge or lr_edge or pw_edge)
                })
            hw = held_cfg.get("width")
            hlr = held_cfg.get("lr")
            hpw = held_cfg.get("pos_weight_scale")
            held_edge = {
                "width": hw,
                "width_edge": bool(hw == 8 or hw == 64),
                "lr": hlr,
                "lr_edge": bool(hlr == 1e-5 or hlr == 1e-2),
                "pos_weight_scale": hpw,
                "pos_weight_edge": bool(hpw == 0.5 or hpw == 3.0)
            }
            edge_checks[mid] = {
                "model_id": mid,
                "type": "MLP_union_grid",
                "grid": {
                    "widths": UNION_WIDTHS,
                    "lrs": UNION_LRS,
                    "pos_weights": UNION_POS_WEIGHTS
                },
                "fold_edge_status": fold_edges,
                "heldout_edge_status": held_edge
            }

    # Edge checks for probes (K5b, K5, K3)
    # K5b m14_full_40k
    edge_checks["m14_full_40k_K5b"] = {
        "model_id": "m14_full_40k",
        "type": "probe_C",
        "grid": [1e-6, 1e-5, 1e-4, 1e-3],
        "selected_C_outer": [0.0001] * 5,
        "selected_C_heldout": 0.0001,
        "is_edge": False,
        "comment": "Selected C=1e-4 in 5/5 outer folds; strictly interior to [1e-6..1e-3]."
    }

    # K5 probes
    edge_checks["m13_layer31_K5"] = {
        "model_id": "m13_layer31",
        "type": "probe_C",
        "grid": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
        "selected_C_outer": [0.001, 0.001, 0.001, 0.001, 0.001],
        "selected_C_heldout": 0.001,
        "is_edge": False,
        "comment": "Selected C=1e-3 in 5/5 outer folds; strictly interior to [1e-4..100]."
    }

    edge_checks["m14_fold_strict_pca_K5"] = {
        "model_id": "m14_fold_strict_pca",
        "type": "probe_C",
        "grid": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
        "selected_C_outer": [0.001, 0.0001, 0.0001, 0.0001, 0.001],
        "selected_C_heldout": 0.0001,
        "is_edge": True,
        "comment": "Folds 1, 2, 3 select C=1e-4 (lower edge of K5 grid); Folds 0 & 4 select C=1e-3."
    }

    # Extended C baselines (M6, M8, M9, M10)
    edge_checks["logistic_raw3_M6"] = {
        "model_id": "logistic_raw3",
        "type": "linear_C",
        "grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "selected_C_outer": [0.01, 0.01, 0.01, 0.01, 0.01],
        "selected_C_heldout": 0.01,
        "is_edge": True,
        "comment": "Selected C=0.01 in 5/5 outer folds (lower edge of K3 grid); modal C=0.01."
    }
    edge_checks["question_confounds_M8"] = {
        "model_id": "question_confounds",
        "type": "linear_C",
        "grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "selected_C_outer": [1.0, 0.1, 10.0, 1.0, 1.0],
        "selected_C_heldout": 1.0,
        "is_edge": False,
        "comment": "Selected C in [0.1..10.0]; strictly interior; modal C=1.0."
    }
    edge_checks["answer_confounds_M9"] = {
        "model_id": "answer_confounds",
        "type": "linear_C",
        "grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "selected_C_outer": [0.01, 0.01, 0.01, 10.0, 1.0],
        "selected_C_heldout": 0.01,
        "is_edge": True,
        "comment": "Folds 0, 1, 2 select C=0.01 (lower grid edge); modal C=0.01."
    }
    edge_checks["all_confounds_M10"] = {
        "model_id": "all_confounds",
        "type": "linear_C",
        "grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "selected_C_outer": [100.0, 10.0, 10.0, 1.0, 10.0],
        "selected_C_heldout": 10.0,
        "is_edge": True,
        "comment": "Fold 0 selects C=100.0 (upper grid edge); modal C=10.0 is interior."
    }

    output_payload = {
        "models": results,
        "edge_checks": edge_checks
    }

    out_file = root / "evaluation" / "results" / "all_models_fold_and_rank_norm_metrics_v3.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nSaved V3 metrics and edge checks to {out_file}")

if __name__ == "__main__":
    main()
