"""
compute_all_models_fold_and_rank_norm_metrics.py

Computes:
1. Mean +/- std of per-outer-fold AUROC for every model.
2. Raw pooled OOF AUROC with group-bootstrap 95% CI (B=2,000 over group_ids).
3. Rank-normalized pooled OOF AUROC with group-bootstrap 95% CI (B=2,000 over group_ids).

Covers:
- All K3 models (M1-M15, including K2 MLP models)
- K4 models (m14_full_40k, m14_fold_strict_pca)
- K5 models (m13_layer31, m14_full_40k, m14_fold_strict_pca)
"""

import sys
import json
import time
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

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

def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "evaluation" / "results"
    k3_dir = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results"
    k4_dir = root / "evaluation" / "kaggle results" / "K4"
    k5_dir = root / "evaluation" / "kaggle results" / "k5"

    splits = json.load(open(results_dir / "splits.json", "r", encoding="utf-8"))
    dev_folds = splits["dev_folds"]

    example_to_fold = {}
    for fold_id, fold_data in enumerate(dev_folds):
        for idx in fold_data["test_indices"]:
            example_to_fold[idx] = fold_id

    # Load canonical group IDs and labels in dev order
    k3_oof = json.load(open(k3_dir / "nested_cv_oof_predictions.json", "r", encoding="utf-8"))
    canonical_preds = k3_oof["rta_128feat"]
    ex_indices = np.array([p["example_idx"] for p in canonical_preds], dtype=np.int64)
    y_true = np.array([p["y_true"] for p in canonical_preds], dtype=np.int32)
    groups = np.array([p["group_id"] for p in canonical_preds], dtype=np.int64)

    # Pre-generate 2,000 bootstrap index selections
    print("Pre-generating B=2,000 group bootstrap samples...")
    rng = np.random.RandomState(42)
    unique_groups = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in unique_groups}

    boot_indices_list = []
    for _ in range(2000):
        sg = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        boot_indices_list.append(idx)
    print(f"Pre-generation complete ({len(boot_indices_list)} replicates).")

    sources = [
        ("K3", k3_oof),
        ("K4", json.load(open(k4_dir / "m14_k4_oof_predictions.json", "r", encoding="utf-8"))),
        ("K5", json.load(open(k5_dir / "k5_oof_predictions.json", "r", encoding="utf-8"))),
    ]

    all_results = {}

    header = f"{'Source':<5} | {'Model Identifier':<28} | {'Mean Fold AUROC +/- Std':<24} | {'Raw Pooled AUROC (95% CI)':<26} | {'Rank-Norm Pooled (95% CI)':<26} | {'Raw vs Mean'}"
    print("\n" + header)
    print("-" * len(header))

    for src_name, oof_dict in sources:
        for model_key, preds in oof_dict.items():
            full_model_id = f"{model_key}__{src_name}"
            
            # Map predictions by example_idx to match canonical order
            pred_map = {p["example_idx"]: p["score"] for p in preds}
            raw_scores = np.array([pred_map[idx] for idx in ex_indices], dtype=np.float64)

            # Per-fold AUROC
            fold_aucs = []
            for f in range(5):
                f_mask = np.array([example_to_fold[idx] == f for idx in ex_indices])
                f_auc = float(fast_auc(y_true[f_mask], raw_scores[f_mask]))
                fold_aucs.append(f_auc)

            mean_fold_auc = float(np.mean(fold_aucs))
            std_fold_auc = float(np.std(fold_aucs, ddof=1))

            # Raw pooled OOF AUROC
            raw_pooled_auc = float(fast_auc(y_true, raw_scores))
            raw_boots = [fast_auc(y_true[b_idx], raw_scores[b_idx]) for b_idx in boot_indices_list]
            raw_ci_lo = float(np.percentile(raw_boots, 2.5))
            raw_ci_hi = float(np.percentile(raw_boots, 97.5))

            # Rank-normalized pooled OOF AUROC
            rank_scores = rank_normalize_by_fold(ex_indices, raw_scores, example_to_fold)
            rank_pooled_auc = float(fast_auc(y_true, rank_scores))
            rank_boots = [fast_auc(y_true[b_idx], rank_scores[b_idx]) for b_idx in boot_indices_list]
            rank_ci_lo = float(np.percentile(rank_boots, 2.5))
            rank_ci_hi = float(np.percentile(rank_boots, 97.5))

            gap = raw_pooled_auc - mean_fold_auc

            all_results[full_model_id] = {
                "model_key": model_key,
                "source": src_name,
                "per_fold_auroc": fold_aucs,
                "mean_fold_auroc": mean_fold_auc,
                "std_fold_auroc": std_fold_auc,
                "raw_pooled_auroc": raw_pooled_auc,
                "raw_pooled_ci_95": [raw_ci_lo, raw_ci_hi],
                "rank_norm_pooled_auroc": rank_pooled_auc,
                "rank_norm_pooled_ci_95": [rank_ci_lo, rank_ci_hi],
                "gap_raw_minus_mean": gap
            }

            mean_str = f"{mean_fold_auc:.4f} +/- {std_fold_auc:.4f}"
            raw_str = f"{raw_pooled_auc:.4f} [{raw_ci_lo:.4f}, {raw_ci_hi:.4f}]"
            rank_str = f"{rank_pooled_auc:.4f} [{rank_ci_lo:.4f}, {rank_ci_hi:.4f}]"
            print(f"{src_name:<5} | {model_key:<28} | {mean_str:<24} | {raw_str:<26} | {rank_str:<26} | {gap:+.4f}")

    out_file = results_dir / "all_models_fold_and_rank_norm_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all metrics to {out_file}")

if __name__ == "__main__":
    main()
