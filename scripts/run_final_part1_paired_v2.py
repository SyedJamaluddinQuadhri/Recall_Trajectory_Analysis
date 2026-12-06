"""
run_final_part1_paired_v2.py
Protocol V2: Paired Group-Bootstrap AUROC Differences (B=2000, resample group_ids).
Evaluates 7 required pairs on Dev OOF and Held-Out across Pooled, TriviaQA, and PopQA.
Modularly integrates K4 variants (m14_full_40k, m14_fold_strict_pca, m14_k3_baseline)
and dynamically supports future K5 variants.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import roc_auc_score

from scipy.stats import rankdata

def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def bootstrap_paired_diff(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
                          groups: np.ndarray, B: int = 2000, alpha: float = 0.05, seed: int = 42) -> Dict:
    rng = np.random.RandomState(seed)
    auc_a = float(roc_auc_score(y_true, scores_a))
    auc_b = float(roc_auc_score(y_true, scores_b))
    delta_pt = auc_a - auc_b

    unique_groups = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in unique_groups}

    boot_deltas = []
    for _ in range(B):
        sg = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        y_boot = y_true[idx]
        if len(np.unique(y_boot)) < 2:
            continue
        b_a = fast_auc(y_boot, scores_a[idx])
        b_b = fast_auc(y_boot, scores_b[idx])
        boot_deltas.append(b_a - b_b)

    lo = float(np.percentile(boot_deltas, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_deltas, 100 * (1 - alpha / 2)))
    excludes_zero = bool(lo > 0 or hi < 0)

    if lo > 0:
        verdict = "statistically detectable positive advantage"
    elif hi < 0:
        verdict = "statistically detectable underperformance / disadvantage"
    else:
        verdict = "not statistically distinguishable"

    return {
        "auc_model_a": auc_a,
        "auc_model_b": auc_b,
        "delta": float(delta_pt),
        "ci_95": [lo, hi],
        "excludes_zero": excludes_zero,
        "verdict": verdict,
        "display": f"{delta_pt:+.4f} [{lo:+.4f}, {hi:+.4f}] ({verdict})"
    }

def main():
    root = Path(__file__).resolve().parent.parent

    # 1. Load predictions
    # K3 predictions
    k3_oof_path = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json"
    k3_held_path = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results" / "heldout_predictions.json"

    with open(k3_oof_path, "r", encoding="utf-8") as f:
        oof_preds = json.load(f)
    with open(k3_held_path, "r", encoding="utf-8") as f:
        held_preds = json.load(f)

    # Alias K3 hidden_probe_concat as m14_k3_baseline
    oof_preds["m14_k3_baseline"] = oof_preds.get("hidden_probe_concat", [])
    held_preds["m14_k3_baseline"] = held_preds.get("hidden_probe_concat", [])

    # Load K4 predictions
    k4_oof_path = root / "evaluation" / "kaggle results" / "K4" / "m14_k4_oof_predictions.json"
    k4_held_path = root / "evaluation" / "kaggle results" / "K4" / "m14_k4_heldout_predictions.json"

    if k4_oof_path.exists() and k4_held_path.exists():
        with open(k4_oof_path, "r", encoding="utf-8") as f:
            k4_oof = json.load(f)
        with open(k4_held_path, "r", encoding="utf-8") as f:
            k4_held = json.load(f)
        for k in ["m14_full_40k", "m14_fold_strict_pca"]:
            if k in k4_oof:
                oof_preds[k] = k4_oof[k]
            if k in k4_held:
                held_preds[k] = k4_held[k]
        print(f"Loaded K4 models: {list(k4_oof.keys())}")

    # Optionally load K5 predictions if already present
    k5_oof_path = root / "evaluation" / "kaggle results" / "K5" / "k5_oof_predictions.json"
    k5_held_path = root / "evaluation" / "kaggle results" / "K5" / "k5_heldout_predictions.json"
    if k5_oof_path.exists() and k5_held_path.exists():
        with open(k5_oof_path, "r", encoding="utf-8") as f:
            k5_oof = json.load(f)
        with open(k5_held_path, "r", encoding="utf-8") as f:
            k5_held = json.load(f)
        for k in k5_oof:
            oof_preds[f"{k}_k5"] = k5_oof[k]
            held_preds[f"{k}_k5"] = k5_held[k]
        print(f"Loaded K5 models: {list(k5_oof.keys())}")

    # Load splits, groups, qa
    with open(root / "evaluation" / "results" / "splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)
    with open(root / "evaluation" / "results" / "group_ids.json", "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups_all = np.array(group_ids_list, dtype=np.int64)

    with open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    sources_all = np.array([q["source"] for q in qa_data])
    labels_all = np.array([1 if q["label"] == "confabulated" else 0 for q in qa_data])

    held_out_idx = np.array(sp["held_out_indices"])
    dev_idx = np.array([i for i in range(len(qa_data)) if i not in set(held_out_idx)])

    # Format predictions arrays indexed by example_idx
    def extract_score_dict(preds_list):
        return {p["example_idx"]: p["score"] for p in preds_list}

    oof_score_dicts = {m: extract_score_dict(preds) for m, preds in oof_preds.items()}
    held_score_dicts = {m: extract_score_dict(preds) for m, preds in held_preds.items()}

    # Check alignment for dev
    for m in oof_score_dicts:
        assert len(oof_score_dicts[m]) == len(dev_idx), f"Dev count mismatch for {m}: {len(oof_score_dicts[m])}"
    for m in held_score_dicts:
        assert len(held_score_dicts[m]) == len(held_out_idx), f"Held-out count mismatch for {m}: {len(held_score_dicts[m])}"

    # Prepare arrays
    y_dev = labels_all[dev_idx]
    g_dev = groups_all[dev_idx]
    s_dev = sources_all[dev_idx]

    y_held = labels_all[held_out_idx]
    g_held = groups_all[held_out_idx]
    s_held = sources_all[held_out_idx]

    # Required pairs
    # 1. rta_128feat vs hidden_probe_concat (variants: m14_full_40k, m14_fold_strict_pca, m14_k3_baseline)
    # 2. rta_128feat vs hidden_probe_best_layer
    # 3. rta_6feat vs all_confounds
    # 4. rta_6feat vs final_layer_only
    # 5. rta_128feat vs rta_6feat
    # 6. confounds_plus_rta6 vs all_confounds
    # 7. confounds_plus_rta128 vs all_confounds

    pairs_to_run = [
        ("rta_128feat", "m14_full_40k", "rta_128feat vs hidden_probe_concat (K4 Full 40k unreduced)"),
        ("rta_128feat", "m14_fold_strict_pca", "rta_128feat vs hidden_probe_concat (K4 Fold-Strict PCA)"),
        ("rta_128feat", "m14_k3_baseline", "rta_128feat vs hidden_probe_concat (K3 Global PCA baseline)"),
        ("rta_128feat", "hidden_probe_best_layer", "rta_128feat vs hidden_probe_best_layer (Layer 31)"),
        ("rta_6feat", "all_confounds", "rta_6feat vs all_confounds"),
        ("rta_6feat", "final_layer_only", "rta_6feat vs final_layer_only"),
        ("rta_128feat", "rta_6feat", "rta_128feat vs rta_6feat"),
        ("rta_128feat", "all_confounds", "rta_128feat vs all_confounds"),
        ("rta_128feat", "final_layer_only", "rta_128feat vs final_layer_only"),
        ("confounds_plus_rta6", "all_confounds", "confounds_plus_rta6 vs all_confounds"),
        ("confounds_plus_rta128", "all_confounds", "confounds_plus_rta128 vs all_confounds"),
    ]

    # Subsets to evaluate
    splits_configs = [
        ("dev_oof", dev_idx, y_dev, g_dev, s_dev, oof_score_dicts),
        ("held_out", held_out_idx, y_held, g_held, s_held, held_score_dicts)
    ]

    subsets = [
        ("pooled", None),
        ("triviaqa", "triviaqa"),
        ("popqa", "popqa")
    ]

    results = {
        "metadata": {
            "description": "Paired group-bootstrap AUROC differences (B=2000, resampling group_ids)",
            "n_bootstraps": 2000,
            "models_available": list(oof_score_dicts.keys())
        },
        "comparisons": {}
    }

    print("\n" + "=" * 90)
    print("PAIRED GROUP-BOOTSTRAP AUROC DIFFERENCES (B=2,000)")
    print("=" * 90)

    for ma, mb, desc in pairs_to_run:
        if ma not in oof_score_dicts or mb not in oof_score_dicts:
            print(f"Skipping {ma} vs {mb}: one or both models not available.")
            continue

        pair_key = f"{ma}__vs__{mb}"
        results["comparisons"][pair_key] = {
            "description": desc,
            "model_a": ma,
            "model_b": mb,
            "splits": {}
        }
        print(f"\n>>> Comparison: {desc}")

        for split_name, idx_arr, y_arr, g_arr, s_arr, score_dicts in splits_configs:
            results["comparisons"][pair_key]["splits"][split_name] = {}
            scores_a = np.array([score_dicts[ma][i] for i in idx_arr])
            scores_b = np.array([score_dicts[mb][i] for i in idx_arr])

            for sub_name, filter_val in subsets:
                if filter_val is None:
                    mask = np.ones(len(y_arr), dtype=bool)
                else:
                    mask = (s_arr == filter_val)

                y_sub = y_arr[mask]
                sa_sub = scores_a[mask]
                sb_sub = scores_b[mask]
                g_sub = g_arr[mask]

                diff_res = bootstrap_paired_diff(y_sub, sa_sub, sb_sub, g_sub, B=2000, seed=42)
                results["comparisons"][pair_key]["splits"][split_name][sub_name] = diff_res

                print(f"  [{split_name:<8} | {sub_name:<8}] N={len(y_sub)}: "
                      f"Δ = {diff_res['display']} (AUC_A={diff_res['auc_model_a']:.4f}, AUC_B={diff_res['auc_model_b']:.4f})")

    out_file = root / "evaluation" / "results" / "part1_paired_comparisons_v2.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 90)
    print(f"Successfully saved paired comparisons to: {out_file}")
    print("=" * 90)

if __name__ == "__main__":
    main()
