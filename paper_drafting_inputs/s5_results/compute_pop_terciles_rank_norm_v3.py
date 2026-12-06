"""
scripts/compute_pop_terciles_rank_norm_v3.py

Computes per-fold rank-normalized dev OOF AUROC and 95% group-bootstrap CIs (B=2000)
across PopQA popularity terciles (Low N=798, Mid N=801, High N=798)
for Table 4.5 in Protocol Report V3.
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from typing import Dict, List, Tuple

B = 2000
SEED = 42

def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def group_bootstrap_auc(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray, rng: np.random.RandomState) -> Tuple[float, float, float]:
    pt = fast_auc(y_true, scores)
    u_groups, inv = np.unique(groups, return_inverse=True)
    n_u = len(u_groups)
    g2idx = [[] for _ in range(n_u)]
    for pos, g in enumerate(inv):
        g2idx[g].append(pos)
    g2idx = [np.array(x, dtype=np.int64) for x in g2idx]

    boot = []
    for _ in range(B):
        sg = rng.choice(n_u, size=n_u, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(fast_auc(yt, scores[idx]))

    if not boot:
        return pt, float("nan"), float("nan")
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))
    return pt, lo, hi

def rank_normalize_by_fold(indices: np.ndarray, scores_map: Dict[int, float], example_to_fold: Dict[int, int]) -> np.ndarray:
    ranks_out = np.zeros(len(indices), dtype=np.float64)
    for f in range(5):
        f_pos = [i for i, idx in enumerate(indices) if example_to_fold[idx] == f]
        f_scores = np.array([scores_map[indices[i]] for i in f_pos])
        r = (rankdata(f_scores) - 0.5) / len(f_scores)
        for pos, rank_val in zip(f_pos, r):
            ranks_out[pos] = rank_val
    return ranks_out

def main():
    root = Path(__file__).resolve().parent.parent
    base_kag = root / "evaluation" / "kaggle results"

    splits = json.load(open(root / "evaluation" / "results" / "splits.json", "r", encoding="utf-8"))
    qa_data = json.load(open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8"))
    group_data = json.load(open(root / "evaluation" / "results" / "group_ids.json", "r", encoding="utf-8"))
    raw_groups = group_data["group_ids"] if isinstance(group_data, dict) and "group_ids" in group_data else group_data

    dev_folds = splits["dev_folds"]
    example_to_fold = {}
    for f_idx, fold in enumerate(dev_folds):
        for idx in fold["test_indices"]:
            example_to_fold[idx] = f_idx

    dev_indices = np.array([i for f in dev_folds for i in f["test_indices"]])
    
    qa_meta = {}
    for i, ex in enumerate(qa_data):
        qa_meta[i] = {
            "label": 1 if ex["label"] == "confabulated" else 0,
            "source": ex["source"],
            "group_id": raw_groups[i],
            "popularity": float(ex.get("popularity") or 0)
        }

    popqa_dev = [(i, qa_meta[i]["popularity"]) for i in dev_indices if qa_meta[i]["source"] == "popqa"]
    pops = [p for _, p in popqa_dev]
    bounds = np.percentile(pops, [33.3, 66.7])
    print(f"PopQA dev examples: {len(popqa_dev)}, tercile bounds: {bounds}")

    terciles = {
        "low": np.array([i for i, p in popqa_dev if p <= bounds[0]]),
        "mid": np.array([i for i, p in popqa_dev if bounds[0] < p <= bounds[1]]),
        "high": np.array([i for i, p in popqa_dev if p > bounds[1]]),
    }
    for k, v in terciles.items():
        print(f"  Tercile {k}: N={len(v)}")

    # Load models
    models_oof = {}

    # K6 Part 1
    k6a_f = base_kag / "K6_part1" / "k6a_mlp_part1_results.json"
    if k6a_f.exists():
        k6a = json.load(open(k6a_f, "r", encoding="utf-8"))
        for m in ["rta_6feat", "rta_128feat", "final_layer_only"]:
            if m in k6a:
                models_oof[m] = {p["idx"]: p["score"] for p in k6a[m]["oof_predictions"]}

    # K6 Part 2
    k6b_f = base_kag / "K6_part2" / "k6b_mlp_part2_results.json"
    if k6b_f.exists():
        k6b = json.load(open(k6b_f, "r", encoding="utf-8"))
        for m in ["confounds_plus_rta6", "confounds_plus_rta128"]:
            if m in k6b:
                models_oof[m] = {p["idx"]: p["score"] for p in k6b[m]["oof_predictions"]}

    # K5b
    k5b_oof_f = base_kag / "K5b" / "k5b_oof_predictions.json"
    if k5b_oof_f.exists():
        k5b_data = json.load(open(k5b_oof_f, "r", encoding="utf-8"))
        models_oof["m14_full_40k"] = {p["example_idx"]: p["score"] for p in k5b_data["m14_full_40k"]}

    # K5
    k5_oof_f = base_kag / "K5" / "k5_oof_predictions.json"
    if k5_oof_f.exists():
        k5_data = json.load(open(k5_oof_f, "r", encoding="utf-8"))
        models_oof["m14_fold_strict_pca"] = {p["example_idx"]: p["score"] for p in k5_data["m14_fold_strict_pca"]}
        models_oof["m13_layer31"] = {p["example_idx"]: p["score"] for p in k5_data["m13_layer31"]}

    # K3
    k3_oof_f = base_kag / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json"
    if k3_oof_f.exists():
        k3_data = json.load(open(k3_oof_f, "r", encoding="utf-8"))
        models_oof["all_confounds"] = {p["example_idx"]: p["score"] for p in k3_data["all_confounds"]}
        models_oof["m14_k3_baseline"] = {p["example_idx"]: p["score"] for p in k3_data["hidden_probe_concat"]}
        models_oof["hidden_probe_best_layer"] = {p["example_idx"]: p["score"] for p in k3_data["hidden_probe_best_layer"]}

    target_models = [
        "rta_128feat",
        "rta_6feat",
        "confounds_plus_rta128",
        "confounds_plus_rta6",
        "all_confounds",
        "hidden_probe_best_layer",
        "m13_layer31",
        "m14_k3_baseline",
        "m14_full_40k",
        "m14_fold_strict_pca"
    ]

    results = {}
    print("\nComputing per-fold rank-normalized tercile AUROCs...")

    for mid in target_models:
        if mid not in models_oof:
            print(f"Skipping {mid} (not found in OOF dict)")
            continue

        oof_map = models_oof[mid]
        # 1. Compute per-fold rank normalization across all dev examples
        rank_norm_scores_dev = rank_normalize_by_fold(dev_indices, oof_map, example_to_fold)
        dev_idx_to_rn_score = {dev_indices[k]: rank_norm_scores_dev[k] for k in range(len(dev_indices))}

        results[mid] = {}
        for t_name, t_indices in terciles.items():
            y_sub = np.array([qa_meta[idx]["label"] for idx in t_indices])
            s_sub = np.array([dev_idx_to_rn_score[idx] for idx in t_indices])
            g_sub = np.array([qa_meta[idx]["group_id"] for idx in t_indices])

            rng = np.random.RandomState(SEED)
            pt, lo, hi = group_bootstrap_auc(y_sub, s_sub, g_sub, rng)
            results[mid][t_name] = {
                "auroc": pt,
                "ci_95": [lo, hi],
                "str": f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"
            }
        print(f"  {mid:25s}: Low={results[mid]['low']['str']} | Mid={results[mid]['mid']['str']} | High={results[mid]['high']['str']}")

    out_file = root / "evaluation" / "results" / "pop_terciles_rank_norm_v3.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved rank-normalized tercile metrics to {out_file}")

if __name__ == "__main__":
    main()
