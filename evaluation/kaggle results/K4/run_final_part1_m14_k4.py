"""
run_final_part1_m14_k4.py
Standalone CPU runner for Notebook K4.
Reruns M14 (Concatenated Hidden Probe) under Nested Stratified Group Cross-Validation.

Evaluates 3 variants:
1. m14_k3_baseline: Loaded from K3 results (global PCA(256) on dev_idx).
2. m14_full_40k: Full 40,960-dim unreduced representation trained with LogisticRegression
   under identical hyperparameters and C grid as M13.
3. m14_fold_strict_pca: PCA(256) fit strictly inside each inner fold and each outer fold (zero leakage).

Features:
- Prints side-by-side hyperparameter parity between M13 and K4.
- Checkpoints progress after each outer fold to disk.
- Tracks and logs ConvergenceWarning counts.
- Sequential inner CV (n_jobs=1) to eliminate joblib /tmp disk memmapping crashes.
- Ultra-robust multi-path resolution for Kaggle dataset hierarchies.
"""

import os
import sys
import time
import json
import warnings
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
LOGREG_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

def print_settings_comparison():
    print("=" * 80)
    print("HYPERPARAMETER AND CONFIGURATION PARITY COMPARISON")
    print("=" * 80)
    print(f"{'Setting / Parameter':<25} | {'M13 (Best Layer)':<22} | {'K4 (Full 40k)':<22} | {'K4 (Fold PCA)':<22}")
    print("-" * 80)
    print(f"{'Classifier':<25} | {'LogisticRegression':<22} | {'LogisticRegression':<22} | {'LogisticRegression':<22}")
    print(f"{'Solver':<25} | {'lbfgs':<22} | {'lbfgs':<22} | {'lbfgs':<22}")
    print(f"{'Class Weight':<25} | {'balanced':<22} | {'balanced':<22} | {'balanced':<22}")
    print(f"{'Max Iterations':<25} | {'2,000':<22} | {'2,000':<22} | {'2,000':<22}")
    print(f"{'Random State':<25} | {'42':<22} | {'42':<22} | {'42':<22}")
    print(f"{'C Grid':<25} | {'[0.01..100.0]':<22} | {'[0.01..100.0]':<22} | {'[0.01..100.0]':<22}")
    print(f"{'Scaling':<25} | {'StandardScaler()':<22} | {'StandardScaler()':<22} | {'StandardScaler()':<22}")
    print(f"{'Feature Dimension':<25} | {'5,120 (Layer 31)':<22} | {'40,960 (8 layers)':<22} | {'256 (PCA)':<22}")
    print(f"{'PCA Placement':<25} | {'None':<22} | {'None':<22} | {'Strict Inner Folds':<22}")
    print(f"{'Execution Mode':<25} | {'Sequential (n_jobs=1)':<22} | {'Sequential (n_jobs=1)':<22} | {'Sequential (n_jobs=1)':<22}")
    print("=" * 80)
    print("TIMING NOTE: The 530 s/fold figure was measured during sequential execution profiling")
    print("of one outer fold (15 LogisticRegression fits with lbfgs on 4,800 x 40,960 features)")
    print("on a Kaggle CPU instance (~35 seconds per individual fit).")
    print("=" * 80)

def find_file(filename: str, candidates: List[str] = None) -> Path:
    """Finds a specific file across candidate paths, subfolders, and /kaggle/input."""
    search_roots = []
    if candidates:
        for c in candidates:
            if c:
                p = Path(c)
                if p.exists():
                    search_roots.append(p)
                    # Also add parent if candidate was a subfolder
                    search_roots.append(p.parent)
                    if p.parent.parent.exists():
                        search_roots.append(p.parent.parent)
    if os.path.exists("/kaggle/input"):
        search_roots.append(Path("/kaggle/input"))
    search_roots.append(Path("."))

    # Remove duplicates while preserving order
    seen = set()
    unique_roots = []
    for r in search_roots:
        resolved = str(r.resolve()) if r.exists() else str(r)
        if resolved not in seen:
            seen.add(resolved)
            unique_roots.append(r)

    for root in unique_roots:
        if not root.exists():
            continue
        # Direct check
        direct = root / filename
        if direct.exists():
            return direct
        # Common subdirectories
        for sub in ["data/processed", "evaluation/results", "results", "hidden-states", "hidden_states"]:
            sub_p = root / sub / filename
            if sub_p.exists():
                return sub_p
        # Glob pattern search
        try:
            matches = list(root.glob(f"**/{filename}"))
            if matches:
                return matches[0]
        except Exception:
            pass

    raise FileNotFoundError(f"Could not find required file '{filename}' across searched locations.")

def find_hidden_states_dir(candidates: List[str] = None) -> Path:
    """Finds directory containing hidden_layer_31_prompt.npy."""
    sample_file = "hidden_layer_31_prompt.npy"
    found_file = find_file(sample_file, candidates)
    return found_file.parent

def find_k3_results_dir(candidates: List[str] = None) -> Path:
    """Finds directory containing nested_cv_results_m13_m15.json if available."""
    try:
        sample_file = "nested_cv_results_m13_m15.json"
        found_file = find_file(sample_file, candidates)
        return found_file.parent
    except Exception:
        return None

def bootstrap_ci(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray,
                 metric_fn, B: int = 2000, alpha: float = 0.05) -> Tuple[float, float, float]:
    rng = np.random.RandomState(42)
    point = metric_fn(y_true, scores)
    unique_groups = np.unique(groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    boot_scores = []
    for _ in range(B):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_indices[g] for g in sampled_groups])
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot_scores.append(metric_fn(y_true[idx], scores[idx]))

    lo = float(np.percentile(boot_scores, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_scores, 100 * (1 - alpha / 2)))
    return float(point), lo, hi

def compute_metrics(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray,
                    sources: np.ndarray = None, B: int = 2000) -> Dict:
    point_auc, auroc_lo, auroc_hi = bootstrap_ci(
        y_true, scores, groups, roc_auc_score, B=B
    )
    point_pr_confab, pr_confab_lo, pr_confab_hi = bootstrap_ci(
        y_true, scores, groups, average_precision_score, B=B
    )
    point_pr_corr, pr_corr_lo, pr_corr_hi = bootstrap_ci(
        1 - y_true, -scores, groups, average_precision_score, B=B
    )

    thresholds = np.linspace(scores.min(), scores.max(), 100)
    baccs = [balanced_accuracy_score(y_true, (scores >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[np.argmax(baccs)])
    best_bacc = float(np.max(baccs))

    y_neg = scores[y_true == 0]
    y_pos = scores[y_true == 1]
    tpr_at_5 = float(np.mean(y_pos >= np.percentile(y_neg, 95))) if len(y_neg) > 0 else 0.0
    tpr_at_10 = float(np.mean(y_pos >= np.percentile(y_neg, 90))) if len(y_neg) > 0 else 0.0

    res = {
        "auroc": point_auc,
        "auroc_ci_lo": auroc_lo,
        "auroc_ci_hi": auroc_hi,
        "auprc_confabulated_positive": point_pr_confab,
        "auprc_confabulated_positive_ci": [pr_confab_lo, pr_confab_hi],
        "auprc_correct_positive": point_pr_corr,
        "auprc_correct_positive_ci": [pr_corr_lo, pr_corr_hi],
        "balanced_accuracy_dev_threshold": best_bacc,
        "dev_optimal_threshold": best_t,
        "tpr_at_5pct_fpr": tpr_at_5,
        "tpr_at_10pct_fpr": tpr_at_10,
    }

    if sources is not None:
        subgroups = []
        for src in ["triviaqa", "popqa"]:
            mask = (sources == src)
            if np.sum(mask) > 0 and len(np.unique(y_true[mask])) >= 2:
                s_auc, s_lo, s_hi = bootstrap_ci(
                    y_true[mask], scores[mask], groups[mask], roc_auc_score, B=B
                )
                subgroups.append({
                    "subgroup": src,
                    "n": int(np.sum(mask)),
                    "auroc": s_auc,
                    "auroc_ci_lo": s_lo,
                    "auroc_ci_hi": s_hi
                })
        res["subgroups"] = subgroups

    return res

def fit_eval_logreg(X_tr: np.ndarray, y_tr: np.ndarray,
                    X_te: np.ndarray, C: float,
                    scaler: StandardScaler = None,
                    warn_tracker: list = None) -> Tuple[np.ndarray, StandardScaler]:
    if scaler is None:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    else:
        X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LogisticRegression(
            C=C, max_iter=2000, class_weight="balanced",
            random_state=42, solver="lbfgs"
        )
        clf.fit(X_tr_s, y_tr)
        if warn_tracker is not None:
            for w in recorded_warnings:
                if issubclass(w.category, ConvergenceWarning):
                    warn_tracker.append(str(w.message))

    preds = clf.predict_proba(X_te_s)[:, 1]
    return preds, scaler

def run_k4_pipeline():
    parser = argparse.ArgumentParser(description="K4 M14 Rerun Pipeline")
    parser.add_argument("--data-dir", type=str, default="/kaggle/input/rta-final-data")
    parser.add_argument("--hidden-states-dir", type=str, default="/kaggle/input/rta-hidden-states")
    parser.add_argument("--k3-results-dir", type=str, default="/kaggle/input/rta-k3-results")
    parser.add_argument("--output-dir", type=str, default="/kaggle/working")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    print_settings_comparison()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Resolving Input Files ---")
    splits_path = find_file("splits.json", [args.data_dir, "evaluation/results", "."])
    group_ids_path = find_file("group_ids.json", [args.data_dir, "evaluation/results", "."])
    qa_path = find_file("labeled_qa.json", [args.data_dir, "data/processed", "."])
    hs_dir = find_hidden_states_dir([args.hidden_states_dir, "hidden_states", "hidden-states", "."])
    k3_dir = find_k3_results_dir([args.k3_results_dir, "K3_analysis/results", "."])

    print(f"  splits.json:        {splits_path}")
    print(f"  group_ids.json:     {group_ids_path}")
    print(f"  labeled_qa.json:    {qa_path}")
    print(f"  Hidden States Dir:  {hs_dir}")
    print(f"  K3 Results Dir:     {k3_dir}")
    print(f"  Output Directory:   {output_dir}")

    # Load splits, groups, labels, metadata
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(group_ids_path, "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups = np.array(group_ids_list, dtype=np.int64)

    with open(qa_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    held_out_idx = np.array(splits["held_out_indices"])
    dev_folds = splits["dev_folds"]
    dev_idx = np.array([i for i in range(len(qa_data)) if i not in set(held_out_idx)])

    labels = np.array([1 if q["label"] == "confabulated" else 0 for q in qa_data])
    sources = np.array([q["source"] for q in qa_data])

    print(f"\nTotal QA examples: {len(qa_data)} (Dev: {len(dev_idx)}, Held-Out: {len(held_out_idx)})")

    # Load hidden states and construct 40,960 concat array
    print("\nLoading hidden-state arrays from 8 layers...")
    hs_layers = {}
    for L in LAYERS:
        hp_path = hs_dir / f"hidden_layer_{L}_prompt.npy"
        if not hp_path.exists():
            hp_path = hs_dir / f"layer_{L}_prompt.npy"
        ha_path = hs_dir / f"hidden_layer_{L}_answer.npy"
        if not ha_path.exists():
            ha_path = hs_dir / f"layer_{L}_answer.npy"

        hp = np.load(hp_path).astype(np.float32)
        ha = np.load(ha_path).astype(np.float32)
        hs_layers[L] = np.concatenate([hp, ha], axis=1) # (6000, 5120)
        print(f"  Layer {L:2d}: prompt {hp.shape} + answer {ha.shape} -> {hs_layers[L].shape}")

    X_full_40k = np.concatenate([hs_layers[L] for L in LAYERS], axis=1).astype(np.float32)
    print(f"\nConstructed full concat hidden states: {X_full_40k.shape} ({X_full_40k.nbytes / (1024**3):.2f} GB RAM)")

    # Checkpoint file setup
    ckpt_file = output_dir / "m14_k4_checkpoint.json"
    ckpt_data = {"outer_folds_full_40k": {}, "outer_folds_fold_pca": {}, "convergence_warnings": []}
    if args.resume and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                ckpt_data = json.load(f)
            print(f"Loaded existing checkpoint with outer folds: full40k={list(ckpt_data['outer_folds_full_40k'].keys())}, pca={list(ckpt_data['outer_folds_fold_pca'].keys())}")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")

    conv_warnings = ckpt_data.get("convergence_warnings", [])

    # Pre-generate inner splits per outer fold for reproducibility
    outer_fold_inners = {}
    for fi, fold in enumerate(dev_folds):
        otr = np.array(fold["train_indices"])
        sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
        outer_fold_inners[fi] = list(sgkf.split(X_full_40k[otr], labels[otr], groups[otr]))

    oof_preds_full_40k = []
    oof_preds_fold_pca = []
    full_40k_fold_cfgs = {}
    fold_pca_fold_cfgs = {}

    # Run Nested CV outer folds
    print("\n" + "=" * 60)
    print("STARTING NESTED CROSS-VALIDATION (5 OUTER FOLDS)")
    print("=" * 60)

    for fi, fold in enumerate(dev_folds):
        fi_str = str(fi)
        otr = np.array(fold["train_indices"])
        ote = np.array(fold["test_indices"])
        print(f"\n>>> [OUTER FOLD {fi+1}/{len(dev_folds)}] Train N={len(otr)}, Test N={len(ote)}")
        t_fold_start = time.time()

        # ── Variant 2: Full 40k Unreduced ─────────────────────────────────────
        if fi_str in ckpt_data["outer_folds_full_40k"]:
            print(f"  [full_40k] Fold {fi} already completed in checkpoint - skipping.")
            fres = ckpt_data["outer_folds_full_40k"][fi_str]
            full_40k_fold_cfgs[fi] = (fres["best_C"], fres["best_inner_auroc"])
            for idx, p in zip(ote, fres["test_preds"]):
                oof_preds_full_40k.append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
        else:
            print(f"  [full_40k] Inner CV across {len(LOGREG_C_GRID)} C values on {N_INNER_FOLDS} folds...")
            c_scores = {}
            for C in LOGREG_C_GRID:
                inner_aurocs = []
                for itr_rel, iva_rel in outer_fold_inners[fi]:
                    itr, iva = otr[itr_rel], otr[iva_rel]
                    preds_val, _ = fit_eval_logreg(
                        X_full_40k[itr], labels[itr], X_full_40k[iva], C=C, warn_tracker=conv_warnings
                    )
                    inner_aurocs.append(roc_auc_score(labels[iva], preds_val))
                c_scores[C] = float(np.mean(inner_aurocs))
                print(f"    C={C:6.2f} -> mean inner AUROC: {c_scores[C]:.4f}")

            best_C_full = max(c_scores, key=c_scores.get)
            best_inner_auc_full = c_scores[best_C_full]
            full_40k_fold_cfgs[fi] = (best_C_full, best_inner_auc_full)
            print(f"  [full_40k] Selected C={best_C_full} (inner AUROC={best_inner_auc_full:.4f}). Training on full outer train set...")

            preds_ote_full, _ = fit_eval_logreg(
                X_full_40k[otr], labels[otr], X_full_40k[ote], C=best_C_full, warn_tracker=conv_warnings
            )
            outer_fold_auc_full = roc_auc_score(labels[ote], preds_ote_full)
            print(f"  [full_40k] Fold {fi} Outer Test AUROC: {outer_fold_auc_full:.4f}")

            ckpt_data["outer_folds_full_40k"][fi_str] = {
                "best_C": best_C_full,
                "best_inner_auroc": best_inner_auc_full,
                "outer_auroc": float(outer_fold_auc_full),
                "test_preds": [float(p) for p in preds_ote_full],
                "c_scores": c_scores
            }
            for idx, p in zip(ote, preds_ote_full):
                oof_preds_full_40k.append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        # ── Variant 3: Strict Inner-Fold PCA(256) ─────────────────────────────
        if fi_str in ckpt_data["outer_folds_fold_pca"]:
            print(f"  [fold_pca] Fold {fi} already completed in checkpoint - skipping.")
            fres = ckpt_data["outer_folds_fold_pca"][fi_str]
            fold_pca_fold_cfgs[fi] = (fres["best_C"], fres["best_inner_auroc"])
            for idx, p in zip(ote, fres["test_preds"]):
                oof_preds_fold_pca.append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
        else:
            print(f"  [fold_pca] Inner CV with PCA(256) fit strictly inside each inner fold...")
            c_scores_pca = {}
            for C in LOGREG_C_GRID:
                inner_aurocs_pca = []
                for itr_rel, iva_rel in outer_fold_inners[fi]:
                    itr, iva = otr[itr_rel], otr[iva_rel]
                    pca_inner = PCA(n_components=256, random_state=42)
                    X_itr_pca = pca_inner.fit_transform(X_full_40k[itr]).astype(np.float32)
                    X_iva_pca = pca_inner.transform(X_full_40k[iva]).astype(np.float32)

                    preds_val_pca, _ = fit_eval_logreg(
                        X_itr_pca, labels[itr], X_iva_pca, C=C, warn_tracker=conv_warnings
                    )
                    inner_aurocs_pca.append(roc_auc_score(labels[iva], preds_val_pca))
                c_scores_pca[C] = float(np.mean(inner_aurocs_pca))
                print(f"    C={C:6.2f} (PCA) -> mean inner AUROC: {c_scores_pca[C]:.4f}")

            best_C_pca = max(c_scores_pca, key=c_scores_pca.get)
            best_inner_auc_pca = c_scores_pca[best_C_pca]
            fold_pca_fold_cfgs[fi] = (best_C_pca, best_inner_auc_pca)
            print(f"  [fold_pca] Selected C={best_C_pca} (inner AUROC={best_inner_auc_pca:.4f}). Fitting PCA(256) on outer train set...")

            pca_outer = PCA(n_components=256, random_state=42)
            X_otr_pca = pca_outer.fit_transform(X_full_40k[otr]).astype(np.float32)
            X_ote_pca = pca_outer.transform(X_full_40k[ote]).astype(np.float32)

            preds_ote_pca, _ = fit_eval_logreg(
                X_otr_pca, labels[otr], X_ote_pca, C=best_C_pca, warn_tracker=conv_warnings
            )
            outer_fold_auc_pca = roc_auc_score(labels[ote], preds_ote_pca)
            print(f"  [fold_pca] Fold {fi} Outer Test AUROC: {outer_fold_auc_pca:.4f}")

            ckpt_data["outer_folds_fold_pca"][fi_str] = {
                "best_C": best_C_pca,
                "best_inner_auroc": best_inner_auc_pca,
                "outer_auroc": float(outer_fold_auc_pca),
                "test_preds": [float(p) for p in preds_ote_pca],
                "c_scores": c_scores_pca
            }
            for idx, p in zip(ote, preds_ote_pca):
                oof_preds_fold_pca.append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        # Save checkpoint after outer fold
        ckpt_data["convergence_warnings"] = conv_warnings
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(ckpt_data, f, indent=2)
        print(f"  Saved outer fold {fi} checkpoint in {time.time() - t_fold_start:.1f}s.")

    # ── Held-Out Evaluations ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HELD-OUT EVALUATION (N=1,185)")
    print("=" * 60)

    # 1. Full 40k Held-out
    all_c_inner_scores_full = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_full_40k"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_inner_scores_full[float(C_str)].append(sc)
    best_overall_C_full = max(all_c_inner_scores_full, key=lambda c: np.mean(all_c_inner_scores_full[c]))
    print(f"[full_40k] Best overall C for held-out: {best_overall_C_full} (mean inner={np.mean(all_c_inner_scores_full[best_overall_C_full]):.4f})")

    preds_held_full, _ = fit_eval_logreg(
        X_full_40k[dev_idx], labels[dev_idx], X_full_40k[held_out_idx], C=best_overall_C_full, warn_tracker=conv_warnings
    )
    held_preds_full_40k = [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_full)]

    # 2. Fold PCA Held-out
    all_c_inner_scores_pca = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_fold_pca"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_inner_scores_pca[float(C_str)].append(sc)
    best_overall_C_pca = max(all_c_inner_scores_pca, key=lambda c: np.mean(all_c_inner_scores_pca[c]))
    print(f"[fold_pca] Best overall C for held-out: {best_overall_C_pca} (mean inner={np.mean(all_c_inner_scores_pca[best_overall_C_pca]):.4f})")

    pca_held = PCA(n_components=256, random_state=42)
    X_dev_pca = pca_held.fit_transform(X_full_40k[dev_idx]).astype(np.float32)
    X_held_pca = pca_held.transform(X_full_40k[held_out_idx]).astype(np.float32)

    preds_held_pca, _ = fit_eval_logreg(
        X_dev_pca, labels[dev_idx], X_held_pca, C=best_overall_C_pca, warn_tracker=conv_warnings
    )
    held_preds_fold_pca = [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_pca)]

    # 3. K3 Baseline (Variant 1)
    k3_baseline_metrics = None
    k3_baseline_held_metrics = None
    if k3_dir is not None:
        try:
            with open(k3_dir / "nested_cv_results_m13_m15.json", "r", encoding="utf-8") as f:
                k3_m13_15 = json.load(f)
                if "hidden_probe_concat" in k3_m13_15:
                    k3_baseline_metrics = k3_m13_15["hidden_probe_concat"]
            with open(k3_dir / "heldout_metrics.json", "r", encoding="utf-8") as f:
                k3_held = json.load(f)
                if "hidden_probe_concat" in k3_held:
                    k3_baseline_held_metrics = k3_held["hidden_probe_concat"]
        except Exception as e:
            print(f"Note: K3 baseline could not be directly loaded: {e}")

    # ── Compute Final Summary Metrics ─────────────────────────────────────────
    print("\nComputing final nested CV dev and held-out metrics (group bootstrap B=2000)...")

    oof_sorted_full = sorted(oof_preds_full_40k, key=lambda x: x["example_idx"])
    y_dev = np.array([p["y_true"] for p in oof_sorted_full])
    scores_dev_full = np.array([p["score"] for p in oof_sorted_full])
    groups_dev = np.array([p["group_id"] for p in oof_sorted_full])
    sources_dev = np.array([qa_data[p["example_idx"]]["source"] for p in oof_sorted_full])

    oof_sorted_pca = sorted(oof_preds_fold_pca, key=lambda x: x["example_idx"])
    scores_dev_pca = np.array([p["score"] for p in oof_sorted_pca])

    dev_metrics_full_40k = compute_metrics(y_dev, scores_dev_full, groups_dev, sources_dev)
    dev_metrics_fold_pca = compute_metrics(y_dev, scores_dev_pca, groups_dev, sources_dev)

    y_held = np.array([p["y_true"] for p in held_preds_full_40k])
    scores_held_full = np.array([p["score"] for p in held_preds_full_40k])
    scores_held_pca = np.array([p["score"] for p in held_preds_fold_pca])
    groups_held = groups[held_out_idx]
    sources_held = np.array([qa_data[idx]["source"] for idx in held_out_idx])

    held_metrics_full_40k = compute_metrics(y_held, scores_held_full, groups_held, sources_held)
    held_metrics_fold_pca = compute_metrics(y_held, scores_held_pca, groups_held, sources_held)

    final_results = {
        "metadata": {
            "execution": "K4 CPU-only standalone rerun",
            "feature_dim_full_40k": 40960,
            "feature_dim_fold_pca": 256,
            "total_convergence_warnings": len(conv_warnings),
            "layers": LAYERS,
            "baseline_note": "M13 and M15 share the identical Layer 31 residual stream representation (5,120 dims) and are treated as a single baseline."
        },
        "models": {
            "m14_full_40k": {
                "description": "Full 40,960-dim concatenated hidden states across 8 layers, LogisticRegression without PCA, nested CV",
                "best_overall_config": {"C": best_overall_C_full},
                "dev_metrics": dev_metrics_full_40k,
                "heldout_metrics": held_metrics_full_40k
            },
            "m14_fold_strict_pca": {
                "description": "PCA(256) fitted strictly inside each inner and outer training fold with zero outer-fold leakage, LogisticRegression, nested CV",
                "best_overall_config": {"C": best_overall_C_pca},
                "dev_metrics": dev_metrics_fold_pca,
                "heldout_metrics": held_metrics_fold_pca
            }
        }
    }

    if k3_baseline_metrics is not None:
        final_results["models"]["m14_k3_baseline"] = {
            "description": "Original K3 baseline with global PCA(256) fitted across dev_idx before cross-validation",
            "dev_metrics": k3_baseline_metrics,
            "heldout_metrics": k3_baseline_held_metrics
        }

    # Print summary table
    print("\n" + "=" * 80)
    print("M14 COMPARATIVE RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Variant':<25} | {'Dev Nested-CV AUROC (95% CI)':<30} | {'Held-Out AUROC (95% CI)':<30}")
    print("-" * 80)
    if "m14_k3_baseline" in final_results["models"] and final_results["models"]["m14_k3_baseline"]["dev_metrics"]:
        m = final_results["models"]["m14_k3_baseline"]
        dev_str = f"{m['dev_metrics']['auroc']:.4f} [{m['dev_metrics']['auroc_ci_lo']:.4f}, {m['dev_metrics']['auroc_ci_hi']:.4f}]"
        held_str = f"{m['heldout_metrics']['auroc']:.4f} [{m['heldout_metrics']['auroc_ci_lo']:.4f}, {m['heldout_metrics']['auroc_ci_hi']:.4f}]" if m['heldout_metrics'] else "N/A"
        print(f"{'m14_k3_baseline (PCA glob)':<25} | {dev_str:<30} | {held_str:<30}")

    m_f = final_results["models"]["m14_full_40k"]
    dev_f_str = f"{m_f['dev_metrics']['auroc']:.4f} [{m_f['dev_metrics']['auroc_ci_lo']:.4f}, {m_f['dev_metrics']['auroc_ci_hi']:.4f}]"
    held_f_str = f"{m_f['heldout_metrics']['auroc']:.4f} [{m_f['heldout_metrics']['auroc_ci_lo']:.4f}, {m_f['heldout_metrics']['auroc_ci_hi']:.4f}]"
    print(f"{'m14_full_40k (No PCA)':<25} | {dev_f_str:<30} | {held_f_str:<30}")

    m_p = final_results["models"]["m14_fold_strict_pca"]
    dev_p_str = f"{m_p['dev_metrics']['auroc']:.4f} [{m_p['dev_metrics']['auroc_ci_lo']:.4f}, {m_p['dev_metrics']['auroc_ci_hi']:.4f}]"
    held_p_str = f"{m_p['heldout_metrics']['auroc']:.4f} [{m_p['heldout_metrics']['auroc_ci_lo']:.4f}, {m_p['heldout_metrics']['auroc_ci_hi']:.4f}]"
    print(f"{'m14_fold_strict_pca (PCA leak-free)':<25} | {dev_p_str:<30} | {held_p_str:<30}")
    print("=" * 80)
    print(f"Total Convergence Warnings recorded across all fits: {len(conv_warnings)}")

    # Save outputs
    res_file = output_dir / "nested_cv_results_m14_k4.json"
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    oof_file = output_dir / "m14_k4_oof_predictions.json"
    with open(oof_file, "w", encoding="utf-8") as f:
        json.dump({
            "m14_full_40k": oof_preds_full_40k,
            "m14_fold_strict_pca": oof_preds_fold_pca
        }, f, indent=1)

    held_file = output_dir / "m14_k4_heldout_predictions.json"
    with open(held_file, "w", encoding="utf-8") as f:
        json.dump({
            "m14_full_40k": held_preds_full_40k,
            "m14_fold_strict_pca": held_preds_fold_pca
        }, f, indent=1)

    print(f"\nSaved all K4 outputs successfully:")
    print(f"  - {res_file}")
    print(f"  - {oof_file}")
    print(f"  - {held_file}")
    print("K4 execution complete.")

if __name__ == "__main__":
    run_k4_pipeline()
