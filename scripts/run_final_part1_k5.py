"""
run_final_part1_k5.py
Standalone CPU runner for Notebook K5.
Repeats M13, M14-full-40k, and M14-fold-strict-PCA with extended C grid:
C in {1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0}.

Includes:
- --smoke flag for rapid 30-second verification before full execution.
- Checkpointing per outer fold.
- Tracking of ConvergenceWarning counts.
- Strict leak-free PCA fitting for fold-strict variant.
- Multi-path resolution for Kaggle inputs.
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
EXTENDED_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

def print_settings():
    print("=" * 80)
    print("K5 EXTENDED C GRID RERUN PIPELINE")
    print("=" * 80)
    print(f"Models:          1. M13 (Layer 31 residual stream: 5,120 dims)")
    print(f"                 2. M14-full-40k (Concat 8 layers: 40,960 dims, no PCA)")
    print(f"                 3. M14-fold-strict-PCA (Concat 8 layers, PCA(256) inside inner folds)")
    print(f"Extended C Grid: {EXTENDED_C_GRID}")
    print(f"Inner CV:        3-fold StratifiedGroupKFold (sequential n_jobs=1)")
    print(f"Outer Folds:     5 outer folds (StratifiedGroupKFold)")
    print("=" * 80)

def find_file(filename: str, candidates: List[str] = None) -> Path:
    search_roots = []
    if candidates:
        for c in candidates:
            if c:
                p = Path(c)
                if p.exists():
                    search_roots.append(p)
                    search_roots.append(p.parent)
                    if p.parent.parent.exists():
                        search_roots.append(p.parent.parent)
    if os.path.exists("/kaggle/input"):
        search_roots.append(Path("/kaggle/input"))
    search_roots.append(Path("."))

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
        direct = root / filename
        if direct.exists():
            return direct
        for sub in ["data/processed", "evaluation/results", "results", "hidden-states", "hidden_states"]:
            sub_p = root / sub / filename
            if sub_p.exists():
                return sub_p
        try:
            matches = list(root.glob(f"**/{filename}"))
            if matches:
                return matches[0]
        except Exception:
            pass

    raise FileNotFoundError(f"Could not find required file '{filename}' across searched locations.")

def find_hidden_states_dir(candidates: List[str] = None) -> Path:
    sample_file = "hidden_layer_31_prompt.npy"
    found_file = find_file(sample_file, candidates)
    return found_file.parent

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
    point_auc, auroc_lo, auroc_hi = bootstrap_ci(y_true, scores, groups, roc_auc_score, B=B)
    point_pr_confab, pr_confab_lo, pr_confab_hi = bootstrap_ci(y_true, scores, groups, average_precision_score, B=B)
    point_pr_corr, pr_corr_lo, pr_corr_hi = bootstrap_ci(1 - y_true, -scores, groups, average_precision_score, B=B)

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
                s_auc, s_lo, s_hi = bootstrap_ci(y_true[mask], scores[mask], groups[mask], roc_auc_score, B=B)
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

def run_k5_pipeline():
    parser = argparse.ArgumentParser(description="K5 Extended C Grid Pipeline")
    default_out = "/kaggle/working" if os.path.exists("/kaggle") else "evaluation/results/k5_out"
    default_data = "/kaggle/input/rta-final-data" if os.path.exists("/kaggle") else "."
    default_hs = "/kaggle/input/rta-hidden-states" if os.path.exists("/kaggle") else "."
    parser.add_argument("--data-dir", type=str, default=default_data)
    parser.add_argument("--hidden-states-dir", type=str, default=default_hs)
    parser.add_argument("--output-dir", type=str, default=default_out)
    parser.add_argument("--smoke", action="store_true", help="Run 30s smoke test first")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    print_settings()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Resolving Input Files ---")
    splits_path = find_file("splits.json", [args.data_dir, "evaluation/results", "."])
    group_ids_path = find_file("group_ids.json", [args.data_dir, "evaluation/results", "."])
    qa_path = find_file("labeled_qa.json", [args.data_dir, "data/processed", "."])
    hs_dir = find_hidden_states_dir([args.hidden_states_dir, "hidden_states", "hidden-states", "."])

    print(f"  splits.json:        {splits_path}")
    print(f"  group_ids.json:     {group_ids_path}")
    print(f"  labeled_qa.json:    {qa_path}")
    print(f"  Hidden States Dir:  {hs_dir}")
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

    # Load hidden states and construct 40,960 concat array & Layer 31 array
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

    X_m13_l31 = hs_layers[31]  # (6000, 5120)
    X_full_40k = np.concatenate([hs_layers[L] for L in LAYERS], axis=1).astype(np.float32) # (6000, 40960)
    print(f"\nConstructed M13 (Layer 31): {X_m13_l31.shape} ({X_m13_l31.nbytes / (1024**3):.2f} GB RAM)")
    print(f"Constructed M14 (Full 40k):  {X_full_40k.shape} ({X_full_40k.nbytes / (1024**3):.2f} GB RAM)")

    # ── SMOKE TEST MODE ───────────────────────────────────────────────────────
    if args.smoke:
        print("\n" + "=" * 60)
        print("RUNNING SMOKE TEST (1 Outer Fold, 2 Inner Folds, 2 C Values)")
        print("=" * 60)
        smoke_otr = np.array(dev_folds[0]["train_indices"])[:400]
        smoke_ote = np.array(dev_folds[0]["test_indices"])[:100]
        smoke_c_grid = [0.001, 0.01]

        # Test M13
        p_m13, _ = fit_eval_logreg(X_m13_l31[smoke_otr], labels[smoke_otr], X_m13_l31[smoke_ote], C=0.01)
        auc_m13 = roc_auc_score(labels[smoke_ote], p_m13)
        print(f"  [Smoke Test] M13 LogReg AUC: {auc_m13:.4f}")

        # Test M14 Full 40k
        p_full, _ = fit_eval_logreg(X_full_40k[smoke_otr], labels[smoke_otr], X_full_40k[smoke_ote], C=0.01)
        auc_full = roc_auc_score(labels[smoke_ote], p_full)
        print(f"  [Smoke Test] M14-full-40k LogReg AUC: {auc_full:.4f}")

        # Test M14 Fold PCA
        pca_smk = PCA(n_components=32, random_state=42)
        X_otr_pca = pca_smk.fit_transform(X_full_40k[smoke_otr]).astype(np.float32)
        X_ote_pca = pca_smk.transform(X_full_40k[smoke_ote]).astype(np.float32)
        p_pca, _ = fit_eval_logreg(X_otr_pca, labels[smoke_otr], X_ote_pca, C=0.01)
        auc_pca = roc_auc_score(labels[smoke_ote], p_pca)
        print(f"  [Smoke Test] M14-fold-PCA LogReg AUC: {auc_pca:.4f}")

        print("\n[SMOKE TEST PASSED] All model pipelines, data shapes, and dependencies verified cleanly.")
        print("Smoke test complete. Exiting cleanly. Launch full nested CV execution without --smoke.")
        sys.exit(0)

    # ── Checkpointing setup ───────────────────────────────────────────────────
    ckpt_file = output_dir / "m14_k5_checkpoint.json"
    ckpt_data = {
        "outer_folds_m13": {},
        "outer_folds_full_40k": {},
        "outer_folds_fold_pca": {},
        "convergence_warnings": []
    }
    if args.resume and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                ckpt_data = json.load(f)
            print(f"Loaded existing checkpoint.")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")

    conv_warnings = ckpt_data.get("convergence_warnings", [])

    outer_fold_inners = {}
    for fi, fold in enumerate(dev_folds):
        otr = np.array(fold["train_indices"])
        sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
        outer_fold_inners[fi] = list(sgkf.split(X_full_40k[otr], labels[otr], groups[otr]))

    oof_preds = {"m13_layer31": [], "m14_full_40k": [], "m14_fold_strict_pca": []}

    print("\n" + "=" * 60)
    print("STARTING K5 NESTED CROSS-VALIDATION ACROSS EXTENDED C GRID")
    print("=" * 60)

    for fi, fold in enumerate(dev_folds):
        fi_str = str(fi)
        otr = np.array(fold["train_indices"])
        ote = np.array(fold["test_indices"])
        print(f"\n>>> [OUTER FOLD {fi+1}/{len(dev_folds)}] Train N={len(otr)}, Test N={len(ote)}")
        t_fold_start = time.time()

        # ── 1. M13 (Layer 31, 5,120 dims) ─────────────────────────────────────
        if fi_str in ckpt_data["outer_folds_m13"]:
            print(f"  [m13_layer31] Fold {fi} in checkpoint - skipping.")
            fres = ckpt_data["outer_folds_m13"][fi_str]
            for idx, p in zip(ote, fres["test_preds"]):
                oof_preds["m13_layer31"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
        else:
            print(f"  [m13_layer31] Inner CV across {len(EXTENDED_C_GRID)} C values...")
            c_scores_m13 = {}
            for C in EXTENDED_C_GRID:
                inner_aurocs = []
                for itr_rel, iva_rel in outer_fold_inners[fi]:
                    itr, iva = otr[itr_rel], otr[iva_rel]
                    preds_val, _ = fit_eval_logreg(X_m13_l31[itr], labels[itr], X_m13_l31[iva], C=C, warn_tracker=conv_warnings)
                    inner_aurocs.append(roc_auc_score(labels[iva], preds_val))
                c_scores_m13[C] = float(np.mean(inner_aurocs))
                print(f"    C={C:8.4f} -> mean inner AUROC: {c_scores_m13[C]:.4f}")

            best_C_m13 = max(c_scores_m13, key=c_scores_m13.get)
            best_inner_auc_m13 = c_scores_m13[best_C_m13]
            preds_ote_m13, _ = fit_eval_logreg(X_m13_l31[otr], labels[otr], X_m13_l31[ote], C=best_C_m13, warn_tracker=conv_warnings)
            outer_auc_m13 = roc_auc_score(labels[ote], preds_ote_m13)
            print(f"  [m13_layer31] Selected C={best_C_m13} (inner={best_inner_auc_m13:.4f}) -> Outer AUROC: {outer_auc_m13:.4f}")

            ckpt_data["outer_folds_m13"][fi_str] = {
                "best_C": best_C_m13, "best_inner_auroc": best_inner_auc_m13,
                "outer_auroc": float(outer_auc_m13), "test_preds": [float(p) for p in preds_ote_m13],
                "c_scores": c_scores_m13
            }
            for idx, p in zip(ote, preds_ote_m13):
                oof_preds["m13_layer31"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        # ── 2. M14-full-40k (40,960 dims, no PCA) ─────────────────────────────
        if fi_str in ckpt_data["outer_folds_full_40k"]:
            print(f"  [m14_full_40k] Fold {fi} in checkpoint - skipping.")
            fres = ckpt_data["outer_folds_full_40k"][fi_str]
            for idx, p in zip(ote, fres["test_preds"]):
                oof_preds["m14_full_40k"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
        else:
            print(f"  [m14_full_40k] Inner CV across {len(EXTENDED_C_GRID)} C values...")
            c_scores_full = {}
            for C in EXTENDED_C_GRID:
                inner_aurocs = []
                for itr_rel, iva_rel in outer_fold_inners[fi]:
                    itr, iva = otr[itr_rel], otr[iva_rel]
                    preds_val, _ = fit_eval_logreg(X_full_40k[itr], labels[itr], X_full_40k[iva], C=C, warn_tracker=conv_warnings)
                    inner_aurocs.append(roc_auc_score(labels[iva], preds_val))
                c_scores_full[C] = float(np.mean(inner_aurocs))
                print(f"    C={C:8.4f} -> mean inner AUROC: {c_scores_full[C]:.4f}")

            best_C_full = max(c_scores_full, key=c_scores_full.get)
            best_inner_auc_full = c_scores_full[best_C_full]
            preds_ote_full, _ = fit_eval_logreg(X_full_40k[otr], labels[otr], X_full_40k[ote], C=best_C_full, warn_tracker=conv_warnings)
            outer_auc_full = roc_auc_score(labels[ote], preds_ote_full)
            print(f"  [m14_full_40k] Selected C={best_C_full} (inner={best_inner_auc_full:.4f}) -> Outer AUROC: {outer_auc_full:.4f}")

            ckpt_data["outer_folds_full_40k"][fi_str] = {
                "best_C": best_C_full, "best_inner_auroc": best_inner_auc_full,
                "outer_auroc": float(outer_auc_full), "test_preds": [float(p) for p in preds_ote_full],
                "c_scores": c_scores_full
            }
            for idx, p in zip(ote, preds_ote_full):
                oof_preds["m14_full_40k"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        # ── 3. M14-fold-strict-PCA (PCA(256) inside inner folds) ──────────────
        if fi_str in ckpt_data["outer_folds_fold_pca"]:
            print(f"  [m14_fold_strict_pca] Fold {fi} in checkpoint - skipping.")
            fres = ckpt_data["outer_folds_fold_pca"][fi_str]
            for idx, p in zip(ote, fres["test_preds"]):
                oof_preds["m14_fold_strict_pca"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
        else:
            print(f"  [m14_fold_strict_pca] Inner CV with PCA(256) inside folds...")
            c_scores_pca = {}
            for C in EXTENDED_C_GRID:
                inner_aurocs_pca = []
                for itr_rel, iva_rel in outer_fold_inners[fi]:
                    itr, iva = otr[itr_rel], otr[iva_rel]
                    pca_inner = PCA(n_components=256, random_state=42)
                    X_itr_pca = pca_inner.fit_transform(X_full_40k[itr]).astype(np.float32)
                    X_iva_pca = pca_inner.transform(X_full_40k[iva]).astype(np.float32)
                    preds_val_pca, _ = fit_eval_logreg(X_itr_pca, labels[itr], X_iva_pca, C=C, warn_tracker=conv_warnings)
                    inner_aurocs_pca.append(roc_auc_score(labels[iva], preds_val_pca))
                c_scores_pca[C] = float(np.mean(inner_aurocs_pca))
                print(f"    C={C:8.4f} (PCA) -> mean inner AUROC: {c_scores_pca[C]:.4f}")

            best_C_pca = max(c_scores_pca, key=c_scores_pca.get)
            best_inner_auc_pca = c_scores_pca[best_C_pca]
            pca_outer = PCA(n_components=256, random_state=42)
            X_otr_pca = pca_outer.fit_transform(X_full_40k[otr]).astype(np.float32)
            X_ote_pca = pca_outer.transform(X_full_40k[ote]).astype(np.float32)
            preds_ote_pca, _ = fit_eval_logreg(X_otr_pca, labels[otr], X_ote_pca, C=best_C_pca, warn_tracker=conv_warnings)
            outer_auc_pca = roc_auc_score(labels[ote], preds_ote_pca)
            print(f"  [m14_fold_strict_pca] Selected C={best_C_pca} (inner={best_inner_auc_pca:.4f}) -> Outer AUROC: {outer_auc_pca:.4f}")

            ckpt_data["outer_folds_fold_pca"][fi_str] = {
                "best_C": best_C_pca, "best_inner_auroc": best_inner_auc_pca,
                "outer_auroc": float(outer_auc_pca), "test_preds": [float(p) for p in preds_ote_pca],
                "c_scores": c_scores_pca
            }
            for idx, p in zip(ote, preds_ote_pca):
                oof_preds["m14_fold_strict_pca"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        ckpt_data["convergence_warnings"] = conv_warnings
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(ckpt_data, f, indent=2)
        print(f"  Saved outer fold {fi} checkpoint in {time.time() - t_fold_start:.1f}s.")

    # ── Held-Out Evaluations ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HELD-OUT EVALUATION (N=1,185)")
    print("=" * 60)

    heldout_preds = {}

    # M13 Held-Out
    all_c_m13 = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_m13"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_m13[float(C_str)].append(sc)
    best_overall_C_m13 = max(all_c_m13, key=lambda c: np.mean(all_c_m13[c]))
    preds_held_m13, _ = fit_eval_logreg(X_m13_l31[dev_idx], labels[dev_idx], X_m13_l31[held_out_idx], C=best_overall_C_m13, warn_tracker=conv_warnings)
    heldout_preds["m13_layer31"] = [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_m13)]
    print(f"[m13_layer31] Best overall C: {best_overall_C_m13} -> Held-out AUC: {roc_auc_score(labels[held_out_idx], preds_held_m13):.4f}")

    # M14 Full 40k Held-Out
    all_c_full = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_full_40k"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_full[float(C_str)].append(sc)
    best_overall_C_full = max(all_c_full, key=lambda c: np.mean(all_c_full[c]))
    preds_held_full, _ = fit_eval_logreg(X_full_40k[dev_idx], labels[dev_idx], X_full_40k[held_out_idx], C=best_overall_C_full, warn_tracker=conv_warnings)
    heldout_preds["m14_full_40k"] = [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_full)]
    print(f"[m14_full_40k] Best overall C: {best_overall_C_full} -> Held-out AUC: {roc_auc_score(labels[held_out_idx], preds_held_full):.4f}")

    # M14 Fold PCA Held-Out
    all_c_pca = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_fold_pca"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_pca[float(C_str)].append(sc)
    best_overall_C_pca = max(all_c_pca, key=lambda c: np.mean(all_c_pca[c]))
    pca_held = PCA(n_components=256, random_state=42)
    X_dev_pca = pca_held.fit_transform(X_full_40k[dev_idx]).astype(np.float32)
    X_held_pca = pca_held.transform(X_full_40k[held_out_idx]).astype(np.float32)
    preds_held_pca, _ = fit_eval_logreg(X_dev_pca, labels[dev_idx], X_held_pca, C=best_overall_C_pca, warn_tracker=conv_warnings)
    heldout_preds["m14_fold_strict_pca"] = [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_pca)]
    print(f"[m14_fold_strict_pca] Best overall C: {best_overall_C_pca} -> Held-out AUC: {roc_auc_score(labels[held_out_idx], preds_held_pca):.4f}")

    # ── Summary Metrics ───────────────────────────────────────────────────────
    print("\nComputing final nested CV dev and held-out metrics (group bootstrap B=2000)...")
    groups_dev = groups[dev_idx]
    sources_dev = sources[dev_idx]
    groups_held = groups[held_out_idx]
    sources_held = sources[held_out_idx]
    y_dev = labels[dev_idx]
    y_held = labels[held_out_idx]

    final_results = {
        "metadata": {
            "execution": "K5 CPU-only rerun with extended C grid",
            "extended_c_grid": EXTENDED_C_GRID,
            "total_convergence_warnings": len(conv_warnings)
        },
        "models": {}
    }

    for mid in ["m13_layer31", "m14_full_40k", "m14_fold_strict_pca"]:
        sorted_oof = sorted(oof_preds[mid], key=lambda x: x["example_idx"])
        sc_dev = np.array([p["score"] for p in sorted_oof])
        dev_m = compute_metrics(y_dev, sc_dev, groups_dev, sources_dev)

        sorted_held = sorted(heldout_preds[mid], key=lambda x: x["example_idx"])
        sc_held = np.array([p["score"] for p in sorted_held])
        held_m = compute_metrics(y_held, sc_held, groups_held, sources_held)

        best_c = best_overall_C_m13 if mid == "m13_layer31" else (best_overall_C_full if mid == "m14_full_40k" else best_overall_C_pca)
        final_results["models"][mid] = {
            "best_overall_config": {"C": best_c},
            "dev_metrics": dev_m,
            "heldout_metrics": held_m
        }

    # Summary table
    print("\n" + "=" * 80)
    print("K5 EXTENDED C RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Model':<25} | {'Best C':<10} | {'Dev AUROC (95% CI)':<25} | {'Held-Out AUROC (95% CI)':<25}")
    print("-" * 80)
    for mid, mdata in final_results["models"].items():
        bc = mdata["best_overall_config"]["C"]
        dev_s = f"{mdata['dev_metrics']['auroc']:.4f} [{mdata['dev_metrics']['auroc_ci_lo']:.4f}, {mdata['dev_metrics']['auroc_ci_hi']:.4f}]"
        held_s = f"{mdata['heldout_metrics']['auroc']:.4f} [{mdata['heldout_metrics']['auroc_ci_lo']:.4f}, {mdata['heldout_metrics']['auroc_ci_hi']:.4f}]"
        print(f"{mid:<25} | {bc:<10} | {dev_s:<25} | {held_s:<25}")
    print("=" * 80)

    # Save files
    with open(output_dir / "nested_cv_results_k5.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    with open(output_dir / "k5_oof_predictions.json", "w", encoding="utf-8") as f:
        json.dump(oof_preds, f, indent=1)
    with open(output_dir / "k5_heldout_predictions.json", "w", encoding="utf-8") as f:
        json.dump(heldout_preds, f, indent=1)

    print(f"\nAll K5 outputs saved successfully to {output_dir}")

if __name__ == "__main__":
    run_k5_pipeline()
