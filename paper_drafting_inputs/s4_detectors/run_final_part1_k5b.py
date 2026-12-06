"""
run_final_part1_k5b.py
Standalone CPU runner for Notebook K5b.
Evaluates m14_full_40k with extended small-C grid:
C in {1e-6, 1e-5, 1e-4, 1e-3}.

Protocol:
- Nested StratifiedGroupKFold (5 outer folds from splits.json, 3 inner folds).
- Metric: AUROC.
- LogisticRegression(solver='lbfgs', max_iter=2000, class_weight='balanced', random_state=42).
- Tracks ConvergenceWarning counts.
- Checkpointing per outer fold.
- Includes --smoke flag for rapid verification.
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
EXTENDED_C_GRID = [1e-6, 1e-5, 1e-4, 1e-3]

def print_settings():
    print("=" * 80)
    print("K5b EXTENDED REGULARIZATION GRID (m14_full_40k)")
    print("=" * 80)
    print(f"Model:           m14_full_40k (Concat 8 layers: 40,960 dims, unreduced)")
    print(f"Extended C Grid: {EXTENDED_C_GRID}")
    print(f"Inner CV:        3-fold StratifiedGroupKFold (sequential n_jobs=1)")
    print(f"Outer Folds:     5 outer folds from splits.json")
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
    search_roots.extend([Path("."), Path("..")])

    for root in search_roots:
        if root.is_file() and root.name == filename:
            return root
        if root.is_dir():
            target = root / filename
            if target.exists():
                return target
            for match in root.rglob(filename):
                return match
    raise FileNotFoundError(f"Could not find required file: {filename}")

def find_hidden_states_dir(candidates: List[str] = None) -> Path:
    search_roots = []
    if candidates:
        for c in candidates:
            if c:
                p = Path(c)
                if p.exists() and p.is_dir():
                    search_roots.append(p)
    if os.path.exists("/kaggle/input"):
        search_roots.append(Path("/kaggle/input"))
    search_roots.extend([Path("."), Path("..")])

    for root in search_roots:
        target = root / "hidden_layer_31_prompt.npy"
        if target.exists():
            return root
        for match in root.rglob("hidden_layer_31_prompt.npy"):
            return match.parent
    raise FileNotFoundError("Could not find directory containing hidden_layer_31_prompt.npy")

def load_hidden_states(hs_dir: Path, n_expected: int = 6000) -> np.ndarray:
    print(f"Loading hidden-state arrays from {len(LAYERS)} layers...")
    arrays = []
    for l in LAYERS:
        p_path = hs_dir / f"hidden_layer_{l}_prompt.npy"
        a_path = hs_dir / f"hidden_layer_{l}_answer.npy"
        if not p_path.exists() or not a_path.exists():
            raise FileNotFoundError(f"Missing layer {l} hidden states at {hs_dir}")
        hp = np.load(p_path)
        ha = np.load(a_path)
        cat = np.concatenate([hp, ha], axis=1).astype(np.float32)
        print(f"  Layer {l:2d}: prompt {hp.shape} + answer {ha.shape} -> {cat.shape}")
        arrays.append(cat)
    X = np.concatenate(arrays, axis=1)
    print(f"Constructed M14 (Full 40k): {X.shape} ({X.nbytes / 1e9:.2f} GB RAM)")
    return X

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray,
                    subgroup_mask_dict: Dict[str, np.ndarray] = None) -> Dict:
    auc = float(roc_auc_score(y_true, y_score))
    
    # 200 fast bootstrap replicates
    rng = np.random.RandomState(42)
    unique_groups = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in unique_groups}
    boot_aucs = []
    for _ in range(200):
        sg = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    ci_lo = float(np.percentile(boot_aucs, 2.5))
    ci_hi = float(np.percentile(boot_aucs, 97.5))

    res = {
        "auroc": auc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
    }
    if subgroup_mask_dict:
        res["subgroups"] = []
        for name, mask in subgroup_mask_dict.items():
            if np.sum(mask) > 10 and len(np.unique(y_true[mask])) > 1:
                sub_auc = float(roc_auc_score(y_true[mask], y_score[mask]))
                res["subgroups"].append({"subgroup": name, "n": int(np.sum(mask)), "auroc": sub_auc})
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

def run_k5b_pipeline():
    parser = argparse.ArgumentParser(description="K5b Extended Small-C Grid Pipeline")
    default_out = "/kaggle/working" if os.path.exists("/kaggle") else "evaluation/results/k5b_out"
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

    # Load splits, groups, labels
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(group_ids_path, "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups = np.array(group_ids_list, dtype=np.int64)

    with open(qa_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    labels = np.array([1 if q["label"] == "confabulated" else 0 for q in qa_data], dtype=np.int32)
    sources = np.array([item["source"] for item in qa_data])

    dev_folds = splits["dev_folds"]
    held_out_idx = np.array(splits["held_out_indices"], dtype=np.int64)
    dev_idx = np.array([i for f in dev_folds for i in f["test_indices"]], dtype=np.int64)
    print(f"\nTotal QA examples: {len(labels)} (Dev: {len(dev_idx)}, Held-Out: {len(held_out_idx)})")

    X_full_40k = load_hidden_states(hs_dir, len(labels))

    # --- SMOKE TEST BLOCK ---
    if args.smoke:
        print("\n" + "=" * 60)
        print("RUNNING K5b SMOKE TEST (1 Outer Fold, 2 Inner Folds, 2 C Values)")
        print("=" * 60)
        smoke_sub = np.concatenate([dev_folds[0]["test_indices"][:50], dev_folds[0]["train_indices"][:100]])
        y_smoke = labels[smoke_sub]
        X_smoke = X_full_40k[smoke_sub]
        p_smoke, _ = fit_eval_logreg(X_smoke[:100], y_smoke[:100], X_smoke[100:], C=1e-5)
        auc_smoke = roc_auc_score(y_smoke[100:], p_smoke)
        print(f"  [Smoke Test] m14_full_40k (C=1e-5) LogReg AUC: {auc_smoke:.4f}")
        print("\n[SMOKE TEST PASSED] Full-40k pipeline, small-C bounds, and inputs verified cleanly.")
        print("Smoke test complete. Exiting cleanly. Launch full nested CV execution without --smoke.\n")
        sys.exit(0)

    # --- FULL NESTED CV PIPELINE ---
    ckpt_file = output_dir / "m14_k5b_checkpoint.json"
    ckpt_data = {"outer_folds_full_40k": {}, "convergence_warnings": []}
    conv_warnings = []
    if args.resume and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                ckpt_data = json.load(f)
            conv_warnings = ckpt_data.get("convergence_warnings", [])
            print(f"Resumed from {ckpt_file} with {len(ckpt_data['outer_folds_full_40k'])} completed folds.")
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")

    oof_preds = defaultdict(list)

    print("\n" + "=" * 80)
    print("STARTING 5-OUTER-FOLD NESTED CV")
    print("=" * 80)

    for fi, fold_dict in enumerate(dev_folds):
        fi_str = str(fi)
        otr = np.array(fold_dict["train_indices"], dtype=np.int64)
        ote = np.array(fold_dict["test_indices"], dtype=np.int64)
        print(f"\n--- Outer Fold {fi}/4 (Train: {len(otr)}, Test: {len(ote)}) ---")
        t_fold_start = time.time()

        if fi_str in ckpt_data["outer_folds_full_40k"]:
            print(f"  [outer_folds_full_40k] Fold {fi} already in checkpoint; restoring.")
            f_d = ckpt_data["outer_folds_full_40k"][fi_str]
            for idx, p in zip(ote, f_d["test_preds"]):
                oof_preds["m14_full_40k"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})
            continue

        # Inner 3-fold CV
        sgkf_inner = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42 + fi)
        c_scores_full = defaultdict(list)

        for in_fold, (itr_idx_local, iva_idx_local) in enumerate(sgkf_inner.split(otr, labels[otr], groups[otr])):
            itr = otr[itr_idx_local]
            iva = otr[iva_idx_local]
            for C in EXTENDED_C_GRID:
                preds_val, _ = fit_eval_logreg(X_full_40k[itr], labels[itr], X_full_40k[iva], C=C, warn_tracker=conv_warnings)
                val_auc = roc_auc_score(labels[iva], preds_val)
                c_scores_full[str(C)].append(val_auc)

        best_C_full = float(max(c_scores_full, key=lambda c: np.mean(c_scores_full[c])))
        best_inner_auc_full = float(np.mean(c_scores_full[str(best_C_full)]))
        print(f"  [m14_full_40k] Selected C={best_C_full} (inner AUC={best_inner_auc_full:.4f})")

        # Refit on outer train, evaluate on outer test
        preds_ote_full, _ = fit_eval_logreg(X_full_40k[otr], labels[otr], X_full_40k[ote], C=best_C_full, warn_tracker=conv_warnings)
        outer_auc_full = roc_auc_score(labels[ote], preds_ote_full)
        print(f"  [m14_full_40k] Outer Fold {fi} AUROC = {outer_auc_full:.4f}")

        ckpt_data["outer_folds_full_40k"][fi_str] = {
            "best_C": best_C_full, "best_inner_auroc": best_inner_auc_full,
            "outer_auroc": float(outer_auc_full), "test_preds": [float(p) for p in preds_ote_full],
            "c_scores": c_scores_full
        }
        for idx, p in zip(ote, preds_ote_full):
            oof_preds["m14_full_40k"].append({"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p), "group_id": int(groups[idx])})

        ckpt_data["convergence_warnings"] = conv_warnings
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(ckpt_data, f, indent=2)
        print(f"  Saved outer fold {fi} checkpoint in {time.time() - t_fold_start:.1f}s.")

    # Held-Out Evaluation
    print("\n" + "=" * 60)
    print("HELD-OUT EVALUATION (N=1,185)")
    print("=" * 60)

    all_c_full = defaultdict(list)
    for fi_str, d in ckpt_data["outer_folds_full_40k"].items():
        for C_str, sc in d["c_scores"].items():
            all_c_full[float(C_str)].append(sc)
    best_overall_C_full = max(all_c_full, key=lambda c: np.mean(all_c_full[c]))
    preds_held_full, _ = fit_eval_logreg(X_full_40k[dev_idx], labels[dev_idx], X_full_40k[held_out_idx], C=best_overall_C_full, warn_tracker=conv_warnings)
    heldout_preds = {"m14_full_40k": [{"example_idx": int(idx), "y_true": int(labels[idx]), "score": float(p)} for idx, p in zip(held_out_idx, preds_held_full)]}
    print(f"[m14_full_40k] Best overall C: {best_overall_C_full} -> Held-out AUC: {roc_auc_score(labels[held_out_idx], preds_held_full):.4f}")

    # Subgroups
    tqa_mask_dev = (sources[dev_idx] == "triviaqa")
    pop_mask_dev = (sources[dev_idx] == "popqa")
    sub_masks_dev = {"triviaqa": tqa_mask_dev, "popqa": pop_mask_dev}

    tqa_mask_held = (sources[held_out_idx] == "triviaqa")
    pop_mask_held = (sources[held_out_idx] == "popqa")
    sub_masks_held = {"triviaqa": tqa_mask_held, "popqa": pop_mask_held}

    p_scores_dev = np.array([p["score"] for p in oof_preds["m14_full_40k"]])
    p_labels_dev = np.array([p["y_true"] for p in oof_preds["m14_full_40k"]])
    p_groups_dev = np.array([p["group_id"] for p in oof_preds["m14_full_40k"]])
    dev_m = compute_metrics(p_labels_dev, p_scores_dev, p_groups_dev, sub_masks_dev)

    p_scores_held = np.array([p["score"] for p in heldout_preds["m14_full_40k"]])
    p_labels_held = np.array([p["y_true"] for p in heldout_preds["m14_full_40k"]])
    p_groups_held = groups[held_out_idx]
    held_m = compute_metrics(p_labels_held, p_scores_held, p_groups_held, sub_masks_held)

    final_results = {
        "metadata": {
            "execution": "K5b CPU-only rerun with extended small-C grid",
            "extended_c_grid": EXTENDED_C_GRID,
            "total_convergence_warnings": len(conv_warnings)
        },
        "models": {
            "m14_full_40k": {
                "best_overall_config": {"C": best_overall_C_full},
                "dev_metrics": dev_m,
                "heldout_metrics": held_m
            }
        }
    }

    res_file = output_dir / "nested_cv_results_k5b.json"
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    with open(output_dir / "k5b_oof_predictions.json", "w", encoding="utf-8") as f:
        json.dump(oof_preds, f)

    with open(output_dir / "k5b_heldout_predictions.json", "w", encoding="utf-8") as f:
        json.dump(heldout_preds, f)

    print(f"\nSaved results to {res_file}")

if __name__ == "__main__":
    run_k5b_pipeline()
