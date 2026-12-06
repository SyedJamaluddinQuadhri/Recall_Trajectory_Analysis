"""
run_final_part1_k8_extended_c.py — K9: Extended C-Grid (up to 1e4) for M10 (all_confounds) / M6, M8, M9.

Evaluates surface confound models under the extended regularization grid:
  C in {1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4}

Target models:
  - logistic_raw3        (M6, d=3)
  - question_confounds   (M8, d=5)
  - answer_confounds     (M9, d=55)
  - all_confounds        (M10, d=60)

Protocol:
  - 5-fold outer cross-validation (from splits.json dev_folds).
  - 3-fold inner StratifiedGroupKFold on each outer training fold.
  - Inner CV selects best_C from EXTENDED_C_GRID based on inner AUROC.
  - Final held-out evaluation on 1,185 fixed test set.
  - Group-bootstrap 95% CI (B=2000) for AUROC.
  - Subgroup breakdown by source (TriviaQA, PopQA).
  - Tracks ConvergenceWarnings.
"""

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure LayerTrajectory can be unpickled even if src is not installed in environment
try:
    from src.instrumentation.trajectory_extractor import LayerTrajectory
except ModuleNotFoundError:
    import types
    from dataclasses import dataclass, field

    @dataclass
    class LayerTrajectory:
        prompt: str = ""
        answer_text: str = ""
        answer_token_ids: List[int] = field(default_factory=list)
        n_layers: int = 32
        n_answer_tokens: int = 1
        prob_trajectory: List[float] = field(default_factory=list)
        entropy_trajectory: List[float] = field(default_factory=list)
        rank_trajectory: List[int] = field(default_factory=list)
        mlp_norm_trajectory: List[float] = field(default_factory=list)
        per_token_prob_trajectories: List[List[float]] = field(default_factory=list)
        top10_tokens_per_layer: List[List[int]] = field(default_factory=list)

    mod_src = types.ModuleType("src")
    mod_inst = types.ModuleType("src.instrumentation")
    mod_traj = types.ModuleType("src.instrumentation.trajectory_extractor")
    mod_traj.LayerTrajectory = LayerTrajectory
    mod_inst.trajectory_extractor = mod_traj
    mod_src.instrumentation = mod_inst
    sys.modules["src"] = mod_src
    sys.modules["src.instrumentation"] = mod_inst
    sys.modules["src.instrumentation.trajectory_extractor"] = mod_traj

import pickle

class TrajectoryUnpickler(pickle.Unpickler):
    """Intercepts LayerTrajectory class lookups during pickle.load."""
    def find_class(self, module, name):
        if name == "LayerTrajectory":
            return LayerTrajectory
        return super().find_class(module, name)

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# ── Global configuration ──────────────────────────────────────────────────────
EXTENDED_C_GRID = [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
BOOTSTRAP_B = 2000

ALL_MODELS = [
    "logistic_raw3",
    "question_confounds",
    "answer_confounds",
    "all_confounds",
]


def parse_args():
    p = argparse.ArgumentParser(description="K8: Extended C Grid for M6, M8, M9, M10")
    p.add_argument("--data-dir", default=None, help="Root path containing data/ and evaluation/")
    p.add_argument("--output-dir", default=None, help="Output directory")
    p.add_argument("--model", default="all", choices=ALL_MODELS + ["all"],
                   help="Specific model to run, or 'all'")
    p.add_argument("--smoke", action="store_true", help="Quick smoke run (1 outer fold, 2 C values)")
    return p.parse_args()


# ── Feature extraction helpers ────────────────────────────────────────────────
def find_input_file(data_dir: Path, filename: str, subpaths: List[str]) -> Path:
    """Robustly find an input file under data_dir, its parent dirs, or /kaggle/input."""
    # 1. Try specified subpaths under data_dir
    for sp in subpaths:
        p = data_dir / sp
        if p.exists():
            return p
    # 2. Try parent directories (handles if data_dir was set to evaluation/results or data/processed)
    for parent in [data_dir.parent, data_dir.parent.parent, data_dir.parent.parent.parent]:
        for sp in subpaths:
            p = parent / sp
            if p.exists():
                return p
    # 3. Recursive search under data_dir
    if data_dir.exists():
        matches = list(data_dir.rglob(filename))
        if matches:
            return matches[0]
    # 4. Fallback search across /kaggle/input
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = list(kaggle_input.rglob(filename))
        if matches:
            return matches[0]
    # 5. Direct check
    p = data_dir / filename
    if p.exists():
        return p
    raise FileNotFoundError(f"Could not locate {filename} in {data_dir} or /kaggle/input (checked {subpaths})")


def build_features(data_dir: Path) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """Build the feature matrices for M6, M8, M9, M10 using labeled_qa.json and all_trajectories.pkl."""
    import pickle

    qa_path = find_input_file(
        data_dir, "labeled_qa.json", ["data/processed/labeled_qa.json", "labeled_qa.json"]
    )
    print(f"Loading QA data from: {qa_path}")
    qa = json.load(open(qa_path, "r", encoding="utf-8"))

    traj_path = find_input_file(
        data_dir, "all_trajectories.pkl", ["data/trajectories/all_trajectories.pkl", "all_trajectories.pkl"]
    )
    print(f"Loading trajectories from: {traj_path}")
    with open(traj_path, "rb") as f:
        try:
            traj_data = TrajectoryUnpickler(f).load()
        except Exception:
            f.seek(0)
            traj_data = pickle.load(f)

    if isinstance(traj_data, dict):
        trajectories = traj_data["trajectories"]
        labels = np.array(traj_data["labels"], dtype=np.int32)
    else:
        trajectories = traj_data
        labels = np.array([1 if ex["label"] in (1, "1", "confabulation") else 0 for ex in qa], dtype=np.int32)

    splits_path = find_input_file(
        data_dir, "splits.json", ["evaluation/results/splits.json", "splits.json"]
    )
    print(f"Loading splits from: {splits_path}")
    splits = json.load(open(splits_path, "r", encoding="utf-8"))
    splits["_qa_path"] = str(qa_path)
    n = len(qa)
    groups = np.array(splits["group_ids"], dtype=np.int32)
    dev_indices = set()
    for fold in splits["dev_folds"]:
        dev_indices.update(fold["train_indices"])
        dev_indices.update(fold["test_indices"])
    dev_indices = sorted(dev_indices)

    print(f"Building features for {n} examples...")

    # 1. Raw 3 signals (M6)
    raw_max_prob = -np.array([max(t.prob_trajectory) for t in trajectories], dtype=np.float32)
    raw_entropy = np.array([np.mean(t.entropy_trajectory) for t in trajectories], dtype=np.float32)
    raw_mean_logprob = -np.array([
        np.mean([np.log(max(t.per_token_prob_trajectories[tok][-1], 1e-12))
                 for tok in range(t.n_answer_tokens)])
        if t.n_answer_tokens > 0 else 0.0
        for t in trajectories
    ], dtype=np.float32)
    X_raw3 = np.column_stack([raw_max_prob, raw_entropy, raw_mean_logprob])

    # 2. Question confounds (M8, d=5)
    subj_norm = [qa[i]["subject"].lower().strip() for i in range(n)]
    subj_freq_map = Counter(subj_norm)
    X_q = np.zeros((n, 5), dtype=np.float32)
    for i, ex in enumerate(qa):
        pop = float(ex.get("popularity") or 0)
        X_q[i, 0] = np.log(pop + 1)
        X_q[i, 1] = float(ex["source"] == "popqa")
        X_q[i, 2] = float(len(ex["question"]))
        X_q[i, 3] = float(len(ex["question"].split()))
        X_q[i, 4] = float(subj_freq_map[subj_norm[i]])

    # 3. Answer confounds (M9, d=55)
    dev_first_tokens = [trajectories[i].answer_token_ids[0]
                        if trajectories[i].answer_token_ids else 0
                        for i in dev_indices]
    first_tok_counts = Counter(dev_first_tokens)
    top50_tokens = {tok: idx for idx, (tok, _) in enumerate(first_tok_counts.most_common(50))}

    def jaccard(a_str: str, b_str: str) -> float:
        A, B = set(a_str.lower().split()), set(b_str.lower().split())
        if not A or not B:
            return 0.0
        return len(A & B) / len(A | B)

    ans_token_counts = [t.n_answer_tokens for t in trajectories]
    X_a = np.zeros((n, 55), dtype=np.float32)
    for i, (ex, t) in enumerate(zip(qa, trajectories)):
        X_a[i, 0] = float(len(ex.get("model_answer", "")))
        X_a[i, 1] = float(ans_token_counts[i])
        X_a[i, 2] = float(ans_token_counts[i] >= 12)
        X_a[i, 3] = float(jaccard(ex.get("model_answer", ""), ex["question"]) >= 0.4)
        first_tok = t.answer_token_ids[0] if t.answer_token_ids else 0
        tok_bucket = top50_tokens.get(first_tok, 50)
        X_a[i, 4 + tok_bucket] = 1.0

    # 4. All confounds (M10, d=60)
    X_all = np.concatenate([X_q, X_a], axis=1)

    features = {
        "logistic_raw3": X_raw3,
        "question_confounds": X_q,
        "answer_confounds": X_a,
        "all_confounds": X_all,
    }
    for k, v in features.items():
        print(f"  {k}: shape {v.shape}")

    return features, labels, groups, splits


# ── Bootstrap helper ──────────────────────────────────────────────────────────
def compute_bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray,
                         groups: np.ndarray, B: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    """Compute AUROC and group-bootstrap 95% CI."""
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.RandomState(seed)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    group_to_indices = defaultdict(list)
    for idx, g in enumerate(groups):
        group_to_indices[g].append(idx)

    boot_aucs = []
    for _ in range(B):
        boot_g = rng.choice(unique_groups, size=n_groups, replace=True)
        boot_idx = []
        for g in boot_g:
            boot_idx.extend(group_to_indices[g])
        boot_y = y_true[boot_idx]
        if len(np.unique(boot_y)) < 2:
            continue
        boot_aucs.append(roc_auc_score(boot_y, y_score[boot_idx]))

    if boot_aucs:
        ci_lo = float(np.percentile(boot_aucs, 2.5))
        ci_hi = float(np.percentile(boot_aucs, 97.5))
    else:
        ci_lo, ci_hi = auc, auc
    return auc, ci_lo, ci_hi


# ── Nested CV Runner ──────────────────────────────────────────────────────────
def run_model_nested_cv(model_id: str, X: np.ndarray, labels: np.ndarray,
                        groups: np.ndarray, splits: dict, c_grid: List[float],
                        smoke: bool = False) -> Dict:
    """Run full 5x3 nested CV for a single Logistic Regression model."""
    print(f"\n{'='*70}")
    print(f"Running Nested CV for: {model_id} (features: {X.shape})")
    print(f"C Grid: {c_grid}")
    print(f"{'='*70}")

    dev_folds = splits["dev_folds"]
    held_out_indices = np.array(splits["held_out_indices"], dtype=np.int32)
    if smoke:
        dev_folds = dev_folds[:1]
        c_grid = c_grid[:2]

    outer_results = {}
    oof_predictions = []
    outer_aucs = []
    total_conv_warnings = 0

    # Collect inner scores across outer folds to select overall best C
    c_inner_scores_accum = defaultdict(list)

    for fi, fold in enumerate(dev_folds):
        t0 = time.time()
        otr = np.array(fold["train_indices"], dtype=np.int32)
        ote = np.array(fold["test_indices"], dtype=np.int32)

        # Inner splits
        sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
        inner_splits = list(sgkf.split(X[otr], labels[otr], groups[otr]))

        c_scores = {}
        for C in c_grid:
            inner_aucs = []
            for tr_sub, va_sub in inner_splits:
                Xtr, Xva = X[otr][tr_sub], X[otr][va_sub]
                ytr, yva = labels[otr][tr_sub], labels[otr][va_sub]
                if len(np.unique(yva)) < 2:
                    continue

                scaler = StandardScaler()
                Xtrs = scaler.fit_transform(Xtr).astype(np.float32)
                Xvas = scaler.transform(Xva).astype(np.float32)

                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf = LogisticRegression(
                        C=C, max_iter=2000, class_weight="balanced",
                        random_state=42, solver="lbfgs"
                    )
                    clf.fit(Xtrs, ytr)
                    total_conv_warnings += len(w)

                preds = clf.predict_proba(Xvas)[:, 1]
                inner_aucs.append(roc_auc_score(yva, preds))

            mean_inner = float(np.mean(inner_aucs)) if inner_aucs else 0.0
            c_scores[str(C)] = mean_inner
            c_inner_scores_accum[C].append(mean_inner)

        # Select best C for this outer fold
        best_C = max(c_grid, key=lambda c: c_scores[str(c)])
        best_inner_auc = c_scores[str(best_C)]

        # Fit outer model
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X[otr]).astype(np.float32)
        Xte_s = scaler.transform(X[ote]).astype(np.float32)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(
                C=best_C, max_iter=2000, class_weight="balanced",
                random_state=42, solver="lbfgs"
            )
            clf.fit(Xtr_s, labels[otr])
            total_conv_warnings += len(w)

        test_preds = clf.predict_proba(Xte_s)[:, 1]
        outer_auc = float(roc_auc_score(labels[ote], test_preds))
        outer_aucs.append(outer_auc)

        for idx, score in zip(ote, test_preds):
            oof_predictions.append({
                "example_idx": int(idx),
                "y_true": int(labels[idx]),
                "score": float(score),
                "group_id": int(groups[idx]),
                "fold": fi,
            })

        outer_results[str(fi)] = {
            "best_C": best_C,
            "best_inner_auroc": best_inner_auc,
            "outer_auroc": outer_auc,
            "c_scores": c_scores,
            "time_s": round(time.time() - t0, 2),
        }
        print(f"  Outer Fold {fi}: best_C={best_C} (inner AUROC={best_inner_auc:.4f}) -> test AUROC={outer_auc:.4f} ({time.time()-t0:.1f}s)")

    # Overall best C across outer folds
    best_overall_C = max(c_grid, key=lambda c: np.mean(c_inner_scores_accum[c]))
    print(f"\nOverall Best C selected across dev folds: {best_overall_C}")

    # Dev pooled OOF AUROC and bootstrap CI
    oof_y = np.array([p["y_true"] for p in oof_predictions])
    oof_scores = np.array([p["score"] for p in oof_predictions])
    oof_groups = np.array([p["group_id"] for p in oof_predictions])
    dev_auc, dev_ci_lo, dev_ci_hi = compute_bootstrap_ci(oof_y, oof_scores, oof_groups, B=BOOTSTRAP_B)

    # Held-out evaluation
    all_dev_indices = np.array([p["example_idx"] for p in oof_predictions], dtype=np.int32)
    scaler_full = StandardScaler()
    X_dev_s = scaler_full.fit_transform(X[all_dev_indices]).astype(np.float32)
    X_held_s = scaler_full.transform(X[held_out_indices]).astype(np.float32)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        final_clf = LogisticRegression(
            C=best_overall_C, max_iter=2000, class_weight="balanced",
            random_state=42, solver="lbfgs"
        )
        final_clf.fit(X_dev_s, labels[all_dev_indices])
        total_conv_warnings += len(w)

    held_scores = final_clf.predict_proba(X_held_s)[:, 1]
    held_y = labels[held_out_indices]
    held_groups = groups[held_out_indices]
    held_auc, held_ci_lo, held_ci_hi = compute_bootstrap_ci(held_y, held_scores, held_groups, B=BOOTSTRAP_B)

    heldout_predictions = [
        {"example_idx": int(idx), "y_true": int(y), "score": float(sc), "group_id": int(g)}
        for idx, y, sc, g in zip(held_out_indices, held_y, held_scores, held_groups)
    ]

    # Subgroup breakdown
    qa_path = splits.get("_qa_path")
    subgroups = []
    if qa_path and Path(qa_path).exists():
        qa_data = json.load(open(qa_path, "r", encoding="utf-8"))
        held_sources = [qa_data[idx].get("source", "") for idx in held_out_indices]
        for src in ["triviaqa", "popqa"]:
            mask = np.array([s == src for s in held_sources])
            if np.sum(mask) > 10 and len(np.unique(held_y[mask])) >= 2:
                src_auc = float(roc_auc_score(held_y[mask], held_scores[mask]))
                subgroups.append({"subgroup": src, "n": int(np.sum(mask)), "auroc": src_auc})

    result_package = {
        "model_id": model_id,
        "best_overall_config": {"C": best_overall_C},
        "selected_c_per_fold": {str(fi): r["best_C"] for fi, r in outer_results.items()},
        "edge_check": {
            "min_c_selected": min(r["best_C"] for r in outer_results.values()),
            "max_c_selected": max(r["best_C"] for r in outer_results.values()),
            "hits_lower_edge": any(r["best_C"] == c_grid[0] for r in outer_results.values()),
            "hits_upper_edge": any(r["best_C"] == c_grid[-1] for r in outer_results.values()),
        },
        "dev_metrics": {
            "auroc": dev_auc,
            "auroc_ci_lo": dev_ci_lo,
            "auroc_ci_hi": dev_ci_hi,
            "mean_outer_auroc": float(np.mean(outer_aucs)),
            "std_outer_auroc": float(np.std(outer_aucs, ddof=1)) if len(outer_aucs) > 1 else 0.0,
        },
        "heldout_metrics": {
            "auroc": held_auc,
            "auroc_ci_lo": held_ci_lo,
            "auroc_ci_hi": held_ci_hi,
            "subgroups": subgroups,
        },
        "outer_folds": outer_results,
        "total_convergence_warnings": total_conv_warnings,
    }

    print(f"\n--- {model_id} Summary ---")
    print(f"  Dev OOF AUROC:      {dev_auc:.4f} [{dev_ci_lo:.4f}, {dev_ci_hi:.4f}]")
    print(f"  Held-out AUROC:     {held_auc:.4f} [{held_ci_lo:.4f}, {held_ci_hi:.4f}]")
    print(f"  Selected C by fold: {result_package['selected_c_per_fold']}")
    print(f"  Hits edges: lower={result_package['edge_check']['hits_lower_edge']}, upper={result_package['edge_check']['hits_upper_edge']}")
    print(f"  Convergence Warnings: {total_conv_warnings}")

    return result_package, oof_predictions, heldout_predictions


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    data_dir = Path(args.data_dir or ".")
    output_dir = Path(args.output_dir or ".")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("K9: Extended C-Grid Nested CV (C up to 1e4)")
    print(f"Extended C Grid: {EXTENDED_C_GRID}")
    print(f"Target model:    {args.model}")
    print(f"Smoke run:       {args.smoke}")
    print("=" * 70)

    features, labels, groups, splits = build_features(data_dir)

    target_models = ALL_MODELS if args.model == "all" else [args.model]

    all_results = {
        "metadata": {
            "execution": "K9 CPU rerun with extended C-grid up to 1e4",
            "extended_c_grid": EXTENDED_C_GRID,
            "smoke": args.smoke,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
    }

    combined_oof = {}
    combined_held = {}

    for m in target_models:
        res, oof, held = run_model_nested_cv(
            model_id=m,
            X=features[m],
            labels=labels,
            groups=groups,
            splits=splits,
            c_grid=EXTENDED_C_GRID,
            smoke=args.smoke,
        )
        all_results["models"][m] = res
        combined_oof[m] = oof
        combined_held[m] = held

        # Save individual model outputs for modular parallel runs
        with open(output_dir / f"nested_cv_results_k9_{m}.json", "w") as f:
            json.dump(res, f, indent=2)
        with open(output_dir / f"k9_{m}_oof_predictions.json", "w") as f:
            json.dump(oof, f, indent=2)
        with open(output_dir / f"k9_{m}_heldout_predictions.json", "w") as f:
            json.dump(held, f, indent=2)

    # Save combined output
    suffix = f"_{args.model}" if args.model != "all" else ""
    with open(output_dir / f"nested_cv_results_k9{suffix}.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(output_dir / f"k9{suffix}_oof_predictions.json", "w") as f:
        json.dump(combined_oof, f, indent=2)
    with open(output_dir / f"k9{suffix}_heldout_predictions.json", "w") as f:
        json.dump(combined_held, f, indent=2)

    print(f"\nAll results saved to {output_dir}")
    print("K9 execution finished successfully.")


if __name__ == "__main__":
    main()
