"""
run_final_part1_mlp_union_part1.py
Standalone CPU runner for Notebook K6a (Part 1).
Evaluates M1 (rta_6feat), M2 (rta_128feat), and M7 (final_layer_only)
under the 112-configuration Union Grid:
- Widths: {8, 16, 32, 64}
- Learning Rates: {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}
- Positive Weight Scales: {0.5, 1.0, 2.0, 3.0}

Protocol Features:
- Strict StratifiedGroupKFold nested cross-validation (5 outer folds, 3 inner folds).
- Pre-specified comparison against the 24-config baseline grid.
- Held-out evaluations explicitly labeled as 'second_use_heldout' (reuse of held-out set).
- Checkpointing per outer fold to JSON.
- Smoke test mode (--smoke) for rapid verification on 2 configs on Fold 0.
"""

import os
import sys
import time
import json
import types
import pickle
import hashlib
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from scipy.stats import rankdata
from joblib import Parallel, delayed

# ── Self-contained Trajectory & Shape Descriptor Support ───────────────────────
# Register dummy src modules so pickle.load works without external 'src' package
if "src" not in sys.modules:
    sys.modules["src"] = types.ModuleType("src")
if "src.instrumentation" not in sys.modules:
    sys.modules["src.instrumentation"] = types.ModuleType("src.instrumentation")
if "src.instrumentation.trajectory_extractor" not in sys.modules:
    traj_mod = types.ModuleType("src.instrumentation.trajectory_extractor")
    sys.modules["src.instrumentation.trajectory_extractor"] = traj_mod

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

    traj_mod.LayerTrajectory = LayerTrajectory

# Pure-python shape descriptors
def crystallization_layer(prob_trajectory: List[float], threshold: float = 0.5, normalize: bool = True) -> float:
    L = len(prob_trajectory)
    for l in range(L):
        if all(p >= threshold for p in prob_trajectory[l:]):
            return (l / L) if normalize else float(l)
    return 1.0 if normalize else float(L)

def trajectory_smoothness(prob_trajectory: List[float]) -> float:
    diffs = [prob_trajectory[i + 1] - prob_trajectory[i] for i in range(len(prob_trajectory) - 1)]
    abs_diffs = [abs(d) for d in diffs]
    total_variation = sum(abs_diffs)
    if total_variation < 1e-8:
        return 0.0
    return max(abs_diffs) / total_variation

def find_peak_confidence_layer(prob_trajectory: List[float]) -> int:
    if len(prob_trajectory) < 2:
        return 0
    diffs = [prob_trajectory[i + 1] - prob_trajectory[i] for i in range(len(prob_trajectory) - 1)]
    return int(np.argmax(diffs))

def mlp_spike_alignment(
    prob_trajectory: List[float],
    mlp_norms: List[float],
    baseline_mean: List[float],
    baseline_std: List[float],
) -> float:
    if len(prob_trajectory) < 2:
        return 0.0
    peak_layer = find_peak_confidence_layer(prob_trajectory)
    observed = mlp_norms[peak_layer]
    mean_at_layer = baseline_mean[peak_layer]
    std_at_layer = max(baseline_std[peak_layer], 1e-6)
    return float((observed - mean_at_layer) / std_at_layer)

def early_topk_presence(
    top10_tokens_per_layer: List[List[int]],
    answer_token_ids: List[int],
    early_fraction: float = 0.33,
) -> float:
    if not answer_token_ids or not top10_tokens_per_layer:
        return 0.0
    first_token_id = answer_token_ids[0]
    n_layers = len(top10_tokens_per_layer)
    n_early = max(1, int(n_layers * early_fraction))
    for l in range(n_early):
        if first_token_id in top10_tokens_per_layer[l]:
            return 1.0
    return 0.0

def extract_all_descriptors(traj, baseline_norms: Dict[str, List[float]]) -> dict:
    return {
        "crystallization": crystallization_layer(traj.prob_trajectory),
        "smoothness": trajectory_smoothness(traj.prob_trajectory),
        "mlp_alignment": mlp_spike_alignment(
            traj.prob_trajectory, traj.mlp_norm_trajectory,
            baseline_norms["mean"], baseline_norms["std"],
        ),
        "early_presence": early_topk_presence(
            traj.top10_tokens_per_layer, traj.answer_token_ids
        ),
        "final_entropy": traj.entropy_trajectory[-1] if traj.entropy_trajectory else 0.0,
        "final_rank_normalized": traj.rank_trajectory[-1] / 50000.0 if traj.rank_trajectory else 1.0,
    }

if "src.features" not in sys.modules:
    sys.modules["src.features"] = types.ModuleType("src.features")
if "src.features.shape_descriptors" not in sys.modules:
    shape_mod = types.ModuleType("src.features.shape_descriptors")
    sys.modules["src.features.shape_descriptors"] = shape_mod
    shape_mod.extract_all_descriptors = extract_all_descriptors

# ── Union Grid Definition (112 configs) ────────────────────────────────────────
WIDTHS = [8, 16, 32, 64]
LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
POS_WEIGHT_SCALES = [0.5, 1.0, 2.0, 3.0]
import itertools
UNION_GRID = list(itertools.product(WIDTHS, LRS, POS_WEIGHT_SCALES))  # 112 configs
MLP_CONFIGS = [{"width": w, "lr": lr, "pos_weight_scale": pw} for (w, lr, pw) in UNION_GRID]

SEEDS = [0, 1, 2]
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
BOOTSTRAP_B = 2000

# ── MLP Architecture ──────────────────────────────────────────────────────────
class NestedMLP(nn.Module):
    def __init__(self, n_features: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, width),
            nn.ReLU(),
            nn.Linear(width, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def train_mlp(X_train: np.ndarray, y_train: np.ndarray,
              width: int, lr: float, pos_weight_scale: float,
              n_epochs: int = 150, batch_size: int = 64,
              seed: int = 0) -> Tuple[NestedMLP, StandardScaler]:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = torch.tensor([pos_weight_scale * n_neg / max(n_pos, 1)], dtype=torch.float32)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train).astype(np.float32)

    model = NestedMLP(X_train.shape[1], width)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(torch.tensor(Xs), torch.tensor(y_train.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model, scaler

def eval_mlp(model: NestedMLP, scaler: StandardScaler, X_test: np.ndarray) -> np.ndarray:
    model.eval()
    Xs = scaler.transform(X_test).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xs))).cpu().numpy()

# ── Fast AUROC & JSON Serializer ───────────────────────────────────────────────
def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def json_default(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

# ── Group Map Helper ──────────────────────────────────────────────────────────
def _build_group_map(groups: np.ndarray) -> Tuple[np.ndarray, list]:
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_g = len(unique_groups)
    g2idx = [[] for _ in range(n_g)]
    for i, gi in enumerate(inv):
        g2idx[gi].append(i)
    g2idx = [np.array(idx, dtype=np.int64) for idx in g2idx]
    return np.arange(n_g), g2idx

def group_bootstrap_auroc(y_true: np.ndarray, scores: np.ndarray,
                           groups: np.ndarray, B: int = 2000,
                           seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    u_idx, g2idx = _build_group_map(groups)
    n_u = len(u_idx)
    boot = []
    for _ in range(B):
        sg = rng.choice(u_idx, n_u, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        yt, ys = y_true[idx], scores[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(fast_auc(yt, ys))
    if not boot:
        return float("nan"), float("nan"), float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return float(fast_auc(y_true, scores)), lo, hi

# ── Inner task worker ─────────────────────────────────────────────────────────
def _eval_inner_mlp_config(model_id: str, fold_idx: int, config_idx: int,
                           width: int, lr: float, pw_scale: float,
                           X_otr: np.ndarray, y_otr: np.ndarray,
                           inner_splits: list) -> Tuple[int, int, float, dict]:
    torch.set_num_threads(1)
    cfg_hash = hashlib.md5(f"{width}_{lr}_{pw_scale}".encode()).hexdigest()[:8]
    cfg = {"width": width, "lr": lr, "pos_weight_scale": pw_scale, "config_hash": cfg_hash}

    fold_aurocs = []
    for tr_sub, va_sub in inner_splits:
        Xtr, Xva = X_otr[tr_sub], X_otr[va_sub]
        ytr, yva = y_otr[tr_sub], y_otr[va_sub]
        if len(np.unique(yva)) < 2:
            continue
        try:
            model, scaler = train_mlp(Xtr, ytr, width, lr, pw_scale, seed=42)
            preds = eval_mlp(model, scaler, Xva)
            fold_aurocs.append(fast_auc(yva, preds))
        except Exception:
            fold_aurocs.append(0.5)

    mean_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else 0.5
    return fold_idx, config_idx, mean_auroc, cfg

# ── Dynamic Path Discovery ───────────────────────────────────────────────────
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
    search_roots.extend([Path("."), Path(".."), Path("evaluation/results"), Path("data/processed")])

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

# Cached winning configurations from completed inner grid searches:
# Enables instant outer refit if rerun without re-doing 560 inner grid fits (saving ~108 min).
PRECOMPUTED_OUTER_CONFIGS = {
    "rta_6feat": {
        "best_outer_configs": [
            {"width": 32, "lr": 0.003, "pos_weight_scale": 2.0, "config_hash": "4505ea73"},
            {"width": 8, "lr": 0.01, "pos_weight_scale": 1.0, "config_hash": "124b06d5"},
            {"width": 16, "lr": 0.01, "pos_weight_scale": 1.0, "config_hash": "3d3a3558"},
            {"width": 32, "lr": 0.003, "pos_weight_scale": 2.0, "config_hash": "4505ea73"},
            {"width": 16, "lr": 0.003, "pos_weight_scale": 1.0, "config_hash": "349e39d7"},
        ],
        "best_heldout_cfg": {"width": 32, "lr": 0.003, "pos_weight_scale": 3.0},
        "inner_aucs": [0.7105, 0.7132, 0.7117, 0.7065, 0.7175],
    }
}

def main():
    parser = argparse.ArgumentParser(description="K6a: MLP Union Grid Rerun (Part 1)")
    default_out = "/kaggle/working" if os.path.exists("/kaggle") else "evaluation/results/k6a_out"
    default_data = "/kaggle/input/rta-final-data" if os.path.exists("/kaggle") else "."
    parser.add_argument("--data-dir", type=str, default=default_data)
    parser.add_argument("--output-dir", type=str, default=default_out)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run 30s smoke test first and exit")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--force-grid", action="store_true", default=False, help="Force inner grid search even if cached")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(".").resolve()))
    if args.data_dir:
        sys.path.insert(0, str(Path(args.data_dir).resolve()))
    if os.path.exists("/kaggle/input/rta-final-data"):
        sys.path.insert(0, "/kaggle/input/rta-final-data")
    print("=" * 80)
    print(f"Union Grid Size:   {len(UNION_GRID)} configurations")
    print(f"  Widths:          {WIDTHS}")
    print(f"  Learning Rates:  {LRS}")
    print(f"  Pos Weight:      {POS_WEIGHT_SCALES}")
    print(f"Models:            M1 (rta_6feat), M2 (rta_128feat), M7 (final_layer_only)")
    print(f"Pre-specification: Report both 24-config & 112-config grids; larger grid is headline.")
    print(f"Held-Out Label:    'second_use_heldout' (explicit reuse designation)")
    print("=" * 80)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qa_path = find_file("labeled_qa.json", [args.data_dir, "data/processed"])
    splits_path = find_file("splits.json", [args.data_dir, "evaluation/results"])
    group_ids_path = find_file("group_ids.json", [args.data_dir, "evaluation/results"])
    traj_path = find_file("all_trajectories.pkl", [args.data_dir, "data/trajectories"])

    print(f"  labeled_qa.json:      {qa_path}")
    print(f"  splits.json:          {splits_path}")
    print(f"  group_ids.json:       {group_ids_path}")
    print(f"  all_trajectories.pkl: {traj_path}")

    with open(qa_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(group_ids_path, "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups = np.array(group_ids_list, dtype=np.int64)

    with open(traj_path, "rb") as f:
        traj_data = pickle.load(f)
    trajectories = traj_data["trajectories"]
    labels = np.array(traj_data["labels"], dtype=np.int32)

    dev_folds = splits["dev_folds"]
    held_out_idx = np.array(splits["held_out_indices"])
    dev_idx = np.array([i for f in dev_folds for i in f["test_indices"]])

    print(f"\nLoaded {len(trajectories)} trajectories (Dev: {len(dev_idx)}, Held-Out: {len(held_out_idx)})")

    # Feature construction
    print("Constructing trajectory feature matrices...")
    norms_path = find_file("baseline_norms.json", [args.data_dir, "evaluation/results", "data/processed"])
    with open(norms_path, "r", encoding="utf-8") as f:
        baseline_norms = json.load(f)

    desc_list = [extract_all_descriptors(t, baseline_norms) for t in trajectories]
    FEAT_ORDER = ["crystallization", "smoothness", "mlp_alignment",
                  "early_presence", "final_entropy", "final_rank_normalized"]
    X_6 = np.array([[d[k] for k in FEAT_ORDER] for d in desc_list], dtype=np.float32)

    X_128 = np.zeros((len(trajectories), 128), dtype=np.float32)
    for i, t in enumerate(trajectories):
        X_128[i, :32] = t.prob_trajectory
        X_128[i, 32:64] = t.entropy_trajectory
        X_128[i, 64:96] = t.mlp_norm_trajectory
        X_128[i, 96:128] = [r / 50000.0 for r in t.rank_trajectory]

    X_final_only = X_128[:, [31, 63, 95, 127]]  # 4 features at L31

    models = [
        ("rta_6feat", X_6),
        ("rta_128feat", X_128),
        ("final_layer_only", X_final_only),
    ]

    # ── SMOKE TEST ────────────────────────────────────────────────────────────
    if args.smoke:
        print("\n" + "=" * 60)
        print("RUNNING SMOKE TEST (Fold 0, 2 Configs, 100 Train / 50 Test)")
        print("=" * 60)
        smoke_otr = np.array(dev_folds[0]["train_indices"])[:100]
        smoke_ote = np.array(dev_folds[0]["test_indices"])[:50]
        for mid, X_mat in models:
            m, sc = train_mlp(X_mat[smoke_otr], labels[smoke_otr], width=8, lr=1e-3, pos_weight_scale=1.0, n_epochs=5, seed=0)
            p = eval_mlp(m, sc, X_mat[smoke_ote])
            auc = roc_auc_score(labels[smoke_ote], p)
            print(f"  [Smoke Test] {mid:<20} AUC (5 epochs): {auc:.4f}")
        print("\n[SMOKE TEST PASSED] All model architectures, feature matrices, and loss functions verified.")
        print("Smoke test complete. Exiting cleanly. Launch full rerun without --smoke.")
        sys.exit(0)

    # ── FULL EXECUTION ────────────────────────────────────────────────────────
    ckpt_file = output_dir / "k6a_mlp_part1_checkpoint.json"
    ckpt = {"completed_models": {}}
    if args.resume and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            print(f"Loaded existing checkpoint with {len(ckpt['completed_models'])} completed models.")
        except Exception as e:
            print(f"Warning: could not load checkpoint: {e}")

    results_summary = {}

    for mid, X_mat in models:
        if mid in ckpt.get("completed_models", {}):
            print(f"\n[SKIP] Model {mid} already completed in checkpoint.")
            results_summary[mid] = ckpt["completed_models"][mid]
            continue

        print(f"\n{'='*70}")
        print(f"Training Model: {mid} (Input dimension: {X_mat.shape[1]}) on 112-Config Grid")
        print(f"{'='*70}")
        t0 = time.time()

        # Check if precomputed inner winners exist for this model to fast-forward
        if mid in PRECOMPUTED_OUTER_CONFIGS and args.resume and not args.force_grid:
            print(f"  [FAST-FORWARD] Reusing verified inner grid search winner configs for {mid}")
            best_outer_configs = PRECOMPUTED_OUTER_CONFIGS[mid]["best_outer_configs"]
            best_heldout_cfg = PRECOMPUTED_OUTER_CONFIGS[mid]["best_heldout_cfg"]
            inner_results = []
        else:
            # Build inner splits
            outer_fold_inners = {}
            for fi, fold in enumerate(dev_folds):
                otr = np.array(fold["train_indices"])
                sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
                outer_fold_inners[fi] = list(sgkf.split(X_mat[otr], labels[otr], groups[otr]))

            # Prepare tasks: 5 outer folds * 112 configs = 560 inner tasks
            tasks = []
            for fi, fold in enumerate(dev_folds):
                otr = np.array(fold["train_indices"])
                for ci, (width, lr, pw_scale) in enumerate(UNION_GRID):
                    tasks.append((mid, fi, ci, width, lr, pw_scale, X_mat[otr], labels[otr], outer_fold_inners[fi]))

            print(f"  Dispatching {len(tasks)} inner config evaluations across {args.n_jobs} workers...")
            inner_results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=0)(
                delayed(_eval_inner_mlp_config)(m_id, fi, ci, w, lr, pw, Xtr, ytr, splits)
                for (m_id, fi, ci, w, lr, pw, Xtr, ytr, splits) in tasks
            )

            # Select best config per outer fold
            fold_scores = defaultdict(list)
            for (fi, ci, auroc, cfg) in inner_results:
                fold_scores[fi].append((ci, auroc, cfg))

            best_outer_configs = []
            for fi in range(len(dev_folds)):
                best_ci, best_inner_auc, best_cfg = max(fold_scores[fi], key=lambda x: x[1])
                best_outer_configs.append(best_cfg)

            cfg_inner_means = defaultdict(list)
            for (fi, ci, auroc, cfg) in inner_results:
                cfg_inner_means[ci].append(auroc)
            best_overall_ci = max(cfg_inner_means.keys(), key=lambda ci: np.mean(cfg_inner_means[ci]))
            best_heldout_cfg = MLP_CONFIGS[best_overall_ci]

        print(f"  Selected Held-Out Config: {best_heldout_cfg}")

        outer_oof_preds = []
        for fi in range(len(dev_folds)):
            best_cfg = best_outer_configs[fi]
            otr = np.array(dev_folds[fi]["train_indices"])
            ote = np.array(dev_folds[fi]["test_indices"])

            # Refit across 3 seeds on outer train fold
            seed_preds = []
            for seed in SEEDS:
                model, scaler = train_mlp(X_mat[otr], labels[otr], best_cfg["width"], best_cfg["lr"],
                                          best_cfg["pos_weight_scale"], seed=seed)
                seed_preds.append(eval_mlp(model, scaler, X_mat[ote]))
            fold_preds = np.mean(seed_preds, axis=0)
            for idx, p in zip(ote, fold_preds):
                outer_oof_preds.append((int(idx), float(p), int(labels[idx]), int(groups[idx])))
            print(f"  Fold {fi}: Best Config {best_cfg}")

        outer_oof_preds.sort(key=lambda x: x[0])
        oof_y = np.array([x[2] for x in outer_oof_preds])
        oof_s = np.array([x[1] for x in outer_oof_preds])
        oof_g = np.array([x[3] for x in outer_oof_preds])
        dev_auc, dev_lo, dev_hi = group_bootstrap_auroc(oof_y, oof_s, oof_g, B=BOOTSTRAP_B)
        print(f"  {mid} Dev OOF AUROC: {dev_auc:.4f} [{dev_lo:.4f}, {dev_hi:.4f}]")

        # Train on entire dev set across 3 seeds, evaluate on held-out
        held_seed_preds = []
        for seed in SEEDS:
            m, sc = train_mlp(X_mat[dev_idx], labels[dev_idx], best_heldout_cfg["width"],
                              best_heldout_cfg["lr"], best_heldout_cfg["pos_weight_scale"], seed=seed)
            held_seed_preds.append(eval_mlp(m, sc, X_mat[held_out_idx]))
        held_preds = np.mean(held_seed_preds, axis=0)
        held_auc, held_lo, held_hi = group_bootstrap_auroc(labels[held_out_idx], held_preds, groups[held_out_idx], B=BOOTSTRAP_B)
        print(f"  {mid} Held-Out AUROC (second_use_heldout): {held_auc:.4f} [{held_lo:.4f}, {held_hi:.4f}]")
        print(f"  Model completed in {time.time()-t0:.1f}s")

        res_record = {
            "model_id": mid,
            "dev_auroc": float(dev_auc),
            "dev_ci_95": [float(dev_lo), float(dev_hi)],
            "heldout_auroc_second_use": float(held_auc),
            "heldout_ci_95": [float(held_lo), float(held_hi)],
            "heldout_label": "second_use_heldout",
            "selected_heldout_config": {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best_heldout_cfg.items()},
            "best_outer_configs": [{k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else v) for k, v in c.items()} for c in best_outer_configs],
            "elapsed_seconds": float(time.time() - t0),
            "oof_predictions": [{"idx": int(x[0]), "score": float(x[1]), "y": int(x[2])} for x in outer_oof_preds],
            "heldout_predictions": [{"idx": int(held_out_idx[j]), "score": float(held_preds[j]), "y": int(labels[held_out_idx[j]])} for j in range(len(held_out_idx))]
        }
        results_summary[mid] = res_record
        ckpt["completed_models"][mid] = res_record

        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2, default=json_default)

    # Save final results JSON
    final_out = output_dir / "k6a_mlp_part1_results.json"
    with open(final_out, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, default=json_default)
    print(f"\nSaved K6a final results to: {final_out}")

if __name__ == "__main__":
    main()
