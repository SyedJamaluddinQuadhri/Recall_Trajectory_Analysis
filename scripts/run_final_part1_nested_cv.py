"""
run_final_part1_nested_cv.py - Nested-CV classifier training for all models
(Parts 1 & 2 of the final RTA protocol).

Protocol:
  - Reduced grid: width {16,64} × lr {1e-4,3e-4,1e-3,3e-3} × pos_weight_scale {0.5,1.0,2.0} = 24 configs
  - 3 seeds for final model training
  - 5 outer folds (from splits.json dev_folds), 3-fold inner StratifiedGroupKFold
  - Held-out set evaluated ONCE, after all choices are frozen
  - Parallelism: joblib 4 workers over outer folds
  - All bootstrap CIs over groups (B=2000), no p-values

No existing files modified. Outputs go to evaluation/results/.
"""

# ── Environment setup (BEFORE any src import) ────────────────────────────────
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_IS_KAGGLE = os.environ.get("KAGGLE_MODE", "0") == "1" or os.path.exists("/kaggle")

if _IS_KAGGLE:
    _DATASET_DIR = os.environ.get("DATASET_DIR", "/kaggle/input/rta-final-data")
    _OUTPUT_DIR = "/kaggle/working"
    sys.path.insert(0, "/kaggle/working")
    sys.path.insert(0, _DATASET_DIR)
else:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
    sys.path.insert(0, _PROJECT_ROOT)
    _DATASET_DIR = _PROJECT_ROOT
    _OUTPUT_DIR = _PROJECT_ROOT

# Monkey-patch setup_environment to silence "RTX 2050" message on Kaggle
import importlib.util
_src_utils_spec = importlib.util.find_spec("src.utils")
if _src_utils_spec is not None:
    import src.utils as _src_utils
    if _IS_KAGGLE:
        _src_utils.setup_environment = lambda: None

# ── Standard imports ─────────────────────────────────────────────────────────
import json
import pickle
import time
import logging
import hashlib
import itertools
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S", level=logging.INFO,
)
log = logging.getLogger("final_part1")

# ── Paths ────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(_DATASET_DIR)
TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
NORMS_JSON = DATA_DIR / "data" / "trajectories" / "baseline_norms.json"
QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
HIDDEN_STATES_DIR = Path(_OUTPUT_DIR) / "hidden_states"

LOG_FILE = RESULTS_DIR / "final_protocol_log.json"
OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
OOF_METRICS_FILE = RESULTS_DIR / "nested_cv_metrics_dev.json"
HELDOUT_PREDS_FILE = RESULTS_DIR / "heldout_predictions.json"
HELDOUT_METRICS_FILE = RESULTS_DIR / "heldout_metrics.json"
PROBE_AUROC_CSV = RESULTS_DIR / "hidden_probe_layer_aurocs.csv"

# ── Reduced grid ─────────────────────────────────────────────────────────────
WIDTHS = [16, 64]
LRS = [1e-4, 3e-4, 1e-3, 3e-3]
POS_WEIGHT_SCALES = [0.5, 1.0, 2.0]
GRID = list(itertools.product(WIDTHS, LRS, POS_WEIGHT_SCALES))  # 24 configs
MLP_CONFIGS = [{"width": w, "lr": lr, "pos_weight_scale": pw} for (w, lr, pw) in GRID]
SEEDS = [0, 1, 2]
N_INNER_FOLDS = 3
LOGREG_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
LAYERS_8 = [3, 7, 11, 15, 19, 23, 27, 31]
BOOTSTRAP_B = 2000


# ── MLP ──────────────────────────────────────────────────────────────────────
class NestedMLP(nn.Module):
    def __init__(self, n_features: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, width), nn.ReLU(), nn.Linear(width, 1)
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

    best_auroc = -1.0
    best_state = None

    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = torch.sigmoid(model(torch.tensor(Xs))).cpu().numpy()

    return model, scaler


def eval_mlp(model: NestedMLP, scaler: StandardScaler,
             X_test: np.ndarray) -> np.ndarray:
    model.eval()
    Xs = scaler.transform(X_test).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xs))).cpu().numpy()


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def _build_group_map(groups: np.ndarray) -> Tuple[np.ndarray, list]:
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_g = len(unique_groups)
    g2idx = [[] for _ in range(n_g)]
    for i, gi in enumerate(inv):
        g2idx[gi].append(i)
    g2idx = [np.array(idx, dtype=np.int64) for idx in g2idx]
    return np.arange(n_g), g2idx


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def load_log() -> Tuple[Dict[str, float], set]:
    """Return (logged_inners, completed_models) from final_protocol_log.json."""
    logged_inners: Dict[str, float] = {}
    completed_outer_folds = set()
    heldout_completed = set()

    if LOG_FILE.exists():
        with open(LOG_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    m = rec.get("model_id")
                    t = rec.get("type")
                    if t == "inner_config":
                        k = f"{m}|{rec.get('outer_fold')}|{rec.get('config_hash')}"
                        logged_inners[k] = float(rec.get("inner_auroc", 0.5))
                    elif t in ("final_outer_fold", "logreg_outer_fold"):
                        completed_outer_folds.add((m, rec.get("outer_fold")))
                    elif t == "heldout_final":
                        heldout_completed.add(m)
                except (json.JSONDecodeError, ValueError):
                    pass

    # A model is fully completed if all 5 outer folds AND heldout_final are recorded
    completed_models = set()
    for m in heldout_completed:
        folds = [fo for (mod, fo) in completed_outer_folds if mod == m]
        if len(set(folds)) >= 5:
            completed_models.add(m)

    return logged_inners, completed_models


def append_log(record: dict):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── Bootstrap CI (optimized with precomputed group map) ─────────────────────────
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
        boot.append(roc_auc_score(yt, ys))
    if not boot:
        return float("nan"), float("nan"), float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return float(roc_auc_score(y_true, scores)), lo, hi


def group_bootstrap_metric(metric_fn, y_true: np.ndarray, scores: np.ndarray,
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
        try:
            boot.append(metric_fn(yt, ys))
        except Exception:
            pass
    if not boot:
        return float("nan"), float("nan"), float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return float(np.mean(boot)), lo, hi


def paired_group_bootstrap(y_true: np.ndarray, s1: np.ndarray, s2: np.ndarray,
                            groups: np.ndarray, metric_fn,
                            B: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    u_idx, g2idx = _build_group_map(groups)
    n_u = len(u_idx)
    boot = []
    for _ in range(B):
        sg = rng.choice(u_idx, n_u, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            delta = metric_fn(yt, s1[idx]) - metric_fn(yt, s2[idx])
            boot.append(delta)
        except Exception:
            pass
    if not boot:
        return float("nan"), float("nan"), float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return float(np.mean(boot)), lo, hi


# ── Metrics suite ─────────────────────────────────────────────────────────────
def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray,
                        target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = probs[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return float(ece / len(y_true))


def compute_all_metrics(y_true: np.ndarray, scores: np.ndarray,
                         groups: np.ndarray, B: int = 2000) -> Dict:
    # Optimal threshold from dev (balanced accuracy)
    thresholds = np.linspace(0.01, 0.99, 50)
    bal_accs = [balanced_accuracy_score(y_true, (scores >= t).astype(int)) for t in thresholds]
    best_thresh = float(thresholds[int(np.argmax(bal_accs))])
    best_bal_acc = float(max(bal_accs))

    auroc = float(roc_auc_score(y_true, scores))
    auroc_val, auroc_lo, auroc_hi = group_bootstrap_auroc(y_true, scores, groups, B)
    auprc_confab = float(average_precision_score(y_true, scores, pos_label=1))
    auprc_correct = float(average_precision_score(y_true, -scores, pos_label=0))
    tpr5 = compute_tpr_at_fpr(y_true, scores, 0.05)
    tpr10 = compute_tpr_at_fpr(y_true, scores, 0.10)
    ece = compute_ece(y_true, scores)

    def _auprc_confab(yt, ys): return average_precision_score(yt, ys, pos_label=1)
    def _auprc_correct(yt, ys): return average_precision_score(yt, -ys, pos_label=0)

    _, auprc_c_lo, auprc_c_hi = group_bootstrap_metric(_auprc_confab, y_true, scores, groups, B)
    _, auprc_r_lo, auprc_r_hi = group_bootstrap_metric(_auprc_correct, y_true, scores, groups, B)

    return {
        "auroc": auroc, "auroc_ci_lo": auroc_lo, "auroc_ci_hi": auroc_hi,
        "auprc_confabulated_positive": auprc_confab,
        "auprc_confabulated_positive_ci": [auprc_c_lo, auprc_c_hi],
        "auprc_correct_positive": auprc_correct,
        "auprc_correct_positive_ci": [auprc_r_lo, auprc_r_hi],
        "balanced_accuracy_dev_threshold": best_bal_acc,
        "dev_optimal_threshold": best_thresh,
        "tpr_at_5pct_fpr": tpr5,
        "tpr_at_10pct_fpr": tpr10,
        "ece": ece,
    }


def compute_subgroup_metrics(y_true: np.ndarray, scores: np.ndarray,
                              groups: np.ndarray, subgroup_mask: np.ndarray,
                              label: str, B: int = 500) -> Dict:
    if subgroup_mask.sum() < 10:
        return {"label": label, "n": int(subgroup_mask.sum()), "auroc": None}
    yt = y_true[subgroup_mask]
    ys = scores[subgroup_mask]
    gs = groups[subgroup_mask]
    if len(np.unique(yt)) < 2:
        return {"label": label, "n": int(subgroup_mask.sum()), "auroc": None}
    auroc, lo, hi = group_bootstrap_auroc(yt, ys, gs, B)
    return {"label": label, "n": int(subgroup_mask.sum()),
            "auroc": auroc, "auroc_ci_lo": lo, "auroc_ci_hi": hi}


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    log.info("Loading data...")
    with open(QA_JSON, encoding="utf-8") as f:
        qa = json.load(f)
    with open(SPLITS_JSON, encoding="utf-8") as f:
        splits = json.load(f)
    with open(GROUP_IDS_JSON, encoding="utf-8") as f:
        _g = json.load(f)
    group_ids = _g["group_ids"] if isinstance(_g, dict) else _g
    with open(NORMS_JSON, encoding="utf-8") as f:
        baseline_norms = json.load(f)
    with open(TRAJ_PKL, "rb") as f:
        traj_data = pickle.load(f)
    trajectories = traj_data["trajectories"]
    labels = np.array(traj_data["labels"], dtype=np.int32)
    groups = np.array(group_ids, dtype=np.int64)
    log.info(f"Loaded {len(trajectories)} trajectories, {len(qa)} QA examples")
    return qa, splits, groups, labels, trajectories, baseline_norms


# ── Feature extraction ────────────────────────────────────────────────────────
def build_features(qa, trajectories, baseline_norms, splits, groups) -> Dict[str, np.ndarray]:
    from src.features.shape_descriptors import extract_all_descriptors
    n = len(trajectories)
    held_out_set = set(splits["held_out_indices"])
    dev_indices = [i for i in range(n) if i not in held_out_set]

    log.info("Extracting RTA 6-feature descriptors...")
    desc_list = [extract_all_descriptors(t, baseline_norms) for t in trajectories]
    FEAT_ORDER = ["crystallization", "smoothness", "mlp_alignment",
                  "early_presence", "final_entropy", "final_rank_normalized"]
    X_6 = np.array([[d[k] for k in FEAT_ORDER] for d in desc_list], dtype=np.float32)

    log.info("Building 128-feature matrix...")
    X_128 = np.zeros((n, 128), dtype=np.float32)
    for i, t in enumerate(trajectories):
        X_128[i, :32] = t.prob_trajectory
        X_128[i, 32:64] = t.entropy_trajectory
        X_128[i, 64:96] = t.mlp_norm_trajectory
        X_128[i, 96:128] = [r / 50000.0 for r in t.rank_trajectory]

    log.info("Building raw confabulation score baselines (-max_prob, +mean_entropy, -mean_logprob)...")
    raw_max_prob = -np.array([max(t.prob_trajectory) for t in trajectories], dtype=np.float32)
    raw_entropy = np.array([np.mean(t.entropy_trajectory) for t in trajectories], dtype=np.float32)
    raw_mean_logprob = -np.array([
        np.mean([np.log(max(t.per_token_prob_trajectories[tok][-1], 1e-12))
                 for tok in range(t.n_answer_tokens)])
        if t.n_answer_tokens > 0 else 0.0
        for t in trajectories
    ], dtype=np.float32)

    X_raw3 = np.column_stack([raw_max_prob, raw_entropy, raw_mean_logprob])

    log.info("Building question-confound features...")
    # subject frequency over all 6000 examples
    from collections import Counter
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

    log.info("Building answer-confound features...")
    # Top-50 first tokens computed on DEV only
    dev_first_tokens = [trajectories[i].answer_token_ids[0]
                        if trajectories[i].answer_token_ids else 0
                        for i in dev_indices]
    from collections import Counter as _Counter
    first_tok_counts = _Counter(dev_first_tokens)
    top50_tokens = {tok: idx for idx, (tok, _) in enumerate(first_tok_counts.most_common(50))}

    def jaccard(a_str: str, b_str: str) -> float:
        A, B = set(a_str.lower().split()), set(b_str.lower().split())
        if not A or not B:
            return 0.0
        return len(A & B) / len(A | B)

    tc_file_1 = DATA_DIR / "data" / "processed" / "answer_token_counts.json"
    tc_file_2 = DATA_DIR / "evaluation" / "results" / "answer_token_counts.json"
    tc_file = tc_file_1 if tc_file_1.exists() else (tc_file_2 if tc_file_2.exists() else None)
    if tc_file:
        try:
            with open(tc_file, "r", encoding="utf-8") as _f:
                _tc_data = json.load(_f)
            ans_token_counts = _tc_data.get("token_counts", [t.n_answer_tokens for t in trajectories])
        except Exception:
            ans_token_counts = [t.n_answer_tokens for t in trajectories]
    else:
        ans_token_counts = [t.n_answer_tokens for t in trajectories]

    X_a = np.zeros((n, 55), dtype=np.float32)
    for i, (ex, t) in enumerate(zip(qa, trajectories)):
        X_a[i, 0] = float(len(ex["model_answer"]))
        X_a[i, 1] = float(ans_token_counts[i])
        X_a[i, 2] = float(ans_token_counts[i] >= 12)
        X_a[i, 3] = float(jaccard(ex["model_answer"], ex["question"]) >= 0.4)
        first_tok = t.answer_token_ids[0] if t.answer_token_ids else 0
        tok_bucket = top50_tokens.get(first_tok, 50)
        X_a[i, 4 + tok_bucket] = 1.0  # one-hot in positions 4..54 (51 buckets -> cols 4..54)

    X_all_confounds = np.concatenate([X_q, X_a], axis=1)  # 5 + 55 = 60 features

    X_final_only = X_128[:, [31, 63, 95, 127]]  # last layer of each signal

    # Store raw scores as 1-D arrays (for no-training baselines)
    feature_sets = {
        "rta_6feat": X_6,
        "rta_128feat": X_128,
        "raw_max_prob": raw_max_prob.reshape(-1, 1),     # kept as arrays for uniformity
        "raw_entropy": raw_entropy.reshape(-1, 1),
        "raw_mean_logprob": raw_mean_logprob.reshape(-1, 1),
        "logistic_raw3": X_raw3,
        "final_layer_only": X_final_only,
        "question_confounds": X_q,
        "answer_confounds": X_a,
        "all_confounds": X_all_confounds,
        "confounds_plus_rta6": np.concatenate([X_all_confounds, X_6], axis=1),
        "confounds_plus_rta128": np.concatenate([X_all_confounds, X_128], axis=1),
        # _raw scores (for no-training baselines)
        "_raw_max_prob": raw_max_prob,
        "_raw_entropy": raw_entropy,
        "_raw_mean_logprob": raw_mean_logprob,
    }

    # Hidden-state features (optional)
    if HIDDEN_STATES_DIR.exists():
        log.info("Loading hidden-state features...")
        hs_arrays = {}
        for L in LAYERS_8:
            p = HIDDEN_STATES_DIR / f"hidden_layer_{L}_prompt.npy"
            a = HIDDEN_STATES_DIR / f"hidden_layer_{L}_answer.npy"
            if p.exists() and a.exists():
                hp = np.load(str(p), mmap_mode="r").astype(np.float32)
                ha = np.load(str(a), mmap_mode="r").astype(np.float32)
                hs_arrays[L] = np.concatenate([hp, ha], axis=1)  # (6000, 5120)
        if hs_arrays:
            concat_all = np.concatenate(list(hs_arrays.values()), axis=1)  # (6000, 40960)
            feature_sets["hidden_probe_concat"] = concat_all
            feature_sets["_hs_arrays"] = hs_arrays   # per-layer, chosen by inner CV
    else:
        log.warning(f"Hidden states not found at {HIDDEN_STATES_DIR} - skipping M13-M15")

    return feature_sets


# ── Inner CV for MLP ──────────────────────────────────────────────────────────
def inner_cv_mlp(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                 grid: list, n_inner: int = 3) -> Tuple[int, float]:
    """Returns (best_grid_idx, best_mean_inner_auroc)."""
    torch.set_num_threads(1)
    sgkf = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=42)
    config_scores = np.zeros(len(grid))
    for ci, (width, lr, pw_scale) in enumerate(grid):
        fold_aurocs = []
        for tr_idx, va_idx in sgkf.split(X, y, groups):
            Xtr, Xva = X[tr_idx], X[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            if len(np.unique(yva)) < 2:
                continue
            try:
                model, scaler = train_mlp(Xtr, ytr, width, lr, pw_scale, seed=42)
                preds = eval_mlp(model, scaler, Xva)
                fold_aurocs.append(roc_auc_score(yva, preds))
            except Exception:
                fold_aurocs.append(0.5)
        config_scores[ci] = np.mean(fold_aurocs) if fold_aurocs else 0.5
    best_idx = int(np.argmax(config_scores))
    return best_idx, float(config_scores[best_idx])


def inner_cv_logreg(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     c_grid: list, n_inner: int = 3) -> Tuple[float, float]:
    """Returns (best_C, best_mean_inner_auroc)."""
    sgkf = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=42)
    c_scores = {}
    for C in c_grid:
        fold_aurocs = []
        for tr_idx, va_idx in sgkf.split(X, y, groups):
            Xtr, Xva = X[tr_idx], X[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            if len(np.unique(yva)) < 2:
                continue
            scaler = StandardScaler()
            Xtrs = scaler.fit_transform(Xtr).astype(np.float32)
            Xvas = scaler.transform(Xva).astype(np.float32)
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                     random_state=42, solver="lbfgs")
            clf.fit(Xtrs, ytr)
            preds = clf.predict_proba(Xvas)[:, 1]
            if len(np.unique(yva)) >= 2:
                fold_aurocs.append(roc_auc_score(yva, preds))
        c_scores[C] = np.mean(fold_aurocs) if fold_aurocs else 0.5
    best_C = max(c_scores, key=c_scores.get)
    return best_C, float(c_scores[best_C])


# ── Fine-grained task workers (outer fold × config parallelization) ────────────
def _eval_inner_mlp_config(model_id: str, fold_idx: int, config_idx: int,
                           width: int, lr: float, pw_scale: float,
                           X_otr: np.ndarray, y_otr: np.ndarray,
                           inner_splits: list, logged_score: Optional[float] = None) -> Tuple[int, int, float, dict]:
    torch.set_num_threads(1)
    config_hash = hashlib.md5(f"{width}_{lr}_{pw_scale}".encode()).hexdigest()[:8]
    cfg = {"width": width, "lr": lr, "pos_weight_scale": pw_scale, "config_hash": config_hash}
    if logged_score is not None:
        return fold_idx, config_idx, logged_score, cfg

    fold_aurocs = []
    for tr_sub, va_sub in inner_splits:
        Xtr, Xva = X_otr[tr_sub], X_otr[va_sub]
        ytr, yva = y_otr[tr_sub], y_otr[va_sub]
        if len(np.unique(yva)) < 2:
            continue
        try:
            model, scaler = train_mlp(Xtr, ytr, width, lr, pw_scale, seed=42)
            preds = eval_mlp(model, scaler, Xva)
            fold_aurocs.append(roc_auc_score(yva, preds))
        except Exception:
            fold_aurocs.append(0.5)

    mean_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else 0.5
    append_log({
        "model_id": model_id, "outer_fold": fold_idx, "config_idx": config_idx,
        "type": "inner_config", "config_hash": config_hash,
        "width": width, "lr": lr, "pos_weight_scale": pw_scale,
        "inner_auroc": mean_auroc, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    })
    return fold_idx, config_idx, mean_auroc, cfg


def _train_outer_mlp_fold(model_id: str, fold_idx: int, best_config: dict,
                          best_inner_score: float,
                          X_otr: np.ndarray, y_otr: np.ndarray,
                          X_ote: np.ndarray, y_ote: np.ndarray,
                          outer_test_idx: np.ndarray, seeds: list) -> Dict:
    torch.set_num_threads(1)
    width = best_config["width"]
    lr = best_config["lr"]
    pw_scale = best_config["pos_weight_scale"]
    all_preds = []
    for seed in seeds:
        model, scaler = train_mlp(X_otr, y_otr, width, lr, pw_scale, seed=seed)
        preds = eval_mlp(model, scaler, X_ote)
        all_preds.append(preds)
    mean_preds = np.mean(all_preds, axis=0)

    append_log({
        "model_id": model_id, "outer_fold": fold_idx,
        "type": "final_outer_fold",
        "best_config": best_config,
        "inner_auroc": best_inner_score,
        "outer_fold_auroc": roc_auc_score(y_ote, mean_preds) if len(set(y_ote)) > 1 else None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    return {
        "fold_idx": fold_idx,
        "best_config": best_config,
        "inner_auroc": best_inner_score,
        "outer_test_idx": outer_test_idx.tolist(),
        "outer_preds": mean_preds.tolist(),
        "outer_y": y_ote.tolist(),
    }


def _eval_inner_logreg_config(model_id: str, fold_idx: int, config_idx: int, C: float,
                              X_otr: np.ndarray, y_otr: np.ndarray,
                              inner_splits: list, logged_score: Optional[float] = None) -> Tuple[int, int, float, dict]:
    torch.set_num_threads(1)
    cfg = {"C": C}
    if logged_score is not None:
        return fold_idx, config_idx, logged_score, cfg

    fold_aurocs = []
    for tr_sub, va_sub in inner_splits:
        Xtr, Xva = X_otr[tr_sub], X_otr[va_sub]
        ytr, yva = y_otr[tr_sub], y_otr[va_sub]
        if len(np.unique(yva)) < 2:
            continue
        try:
            scaler = StandardScaler()
            Xtrs = scaler.fit_transform(Xtr).astype(np.float32)
            Xvas = scaler.transform(Xva).astype(np.float32)
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                     random_state=42, solver="lbfgs")
            clf.fit(Xtrs, ytr)
            preds = clf.predict_proba(Xvas)[:, 1]
            fold_aurocs.append(roc_auc_score(yva, preds))
        except Exception:
            fold_aurocs.append(0.5)

    mean_auroc = float(np.mean(fold_aurocs)) if fold_aurocs else 0.5
    append_log({
        "model_id": model_id, "outer_fold": fold_idx, "config_idx": config_idx,
        "type": "inner_config_logreg", "C": C,
        "inner_auroc": mean_auroc, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    })
    return fold_idx, config_idx, mean_auroc, cfg


def _train_outer_logreg_fold(model_id: str, fold_idx: int, best_config: dict,
                             best_inner_score: float,
                             X_otr: np.ndarray, y_otr: np.ndarray,
                             X_ote: np.ndarray, y_ote: np.ndarray,
                             outer_test_idx: np.ndarray) -> Dict:
    torch.set_num_threads(1)
    best_C = best_config["C"]
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_otr).astype(np.float32)
    Xte_s = scaler.transform(X_ote).astype(np.float32)
    clf = LogisticRegression(C=best_C, max_iter=2000, class_weight="balanced",
                             random_state=42, solver="lbfgs")
    clf.fit(Xtr_s, y_otr)
    preds = clf.predict_proba(Xte_s)[:, 1]

    append_log({
        "model_id": model_id, "outer_fold": fold_idx,
        "type": "logreg_outer_fold",
        "best_config": best_config,
        "inner_auroc": best_inner_score,
        "outer_fold_auroc": roc_auc_score(y_ote, preds) if len(set(y_ote)) > 1 else None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    return {
        "fold_idx": fold_idx,
        "best_config": best_config,
        "inner_auroc": best_inner_score,
        "outer_test_idx": outer_test_idx.tolist(),
        "outer_preds": preds.tolist(),
        "outer_y": y_ote.tolist(),
    }


def compute_model_metrics(preds: list, dev_idx: np.ndarray, sources: np.ndarray,
                          popularities: np.ndarray, tercile_bounds: list) -> Dict:
    preds_sorted = sorted(preds, key=lambda x: x["example_idx"])
    y_true = np.array([p["y_true"] for p in preds_sorted])
    scores = np.array([p["score"] for p in preds_sorted])
    grps = np.array([p["group_id"] for p in preds_sorted])
    ex_idx = np.array([p["example_idx"] for p in preds_sorted])

    src_arr = sources[ex_idx]
    pop_arr = popularities[ex_idx]

    metrics = compute_all_metrics(y_true, scores, grps)
    triviaqa_mask = (src_arr == "triviaqa")
    popqa_mask = (src_arr == "popqa")
    metrics["subgroups"] = [
        compute_subgroup_metrics(y_true, scores, grps, triviaqa_mask, "triviaqa", B=500),
        compute_subgroup_metrics(y_true, scores, grps, popqa_mask, "popqa", B=500),
    ]
    if tercile_bounds[0] != 0:
        for t_label, t_mask_fn in [
            ("popqa_low", lambda p: p < tercile_bounds[0]),
            ("popqa_mid", lambda p: (p >= tercile_bounds[0]) & (p < tercile_bounds[1])),
            ("popqa_high", lambda p: p >= tercile_bounds[1]),
        ]:
            mask = popqa_mask & t_mask_fn(pop_arr)
            metrics["subgroups"].append(
                compute_subgroup_metrics(y_true, scores, grps, mask, t_label, B=200)
            )
    return metrics


def compute_heldout_metrics(held_preds: list, held_out_idx: np.ndarray,
                            labels: np.ndarray, groups: np.ndarray,
                            sources: np.ndarray, popularities: np.ndarray,
                            tercile_bounds: list) -> Dict:
    preds_sorted = sorted(held_preds, key=lambda x: x["example_idx"])
    y_held = np.array([p["y_true"] for p in preds_sorted])
    scores_held = np.array([p["score"] for p in preds_sorted])
    g_held = groups[held_out_idx]
    src_held = sources[held_out_idx]
    pop_held = popularities[held_out_idx]

    metrics = compute_all_metrics(y_held, scores_held, g_held)
    triviaqa_mask = (src_held == "triviaqa")
    popqa_mask = (src_held == "popqa")
    metrics["subgroups"] = [
        compute_subgroup_metrics(y_held, scores_held, g_held, triviaqa_mask, "triviaqa", B=500),
        compute_subgroup_metrics(y_held, scores_held, g_held, popqa_mask, "popqa", B=500),
    ]
    if tercile_bounds[0] != 0:
        for t_label, t_mask_fn in [
            ("popqa_low", lambda p: p < tercile_bounds[0]),
            ("popqa_mid", lambda p: (p >= tercile_bounds[0]) & (p < tercile_bounds[1])),
            ("popqa_high", lambda p: p >= tercile_bounds[1]),
        ]:
            mask = popqa_mask & t_mask_fn(pop_held)
            metrics["subgroups"].append(
                compute_subgroup_metrics(y_held, scores_held, g_held, mask, t_label, B=200)
            )
    return metrics


# ── Hidden probe per-layer selection ─────────────────────────────────────────
def run_hidden_probe_per_layer(hs_arrays: Dict, y: np.ndarray,
                                groups: np.ndarray, splits: dict) -> Tuple[int, Dict]:
    """Run LogReg on each of the 8 layers; return best layer and per-layer AUROCs."""
    dev_idx = set()
    for fold in splits["dev_folds"]:
        dev_idx.update(fold["train_indices"])
        dev_idx.update(fold["test_indices"])
    dev_idx = np.array(sorted(dev_idx))

    layer_aurocs = {}
    for L, Xhs in sorted(hs_arrays.items()):
        Xdev = Xhs[dev_idx]
        ydev = y[dev_idx]
        gdev = groups[dev_idx]
        # Quick 3-fold CV AUROC to pick best layer
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        fold_aurocs = []
        for tr, te in sgkf.split(Xdev, ydev, gdev):
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(Xdev[tr]).astype(np.float32)
            Xte_s = scaler.transform(Xdev[te]).astype(np.float32)
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                                     random_state=42, solver="lbfgs")
            clf.fit(Xtr_s, ydev[tr])
            if len(np.unique(ydev[te])) >= 2:
                fold_aurocs.append(roc_auc_score(ydev[te], clf.predict_proba(Xte_s)[:, 1]))
        layer_aurocs[L] = float(np.mean(fold_aurocs)) if fold_aurocs else 0.5

    best_layer = max(layer_aurocs, key=layer_aurocs.get)
    log.info(f"Best hidden state layer: {best_layer} (AUROC={layer_aurocs[best_layer]:.4f})")
    return best_layer, layer_aurocs


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Run nested CV for RTA final protocol")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--hidden-states-dir", default=None, help="Hidden states directory")
    parser.add_argument("--models", default="all", help="Comma-separated model IDs or 'all'")
    parser.add_argument("--n-jobs", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--resume", action="store_true", default=True, help="Merge with existing results")
    parser.add_argument("--quick-grid", action="store_true", help="Use 2 configs and 1 seed for smoke testing")
    args, _ = parser.parse_known_args()
    return args


# ── Main run ──────────────────────────────────────────────────────────────────
def main():
    t_start = time.time()
    args = parse_args()

    global GRID, MLP_CONFIGS, SEEDS, LOGREG_C_GRID, BOOTSTRAP_B
    if args.quick_grid or os.environ.get("RTA_SMOKE_TEST") == "1":
        WIDTHS = [16]
        LRS = [1e-3, 3e-3]
        POS_WEIGHT_SCALES = [1.0]
        GRID = list(itertools.product(WIDTHS, LRS, POS_WEIGHT_SCALES))
        MLP_CONFIGS = [{"width": w, "lr": lr, "pos_weight_scale": pw} for (w, lr, pw) in GRID]
        SEEDS = [42]
        LOGREG_C_GRID = [0.1, 1.0]
        BOOTSTRAP_B = 100
        log.info(f"Quick grid enabled: {len(MLP_CONFIGS)} configs, {len(SEEDS)} seed, B={BOOTSTRAP_B}")

    global _DATASET_DIR, _OUTPUT_DIR, DATA_DIR, RESULTS_DIR, HIDDEN_STATES_DIR
    global TRAJ_PKL, NORMS_JSON, QA_JSON, SPLITS_JSON, GROUP_IDS_JSON
    global LOG_FILE, OOF_PREDS_FILE, OOF_METRICS_FILE, HELDOUT_PREDS_FILE, HELDOUT_METRICS_FILE, PROBE_AUROC_CSV

    if args.data_dir:
        _DATASET_DIR = args.data_dir
    if args.output_dir:
        _OUTPUT_DIR = args.output_dir

    DATA_DIR = Path(_DATASET_DIR)
    RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
    NORMS_JSON = DATA_DIR / "data" / "trajectories" / "baseline_norms.json"
    QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
    SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
    GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"

    # Hidden states resolution
    if args.hidden_states_dir and Path(args.hidden_states_dir).exists():
        HIDDEN_STATES_DIR = Path(args.hidden_states_dir)
    elif os.environ.get("HS_DIR") and Path(os.environ["HS_DIR"]).exists():
        HIDDEN_STATES_DIR = Path(os.environ["HS_DIR"])
    elif Path("/kaggle/input/rta-hidden-states").exists():
        HIDDEN_STATES_DIR = Path("/kaggle/input/rta-hidden-states")
    elif Path("/kaggle/input/rta-hidden-states/hidden_states").exists():
        HIDDEN_STATES_DIR = Path("/kaggle/input/rta-hidden-states/hidden_states")
    elif (Path(_OUTPUT_DIR) / "hidden_states").exists():
        HIDDEN_STATES_DIR = Path(_OUTPUT_DIR) / "hidden_states"
    elif (DATA_DIR / "hidden_states").exists():
        HIDDEN_STATES_DIR = DATA_DIR / "hidden_states"
    else:
        HIDDEN_STATES_DIR = Path(_OUTPUT_DIR) / "hidden_states"

    LOG_FILE = RESULTS_DIR / "final_protocol_log.json"
    OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
    OOF_METRICS_FILE = RESULTS_DIR / "nested_cv_metrics_dev.json"
    HELDOUT_PREDS_FILE = RESULTS_DIR / "heldout_predictions.json"
    HELDOUT_METRICS_FILE = RESULTS_DIR / "heldout_metrics.json"
    PROBE_AUROC_CSV = RESULTS_DIR / "hidden_probe_layer_aurocs.csv"

    n_workers = args.n_jobs
    log.info("=== run_final_part1_nested_cv.py ===")
    log.info(f"KAGGLE_MODE={_IS_KAGGLE}, DATA_DIR={DATA_DIR}, OUTPUT_DIR={_OUTPUT_DIR}, HS_DIR={HIDDEN_STATES_DIR}, N_JOBS={n_workers}")

    qa, splits, groups, labels, trajectories, baseline_norms = load_data()
    features = build_features(qa, trajectories, baseline_norms, splits, groups)

    held_out_idx = np.array(splits["held_out_indices"])
    dev_folds = splits["dev_folds"]
    n_total = len(labels)

    # Build dev index from folds
    dev_idx_set = set()
    for fold in dev_folds:
        dev_idx_set.update(fold["train_indices"])
        dev_idx_set.update(fold["test_indices"])
    dev_idx = np.array(sorted(dev_idx_set))
    if n_total == 6000:
        assert len(dev_idx) == 4815, f"Expected 4815 dev examples, got {len(dev_idx)}"
        assert len(held_out_idx) == 1185, f"Expected 1185 held-out examples, got {len(held_out_idx)}"

    # Source & popularity arrays for subgroup analysis
    sources = np.array([qa[i]["source"] for i in range(n_total)])
    popularities = np.array([float(qa[i].get("popularity") or 0) for i in range(n_total)])

    # PopQA popularity terciles (from dev examples only)
    dev_popqa_mask = (sources[dev_idx] == "popqa")
    dev_popqa_pops = popularities[dev_idx][dev_popqa_mask]
    if len(dev_popqa_pops) > 0:
        tercile_bounds = np.percentile(dev_popqa_pops, [33.3, 66.7])
    else:
        tercile_bounds = [0, 0]

    log.info(f"PopQA popularity tercile bounds (dev): {tercile_bounds}")

    # Determine which models have hidden state features
    has_hidden = "hidden_probe_concat" in features
    hs_arrays = features.get("_hs_arrays", {})

    MODEL_ID_MAP = {
        "m1": "rta_6feat",
        "m2": "rta_128feat",
        "m3": "raw_max_prob",
        "m4": "raw_entropy",
        "m5": "raw_mean_logprob",
        "m6": "logistic_raw3",
        "m7": "final_layer_only",
        "m8": "question_confounds",
        "m9": "answer_confounds",
        "m10": "all_confounds",
        "m11": "confounds_plus_rta6",
        "m12": "confounds_plus_rta128",
        "m13": "hidden_probe_best_layer",
        "m14": "hidden_probe_concat",
        "m15": "simplified_single_layer_probe",
        "rta_6feat": "rta_6feat",
        "rta_128feat": "rta_128feat",
        "raw_max_prob": "raw_max_prob",
        "raw_entropy": "raw_entropy",
        "raw_mean_logprob": "raw_mean_logprob",
        "logistic_raw3": "logistic_raw3",
        "final_layer_only": "final_layer_only",
        "question_confounds": "question_confounds",
        "answer_confounds": "answer_confounds",
        "all_confounds": "all_confounds",
        "confounds_plus_rta6": "confounds_plus_rta6",
        "confounds_plus_rta128": "confounds_plus_rta128",
        "hidden_probe_best_layer": "hidden_probe_best_layer",
        "hidden_probe_concat": "hidden_probe_concat",
        "simplified_single_layer_probe": "simplified_single_layer_probe",
    }

    selected_model_names = None
    if args.models and args.models.strip().lower() != "all":
        selected_model_names = set()
        for tok in args.models.split(","):
            tok = tok.strip().lower()
            if tok in MODEL_ID_MAP:
                selected_model_names.add(MODEL_ID_MAP[tok])
            elif tok:
                selected_model_names.add(tok)
        log.info(f"Filtered models to run: {sorted(selected_model_names)}")

    # ── Per-layer hidden probe analysis (M14 timing) ────────────────────────
    best_hs_layer = None
    layer_aurocs = {}
    needs_hs = selected_model_names is None or any(
        m in selected_model_names for m in ["hidden_probe_concat", "hidden_probe_best_layer", "simplified_single_layer_probe"]
    )
    if has_hidden and hs_arrays and needs_hs:
        # Pre-emptive check: if FORCE_M14_PCA is set, apply PCA(256) immediately to avoid 9-min unreduced timing run & disk exhaustion
        if os.environ.get("FORCE_M14_PCA") == "1":
            log.warning(
                "[M14 RUNTIME GUARD] FORCE_M14_PCA=1 detected. "
                "Applying PCA(256) dimensionality reduction for hidden_probe_concat upfront to prevent disk exhaustion."
            )
            from sklearn.decomposition import PCA
            pca_dim = min(256, features["hidden_probe_concat"].shape[1])
            pca = PCA(n_components=pca_dim, random_state=42)
            # Fit PCA strictly on dev_idx to prevent data leakage from held-out set
            pca.fit(features["hidden_probe_concat"][dev_idx])
            features["hidden_probe_concat"] = pca.transform(features["hidden_probe_concat"]).astype(np.float32)
            log.info(f"[M14 RUNTIME GUARD] Reduced hidden_probe_concat shape to {features['hidden_probe_concat'].shape} via PCA(256).")
            append_log({
                "model_id": "hidden_probe_concat",
                "event": "m14_pca_fallback",
                "reason": "FORCE_M14_PCA=1 override upfront",
                "pca_dim": pca_dim,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })

        log.info("Running per-layer hidden probe analysis (M14 timing measurement)...")
        t_m14_start = time.time()
        # Run ONE outer fold of M14 for timing
        fold0_tr = np.array(dev_folds[0]["train_indices"])
        fold0_te = np.array(dev_folds[0]["test_indices"])
        X_m14_fold = features["hidden_probe_concat"]
        best_C_m14, best_score_m14 = inner_cv_logreg(
            X_m14_fold[fold0_tr], labels[fold0_tr], groups[fold0_tr], LOGREG_C_GRID, N_INNER_FOLDS
        )
        result_fold0_m14 = _train_outer_logreg_fold(
            "hidden_probe_concat", 0, {"C": best_C_m14}, best_score_m14,
            X_m14_fold[fold0_tr], labels[fold0_tr],
            X_m14_fold[fold0_te], labels[fold0_te],
            fold0_te
        )
        t_m14_one_fold = time.time() - t_m14_start
        t_m14_estimated = t_m14_one_fold * len(dev_folds)
        log.info(f"M14 one-fold time: {t_m14_one_fold:.1f}s | estimated total: {t_m14_estimated/3600:.2f} hours")
        print(f"\n[M14 TIMING] One-fold: {t_m14_one_fold:.1f}s -> Estimated total: {t_m14_estimated/3600:.2f}h\n")

        # Runtime guard for M14: if estimated total time > 0.5 hours or > 1.5 hours, fallback to PCA(256)
        m14_time_limit_sec = 0.5 * 3600
        if (t_m14_estimated > m14_time_limit_sec or os.environ.get("FORCE_M14_PCA") == "1") and features["hidden_probe_concat"].shape[1] > 256:
            log.warning(
                f"[M14 RUNTIME GUARD] Estimated total time {t_m14_estimated/3600:.2f}h exceeds limit! "
                f"Falling back to PCA(256) dimensionality reduction for hidden_probe_concat."
            )
            from sklearn.decomposition import PCA
            pca_dim = min(256, features["hidden_probe_concat"].shape[1])
            pca = PCA(n_components=pca_dim, random_state=42)
            # Fit PCA strictly on dev_idx to prevent data leakage from held-out set
            pca.fit(features["hidden_probe_concat"][dev_idx])
            features["hidden_probe_concat"] = pca.transform(features["hidden_probe_concat"]).astype(np.float32)
            log.info(f"[M14 RUNTIME GUARD] Reduced hidden_probe_concat shape to {features['hidden_probe_concat'].shape} via PCA(256).")
            append_log({
                "model_id": "hidden_probe_concat",
                "event": "m14_pca_fallback",
                "reason": f"Estimated runtime {t_m14_estimated/3600:.2f}h > 0.5h",
                "pca_dim": pca_dim,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })

        best_hs_layer, layer_aurocs = run_hidden_probe_per_layer(hs_arrays, labels, groups, splits)

        # Write per-layer CSV
        with open(PROBE_AUROC_CSV, "w") as f:
            f.write("layer,auroc_concat\n")
            for L, auroc in sorted(layer_aurocs.items()):
                f.write(f"{L},{auroc:.6f}\n")
        log.info(f"Written {PROBE_AUROC_CSV}")

    # ── Define model list ─────────────────────────────────────────────────────
    # (model_id, feature_key, model_type)
    MLP_MODELS = [
        ("rta_6feat", "rta_6feat"),
        ("rta_128feat", "rta_128feat"),
        ("final_layer_only", "final_layer_only"),
        ("confounds_plus_rta6", "confounds_plus_rta6"),
        ("confounds_plus_rta128", "confounds_plus_rta128"),
    ]
    LOGREG_MODELS = [
        ("logistic_raw3", "logistic_raw3"),
        ("question_confounds", "question_confounds"),
        ("answer_confounds", "answer_confounds"),
        ("all_confounds", "all_confounds"),
    ]
    if has_hidden and hs_arrays:
        LOGREG_MODELS += [
            ("hidden_probe_best_layer", f"hidden_probe_best_layer"),
            ("hidden_probe_concat", "hidden_probe_concat"),
            ("simplified_single_layer_probe", "hidden_probe_best_layer"),  # same features, labeled differently
        ]

    RAW_MODELS = [
        ("raw_max_prob", "_raw_max_prob"),
        ("raw_entropy", "_raw_entropy"),
        ("raw_mean_logprob", "_raw_mean_logprob"),
    ]

    if selected_model_names is not None:
        RAW_MODELS = [m for m in RAW_MODELS if m[0] in selected_model_names]
        MLP_MODELS = [m for m in MLP_MODELS if m[0] in selected_model_names]
        LOGREG_MODELS = [m for m in LOGREG_MODELS if m[0] in selected_model_names]

    # ── Load existing state and logged results ────────────────────────────────
    logged_inners, completed_models = load_log()
    oof_predictions: Dict[str, list] = {}
    dev_metrics: Dict[str, Dict] = {}
    heldout_predictions: Dict[str, list] = {}
    heldout_metrics: Dict[str, Dict] = {}
    best_configs_per_model: Dict[str, Dict] = {}

    if args.resume and OOF_PREDS_FILE.exists():
        try:
            with open(OOF_PREDS_FILE, "r", encoding="utf-8") as f:
                oof_predictions = json.load(f)
            log.info(f"Loaded existing OOF predictions for: {list(oof_predictions.keys())}")
        except Exception as e:
            log.warning(f"Could not load OOF predictions: {e}")

    if args.resume and OOF_METRICS_FILE.exists():
        try:
            with open(OOF_METRICS_FILE, "r", encoding="utf-8") as f:
                dev_metrics = json.load(f)
            log.info(f"Loaded existing dev metrics for: {list(dev_metrics.keys())}")
        except Exception as e:
            log.warning(f"Could not load dev metrics: {e}")

    if args.resume and HELDOUT_PREDS_FILE.exists():
        try:
            with open(HELDOUT_PREDS_FILE, "r", encoding="utf-8") as f:
                heldout_predictions = json.load(f)
            log.info(f"Loaded existing heldout predictions for: {list(heldout_predictions.keys())}")
        except Exception as e:
            log.warning(f"Could not load heldout predictions: {e}")

    if args.resume and HELDOUT_METRICS_FILE.exists():
        try:
            with open(HELDOUT_METRICS_FILE, "r", encoding="utf-8") as f:
                heldout_metrics = json.load(f)
            log.info(f"Loaded existing heldout metrics for: {list(heldout_metrics.keys())}")
        except Exception as e:
            log.warning(f"Could not load heldout metrics: {e}")

    # Helper to save all current predictions and metrics to disk after each model
    def _save_progress():
        with open(OOF_PREDS_FILE, "w", encoding="utf-8") as f:
            json.dump(oof_predictions, f)
        with open(OOF_METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(dev_metrics, f, indent=2)
        with open(HELDOUT_PREDS_FILE, "w", encoding="utf-8") as f:
            json.dump(heldout_predictions, f)
        with open(HELDOUT_METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(heldout_metrics, f, indent=2)

        m1_m12_keys = ["rta_6feat", "rta_128feat", "final_layer_only", "confounds_plus_rta6", "confounds_plus_rta128"]
        bl_keys = ["raw_max_prob", "raw_entropy", "raw_mean_logprob", "logistic_raw3", "question_confounds", "answer_confounds", "all_confounds"]
        m13_m15_keys = ["hidden_probe_best_layer", "hidden_probe_concat", "simplified_single_layer_probe"]

        m1_m12_m = {k: dev_metrics[k] for k in m1_m12_keys if k in dev_metrics}
        if m1_m12_m:
            with open(RESULTS_DIR / "nested_cv_results_m1_m2_m7_m11_m12.json", "w", encoding="utf-8") as f:
                json.dump(m1_m12_m, f, indent=2)

        bl_m = {k: dev_metrics[k] for k in bl_keys if k in dev_metrics}
        if bl_m:
            with open(RESULTS_DIR / "nested_cv_results_baselines.json", "w", encoding="utf-8") as f:
                json.dump(bl_m, f, indent=2)

        m13_m15_m = {k: dev_metrics[k] for k in m13_m15_keys if k in dev_metrics}
        if m13_m15_m:
            with open(RESULTS_DIR / "nested_cv_results_m13_m15.json", "w", encoding="utf-8") as f:
                json.dump(m13_m15_m, f, indent=2)

    # ── Raw score baselines (no training) ─────────────────────────────────────
    for model_id, feat_key in RAW_MODELS:
        if (model_id in completed_models) or (model_id in oof_predictions and model_id in heldout_predictions):
            log.info(f"Model {model_id} already completed - skipping.")
            continue

        log.info(f"\n{'='*60}")
        log.info(f"Processing Raw Score baseline: {model_id}")
        raw_scores = features[feat_key]
        preds = []
        for fold in dev_folds:
            test_idx = np.array(fold["test_indices"])
            for i in test_idx:
                preds.append({"example_idx": int(i), "y_true": int(labels[i]),
                              "score": float(raw_scores[i]), "group_id": int(groups[i])})
        oof_predictions[model_id] = preds
        best_configs_per_model[model_id] = {"type": "raw_score"}
        dev_metrics[model_id] = compute_model_metrics(preds, dev_idx, sources, popularities, tercile_bounds)

        # Held-out
        scores_held = raw_scores[held_out_idx].flatten()
        held_preds = [{"example_idx": int(held_out_idx[j]), "y_true": int(labels[held_out_idx[j]]),
                       "score": float(scores_held[j])} for j in range(len(held_out_idx))]
        heldout_predictions[model_id] = held_preds
        heldout_metrics[model_id] = compute_heldout_metrics(held_preds, held_out_idx, labels, groups, sources, popularities, tercile_bounds)
        append_log({
            "model_id": model_id, "type": "heldout_final",
            "heldout_auroc": heldout_metrics[model_id]["auroc"],
            "heldout_auroc_ci": [heldout_metrics[model_id]["auroc_ci_lo"], heldout_metrics[model_id]["auroc_ci_hi"]],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        log.info(f"  {model_id} done - Dev AUROC={dev_metrics[model_id]['auroc']:.4f}, Held-Out AUROC={heldout_metrics[model_id]['auroc']:.4f}")
        _save_progress()

    # ── MLP models (outer fold × config parallelization) ──────────────────────
    for model_id, feat_key in MLP_MODELS:
        if (model_id in completed_models) or (model_id in oof_predictions and model_id in heldout_predictions):
            log.info(f"Model {model_id} already completed - skipping.")
            continue

        X_model = features[feat_key]
        log.info(f"\n{'='*60}")
        log.info(f"Training MLP model: {model_id} (features: {X_model.shape})")
        t_model_start = time.time()

        # Build inner splits for each outer fold
        outer_fold_inners = {}
        for fi, fold in enumerate(dev_folds):
            otr = np.array(fold["train_indices"])
            sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
            outer_fold_inners[fi] = list(sgkf.split(X_model[otr], labels[otr], groups[otr]))

        # Build (outer fold × config) tasks
        tasks = []
        for fi, fold in enumerate(dev_folds):
            otr = np.array(fold["train_indices"])
            for ci, (width, lr, pw_scale) in enumerate(GRID):
                cfg_hash = hashlib.md5(f"{width}_{lr}_{pw_scale}".encode()).hexdigest()[:8]
                k = f"{model_id}|{fi}|{cfg_hash}"
                logged_score = logged_inners.get(k)
                tasks.append((fi, ci, width, lr, pw_scale, otr, outer_fold_inners[fi], logged_score))

        log.info(f"  [{model_id}] Dispatching {len(tasks)} inner config tasks across {n_workers} workers...")
        inner_results = Parallel(n_jobs=n_workers, backend="loky", verbose=0)(
            delayed(_eval_inner_mlp_config)(
                model_id, fi, ci, width, lr, pw_scale,
                X_model[otr], labels[otr], inner_splits, logged_score
            )
            for (fi, ci, width, lr, pw_scale, otr, inner_splits, logged_score) in tasks
        )

        # Group by outer fold fi -> find best config per outer fold
        fold_scores: Dict[int, list] = defaultdict(list)
        for (fi, ci, score, cfg) in inner_results:
            fold_scores[fi].append((ci, score, cfg))

        outer_tasks = []
        for fi in range(len(dev_folds)):
            fold_scores[fi].sort(key=lambda x: x[0])  # sort by ci
            best_ci, best_inner_score, best_cfg = max(fold_scores[fi], key=lambda x: x[1])
            otr = np.array(dev_folds[fi]["train_indices"])
            ote = np.array(dev_folds[fi]["test_indices"])
            outer_tasks.append((fi, best_cfg, best_inner_score, otr, ote))
            log.info(f"  [{model_id}] fold {fi}: best config {best_cfg} (inner AUROC={best_inner_score:.4f})")

        # Train final outer folds in parallel
        log.info(f"  [{model_id}] Training final outer folds across {len(SEEDS)} seeds...")
        outer_results = Parallel(n_jobs=min(len(dev_folds), n_workers), backend="loky", verbose=0)(
            delayed(_train_outer_mlp_fold)(
                model_id, fi, best_cfg, best_inner_score,
                X_model[otr], labels[otr], X_model[ote], labels[ote],
                ote, SEEDS
            )
            for (fi, best_cfg, best_inner_score, otr, ote) in outer_tasks
        )
        outer_results.sort(key=lambda r: r["fold_idx"])

        # Collect OOF predictions
        preds = []
        for fr in outer_results:
            test_idx = fr["outer_test_idx"]
            for i, score in zip(test_idx, fr["outer_preds"]):
                preds.append({"example_idx": int(i), "y_true": int(labels[i]),
                              "score": float(score), "group_id": int(groups[i])})
        oof_predictions[model_id] = preds
        dev_metrics[model_id] = compute_model_metrics(preds, dev_idx, sources, popularities, tercile_bounds)

        # Select configuration for held-out evaluation:
        # Choose the config with the highest mean inner AUROC across all outer folds
        config_inner_scores: Dict[int, list] = defaultdict(list)
        for (fi, ci, score, cfg_item) in inner_results:
            config_inner_scores[ci].append(score)

        mean_inner_by_config = {ci: float(np.mean(scores)) for ci, scores in config_inner_scores.items()}
        best_overall_ci = max(mean_inner_by_config.keys(), key=lambda ci: mean_inner_by_config[ci])
        best_overall_score = mean_inner_by_config[best_overall_ci]
        best_config_heldout = MLP_CONFIGS[best_overall_ci]
        best_configs_per_model[model_id] = best_config_heldout

        append_log({
            "model_id": model_id, "type": "heldout_config_selected",
            "selected_config": best_config_heldout,
            "mean_inner_auroc": best_overall_score,
            "n_outer_folds": len(dev_folds),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        log.info(f"  [{model_id}] Held-out config selected (highest mean inner AUROC={best_overall_score:.4f} across {len(dev_folds)} outer folds): {best_config_heldout}")

        # Held-out evaluation: train final model on entire dev set using the selected best_config
        cfg = best_config_heldout
        X_dev = X_model[dev_idx]
        X_held = X_model[held_out_idx]
        y_dev = labels[dev_idx]
        all_held_preds = []
        for seed in SEEDS:
            m, sc = train_mlp(X_dev, y_dev, cfg["width"], cfg["lr"], cfg["pos_weight_scale"], seed=seed)
            all_held_preds.append(eval_mlp(m, sc, X_held))
        scores_held = np.mean(all_held_preds, axis=0)

        held_preds = [{"example_idx": int(held_out_idx[j]), "y_true": int(labels[held_out_idx[j]]),
                       "score": float(scores_held[j])} for j in range(len(held_out_idx))]
        heldout_predictions[model_id] = held_preds
        heldout_metrics[model_id] = compute_heldout_metrics(held_preds, held_out_idx, labels, groups, sources, popularities, tercile_bounds)
        append_log({
            "model_id": model_id, "type": "heldout_final",
            "heldout_auroc": heldout_metrics[model_id]["auroc"],
            "heldout_auroc_ci": [heldout_metrics[model_id]["auroc_ci_lo"], heldout_metrics[model_id]["auroc_ci_hi"]],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        log.info(f"  {model_id} done in {time.time()-t_model_start:.0f}s - Dev AUROC={dev_metrics[model_id]['auroc']:.4f}, Held-Out AUROC={heldout_metrics[model_id]['auroc']:.4f}")
        _save_progress()

    # ── LogReg models (outer fold × C parallelization) ────────────────────────
    for model_id, feat_key in LOGREG_MODELS:
        if (model_id in completed_models) or (model_id in oof_predictions and model_id in heldout_predictions):
            log.info(f"Model {model_id} already completed - skipping.")
            continue

        if feat_key == "hidden_probe_best_layer":
            if best_hs_layer is None or best_hs_layer not in hs_arrays:
                log.warning(f"Skipping {model_id}: no best_hs_layer found")
                continue
            X_model = hs_arrays[best_hs_layer]
        else:
            X_model = features.get(feat_key)
            if X_model is None:
                log.warning(f"Skipping {model_id}: feature set not available")
                continue

        label_for_log = model_id
        if model_id == "simplified_single_layer_probe":
            label_for_log = "simplified_single_layer_probe (not the original SEP method)"

        log.info(f"\n{'='*60}")
        log.info(f"Training LogReg model: {label_for_log} (features: {X_model.shape})")
        t_model_start = time.time()

        outer_fold_inners = {}
        for fi, fold in enumerate(dev_folds):
            otr = np.array(fold["train_indices"])
            sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=42)
            outer_fold_inners[fi] = list(sgkf.split(X_model[otr], labels[otr], groups[otr]))

        tasks = []
        for fi, fold in enumerate(dev_folds):
            otr = np.array(fold["train_indices"])
            for ci, C in enumerate(LOGREG_C_GRID):
                logged_score = logged_inners.get(f"{model_id}|{fi}|{C}")
                tasks.append((fi, ci, C, otr, outer_fold_inners[fi], logged_score))

        log.info(f"  [{model_id}] Dispatching {len(tasks)} inner config tasks across {n_workers} workers...")
        inner_results = Parallel(n_jobs=n_workers, backend="loky", verbose=0)(
            delayed(_eval_inner_logreg_config)(
                model_id, fi, ci, C,
                X_model[otr], labels[otr], inner_splits, logged_score
            )
            for (fi, ci, C, otr, inner_splits, logged_score) in tasks
        )

        fold_scores: Dict[int, list] = defaultdict(list)
        for (fi, ci, score, cfg) in inner_results:
            fold_scores[fi].append((ci, score, cfg))

        outer_tasks = []
        for fi in range(len(dev_folds)):
            fold_scores[fi].sort(key=lambda x: x[0])
            best_ci, best_inner_score, best_cfg = max(fold_scores[fi], key=lambda x: x[1])
            otr = np.array(dev_folds[fi]["train_indices"])
            ote = np.array(dev_folds[fi]["test_indices"])
            outer_tasks.append((fi, best_cfg, best_inner_score, otr, ote))
            log.info(f"  [{model_id}] fold {fi}: best C={best_cfg['C']} (inner AUROC={best_inner_score:.4f})")

        outer_results = Parallel(n_jobs=min(len(dev_folds), n_workers), backend="loky", verbose=0)(
            delayed(_train_outer_logreg_fold)(
                model_id, fi, best_cfg, best_inner_score,
                X_model[otr], labels[otr], X_model[ote], labels[ote],
                ote
            )
            for (fi, best_cfg, best_inner_score, otr, ote) in outer_tasks
        )
        outer_results.sort(key=lambda r: r["fold_idx"])

        preds = []
        for fr in outer_results:
            test_idx = fr["outer_test_idx"]
            for i, score in zip(test_idx, fr["outer_preds"]):
                preds.append({"example_idx": int(i), "y_true": int(labels[i]),
                              "score": float(score), "group_id": int(groups[i])})
        oof_predictions[model_id] = preds
        dev_metrics[model_id] = compute_model_metrics(preds, dev_idx, sources, popularities, tercile_bounds)

        # Select configuration for held-out evaluation:
        # Choose the C with the highest mean inner AUROC across all outer folds
        c_inner_scores: Dict[int, list] = defaultdict(list)
        for (fi, ci, score, cfg_item) in inner_results:
            c_inner_scores[ci].append(score)

        mean_inner_by_c = {ci: float(np.mean(scores)) for ci, scores in c_inner_scores.items()}
        best_overall_ci = max(mean_inner_by_c.keys(), key=lambda ci: mean_inner_by_c[ci])
        best_overall_score = mean_inner_by_c[best_overall_ci]
        best_C_heldout = LOGREG_C_GRID[best_overall_ci]
        best_configs_per_model[model_id] = {"C": best_C_heldout}

        append_log({
            "model_id": model_id, "type": "heldout_config_selected",
            "selected_config": {"C": best_C_heldout},
            "mean_inner_auroc": best_overall_score,
            "n_outer_folds": len(dev_folds),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        log.info(f"  [{model_id}] Held-out config selected (highest mean inner AUROC={best_overall_score:.4f} across {len(dev_folds)} outer folds): C={best_C_heldout}")

        # Held-out evaluation: train final model on entire dev set using the selected best_C
        best_C = best_C_heldout
        scaler = StandardScaler()
        X_dev_s = scaler.fit_transform(X_model[dev_idx]).astype(np.float32)
        X_held_s = scaler.transform(X_model[held_out_idx]).astype(np.float32)
        clf = LogisticRegression(C=best_C, max_iter=2000, class_weight="balanced", random_state=42, solver="lbfgs")
        clf.fit(X_dev_s, labels[dev_idx])
        scores_held = clf.predict_proba(X_held_s)[:, 1]

        held_preds = [{"example_idx": int(held_out_idx[j]), "y_true": int(labels[held_out_idx[j]]),
                       "score": float(scores_held[j])} for j in range(len(held_out_idx))]
        heldout_predictions[model_id] = held_preds
        heldout_metrics[model_id] = compute_heldout_metrics(held_preds, held_out_idx, labels, groups, sources, popularities, tercile_bounds)
        append_log({
            "model_id": model_id, "type": "heldout_final",
            "heldout_auroc": heldout_metrics[model_id]["auroc"],
            "heldout_auroc_ci": [heldout_metrics[model_id]["auroc_ci_lo"], heldout_metrics[model_id]["auroc_ci_hi"]],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        log.info(f"  {model_id} done in {time.time()-t_model_start:.0f}s - Dev AUROC={dev_metrics[model_id]['auroc']:.4f}, Held-Out AUROC={heldout_metrics[model_id]['auroc']:.4f}")
        _save_progress()

    # ── Paired bootstrap: RTA vs each baseline ──────────────────────────────
    if "rta_6feat" in oof_predictions and "rta_128feat" in oof_predictions:
        log.info("Computing paired bootstrap CIs (RTA vs baselines)...")
        paired_cis = {}
        rta128_preds = sorted(oof_predictions["rta_128feat"], key=lambda x: x["example_idx"])
        rta128_scores = np.array([p["score"] for p in rta128_preds])
        rta128_y = np.array([p["y_true"] for p in rta128_preds])
        rta128_g = np.array([p["group_id"] for p in rta128_preds])

        for baseline_id in ["raw_max_prob", "raw_entropy", "logistic_raw3",
                             "question_confounds", "all_confounds"]:
            if baseline_id not in oof_predictions:
                continue
            bl_preds = sorted(oof_predictions[baseline_id], key=lambda x: x["example_idx"])
            bl_scores = np.array([p["score"] for p in bl_preds])
            delta, lo, hi = paired_group_bootstrap(
                rta128_y, rta128_scores, bl_scores, rta128_g, roc_auc_score
            )
            paired_cis[f"rta_128feat_vs_{baseline_id}"] = {
                "delta_auroc": delta, "ci_lo": lo, "ci_hi": hi
            }
        dev_metrics["_paired_bootstrap_cis"] = paired_cis
        _save_progress()

    # ── Summary table ─────────────────────────────────────────────────────────
    log.info("\n" + "="*70)
    log.info(f"{'Model':<30} {'Dev AUROC':>12} {'Held-Out AUROC':>16} {'Dev CI':>20}")
    log.info("-"*70)
    for model_id in sorted(set(list(dev_metrics.keys()) + list(heldout_metrics.keys()))):
        if model_id.startswith("_"):
            continue
        dm = dev_metrics.get(model_id, {})
        hm = heldout_metrics.get(model_id, {})
        dev_auroc = f"{dm.get('auroc', float('nan')):.4f}"
        dev_ci = f"[{dm.get('auroc_ci_lo', float('nan')):.4f},{dm.get('auroc_ci_hi', float('nan')):.4f}]"
        held_auroc = f"{hm.get('auroc', float('nan')):.4f}" if hm else "-"
        log.info(f"  {model_id:<28} {dev_auroc:>12} {held_auroc:>16} {dev_ci:>20}")
    log.info("="*70)
    log.info(f"\nTotal runtime: {(time.time()-t_start)/3600:.2f} hours")


if __name__ == "__main__":
    main()

