"""
run_final_part6_importance.py — Feature importance analysis for the 128-feature
model (Part 6 of the final RTA protocol).

Loads best configs from final_protocol_log.json, retrains M2 on each outer fold,
then runs permutation importance, ablations, and sequence test.
"""

import os, sys, json, time, logging, itertools
from pathlib import Path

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

logging.basicConfig(format="[%(asctime)s] %(levelname)s — %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("part6_importance")

import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
DATA_DIR = Path(_DATASET_DIR)
TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
NORMS_JSON = DATA_DIR / "data" / "trajectories" / "baseline_norms.json"
SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
LOG_FILE = RESULTS_DIR / "final_protocol_log.json"
OUT_FILE = RESULTS_DIR / "part6_importance.json"
PROBE_CSV = RESULTS_DIR / "hidden_probe_layer_aurocs.csv"

_IS_SMOKE = os.environ.get("RTA_SMOKE_TEST") == "1"
SEEDS = [0] if _IS_SMOKE else [0, 1, 2]
N_PERM = 5 if _IS_SMOKE else 200   # permutation resamples
DEFAULT_EPOCHS = 10 if _IS_SMOKE else 150


class NestedMLP(nn.Module):
    def __init__(self, n_features: int, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_train, y_train, width, lr, pw_scale, n_epochs=DEFAULT_EPOCHS, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = torch.tensor([pw_scale * n_neg / max(n_pos, 1)], dtype=torch.float32)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train).astype(np.float32)
    model = NestedMLP(X_train.shape[1], width)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ds = TensorDataset(torch.tensor(Xs), torch.tensor(y_train.astype(np.float32)))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model, scaler


def eval_mlp(model, scaler, X_test):
    model.eval()
    Xs = scaler.transform(X_test).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xs))).cpu().numpy()


def mean_preds_multi_seed(X_tr, y_tr, X_te, width, lr, pw_scale):
    all_preds = [eval_mlp(*train_mlp(X_tr, y_tr, width, lr, pw_scale, n_epochs=DEFAULT_EPOCHS, seed=s), X_te)
                 for s in SEEDS]
    return np.mean(all_preds, axis=0)


def load_best_config_per_fold(model_id="rta_128feat"):
    """Read final_protocol_log.json and return best config per outer fold."""
    configs = {}
    if not LOG_FILE.exists():
        return {}
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model_id") == model_id and rec.get("type") == "final_outer_fold":
                fi = rec.get("outer_fold")
                cfg = rec.get("best_config", {})
                if fi is not None and "width" in cfg:
                    configs[fi] = cfg
    return configs


def perm_importance(model, scaler, X_te, y_te, feature_indices, n_perm=N_PERM, seed=42):
    """Return (mean_drop, std_drop) when permuting the specified feature indices."""
    baseline = roc_auc_score(y_te, eval_mlp(model, scaler, X_te))
    rng = np.random.RandomState(seed)
    drops = []
    for _ in range(n_perm):
        X_perm = X_te.copy()
        perm_order = rng.permutation(len(X_te))
        X_perm[:, feature_indices] = X_te[perm_order][:, feature_indices]
        auroc_perm = roc_auc_score(y_te, eval_mlp(model, scaler, X_perm))
        drops.append(baseline - auroc_perm)
    return float(np.mean(drops)), float(np.std(drops)), baseline


def main():
    t0 = time.time()
    import argparse
    parser = argparse.ArgumentParser(description="Part 6: Importance analysis")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args, _ = parser.parse_known_args()

    global _DATASET_DIR, _OUTPUT_DIR, DATA_DIR, RESULTS_DIR
    global TRAJ_PKL, NORMS_JSON, SPLITS_JSON, GROUP_IDS_JSON, LOG_FILE, OUT_FILE, PROBE_CSV

    if args.data_dir:
        _DATASET_DIR = args.data_dir
    if args.output_dir:
        _OUTPUT_DIR = args.output_dir

    DATA_DIR = Path(_DATASET_DIR)
    RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
    NORMS_JSON = DATA_DIR / "data" / "trajectories" / "baseline_norms.json"
    SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
    GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
    LOG_FILE = RESULTS_DIR / "final_protocol_log.json"
    OUT_FILE = RESULTS_DIR / "part6_importance.json"
    PROBE_CSV = RESULTS_DIR / "hidden_probe_layer_aurocs.csv"

    log.info("=== run_final_part6_importance.py ===")
    log.info(f"DATA_DIR={DATA_DIR}, OUTPUT_DIR={_OUTPUT_DIR}")
    torch.set_num_threads(1)

    with open(TRAJ_PKL, "rb") as f:
        traj_data = pickle.load(f)
    trajectories = traj_data["trajectories"]
    labels = np.array(traj_data["labels"], dtype=np.int32)
    with open(SPLITS_JSON, encoding="utf-8") as f:
        splits = json.load(f)
    with open(GROUP_IDS_JSON, encoding="utf-8") as f:
        _g = json.load(f)
    group_ids = _g["group_ids"] if isinstance(_g, dict) else _g
    groups = np.array(group_ids)

    # Build 128-feature matrix
    n = len(trajectories)
    X_128 = np.zeros((n, 128), dtype=np.float32)
    for i, t in enumerate(trajectories):
        X_128[i, :32] = t.prob_trajectory
        X_128[i, 32:64] = t.entropy_trajectory
        X_128[i, 64:96] = t.mlp_norm_trajectory
        X_128[i, 96:128] = [r / 50000.0 for r in t.rank_trajectory]

    dev_folds = splits["dev_folds"]

    # Load best configs per fold
    configs = load_best_config_per_fold("rta_128feat")
    if not configs:
        log.warning("No logged configs for rta_128feat found. Using defaults (width=64, lr=1e-3, pw=1.0)")
        for fi in range(len(dev_folds)):
            configs[fi] = {"width": 64, "lr": 1e-3, "pos_weight_scale": 1.0}

    results = {}

    # ── Layer block definitions ───────────────────────────────────────────────
    # Feature order: prob[0..31], entropy[32..63], mlp_norm[64..95], rank[96..127]
    # Layer blocks (across all 4 signals):
    layer_blocks = {
        "layers_0_7":   [list(range(s*32+0,  s*32+8))  for s in range(4)],
        "layers_8_15":  [list(range(s*32+8,  s*32+16)) for s in range(4)],
        "layers_16_23": [list(range(s*32+16, s*32+24)) for s in range(4)],
        "layers_24_31": [list(range(s*32+24, s*32+32)) for s in range(4)],
    }
    # Flatten each block across all 4 signals
    layer_blocks_flat = {k: [i for sublist in v for i in sublist] for k, v in layer_blocks.items()}

    # Signal type blocks (32 features each)
    signal_blocks = {
        "prob":      list(range(0, 32)),
        "entropy":   list(range(32, 64)),
        "mlp_norm":  list(range(64, 96)),
        "rank":      list(range(96, 128)),
    }

    # ── Per-fold importance computation ──────────────────────────────────────
    log.info("Computing per-fold permutation importance...")
    layer_block_results = {k: [] for k in layer_blocks_flat}
    signal_type_results = {k: [] for k in signal_blocks}
    fold_baseline_aurocs = []
    ablation_results = {}

    ablation_configs = {
        "drop_prob":     [i for i in range(128) if i not in signal_blocks["prob"]],
        "drop_entropy":  [i for i in range(128) if i not in signal_blocks["entropy"]],
        "drop_mlp_norm": [i for i in range(128) if i not in signal_blocks["mlp_norm"]],
        "drop_rank":     [i for i in range(128) if i not in signal_blocks["rank"]],
        "only_prob":     signal_blocks["prob"],
        "only_entropy":  signal_blocks["entropy"],
        "only_mlp_norm": signal_blocks["mlp_norm"],
        "only_rank":     signal_blocks["rank"],
        "first_half":    [i for s in range(4) for i in range(s*32, s*32+16)],  # layers 0-15
        "last_half":     [i for s in range(4) for i in range(s*32+16, s*32+32)],  # layers 16-31
    }
    ablation_fold_aurocs = {k: [] for k in ablation_configs}

    for fi, fold in enumerate(dev_folds):
        cfg = configs.get(fi, configs.get(0, {"width": 64, "lr": 1e-3, "pos_weight_scale": 1.0}))
        width, lr, pw = cfg["width"], cfg["lr"], cfg["pos_weight_scale"]

        tr_idx = np.array(fold["train_indices"])
        te_idx = np.array(fold["test_indices"])
        X_tr, X_te = X_128[tr_idx], X_128[te_idx]
        y_tr, y_te = labels[tr_idx], labels[te_idx]

        log.info(f"  Fold {fi}: training M2 (width={width}, lr={lr}, pw={pw})...")
        # Train one seed for importance (faster), average for final score
        best_model, best_scaler = train_mlp(X_tr, y_tr, width, lr, pw, seed=0)
        fold_auroc = roc_auc_score(y_te, eval_mlp(best_model, best_scaler, X_te))
        fold_baseline_aurocs.append(fold_auroc)

        # Layer block permutation importance
        for block_name, feat_idx in layer_blocks_flat.items():
            drop_mean, drop_std, baseline = perm_importance(
                best_model, best_scaler, X_te, y_te, feat_idx, n_perm=N_PERM)
            layer_block_results[block_name].append({"drop_mean": drop_mean, "drop_std": drop_std})

        # Signal type permutation importance
        for sig_name, feat_idx in signal_blocks.items():
            drop_mean, drop_std, baseline = perm_importance(
                best_model, best_scaler, X_te, y_te, feat_idx, n_perm=N_PERM)
            signal_type_results[sig_name].append({"drop_mean": drop_mean, "drop_std": drop_std})

        # Ablations (retrain on subset of features)
        for abl_name, feat_cols in ablation_configs.items():
            X_tr_abl = X_tr[:, feat_cols]
            X_te_abl = X_te[:, feat_cols]
            preds = mean_preds_multi_seed(X_tr_abl, y_tr, X_te_abl, width, lr, pw)
            if len(np.unique(y_te)) >= 2:
                abl_auroc = roc_auc_score(y_te, preds)
                ablation_fold_aurocs[abl_name].append(float(abl_auroc))

    # Aggregate layer block results
    results["layer_block_permutation_importance"] = {}
    for block_name, fold_drops in layer_block_results.items():
        mean_drop = float(np.mean([d["drop_mean"] for d in fold_drops]))
        std_drop = float(np.std([d["drop_mean"] for d in fold_drops]))
        results["layer_block_permutation_importance"][block_name] = {
            "mean_auroc_drop": mean_drop, "std_across_folds": std_drop,
        }

    # Aggregate signal type results
    results["signal_type_permutation_importance"] = {}
    for sig_name, fold_drops in signal_type_results.items():
        mean_drop = float(np.mean([d["drop_mean"] for d in fold_drops]))
        std_drop = float(np.std([d["drop_mean"] for d in fold_drops]))
        results["signal_type_permutation_importance"][sig_name] = {
            "mean_auroc_drop": mean_drop, "std_across_folds": std_drop,
        }

    results["baseline_fold_aurocs"] = fold_baseline_aurocs
    results["mean_baseline_auroc"] = float(np.mean(fold_baseline_aurocs))

    # Aggregate ablation results
    results["ablations"] = {}
    for abl_name, fold_aurocs in ablation_fold_aurocs.items():
        if fold_aurocs:
            results["ablations"][abl_name] = {
                "mean_auroc": float(np.mean(fold_aurocs)),
                "std_auroc": float(np.std(fold_aurocs)),
                "fold_aurocs": fold_aurocs,
            }

    # ── Sequence test: first-difference features vs raw ───────────────────────
    log.info("Sequence test: first-difference features...")
    # X_diff: diff[l] = X_128[l+1] - X_128[l] per signal. 4 signals × 31 diffs = 124 features
    X_diff = np.zeros((n, 124), dtype=np.float32)
    for s in range(4):  # signal block offset
        for l in range(31):
            X_diff[:, s*31+l] = X_128[:, s*32+l+1] - X_128[:, s*32+l]

    diff_fold_aurocs = []
    raw_fold_aurocs = fold_baseline_aurocs.copy()  # already computed above

    for fi, fold in enumerate(dev_folds):
        cfg = configs.get(fi, {"width": 64, "lr": 1e-3, "pos_weight_scale": 1.0})
        width, lr, pw = cfg["width"], cfg["lr"], cfg["pos_weight_scale"]
        tr_idx = np.array(fold["train_indices"])
        te_idx = np.array(fold["test_indices"])

        preds = mean_preds_multi_seed(X_diff[tr_idx], labels[tr_idx],
                                      X_diff[te_idx], width, lr, pw)
        if len(np.unique(labels[te_idx])) >= 2:
            diff_fold_aurocs.append(float(roc_auc_score(labels[te_idx], preds)))

    delta_diff_vs_raw = float(np.mean(diff_fold_aurocs)) - float(np.mean(raw_fold_aurocs))
    log.info(f"  Raw 128-feat AUROC: {np.mean(raw_fold_aurocs):.4f}")
    log.info(f"  Diff 124-feat AUROC: {np.mean(diff_fold_aurocs):.4f}")
    log.info(f"  Delta (diff - raw): {delta_diff_vs_raw:.4f}")
    results["sequence_test"] = {
        "raw_128feat_mean_auroc": float(np.mean(raw_fold_aurocs)),
        "raw_128feat_std_auroc": float(np.std(raw_fold_aurocs)),
        "diff_124feat_mean_auroc": float(np.mean(diff_fold_aurocs)),
        "diff_124feat_std_auroc": float(np.std(diff_fold_aurocs)),
        "delta_diff_minus_raw": delta_diff_vs_raw,
        "n_features_diff": 124,
        "interpretation": (
            "Positive delta: trajectory shape (first-difference) carries more signal than raw values. "
            "Negative delta: raw per-layer values carry more signal than differences."
        ),
    }

    # ── Plain-language summary ────────────────────────────────────────────────
    lb_results = results["layer_block_permutation_importance"]
    best_lb = max(lb_results, key=lambda k: lb_results[k]["mean_auroc_drop"])
    sig_results = results["signal_type_permutation_importance"]
    best_sig = max(sig_results, key=lambda k: sig_results[k]["mean_auroc_drop"])
    traj_beats_raw = delta_diff_vs_raw > 0

    results["plain_language_summary"] = {
        "layers_carry_signal": (
            f"Layer block '{best_lb}' shows the highest permutation importance "
            f"(mean AUROC drop = {lb_results[best_lb]['mean_auroc_drop']:.4f}). "
            f"Later layers (24-31) vs earlier layers — see above table for relative ranking."
        ),
        "dominant_signal_type": (
            f"Signal type '{best_sig}' shows the highest permutation importance "
            f"(mean AUROC drop = {sig_results[best_sig]['mean_auroc_drop']:.4f})."
        ),
        "trajectory_shape_vs_per_layer": (
            f"First-difference features (trajectory shape) {'outperform' if traj_beats_raw else 'underperform'} "
            f"raw per-layer values by {abs(delta_diff_vs_raw):.4f} AUROC. "
            f"This is consistent with the claim that "
            f"{'trajectory shape matters beyond per-layer snapshots' if traj_beats_raw else 'per-layer values already capture the main signal'}."
        ),
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved to {OUT_FILE}")

    # Print importance tables
    print("\n" + "="*60)
    print("Layer Block Permutation Importance")
    print("="*60)
    for k, v in sorted(results["layer_block_permutation_importance"].items(),
                        key=lambda x: -x[1]["mean_auroc_drop"]):
        print(f"  {k:<20}: drop={v['mean_auroc_drop']:.4f} ± {v['std_across_folds']:.4f}")

    print("\nSignal Type Permutation Importance")
    print("="*60)
    for k, v in sorted(results["signal_type_permutation_importance"].items(),
                        key=lambda x: -x[1]["mean_auroc_drop"]):
        print(f"  {k:<15}: drop={v['mean_auroc_drop']:.4f} ± {v['std_across_folds']:.4f}")

    print("\nAblation Results")
    print("="*60)
    baseline_auroc = results["mean_baseline_auroc"]
    for k, v in sorted(results["ablations"].items(), key=lambda x: -x[1]["mean_auroc"]):
        delta = v["mean_auroc"] - baseline_auroc
        print(f"  {k:<20}: AUROC={v['mean_auroc']:.4f} (Δ={delta:+.4f})")

    print("\n" + results["plain_language_summary"]["trajectory_shape_vs_per_layer"])
    log.info(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

