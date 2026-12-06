"""
compute_diff_paired_ci.py
Computes paired group-bootstrap AUROC difference (B=2000, resample group_ids)
between first-difference (124-feat) and raw per-layer (128-feat) trajectory models on dev OOF.
"""

import pickle
import json
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scripts.run_final_part1_paired_v2 import bootstrap_paired_diff

def main():
    print("Loading data...")
    with open("data/trajectories/all_trajectories.pkl", "rb") as f:
        traj_data = pickle.load(f)
    trajectories = traj_data["trajectories"]
    labels = np.array(traj_data["labels"], dtype=np.int32)

    with open("evaluation/results/splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_folds = splits["dev_folds"]
    dev_idx = np.array([i for f in dev_folds for i in f["test_indices"]])

    with open("evaluation/results/group_ids.json", "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups = np.array(group_ids_list, dtype=np.int64)

    # Build X_128 and X_diff
    n = len(trajectories)
    X_128 = np.zeros((n, 128), dtype=np.float32)
    for i, t in enumerate(trajectories):
        X_128[i, :32] = t.prob_trajectory
        X_128[i, 32:64] = t.entropy_trajectory
        X_128[i, 64:96] = t.mlp_norm_trajectory
        X_128[i, 96:128] = [r / 50000.0 for r in t.rank_trajectory]

    X_diff = np.zeros((n, 124), dtype=np.float32)
    for s in range(4):
        for l in range(31):
            X_diff[:, s*31+l] = X_128[:, s*32+l+1] - X_128[:, s*32+l]

    # Load rta_128feat OOF predictions from K3
    with open("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_oof_predictions.json", "r", encoding="utf-8") as f:
        oof = json.load(f)
    raw_oof_dict = {p["example_idx"]: p["score"] for p in oof["rta_128feat"]}
    raw_preds = np.array([raw_oof_dict[i] for i in dev_idx])

    k2_configs = {
        0: {'width': 64, 'lr': 0.0001, 'pos_weight_scale': 1.0},
        1: {'width': 64, 'lr': 0.0001, 'pos_weight_scale': 1.0},
        2: {'width': 64, 'lr': 0.0001, 'pos_weight_scale': 1.0},
        3: {'width': 64, 'lr': 0.0001, 'pos_weight_scale': 1.0},
        4: {'width': 64, 'lr': 0.0001, 'pos_weight_scale': 2.0},
    }

    class NestedMLP(nn.Module):
        def __init__(self, n_features: int, width: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(), nn.Linear(width, 1))
        def forward(self, x): return self.net(x).squeeze(-1)

    def train_eval(Xtr, ytr, Xte, width, lr, pw_scale, seeds=[0, 1, 2]):
        preds_all = []
        for s in seeds:
            torch.manual_seed(s)
            torch.set_num_threads(1)
            n_pos = int((ytr == 1).sum())
            n_neg = int((ytr == 0).sum())
            pos_weight = torch.tensor([pw_scale * n_neg / max(n_pos, 1)], dtype=torch.float32)
            scaler = StandardScaler()
            Xtrs = scaler.fit_transform(Xtr).astype(np.float32)
            Xtes = scaler.transform(Xte).astype(np.float32)
            m = NestedMLP(Xtr.shape[1], width)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            ds = TensorDataset(torch.tensor(Xtrs), torch.tensor(ytr.astype(np.float32)))
            dl = DataLoader(ds, batch_size=64, shuffle=True)
            for _ in range(150):
                m.train()
                for xb, yb in dl:
                    l = crit(m(xb), yb)
                    opt.zero_grad()
                    l.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                preds_all.append(torch.sigmoid(m(torch.tensor(Xtes))).cpu().numpy())
        return np.mean(preds_all, axis=0)

    print("Fitting diff_124feat across 5 outer folds (3 seeds each)...")
    diff_preds_dict = {}
    for fi, fold in enumerate(dev_folds):
        cfg = k2_configs[fi]
        otr = np.array(fold["train_indices"])
        ote = np.array(fold["test_indices"])
        p = train_eval(X_diff[otr], labels[otr], X_diff[ote], cfg["width"], cfg["lr"], cfg["pos_weight_scale"])
        for idx, sc in zip(ote, p):
            diff_preds_dict[idx] = float(sc)
        print(f"  Fold {fi} diff AUROC: {roc_auc_score(labels[ote], p):.4f}")

    diff_preds = np.array([diff_preds_dict[i] for i in dev_idx])
    y_dev = labels[dev_idx]
    g_dev = groups[dev_idx]

    auc_raw = roc_auc_score(y_dev, raw_preds)
    auc_diff = roc_auc_score(y_dev, diff_preds)
    print(f"\nOverall Dev OOF Raw AUROC:  {auc_raw:.4f}")
    print(f"Overall Dev OOF Diff AUROC: {auc_diff:.4f}")

    # Compute paired diff: diff - raw
    res_diff_vs_raw = bootstrap_paired_diff(y_dev, diff_preds, raw_preds, g_dev, B=2000, seed=42)
    print(f"Paired Difference (Diff − Raw): {res_diff_vs_raw['display']}")

    out_data = {
        "auc_raw": auc_raw,
        "auc_diff": auc_diff,
        "paired_diff": res_diff_vs_raw
    }
    with open("evaluation/results/diff_vs_raw_paired.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print("Saved evaluation/results/diff_vs_raw_paired.json")

if __name__ == "__main__":
    main()
