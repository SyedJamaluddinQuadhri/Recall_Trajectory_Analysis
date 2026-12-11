"""Independent development-fold and archived-prediction checks."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

folder = Path(sys.argv[1])
records = np.genfromtxt(folder/"oof.csv", delimiter=",", names=True)
summary = json.loads((folder/"summary.json").read_text())
splits = json.loads((folder.parents[1]/"splits.json").read_text())
idx = records["example_idx"].astype(int)
assert len(idx) == len(set(idx)) == 4815
assert np.array_equal(np.asarray(splits["group_ids"])[idx], records["group"])
for model, m in summary["metrics"].items():
    ranks = np.empty(len(idx))
    scores = []
    for n, fold in enumerate(splits["dev_folds"]):
        mask = records["fold"] == n
        assert set(idx[mask]) == set(fold["test_indices"])
        ranks[mask] = (rankdata(records[model][mask])-0.5)/mask.sum()
        scores.append(roc_auc_score(records["label"][mask], records[model][mask]))
    actual = [roc_auc_score(records["label"], records[model]), roc_auc_score(records["label"], ranks),
              np.mean(scores), np.std(scores,ddof=1), *scores]
    np.testing.assert_allclose(actual, [m["raw"], m["rank_normalized"], m["mean"], m["sd"], *m["folds"]], atol=1e-12)
for b, p in summary["paired"].items():
    np.testing.assert_allclose(p["delta"], summary["metrics"][b+"_rta"]["raw"]-summary["metrics"][b]["raw"])
    assert -1 <= p["ci95"][0] <= p["ci95"][1] <= 1
print("Verified OOF membership, groups, seven sets of AUROCs and three point contrasts.")

# Independent pair-count AUROC with fractional credit for ties.
cfg = json.loads((folder/"config.json").read_text())
groups, inverse = np.unique(records["group"], return_inverse=True)
rng = np.random.default_rng(cfg["seed"])
label = records["label"]
bins = {m: np.unique(records[m],return_inverse=True)[1] for m in summary["metrics"]}
samples = {b: [] for b in summary["paired"]}
for _ in range(cfg["bootstrap"]):
    counts = np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[inverse]
    pos, neg = counts*label, counts*(1-label)
    areas = {}
    for m, score_bins in bins.items():
        p = np.bincount(score_bins,weights=pos)
        q = np.bincount(score_bins,weights=neg)
        areas[m] = np.dot(p, np.cumsum(q)-q/2)/(pos.sum()*neg.sum())
    for b in samples:
        samples[b].append(areas[b+"_rta"]-areas[b])
for b, draws in samples.items():
    np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]), summary["paired"][b]["ci95"],atol=1e-12)
print("Independently verified all paired group-bootstrap interval endpoints.")

# Check tuning decisions and inner memberships against original integer indices.
original_groups = np.asarray(splits["group_ids"])
for n, outer in enumerate(splits["dev_folds"]):
    log = json.loads((folder/f"fold_{n}.json").read_text())
    inner = log["inner_validation"]
    train = np.array(outer["train_indices"])
    np.testing.assert_array_equal(np.sort(np.concatenate(inner)), np.sort(train))
    for valid in inner:
        fit_indices = np.setdiff1d(train, valid)
        assert not np.intersect1d(original_groups[fit_indices], original_groups[valid]).size
    for m, fit in log["models"].items():
        grid_scores = np.array(fit["auc_grid"])
        assert grid_scores.shape == (cfg["inner_folds"], len(cfg["C"]))
        assert np.isfinite(grid_scores).all()
        best = np.argmax(grid_scores.mean(axis=0))
        assert fit["C"] == cfg["C"][best]
        assert fit["boundary"] == (best in (0, len(cfg["C"])-1))
print("Verified inner group isolation and every recorded hyperparameter selection.")
