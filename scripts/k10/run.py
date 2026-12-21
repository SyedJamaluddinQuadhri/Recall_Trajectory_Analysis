"""K10. Run from any directory with the original repository layout."""
import csv
import hashlib
import json
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "evaluation/results"
CFG = json.loads((HERE / "config.json").read_text())
GRID = CFG["C"]
BASES = ("full", "pca", "single")
MODELS = ("rta", *BASES, *(b + "_rta" for b in BASES))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Loader(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "LayerTrajectory":
            return SimpleNamespace
        return super().find_class(module, name)


def inputs():
    splits = read(RESULTS / "splits.json")
    qa = read(ROOT / "data/processed/labeled_qa.json")
    folder = ROOT / "evaluation/kaggle results/K1_hidden_states/hidden-states"
    index = read(folder / "index.json")
    with (ROOT / "kaggle_package/data/trajectories/all_trajectories.pkl").open("rb") as f:
        archive = Loader(f).load()
    dev = np.sort(np.concatenate([f["test_indices"] for f in splits["dev_folds"]]))
    held = splits["held_out_indices"]
    assert len(np.unique(dev)) == len(dev) == 4815
    assert not np.intersect1d(dev, held).size
    groups = np.array(splits["group_ids"])
    assert not np.intersect1d(groups[dev], groups[held]).size
    folds = []
    for f in splits["dev_folds"]:
        tr, va = (np.asarray(f[k]) for k in ("train_indices", "test_indices"))
        assert np.array_equal(np.sort(tr), np.setdiff1d(dev, va))
        assert not np.intersect1d(groups[tr], groups[va]).size
        folds.append((np.searchsorted(dev, tr), np.searchsorted(dev, va)))
    lookup = {r["example_idx"]: r for r in index}
    assert set(lookup) == set(range(len(qa))) == {r["row"] for r in index}
    assert len(index) == len(qa) == len(archive["trajectories"]) == len(archive["labels"])
    labels, features, rows = [], [], []
    for i in dev:
        q, r, t = qa[i], lookup[i], archive["trajectories"][i]
        assert q["label"] in ("correct", "confabulated")
        label = int(q["label"] == "confabulated")
        assert label == r["label"] == archive["labels"][i] and q["source"] == r["source"]
        assert t.prompt == "Q: " + q["question"] + "\nA:" and t.answer_text == q["model_answer"]
        labels.append(label)
        rows.append(r["row"])
        features.append(np.r_[t.prob_trajectory, t.entropy_trajectory, t.mlp_norm_trajectory,
                              np.asarray(t.rank_trajectory) / 50000])
    features = np.array(features)
    assert features.shape == (len(dev), 128) and np.isfinite(features).all()
    full = np.zeros((len(dev), len(dev)))
    single = np.zeros_like(full)
    for layer in CFG["layers"]:
        for position in ("prompt", "answer"):
            a = np.load(folder / f"hidden_layer_{layer}_{position}.npy", mmap_mode="r")
            assert a.shape == (len(qa), 2560)
            x = np.asarray(a[rows], dtype=np.float64)
            assert np.isfinite(x).all()
            kernel = x @ x.T
            full += kernel
            if layer == CFG["single_layer"]:
                single += kernel
    return dev, np.asarray(labels), groups[dev], folds, features, full, single


def axes(kernel, train, valid):
    gram = kernel[np.ix_(train, train)]
    cross = kernel[np.ix_(valid, train)]
    avg = gram.mean(axis=0)
    gram -= avg[:, None] + avg - avg.mean()
    cross -= cross.mean(axis=1)[:, None] + avg - avg.mean()
    values, vectors = eigh(gram, check_finite=False, driver="evd")
    keep = values > values[-1] * len(train) * np.finfo(float).eps
    roots = np.sqrt(values[keep])
    vectors = vectors[:, keep]
    return vectors * roots, (cross @ vectors) / roots


def designs(train, valid, rta, full, single):
    scaler = StandardScaler().fit(rta[train])
    rt, rv = [scaler.transform(rta[ix]) / np.sqrt(128) for ix in (train, valid)]
    yield "rta", rt, rv
    for key, kernel in (("full", full), ("single", single)):
        xt, xv = axes(kernel, train, valid)
        blocks = [(key, xt, xv)]
        if key == "full":
            k = CFG["components"]
            assert xt.shape[1] >= k
            blocks.append(("pca", xt[:, -k:], xv[:, -k:]))
        for name, a, b in blocks:
            scale = np.sqrt(np.sum(a*a) / len(train))
            a, b = a/scale, b/scale
            yield name, a, b
            yield name + "_rta", np.column_stack((a, rt)), np.column_stack((b, rv))


def fit(a, b, y, c):
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, tol=1e-8)
    return model.fit(a, y).decision_function(b)


def run(out):
    dev, y, groups, folds, rta, full, single = inputs()
    oof = {name: np.full(len(y), np.nan) for name in MODELS}
    fold = np.full(len(y), -1)
    for n, (train, valid) in enumerate(folds):
        inner = StratifiedGroupKFold(CFG["inner_folds"], shuffle=True, random_state=CFG["seed"])
        scores = {name: [] for name in MODELS}
        memberships = []
        for ti, vi in inner.split(train, y[train], groups[train]):
            t, v = train[ti], train[vi]
            assert not np.intersect1d(groups[t], groups[v]).size
            memberships.append(dev[v].tolist())
            for name, a, b in designs(t, v, rta, full, single):
                scores[name].append([auc(y[v], fit(a, b, y[t], c)) for c in GRID])
        fitlog = {}
        for name, a, b in designs(train, valid, rta, full, single):
            j = int(np.argmax(np.mean(scores[name], axis=0)))
            oof[name][valid] = fit(a, b, y[train], GRID[j])
            fitlog[name] = dict(C=GRID[j], boundary=j in (0, len(GRID)-1), auc_grid=scores[name])
        fold[valid] = n
        (out/f"fold_{n}.json").write_text(json.dumps(dict(models=fitlog, inner_validation=memberships)))
        print(f"Completed outer fold {n+1}/{len(folds)}", flush=True)
    assert min(fold) >= 0 and all(np.isfinite(x).all() for x in oof.values())
    with (out/"oof.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["example_idx", "group", "fold", "label", *MODELS])
        writer.writerows(zip(dev, groups, fold, y, *(oof[k] for k in MODELS)))
    metrics = {}
    for name, pred in oof.items():
        ranks = np.empty(len(y))
        values = []
        for n in range(len(folds)):
            mask = fold == n
            ranks[mask] = (rankdata(pred[mask])-0.5)/mask.sum()
            values.append(auc(y[mask], pred[mask]))
        metrics[name] = dict(raw=auc(y,pred), rank_normalized=auc(y,ranks), folds=values,
                             mean=np.mean(values), sd=np.std(values,ddof=1))
    rng = np.random.default_rng(CFG["seed"])
    ids, inverse = np.unique(groups, return_inverse=True)
    differences = {b: [] for b in BASES}
    for _ in range(CFG["bootstrap"]):
        weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[inverse]
        for b in BASES:
            differences[b].append(auc(y,oof[b+"_rta"],sample_weight=weights)
                                  - auc(y,oof[b],sample_weight=weights))
    paired = {b: dict(delta=metrics[b+"_rta"]["raw"]-metrics[b]["raw"],
                      ci95=np.percentile(differences[b],[2.5,97.5]).tolist()) for b in BASES}
    (out/"summary.json").write_text(json.dumps(dict(metrics=metrics, paired=paired), indent=2))


if __name__ == "__main__":
    warnings.simplefilter("error", ConvergenceWarning)
    out = RESULTS / "K10" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    for path in (HERE/"config.json", HERE/"README.md", Path(__file__)):
        (out/path.name).write_bytes(path.read_bytes())
    with threadpool_limits(limits=4):
        run(out)
