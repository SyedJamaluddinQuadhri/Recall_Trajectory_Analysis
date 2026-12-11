"""Verify archived Mistral scores and splits without fitting or loading any model."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

here = Path(__file__).resolve().parent
root = here.parents[3]
digest = lambda b: hashlib.sha256(b).hexdigest()
with ZipFile(here/"k13_mistral_results.zip") as z:
    assert z.testzip() is None
    payload = {name:z.read(name) for name in z.namelist()}
get = lambda key: json.loads(payload[key])
protocol, assets, fit = (get(f"{x}.json") for x in ("protocol","assets","fit_lock"))
for f in ("protocol","manifest","corpus"):
    assert assets[f"{f}_sha256"] == digest(payload[f"{f}.json"])
provenance = get("cpu_fit_provenance.json")
assert provenance["worker_sha256"] == digest(payload["cpu_worker.py"])
assert provenance["protocol_sha256"] == assets["protocol_sha256"]
assert provenance["runner_sha256"] == protocol["implementation_sha256"]
assert protocol["k10_sha256"] == digest((root/"K10/run.py").read_bytes())
qa_bytes = (root/"data/processed/labeled_qa.json").read_bytes()
split_bytes = (root/"evaluation/results/splits.json").read_bytes()
assert protocol["manifest_sha256"] == digest(qa_bytes)
assert protocol["splits_sha256"] == digest(split_bytes)
qa, splits = json.loads(qa_bytes), json.loads(split_bytes)
groups = {i:str(g) for i,g in enumerate(splits["group_ids"])}
outer = {i:f for f,part in enumerate(splits["dev_folds"]) for i in part["test_indices"]}
archive = {r["example_idx"]:r for r in get("manifest.json")}
assert set(archive) == set(outer)
for i,row in archive.items():
    assert (row["fold"],row["group"]) == (outer[i],groups[i])
    assert all(row[k] == qa[i][k] for k in ("question","gold_answers","source"))
obs = list(csv.DictReader(io.StringIO(payload["oof.csv"].decode("utf8"))))
scored = {int(r["example_idx"]):r for r in obs}
excluded = {r["example_idx"]:r["status"] for r in get("exclusions.json")}
assert len(scored)==len(obs)==4811 and len(excluded)==4
assert set(scored).isdisjoint(excluded) and set(scored)|set(excluded)==set(archive)
assert set(map(int,fit["records"])) == set(archive)
assert set(scored).isdisjoint(splits["held_out_indices"])
for i,row in scored.items():
    assert (int(row["fold"]),row["group"],row["source"]) == (outer[i],groups[i],qa[i]["source"])
summary = get("summary.json")
names = list(summary["metrics"])
for f in range(5):
    record = get(f"folds/fold_{f}.json")
    assert record["fit_lock_sha256"] == digest(payload["fit_lock.json"])
    tested = {i for i in scored if outer[i]==f}
    train = set(scored)-tested
    assert set(record["ids"])==tested
    inner = record["inner_validation"]
    assert len(inner)==3 and set().union(*map(set,inner))==train
    assert sum(map(len,inner))==len(train)
    for block in [tested, *map(set,inner)]:
        within = train if block == tested else train-block
        assert {groups[i] for i in block}.isdisjoint(groups[i] for i in within)
    for model in names:
        selected = record["models"][model]
        assert selected["C"] == protocol["C"][np.argmax(np.mean(selected["auc_grid"],axis=0))]
        np.testing.assert_allclose(record["predictions"][model],
            [float(scored[i][model]) for i in record["ids"]],atol=1e-14,rtol=1e-13)

y = np.array([int(row["label"]) for row in obs])
assert set(y)=={0,1}
fold = np.array([int(row["fold"]) for row in obs])
source = np.array([row["source"] for row in obs])
unique, inv = np.unique([row["group"] for row in obs],return_inverse=True)
assert summary["groups"]==len(unique) and summary["n"]==len(y)
assert summary["labels"]=={str(k):int((y==k).sum()) for k in (0,1)}
assert summary["source_counts"]=={s:int((source==s).sum()) for s in np.unique(source)}
scores = {name:np.array([float(r[name]) for r in obs]) for name in names}
for name,x in scores.items():
    report = summary["metrics"][name]
    ranks = np.empty(len(y))
    aucs = []
    for f in range(5):
        mask = fold==f
        ranks[mask] = (rankdata(x[mask])-.5)/mask.sum()
        aucs.append(roc_auc_score(y[mask],x[mask]))
    actual = [roc_auc_score(y,x),roc_auc_score(y,ranks),np.mean(aucs),np.std(aucs,ddof=1),*aucs]
    claimed = [report["raw"],report["rank_normalized"],report["mean"],report["sd"],*report["folds"]]
    np.testing.assert_allclose(actual,claimed,atol=1e-13,rtol=1e-13)
    for s in np.unique(source):
        mask = source==s
        np.testing.assert_allclose(roc_auc_score(y[mask],x[mask]),report["by_source"][s],atol=1e-13)
bins = {name:np.unique(x,return_inverse=True)[1] for name,x in scores.items()}
draws = {b:[] for b in summary["paired"]}
rng = np.random.default_rng(protocol["seed"])
for _ in range(protocol["bootstrap"]):
    w = np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))[inv]
    pos,neg = w*y,w*(1-y)
    def area(name):
        p = np.bincount(bins[name],weights=pos)
        n = np.bincount(bins[name],weights=neg)
        return np.dot(p,np.cumsum(n)-.5*n)/(pos.sum()*neg.sum())
    for b in draws:
        draws[b].append(area(b+"_rta")-area(b))
for b,delta in draws.items():
    assert summary["paired"][b]["bootstrap_valid"]==len(delta)
    np.testing.assert_allclose(np.percentile(delta,[2.5,97.5]),summary["paired"][b]["ci95"],atol=1e-13)
    np.testing.assert_allclose(roc_auc_score(y,scores[b+"_rta"])-roc_auc_score(y,scores[b]),
                               summary["paired"][b]["delta"],atol=1e-13)
print("Verified 4,811 OOF rows across five group-disjoint folds, all nine AUROCs,")
print("all 45 inner-C selections, and all three paired bootstrap intervals.")
print("Results ZIP SHA-256:",digest((here/"k13_mistral_results.zip").read_bytes()))

