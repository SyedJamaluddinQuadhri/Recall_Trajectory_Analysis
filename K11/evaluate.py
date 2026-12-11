"""Score the locked manifest with development-only preprocessing."""
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from manifest import ROOT, PROTOCOL, read, digest, write

ARCHIVE = ROOT/"evaluation/results/K10/20261206T145045Z"
sys.path.insert(0, str(ROOT/"K10"))
import run as k10

FOLDER = ROOT/"evaluation/kaggle results/K1_hidden_states/hidden-states"


def check_training():
    cfg = read(PROTOCOL)
    assert digest(ARCHIVE/"run.py") == digest(k10.HERE/"run.py")
    assert read(ARCHIVE/"config.json") == k10.CFG
    for fold in range(5):
        models = read(ARCHIVE/f"fold_{fold}.json")["models"]
        assert set(models) == set(cfg["models"])
        assert all(m["C"] == cfg["C"] and not m["boundary"] for m in models.values())
    for path, sha in read(ARCHIVE/"provenance.json")["inputs"].items():
        assert digest(ROOT/path) == sha


def predict(features):
    check_training()
    cfg = read(PROTOCOL)
    dev, y, _, _, rta, full, single = k10.inputs()
    assert len(dev) == 4815
    lookup = {r["example_idx"]: r["row"] for r in read(FOLDER/"index.json")}
    rows = [lookup[i] for i in dev]
    n, m = len(dev), len(features["rta"])
    assert features["hidden"].shape == (m,16,2560)
    assert features["rta"].shape == (m,128)
    assert m > 0
    cross_full, cross_single = np.zeros((m,n)), np.zeros((m,n))
    hidden = features["hidden"]
    for j, layer in enumerate(k10.CFG["layers"]):
        for k, position in enumerate(("prompt","answer")):
            a = np.load(FOLDER/f"hidden_layer_{layer}_{position}.npy", mmap_mode="r")
            cross = hidden[:,2*j+k,:].astype(float) @ np.asarray(a[rows], dtype=float).T
            cross_full += cross
            if layer == k10.CFG["single_layer"]:
                cross_single += cross

    # K10 only indexes training-training and evaluation-training entries.
    def extend(gram, cross):
        result = np.zeros((n+m,n+m))
        result[:n,:n], result[n:,:n] = gram, cross
        return result

    scores = {}
    for name, a, b in k10.designs(np.arange(n), np.arange(n,n+m),
                                   np.vstack((rta,features["rta"])),
                                   extend(full,cross_full), extend(single,cross_single)):
        scores[name] = k10.fit(a,b,y,cfg["C"])
    assert all(np.isfinite(score).all() for score in scores.values())
    return dev, scores


def aligned(run):
    lock = read(run/"execution_lock.json")
    assert lock["manifest_sha256"] == digest(run/"manifest.json")
    assert lock["protocol_sha256"] == digest(PROTOCOL)
    assert all(digest(PROTOCOL.parent/name) == sha for name,sha in lock["implementation_sha256"].items())
    manifest = read(run/"manifest.json")
    assert digest(run/"manifest.json") == (run/"manifest.sha256").read_text().strip()
    assert manifest["input_sha256"]["protocol"] == digest(PROTOCOL)
    report = read(run/"extraction.json")
    assert report["features_sha256"] == digest(run/"features.npz")
    examples = []
    assert len(manifest["rows"]) == len(report["records"])
    for row, record in zip(manifest["rows"], report["records"]):
        assert (row["source"], row["id"]) == (record["source"], record["id"])
        if record["status"] == "ok":
            assert record["label"] in (0,1)
            examples.append((row["source"],row["id"],row["group"],record["label"]))
    features = np.load(run/"features.npz", allow_pickle=False)
    assert features["ids"].tolist() == [list(row[:2]) for row in examples]
    return examples, features


def main():
    run = Path(sys.argv[1])
    assert not (run/"predictions.csv").exists()
    started = time.perf_counter()
    examples, features = aligned(run)
    with threadpool_limits(4):
        warnings.simplefilter("error", ConvergenceWarning)
        dev, scores = predict(features)
    models = read(PROTOCOL)["models"]
    with (run/"predictions.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source","id","group","label",*models])
        writer.writerows((*row, *(scores[m][i] for m in models)) for i,row in enumerate(examples))
    write(run/"fit.json", dict(training_indices=dev.tolist(), C=read(PROTOCOL)["C"],
         seconds=time.perf_counter()-started, prediction_sha256=digest(run/"predictions.csv"),
         archived_k10_run_sha256=digest(k10.HERE/"run.py")))


if __name__ == "__main__":
    main()


