"""Verify locked inputs, common-case alignment, refits and published results."""
import csv
import io
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import aligned, predict
from manifest import construct, digest, read
from results import render, statistics, table


def pair_auc(y, score, weight):
    _, bins = np.unique(score, return_inverse=True)
    pos = np.bincount(bins, weights=y*weight)
    neg = np.bincount(bins, weights=(1-y)*weight)
    return np.dot(pos,np.cumsum(neg)-neg/2)/(pos.sum()*neg.sum())


def main():
    run, pool, prior = map(Path,sys.argv[1:])
    from manifest import HISTORY
    manifest = read(run/"manifest.json")
    for key,path in (("pool",pool),("prior",prior),("historical_qa",HISTORY)):
        assert manifest["input_sha256"][key] == digest(path)
    picked,audit = construct(read(pool),read(prior))
    assert picked == manifest["rows"] and audit == read(run/"overlap.json")
    examples, features = aligned(run)
    fit = read(run/"fit.json")
    assert fit["prediction_sha256"] == digest(run/"predictions.csv")
    assert fit["C"] == 1
    with (run/"predictions.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["source"],r["id"],int(r["group"]),int(r["label"])) for r in rows] == examples
    with threadpool_limits(4):
        dev,scores = predict(features)
    assert dev.tolist() == fit["training_indices"]
    for model, values in scores.items():
        np.testing.assert_allclose(values, [float(r[model]) for r in rows], atol=1e-9)
    actual = statistics(rows,pair_auc)
    saved = read(run/"results.json")
    for slice_, expected in saved["metrics"].items():
        section = actual[slice_]
        for key in ("n","positive","negative","groups","bootstrap_valid"):
            assert section[key] == expected[key]
        for a,b in zip(table({slice_:section}),table({slice_:expected})):
            assert a[:3] == b[:3]
            for v,w in zip(a[3:],b[3:]):
                if isinstance(w,float):
                    np.testing.assert_allclose(v,w,atol=1e-12)
                else:
                    assert v == w
    expected_csv = io.StringIO()
    writer = csv.writer(expected_csv,lineterminator="\n")
    writer.writerow(["slice","model","metric","estimate","lower95","upper95"])
    writer.writerows(table(saved["metrics"]))
    assert (run/"results.csv").read_text() == expected_csv.getvalue()
    assert (run/"RESULTS.md").read_text(encoding="utf8") == render(saved["metrics"], saved["flow"])
    with (run/"VERIFICATION.md").open("x", encoding="utf8") as stream:
        stream.write("# K11 verification passed\n\nManifest hashes and overlap audit reproduced. "
                     "Aligned predictions reproduced by development-only refits. "
                     "Independent weighted pair-count AUROCs and bootstrap endpoints agree with JSON, CSV and Markdown.\n")


if __name__ == "__main__":
    main()
