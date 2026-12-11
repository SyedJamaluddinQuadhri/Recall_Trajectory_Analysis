"""Summarize the common-case predictions with paired group resampling."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from manifest import PROTOCOL, read, write


def statistics(rows, auc):
    cfg = read(PROTOCOL)
    pairs = [cfg["primary"], *cfg["secondary"]]
    models = cfg["models"]
    result = {}
    for name in ("pooled", *cfg["targets"]):
        subset = [r for r in rows if name == "pooled" or r["source"] == name]
        y = np.array([int(r["label"]) for r in subset])
        groups, inverse = np.unique([r["group"] for r in subset], return_inverse=True)
        scores = np.array([[float(r[m]) for r in subset] for m in models])
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        point = [auc(y,s,np.ones(len(y))) for s in scores] if len(set(y)) == 2 else [None]*len(models)
        draws = []
        if len(set(y)) == 2:
            for _ in range(cfg["bootstrap_replicates"]):
                weights = np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[inverse]
                if weights[y==0].sum() and weights[y==1].sum():
                    draws.append([auc(y,s,weights) for s in scores])
        contrasts = {}
        for a,b in pairs:
            i,j = models.index(a),models.index(b)
            ci = np.percentile(np.asarray(draws)[:,i]-np.asarray(draws)[:,j],[2.5,97.5]).tolist() if draws else None
            contrasts[a] = dict(baseline=b, delta=point[i]-point[j] if point[i] is not None else None, ci95=ci)
        result[name] = dict(n=len(y), positive=int(y.sum()), negative=len(y)-int(y.sum()),
                            groups=len(groups), bootstrap_valid=len(draws),
                            auroc=dict(zip(models,point)), paired=contrasts)
    return result


def table(result):
    for source, section in result.items():
        for name, val in section["auroc"].items():
            yield [source,name,"AUROC",val,"",""]
        for name, val in section["paired"].items():
            yield [source,name,"delta vs "+val["baseline"],val["delta"],*(val["ci95"] or ["",""])]


def render(result, flow):
    ci = result["pooled"]["paired"]["full_rta"]["ci95"]
    if ci is None:
        conclusion = "The primary comparison was not estimable."
    elif ci[0] > 0:
        conclusion = "The fresh evaluation supports incremental predictive value under the locked protocol."
    elif ci[1] < 0:
        conclusion = "The development-partition complementarity did not replicate. The interval supports a decline."
    else:
        conclusion = "Independent confirmation remains inconclusive because the interval includes zero."
    if ci and ci[0] <= 0 <= ci[1] and result["pooled"]["paired"]["full_rta"]["delta"] < 0:
        conclusion += " The point estimate was negative."
    lines = ["# K11 results", "", conclusion, "",
             "Only the pooled full-state comparison is confirmatory. Group intervals condition on fixed fitted models.",
             "", "| Slice | Model | Measure | Estimate | Lower 95% | Upper 95% |",
             "|---|---|---|---:|---:|---:|"]
    for row in table(result):
        lines.append("| " + " | ".join(f"{v:.8f}" if isinstance(v,float) else str(v or "") for v in row) + " |")
    for name, section in result.items():
        lines += ["", f"{name} had {section['n']} scored examples, {section['positive']} errors, "
                  f"{section['negative']} correct answers and {section['groups']} groups. "
                  f"{section['bootstrap_valid']} bootstrap draws were usable."]
    lines += ["", "Extraction flow and compute", "", *[f"- {k} = {v}" for k,v in flow.items()]]
    return "\n".join(lines)+"\n"


def main():
    run = Path(sys.argv[1])
    with (run/"predictions.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    result = statistics(rows, lambda y,s,w: roc_auc_score(y,s,sample_weight=w))
    extraction = read(run/"extraction.json")
    flow = dict(sorted(Counter(r["status"] for r in extraction["records"]).items()))
    flow["status_by_source"] = {source: dict(sorted(Counter(
        r["status"] for r in extraction["records"] if r["source"] == source).items()))
        for source in read(PROTOCOL)["targets"]}
    flow.update(extraction_seconds=extraction["seconds"], gpu=extraction["gpu"],
                peak_cuda_allocated_bytes=extraction["peak_cuda_allocated_bytes"],
                fit_seconds=read(run/"fit.json")["seconds"], overlap_exclusions=read(run/"overlap.json"))
    write(run/"results.json", dict(metrics=result, flow=flow))
    with (run/"results.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["slice","model","metric","estimate","lower95","upper95"])
        writer.writerows(table(result))
    with (run/"RESULTS.md").open("x", encoding="utf8") as stream:
        stream.write(render(result,flow))


if __name__ == "__main__":
    main()

