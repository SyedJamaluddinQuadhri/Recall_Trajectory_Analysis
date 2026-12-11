"""Post hoc comparison on matched SciQ generations, without new inference."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
P = Path(__file__).resolve().parents[1]
R = P.parent / "evaluation/results"
def load(name):
    return json.loads((R/name).read_text(encoding="utf8"))
def auc(y, s):
    npos = y.sum()
    return (rankdata(s)[y].sum()-npos*(npos+1)/2)/(npos*(len(y)-npos))
probe = load("ood_sciq_12tok_cap8_posfixed_checkpoint.json")["results"]
previous = {r["question"]:r for r in load("ood_sciq_12tok_checkpoint.json")["results"]}
nll = {r["question"]:r for r in load("ood_sciq_baselines_12tok_checkpoint.json")["nll"]}
assert len(probe)==len(previous)==len(nll)==len({r["question"] for r in probe})==1000
length=[]
for r in probe:
    q = r["question"]
    assert previous[q]["generated"]==r["generated"]
    assert r["label"]==nll[q]["label"]==previous[q]["label"]
    # These two reductions apply to the same per-token loss vector.
    v=nll[q]["sum_nll"]/nll[q]["mean_nll"]
    assert abs(v-round(v))<1e-4
    length.append(round(v))
y=np.array([r["label"]==1 for r in probe])
risk=np.array([r["risk_score"] for r in probe])
length=np.array(length)
assert np.isclose(auc(y,length),load("sciq_length_and_nll_12tok.json")["answer_length_auroc"]["token_len"]["auroc_longer_is_confab"],atol=5e-7)
rng=np.random.RandomState(42)
diffs=[]
for _ in range(5000):
    ix=rng.randint(0,len(y),len(y))
    if 0<y[ix].sum()<len(ix):
        diffs.append(auc(y[ix],risk[ix])-auc(y[ix],length[ix]))
result=dict(n=len(y),probe=auc(y,risk),length=auc(y,length),probe_minus_length=auc(y,risk)-auc(y,length),ci95=np.percentile(diffs,[2.5,97.5]).tolist(),bootstrap="Paired question bootstrap, B=5000, seed=42. Exploratory; unadjusted.")
(P/"verification/sciq_paired_length.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(result)

