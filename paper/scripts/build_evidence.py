"""Rebuild manuscript displays and verify saved scores. No fitting or model inference."""
from pathlib import Path
from collections import Counter
import ast, hashlib, json, re
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = Path(__file__).resolve().parents[1]
R = P.parent
D = R / "paper_drafting_inputs"
K = R / "evaluation/kaggle results"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def artifact(name):
    return read(next(D.rglob(name + ".json")))
def write(name, s):
    (P / name).write_text(s + "\n", encoding="utf-8")
def table(name, headers, rows, caption):
    body = [" & ".join(map(str, row)) + r" \\" for row in rows]
    write("tables/"+name+".tex","\n".join([r"\begin{table}[htbp]\centering\small",r"\caption{"+caption+"}",r"\label{tab:"+name+"}",r"\begin{tabular}{l"+"r"*(len(headers)-1)+"}",r"\toprule"," & ".join(headers)+r" \\",r"\midrule",*body,r"\bottomrule\end{tabular}\end{table}"]))
def fig(name):
    plt.tight_layout()
    plt.savefig(P/"figures"/(name+".pdf"),bbox_inches="tight",metadata={"Author":"","Creator":"Matplotlib"})
    plt.close()
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
qa=read(R/"data/processed/labeled_qa.json")
y=np.array([int(x["label"]=="confabulated") for x in qa])
source=np.array([x["source"] for x in qa])
groups=np.array(artifact("group_ids")["group_ids"])
sp=artifact("splits")
held=np.array(sorted(sp["held_out_indices"]))
folds=[np.array(f["test_indices"]) for f in sp["dev_folds"]]
dev=np.concatenate(folds)
assert len(set(dev)|set(held))==len(qa)==len(dev)+len(held)
assert not set(groups[dev])&set(groups[held])
for f in sp["dev_folds"]:
    assert not set(groups[f["train_indices"]]) & set(groups[f["test_indices"]])
rows=[]
for split,idx in [("Development",dev),("Held-out",held),("Total",np.arange(len(qa)))]:
    for s in ["popqa","triviaqa","Both"]:
        i=idx[source[idx]==s] if s!="Both" else idx
        rows.append([split,{"popqa":"PopQA","triviaqa":"TriviaQA","Both":"Both"}[s],len(i),sum(1-y[i]),sum(y[i]),f"{100*y[i].mean():.1f}"])
table("composition",["Partition","Source","Answers","Matched","Unmatched",r"Unmatched (\%)"],rows,"Original Phi-2 answer labels by source and partition. Unmatched answers are the positive class.")
models=artifact("all_models_fold_and_rank_norm_metrics_v3")["models"]
names={"raw_max_prob":"Peak probability","raw_entropy":"Mean entropy","raw_mean_logprob":"Final token NLL","logistic_raw3":"Three scores","question_confounds":"Question","answer_confounds":"Answer","all_confounds":"All surface","final_layer_only":"Last layer","rta_6feat":"RTA-6","confounds_plus_rta6":"Surface + RTA-6","rta_128feat":"RTA-128","confounds_plus_rta128":"Surface + RTA-128","m13_layer31":"Layer 31 probe","m14_fold_strict_pca":"PCA probe","m14_full_40k":"Full probe"}
def preds(m):
    if m in ["m14_fold_strict_pca","m13_layer31","m14_full_40k"]:
        phase="K5b" if m=="m14_full_40k" else "K5"
        paths=[K/phase/(phase.lower()+"_"+s+"_predictions.json") for s in ["oof","heldout"]]
        return [read(p)[m] for p in paths],paths
    if "rta" in m or m=="final_layer_only":
        part=2 if m.startswith("confounds") else 1
        path=next((K/f"K6_part{part}").glob("*results.json"))
        d=read(path)[m]
        return [d["oof_predictions"],d["heldout_predictions"]],[path,path]
    root=K/"K3_analysis/K3_analysis/results"
    paths=[root/f for f in ["nested_cv_oof_predictions.json","heldout_predictions.json"]]
    return [read(p)[m] for p in paths],paths
scores={}; rows=[]; checks=[]; calibration=[]; ledger=[]
for model,name in names.items():
    records,paths=preds(model)
    arrays=[]
    for ids,rec in zip([dev,held],records):
        lookup={p.get("idx",p.get("example_idx")):p for p in rec}
        assert set(lookup)==set(ids)
        assert all(lookup[i].get("y",lookup[i].get("y_true",y[i]))==y[i] for i in ids)
        arrays.append(np.array([lookup[i]["score"] for i in ids]))
    oo,hs=arrays
    scores[model]=hs
    fold_scores=np.split(oo,np.cumsum([len(f) for f in folds])[:-1])
    percentiles=np.concatenate([(rankdata(s)-1)/(len(s)-1) for s in fold_scores])
    aucs=[roc_auc_score(y[f],s) for f,s in zip(folds,fold_scores)]
    observed=[np.mean(aucs),np.std(aucs,ddof=1),roc_auc_score(y[dev],oo),roc_auc_score(y[dev],percentiles),roc_auc_score(y[held],hs)]
    metrics=next(v for v in models.values() if v["headline"] and v["model_id"]==model)
    keys=["mean_fold_auroc","std_fold_auroc","raw_pooled_auroc","rank_norm_pooled_auroc","heldout_auroc"]
    diff=max(abs(a-metrics[k]) for k,a in zip(keys,observed))
    assert diff<1e-7,(model,diff)
    lo,hi=metrics["heldout_ci_95"]
    rows.append([name,f"{observed[0]:.4f} ({observed[1]:.4f})",*[f"{n:.4f}" for n in observed[2:]],f"[{lo:.4f}, {hi:.4f}]"])
    checks.append(f"| {name} | {paths[-1].relative_to(R).as_posix()} | {observed[-1]:.9f} | {diff:.2g} |")
    ledger.append((name,metrics))
    if model in ["rta_128feat","rta_6feat","m14_full_40k","m14_fold_strict_pca","all_confounds"]:
        bins=np.minimum((hs*10).astype(int),9)
        ece=sum(np.mean(bins==b)*abs(hs[bins==b].mean()-y[held][bins==b].mean()) for b in np.unique(bins))
        calibration.append([name,*[f"{n:.4f}" for n in (hs.mean(),y[held].mean(),np.mean((hs-y[held])**2),ece)]])
table("detectors",["Representation","Fold mean (SD)","Raw OOF","Rank OOF","Held-out","95\\% CI"],rows,"Error-detection AUROC. Development estimates use five out-of-fold (OOF) score vectors. The held-out column uses one development refit per model. Intervals are unadjusted marginal group bootstraps.")
table("calibration",["Model","Mean score","Error rate","Brier","ECE"],calibration,"Descriptive held-out calibration on saved classifier outputs. ECE uses ten equal-width bins and empirical bin weights. Class weighting can shift absolute risk estimates.")
paired=artifact("part1_paired_comparisons_v3")
rows=[]
for v in paired.values():
    if not isinstance(v,dict) or "held_out" not in v:continue
    a,b=v["model_a"],v["model_b"]
    h=v["held_out"]["pooled"]; d=v["dev"]["pooled"]
    assert abs(h["delta"]-(roc_auc_score(y[held],scores[a])-roc_auc_score(y[held],scores[b])))<1e-8
    rows.append([names[a],names[b],f"{d['rank_norm_pooled_delta']:+.4f}",f"{h['delta']:+.4f}",f"[{h['ci_95'][0]:+.4f}, {h['ci_95'][1]:+.4f}]"])
table("paired",["First","Second","Dev.","Held-out","95\\% CI"],rows,"Paired AUROC differences, first minus second. Each bootstrap replicate preserves the pairing across models. The development column pools within-fold ranks.")
plt.figure(figsize=(6.0,3.4))
for j,(name,m) in enumerate(ledger):
    val=m["heldout_auroc"];lo,hi=m["heldout_ci_95"]
    plt.errorbar(val,j,xerr=[[val-lo],[hi-val]],fmt="o",ms=3,color="#0072B2",lw=1)
plt.yticks(range(len(ledger)),[n for n,_ in ledger]);plt.xlabel("Held-out AUROC (95% group-bootstrap interval)");plt.axvline(.5,color="gray",ls=":");fig("detectors")
plt.figure(figsize=(5.5,2.8))
for k,ls in zip(["all_confounds","rta_6feat","rta_128feat","m14_full_40k"],[":","-.","--","-"]):
    ordered=y[held][np.argsort(scores[k],kind="stable")]
    n=np.arange(1,len(held)+1)
    plt.plot(n/len(n),np.cumsum(ordered)/n,ls,label=names[k],lw=1.3)
plt.axhline(y[held].mean(),color="gray",lw=.8);plt.legend(fontsize=8);plt.xlabel("Fraction of answers retained");plt.ylabel("Error among retained answers");plt.ylim(0,1);fig("risk")
plt.figure(figsize=(5.3,2.4))
pop=artifact("pop_terciles_rank_norm_v3")
for j,k in enumerate(["rta_128feat","m14_full_40k","all_confounds"]):
    v=pop[k];pts=np.array([v[s]["auroc"] for s in ["low","mid","high"]]);ci=np.array([v[s]["ci_95"] for s in ["low","mid","high"]])
    plt.errorbar(np.arange(3)+.12*(j-1),pts,yerr=[pts-ci[:,0],ci[:,1]-pts],fmt=["o","s","^"][j],label=names[k],capsize=2)
plt.xticks(range(3),["Low","Middle","High"]);plt.xlabel("PopQA development popularity tercile");plt.ylabel("Rank-pooled AUROC");plt.legend(fontsize=7,ncol=3);fig("popularity")
imp=artifact("part6_importance")["layer_block_permutation_importance"]
plt.figure(figsize=(4.5,2.35));plt.bar([s.replace("layers_","").replace("_","–") for s in imp],[v["mean_auroc_drop"] for v in imp.values()],yerr=[v["std_across_folds"] for v in imp.values()],color="#0072B2",capsize=3);plt.ylabel("Mean AUROC loss");plt.xlabel("Permuted layer block");fig("importance")
patchrows=[]
for mode,suffix in [("MLP","FINAL_n400_single_layer"),("Attention","results_n400_s7_attention"),("MLP window","results_n120_s42_window"),("Residual","results_n120_s42_residual_stream")]:
    v=artifact("causal_patching_"+suffix);row=[mode,len(v["target_results"])]
    for cond,field in [("target_layer","target_results"),("layer_control","layer_control_results"),("noise_control","noise_control_results")]:
        value=np.mean([r["answer_changed"] for r in v[field]])
        assert abs(value-v["summary"][cond]["answer_changed_rate"])<1e-9
        row.append(f"{100*value:.1f}")
    patchrows.append(row)
table("patch",["Patched output","Pairs","Donor at peak","Random layers","Noise at peak"],patchrows,"Composite intervention response (percent). Each pair contributes two random-layer trials. Window and residual pilots use a smaller sample.")
corr=artifact("stage6_gated_correction_summary");examples=artifact("stage6_gated_correction")["per_example"]
def norm(text):
    return " ".join(re.sub(r"[^\w\s]",""," "+re.sub(r"\b(a|an|the)\b"," ",text.lower())+" ").split())
def matches(text,aliases):
    a=norm(text)
    if isinstance(aliases,str):aliases=ast.literal_eval(aliases)
    return any(norm(g) and (norm(g) in a or a in norm(g)) for g in aliases)
within=[];rows=[]
for ex in examples:
    cand=ex["candidates"]; labels=[int(matches(c["answer"],ex["gold_answers"])) for c in cand]
    if len(set(labels))==2:within.append(roc_auc_score(labels,[-float(c["confab_prob"]) for c in cand]))
assert abs(np.mean(within)-artifact("part5_knowledge_decomposition")["within_example_auroc"]["mean_auroc"])<1e-8
for v in corr["threshold_results"]:
    assert v["n_fixed"]-v["n_disturbed"]==round(v["net_accuracy_change"]*len(examples))
    rows.append([f"{v['tau']:.2f}",v["n_triggered"],v["n_fixed"],v["n_disturbed"],f"{100*v['accuracy_after']:.2f}",f"{100*v['net_accuracy_change']:+.2f}"])
table("correction",["Gate","Triggered","Fixed","Lost","Accuracy (\\%)","Change (pp)"],rows,"All recorded gate settings on the earlier test fold. The greedy policy correctly answered 304 of 1,200 questions (25.33\\%).")
tim=artifact("latency_summary_controlled_v4")
df=pd.read_csv(next(D.rglob("latency_controlled_v4.csv")))
rows=[]
for m in tim["modes"]:
    s=df[df["mode"]==m["mode"]];assert np.isclose(s.latency_s.median(),m["latency_median_s"])
    rows.append([m["mode"].capitalize(),len(s),f"{s.latency_s.median():.3f}",f"{s.latency_s.quantile(.25):.3f}--{s.latency_s.quantile(.75):.3f}",f"{s.peak_vram_mb.mean():.1f}",f"{s.cpu_ram_delta_mb.mean():.3f}"])
table("latency",["Mode","Queries","Median (s)","IQR (s)","GPU peak (MB)","Host delta (MB)"],rows,"Controlled RTX 2050 measurements. GPU peak denotes the mean of per-query peaks. Timings include answer generation.")
write("verification/NUMERICAL_VERIFICATION.md","# Numerical verification of the historical Phi-2 analyses\n\nIndependent score joins on original integer example indices. All five point statistics per model agree with stored V3 results to the tolerances below. SD uses one degree of freedom. Intervals are transcribed from recorded bootstrap outputs unless otherwise indicated. No classifier was refitted.\n\n| Model | Held-out prediction file | Recomputed AUROC | Largest absolute discrepancy over five statistics |\n|---|---|---:|---:|\n"+"\n".join(checks)+f"\n\nVerified disjoint groups across held-out and all five outer folds. Within-question AUROC {np.mean(within):.9f} from {len(within)} mixed pools. Patching percentages checked from individual outcomes. Latency medians checked against controlled CSV. See build_evidence.py for assertions and calibration formulas.")
print("Verified",len(names),"model score vectors; candidate AUROC",np.mean(within))


