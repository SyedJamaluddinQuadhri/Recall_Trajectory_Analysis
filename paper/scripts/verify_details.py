"""Secondary verification, paired inference, dataset diagnostics and measurement plots."""
from build_evidence import *
from sklearn.metrics import cohen_kappa_score
import random
import csv
logs=[]
def note(s):
    logs.append(s)
def record(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
# Reproduce the bootstrap with shared component multiplicities. Weighted
# Mann-Whitney statistics retain ties and avoid repeatedly sorting scores.
g,inv=np.unique(groups[held],return_inverse=True)
rng=np.random.RandomState(42)
weights=np.stack([np.bincount(rng.choice(len(g),len(g)),minlength=len(g))[inv] for _ in range(2000)])
boot={}
for model,name in names.items():
    ss=scores[model]
    order=np.argsort(ss)
    yord=y[held][order]
    starts=np.r_[0,np.flatnonzero(np.diff(ss[order]))+1]
    pos=np.add.reduceat(weights[:,order]*yord,starts,axis=1)
    neg=np.add.reduceat(weights[:,order]*(1-yord),starts,axis=1)
    auc=np.sum(pos*(neg.cumsum(axis=1)-.5*neg),axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))
    boot[model]=auc
    ci=np.percentile(auc,[2.5,97.5])
    v=next(x for x in models.values() if x['headline'] and x['model_id']==model)
    assert np.allclose(ci,v["heldout_ci_95"],atol=1e-9)
for v in paired.values():
    if "held_out" not in v:continue
    ci=np.percentile(boot[v["model_a"]]-boot[v["model_b"]],[2.5,97.5])
    assert np.allclose(ci,v["held_out"]["pooled"]["ci_95"],atol=1e-9)
note("Independent weighted Mann–Whitney implementation reproduced all 15 marginal held-out AUROC intervals and all 12 pooled paired held-out intervals with 2,000 component resamples (seed 42).")
# Audit sheet versions and outcome-weighted rates
aud=pd.read_csv(next(D.rglob("label_audit_sheet_reviewed.csv"))).set_index("id")
for f in R.rglob("label_audit_sheet*.csv"):
    draft=pd.read_csv(f).set_index("id")
    a,b=aud.human_label.align(draft.human_label,join="inner")
    known=a.notna()&b.notna()
    if known.any():
        note(f"{f.relative_to(R).as_posix()} compared by ID to reviewed sheet: {sum(a[known]==b[known])}/{known.sum()} same labels, kappa {cohen_kappa_score(a[known],b[known]):.4f}.")
wrong=aud[aud.label=="confabulated"]
for lab in ["incorrect","ambiguous","correct"]:
    rate=sum(weight*(wrong[wrong.lenient_match_flag==flag].human_label==lab).mean() for flag,weight in [(True,95/4478),(False,4383/4478)])
    assert np.isclose(rate,artifact("part4_audit_v3")["class_level_rates"]["confabulated_class"]["rates"][lab]["point"])
note("All three weighted rates in the unmatched stratum agree with the reviewed CSV.")
mismatch=sum(matches(x["model_answer"],x["gold_answers"])!=(x["label"]=="correct") for x in qa)
note(f"Bidirectional normalization and alias containment differ from {mismatch} of the 6,000 recorded labels.")
note(f"Actual packaged split file SHA-256 {record(next(D.rglob('splits.json')))}; stored split identifier {sp['sha256']}. Reviewed audit bytes {record(next(D.rglob('label_audit_sheet_reviewed.csv')))}.")
# Recompute within-study gate accuracy directly from saved per-question outcomes.
for row in corr['threshold_results']:
    truth=lambda v:str(v).lower()=="true"
    trig=[x for x in examples if float(x['original_confab_prob'])>=row['tau']]
    fixed=sum(not truth(x['originally_correct']) and truth(x['corrected_is_correct']) for x in trig)
    lost=sum(truth(x['originally_correct']) and not truth(x['corrected_is_correct']) for x in trig)
    assert (len(trig),fixed,lost)==(row['n_triggered'],row['n_fixed'],row['n_disturbed'])
note("All six gate rows reproduce directly from per-example original and corrected flags.")
pool=read(R/"data/processed/matched_pairs.json")
v=artifact("causal_patching_FINAL_n400_single_layer")
sel=random.Random(7).sample(pool,400)
eq=sum((a['correct_prompt'],a['confab_prompt'])==(b['correct_prompt'],b['confab_prompt']) for a,b in zip(sel,v['target_results']))
note(f"Seed-7 sampling from {len(pool)} cached pairs reconstructs {eq}/400 archived prompt pairs in order.")
# Diagnostic difference between composite responses and true argmax changes.
patchcounts=[]
for mode,f in [("MLP","FINAL_n400_single_layer"),("Attention","results_n400_s7_attention")]:
    data=artifact("causal_patching_"+f)
    for cond,k in [("Donor","target_results"),("Random layer","layer_control_results"),("Noise","noise_control_results")]:
        rec=data[k];patchcounts.append([mode,cond,len(rec),sum(x["argmax_flipped"] for x in rec),sum(x["answer_changed"] for x in rec)])
table("patch_endpoints",["Output","Condition","Trials","Top-token flips","Composite responses"],patchcounts,"Comparison of top-token changes and the broader intervention endpoint, from per-patch records.")
tr=artifact("part4_answer_side_v3")["models"];noise=artifact("part4_label_noise_bounds_v3")["models"]
rows=[]
for m in ["all_confounds","rta_6feat","rta_128feat","m13_layer31","m14_fold_strict_pca","m14_full_40k"]:
    v=tr[m];n=noise[m]
    rows.append([names[m],*[f"{v[k]['auroc']:.4f}" for k in ["all_dev_baseline","truncated_subset_alone","non_truncated_subset"]],*[f"{n[k]['mean']:.4f}" for k in ["strict_bound","conservative_bound","drop_ambiguous_bound"]]])
table("robustness",["Reader","All","At cap","Below cap","Strict","Lenient","Omit ambiguous"],rows,"Development AUROC by answer length and under simulated audit-based target changes. The last three columns average draws with predictions fixed.")
dsrows=[]
for m in names:
    v=next(x for x in models.values() if x["headline"] and x["model_id"]==m)
    dsrows.append([names[m],*[f"{v[k]:.4f}" for k in ["dev_popqa_auroc","dev_triviaqa_auroc","heldout_popqa_auroc","heldout_triviaqa_auroc"]]])
table("datasets",["Reader","Dev PopQA","Dev TriviaQA","Held PopQA","Held TriviaQA"],dsrows,"AUROC within source. Development scores were rank-normalized within fold before subsetting.")
# Compare primary cost observations without imputing missing accuracy or timing.
cost=artifact("cost_vs_auroc_data_v5")["primary_points"]
plt.figure(figsize=(5.3,2.6))
for m,mark,label,offset in zip(cost.values(),["o","s","^"],["Probe / RTX","SciQ probe / RTX","Sampling / T4"],[(8,0),(8,2),(-82,6)]):
    x=m["latency_median_s"];a=m["auroc"]
    plt.errorbar(x,a,xerr=[[x-m["latency_q25_s"]],[m["latency_q75_s"]-x]],yerr=[[a-m["auroc_ci_lo"]],[m["auroc_ci_hi"]-a]],fmt=mark,color="#0072B2",capsize=2)
    plt.annotate(label,(x,a),xytext=offset,textcoords="offset points",fontsize=8)
plt.xlim(.7,3.3);plt.ylim(.60,.87);plt.xlabel("Median end-to-end latency (seconds)");plt.ylabel("AUROC");fig("cost")
plt.figure(figsize=(5.4,2.4))
for i,(key,label) in enumerate([("target_layer","Donor at peak"),("layer_control","Random layer"),("noise_control","Noise at peak")]):
    vals=[];los=[];his=[]
    for suffix in ["FINAL_n400_single_layer","results_n400_s7_attention","results_n120_s42_window","results_n120_s42_residual_stream"]:
        z=artifact("causal_patching_"+suffix)["summary"][key];a=z["answer_changed_rate"]
        vals.append(a);los.append(a-z["ci_lower"]);his.append(z["ci_upper"]-a)
    plt.errorbar(np.arange(4)+.13*(i-1),vals,yerr=[los,his],fmt=["o","s","^"][i],capsize=2,label=label)
plt.xticks(range(4),["MLP","Attention","MLP window","Residual"]);plt.ylabel("Composite response rate");plt.legend(fontsize=7,ncol=3,loc="upper left");fig("patching")
# Provenance manifest of source materials (relative paths only).
used=list(D.rglob("*"))+list((R/"evaluation/kaggle results").rglob("*.json"))+[R/"data/processed/labeled_qa.json",R/"data/processed/matched_pairs.json"]
with (P/"verification/source_manifest.csv").open("w",newline="",encoding="utf8") as h:
    out=csv.writer(h);out.writerow(["repository_path","bytes","sha256"])
    for path in sorted(set(used)):
        if path.is_file():out.writerow([path.relative_to(R).as_posix(),path.stat().st_size,record(path)])
with (P/"verification/NUMERICAL_VERIFICATION.md").open("a",encoding="utf8") as h:h.write("\n## Independent cross-checks\n\n"+"\n\n".join(logs)+"\n")
with (P/"verification/NUMERICAL_VERIFICATION.md").open("a",encoding="utf8") as h:
    h.write("\nThe three-model checks are in CROSS_MODEL_AUDIT.md and cross_model_metrics.csv. They replay seven K10 and eighteen K13 model score columns, 125 within-fold AUROCs, 125 recorded C selections and all nine paired intervals.\n")
print("\n".join(logs))

