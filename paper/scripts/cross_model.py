"""Replay saved-score checks and regenerate all three-model exhibits, without model inference."""
import ast
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from verify_replications import digest, verify

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
RESULTS = ROOT / "evaluation/results"
PHI = RESULTS / "K10/20261206T145045Z"
NAMES = {"phi": "Phi-2", "qwen": "Qwen2.5-3B", "mistral": "Mistral-7B-v0.3"}
BASES = {"full": "Full hidden", "pca": "PCA-256", "single": "Single layer"}
READERS = {"rta": "Full trajectory", "single": "Single-layer hidden", "pca": "PCA-256 hidden",
           "full": "Full hidden", "single_rta": "Single-layer hidden + trajectory",
           "pca_rta": "PCA-256 hidden + trajectory", "full_rta": "Full hidden + trajectory",
           "final": "Last-layer trajectory (4)", "compact": "Compact trajectory (6)"}


def table(name, caption, headers, rows):
    lines = [r"\begin{table}[htbp]\centering\small", r"\caption{" + caption + "}",
             r"\label{tab:" + name + "}", r"\begin{tabular}{l" + "r"*(len(headers)-1) + "}",
             r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(str(s) for s in row) + r" \\" for row in rows)
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (PAPER / "tables" / (name + ".tex")).write_text("\n".join(lines)+"\n", encoding="utf8")


def load_archives():
    subprocess.run([sys.executable, str(ROOT/"scripts/k10/verify.py"), str(PHI)], check=True)
    qa = json.loads((ROOT/"data/processed/labeled_qa.json").read_bytes())
    phi = pd.read_csv(PHI/"oof.csv")
    phi["source"] = [qa[i]["source"] for i in phi.example_idx]
    assert list(phi.label) == [int(qa[i]["label"]=="confabulated") for i in phi.example_idx]
    runs = {"phi": (json.loads((PHI/"summary.json").read_bytes()), phi)}
    validations, provenance = {}, {}
    with ZipFile(RESULTS/"K13/K13_Replication_Bundle.zip") as bundle:
        runner = digest(bundle.read("k13.py"))
    for m in ("qwen", "mistral"):
        folder = RESULTS/"K13"/m
        archive = folder/f"k13_{m}_results.zip"
        verify(archive, ROOT)
        notebook = next(folder.glob("*.ipynb"))
        log = next(folder.glob("*.log"))
        cells = json.loads(notebook.read_bytes())["cells"]
        assignment = next("".join(c["source"]) for c in cells if "".join(c["source"]).startswith("WORKER_SOURCE"))
        worker = ast.literal_eval(ast.parse(assignment).body[0].value)
        with ZipFile(archive) as z:
            def read(name):
                return json.loads(z.read(name+".json"))
            protocol, corpus = read("protocol"), read("corpus")
            assert protocol["implementation_sha256"] == runner
            assert worker.strip() == z.read("cpu_worker.py").decode().strip()
            assert protocol["train_sentences"] == len(corpus["train"]) == 2000
            assert protocol["validation_sentences"] == len(corpus["validation"]) == 300
            assert set(corpus["train"]).isdisjoint(corpus["validation"])
            assert read("verification")["passed"] and read("lens_validation")["passed"]
            run_log = log.read_text(encoding="utf8",errors="replace")
            assert '"passed": true' in run_log and 'Running fit with Newton-CG' in run_log
            assert f"Verified 4815 records; evaluable: {read('summary')['n']}" in run_log
            runs[m] = read("summary"), pd.read_csv(io.BytesIO(z.read("oof.csv")))
            validations[m] = read("lens_validation")
            provenance[m] = {"protocol": protocol, "software": read("software"),
                             "fit": read("cpu_fit_provenance"), "lens": validations[m]["lens_sha256"],
                             "gpu": read("smoke")["gpu"], "exclusions": read("exclusions"),
                             "hashes": {f.name:digest(f.read_bytes()) for f in (archive,notebook,log)},
                             "members": {n:digest(z.read(n)) for n in z.namelist()}}
    return runs, validations, provenance


def displays(runs, validations):
    def metric(m,k):
        return runs[m][0]["metrics"].get(k)
    def pair(m,b):
        return runs[m][0]["paired"][b]
    table("cross_auc", "Raw pooled out-of-fold AUROC for reference mismatch. All rows in a column use the same answers. Dashes indicate controls outside the seven-detector Phi-2 experiment. Each model generates its own answers.",
          ["Reader", *NAMES.values()], [[v,*[f"{metric(m,k)['raw']:.5f}" if metric(m,k) else "---" for m in NAMES]] for k,v in READERS.items()])
    def diffrow(m,b):
        p = pair(m,b)
        lo,hi = p["ci95"]
        return [NAMES[m],BASES[b],f"{p['delta']:+.5f}",f"[{lo:.5f}, {hi:.5f}]"]
    headers = ["Generator","Hidden representation",r"$\Delta$AUROC","95\\% paired interval"]
    table("primary", "Primary comparison. Each difference subtracts the full hidden-only probe from the combined probe on identical answers. Percentile intervals resample question groups 2,000 times with the fitted scores fixed.", ["Generator","Hidden","Combined",r"$\Delta$AUROC","95\\% paired interval"],
          [[NAMES[m], f"{metric(m,'full')['raw']:.5f}", f"{metric(m,'full_rta')['raw']:.5f}", *diffrow(m,"full")[2:]] for m in runs])
    table("supporting","Supporting paired contrasts on development folds. All intervals are marginal and unadjusted for multiple comparisons.", headers,[diffrow(m,b) for b in ("pca","single") for m in runs])
    srcrows, foldrows, ledger = [], [], []
    for m,(summary,df) in runs.items():
        for source,block in df.groupby("source",sort=True):
            a,b = [roc_auc_score(block.label,block[k]) for k in ("full","full_rta")]
            srcrows.append([NAMES[m],{"popqa":"PopQA","triviaqa":"TriviaQA"}[source],len(block),int(block.label.sum()),f"{a:.4f}",f"{b:.4f}",f"{b-a:+.4f}"])
        for name in BASES:
            a,b = [metric(m,k) for k in (name,name+"_rta")]
            foldrows.append([NAMES[m],BASES[name],*[f"{x:+.4f}" for x in np.subtract(b["folds"],a["folds"])]])
        for name,entry in summary["metrics"].items():
            ledger.append([NAMES[m],name,len(df),df.group.nunique(),entry["raw"],entry["rank_normalized"],entry["mean"],entry["sd"],*entry["folds"]])
    table("cross_source","Full hidden probe and combined probe within each source. Errors count automatic reference mismatches. Differences are descriptive and use the original pooled raw scores restricted to that source.",
          ["Model","Source","Answers","Errors","Hidden","+ trajectory",r"$\Delta$"],srcrows)
    table("cross_folds","Within-fold change in AUROC after adding trajectories. Each row compares readers on the same examples within each archived outer fold. Fold estimates share training examples.",
          ["Model","Hidden block","Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"],foldrows)
    with (PAPER/"verification/cross_model_metrics.csv").open("w",newline="",encoding="utf8") as h:
        w=csv.writer(h)
        w.writerow(["model","reader","n","groups","pooled_raw","pooled_rank","fold_mean","fold_sd",*[f"fold_{i}" for i in range(5)]])
        w.writerows(ledger)
    rankrows = [[r[0],READERS[r[1]],*[f"{v:.5f}" for v in r[4:8]]] for r in ledger if r[1] in ("full","full_rta")]
    table("cross_pooling","Sensitivity of the primary comparison to pooling. SD is the sample standard deviation over five fold AUROCs.",["Model","Reader","Raw","Rank","Fold mean","Fold SD"],rankrows)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(6.2,2.65),layout="constrained")
    for j,(b,label) in enumerate(BASES.items()):
        pos=np.array([2,1,0])+(1-j)*0.19
        vals=np.array([pair(m,b)["delta"] for m in runs])
        limits=np.array([pair(m,b)["ci95"] for m in runs])
        ax.errorbar(vals,pos,xerr=np.stack((vals-limits[:,0],limits[:,1]-vals)),
                    fmt=["o","s","^"][j],color=["#0072B2","#D55E00","#008063"][j],capsize=2.8,
                    label=label+(" (primary)" if b=="full" else ""))
    ax.axvline(0,color="0.45",lw=0.8)
    ax.set(yticks=[2,1,0],yticklabels=list(NAMES.values()),ylim=(-.45,2.47),xlabel="Change in pooled AUROC after adding trajectory features")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=3,frameon=False,fontsize=8)
    fig.savefig(PAPER/"figures/paired_trajectories.pdf")
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(4.9,2.25),layout="constrained")
    for m,color,ls in [("qwen","#0072B2","-"),("mistral","#D55E00","--")]:
        acc=validations[m]["layer_accuracy"]
        ax.plot(np.arange(len(acc)),acc,label=NAMES[m],color=color,ls=ls,lw=1.75)
    ax.set(xlabel="Transformer block (zero-based)",ylabel="Next-token accuracy",ylim=(.15,.49))
    ax.legend(frameon=False)
    fig.savefig(PAPER/"figures/lens_replication.pdf")
    plt.close(fig)
    for row in srcrows+foldrows:
        print(*row)


def write_claim_audit(runs):
    lines = ["# Source-to-claim audit for the paired development experiment", "",
             "Section 5 and the abstract report the full-hidden contrast as primary. Each interval below was independently replayed from indexed OOF decision scores using 2,000 paired group draws. The PCA and single-layer rows are supporting contrasts. The intervals are conditional and marginal.", ""]
    for m,(summary,frame) in runs.items():
        source = PHI if m=="phi" else RESULTS/"K13"/m/f"k13_{m}_results.zip"
        lines += [f"## {NAMES[m]}", "", f"Exact source: `{source.relative_to(ROOT).as_posix()}`. Read `oof.csv` and `summary.json` in this run directory or archive. Scored {len(frame):,} original development indices across {frame.group.nunique():,} groups. Every row below uses this same population.", "",
                  "| Control | Hidden AUROC | Combined AUROC | Difference | Paired 95% interval | Exact summary keys |",
                  "|---|---:|---:|---:|---|---|"]
        for b in BASES:
            pair = summary["paired"][b]
            lo,hi = pair["ci95"]
            a,ab = [summary["metrics"][k]["raw"] for k in (b,b+"_rta")]
            lines.append(f"| {b} | {a:.8f} | {ab:.8f} | {pair['delta']:+.8f} | [{lo:.8f}, {hi:.8f}] | `metrics.{b}.raw`, `metrics.{b}_rta.raw`, `paired.{b}.delta`, `paired.{b}.ci95` |")
        lines += ["", "For the nine- or seven-reader table, `summary.json:metrics.<reader>.raw` maps directly to the similarly named decision-score column, including `rta` for the standalone full trajectory. Per-fold and rank checks use `metrics.<reader>.folds` and `.rank_normalized`. The full-precision values and fold means/SDs are in `cross_model_metrics.csv`.", ""]
    lines += ["## Supporting displays", "",
              "- Forest plot and supporting interval table use the nine verified paired rows above. No model-family pooled effect is estimated.",
              "- Source table joins `example_idx` to `data/processed/labeled_qa.json:source` for Phi-2 and checks the archived source column against this dataset for both replications. Columns are computed on the restricted score vectors; no source-specific CI or interaction was estimated.",
              "- Fold differences subtract within-fold AUROCs. Each per-fold file contains inner-validation IDs and every C grid. The shared split source is `evaluation/results/splits.json:dev_folds[*].test_indices,group_ids`.",
              "- The lens figure reads `lens_validation.json:layer_accuracy` in each K13 ZIP. The separate final-layer agreement statistic reads `agreement`. Training and validation sizes refer to fragments in `corpus.json`.",
              "- Automatic labels, exclusions and group counts derive from `oof.csv:label,group,example_idx`, `exclusions.json` and `manifest.json`. Extraction hashes identify omitted records; they cannot substitute for reading those records.",
              "- The verifier checks archived inner splits and selected C values on each fold. CPU fitting and model revision details are in `cpu_fit_provenance.json`, `cpu_worker.py`, `protocol.json` and `software.json`. The preserved notebooks have matching worker source. See `cross_model_provenance.json` for original file hashes.",
              "- For the historical Phi-2 diagnostics, see the paragraph-by-paragraph `CLAIM_EVIDENCE_MAP.md` and `numerical_ledger.csv`."] 
    (PAPER/"verification/CROSS_MODEL_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    runs, validations, provenance = load_archives()
    displays(runs,validations)
    write_claim_audit(runs)
    (PAPER/"verification/cross_model_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf8")

