"""Build the presentation's K10 table and plot from the archived summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

deck = Path(__file__).resolve().parent
archive = deck.parent / "evaluation/results/K10/20261206T145045Z/summary.json"
summary = json.loads(archive.read_text(encoding="utf8"))

labels = {
    "rta": "RTA-128 only", "full": "Full hidden-state",
    "full_rta": "Full hidden-state + RTA-128", "pca": "PCA-256",
    "pca_rta": "PCA-256 + RTA-128", "single": "Layer 31",
    "single_rta": "Layer 31 + RTA-128",
}
lines = [r"\begin{tabularx}{\linewidth}{@{}Lrrr@{}}", r"\toprule",
         r"\textbf{Detector} & \textbf{Raw pooled AUROC} & \textbf{Rank pooled AUROC} & \textbf{Fold SD} \\",
         r"\midrule"]
for key, label in labels.items():
    m = summary["metrics"][key]
    cells = [label, f'{m["raw"]:.5f}', f'{m["rank_normalized"]:.5f}', f'{m["sd"]:.5f}']
    if key == "full_rta":
        cells = [r"\textbf{" + cell + "}" for cell in cells]
    lines.append(" & ".join(cells) + r" \\")
lines.extend([r"\bottomrule",r"\end{tabularx}"])
(deck / "tables/k10_models.tex").write_text("\n".join(lines)+"\n",encoding="utf8")

plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":12,
                     "text.color":"#252b35","axes.labelcolor":"#252b35",
                     "xtick.color":"#495363","ytick.color":"#252b35"})
fig, ax = plt.subplots(figsize=(9.3,2.65))
fig.subplots_adjust(left=.25,right=.975,bottom=.275,top=.94)
ax.axvline(0,color="#7c8695",lw=1.15,ls="--")
names = ["Full hidden-state", "PCA-256", "Layer 31"]
for y, key in zip((2,1,0), ("full","pca","single")):
    m = summary["paired"][key]
    est = m["delta"]
    lo, hi = m["ci95"]
    color = "#9e1b32" if key=="full" else "#395875"
    ax.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt="o",color=color,
                elinewidth=2,capsize=4,markersize=7,zorder=3)
    ax.annotate(f"+{est:.5f}",(hi,y),xytext=(8,0),textcoords="offset points",
                color=color,va="center",fontsize=11)
ax.set_yticks([2,1,0],names)
ax.set_xlim(-.003,.035)
ax.set_ylim(-.55,2.55)
ax.set_xticks([0,.01,.02,.03])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:+.2f}" if x else "0"))
ax.set_xlabel("Paired pooled AUROC gain after adding RTA-128",labelpad=9)
ax.tick_params(axis="y",length=0,pad=10)
ax.grid(axis="x",color="#e1e6eb")
for spine in ("top","left","right"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#b4bdc7")
fig.savefig(deck / "figures/k10_paired.pdf")
