"""Verify a completed run before rendering its development-only report."""
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
subprocess.run([sys.executable, str(here/"verify.py"), str(folder)], check=True)
result = json.loads((folder/"summary.json").read_text())
folds = [json.loads(p.read_text())["models"] for p in sorted(folder.glob("fold_*.json"))]
lines = ["# K10 incremental value on the development partition", "",
         "All seven fits used the same 4,815 development examples and five archived outer folds. "
         "Scores increase with predicted factual error. Each paired difference subtracts the corresponding hidden-only control.", "",
         "| Model | Pooled AUROC | Rank pooled | Fold mean | Fold SD | Selected C by outer fold |",
         "|---|---:|---:|---:|---:|---|"]
for model, m in result["metrics"].items():
    cs = ", ".join(str(f[model]["C"]) + ("*" if f[model]["boundary"] else "") for f in folds)
    lines.append(f"| {model} | {m['raw']:.5f} | {m['rank_normalized']:.5f} | {m['mean']:.5f} | {m['sd']:.5f} | {cs} |")
lines.extend(["", "An asterisk marks a grid endpoint. The fixed search covered C from 0.01 to 100 in decade steps. "
              "Endpoint selections leave open whether a wider grid would change the comparison.", "",
              "| RTA addition | Paired pooled AUROC difference | Marginal 95% group-bootstrap interval |",
              "|---|---:|---:|"])
for b, p in result["paired"].items():
    lo, hi = p["ci95"]
    lines.append(f"| {b} | {p['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
lines.extend(["", "The primary comparison uses the full hidden-state block. PCA and single-layer comparisons are secondary. "
              "The intervals resample groups conditional on these fitted OOF predictions and omit refitting uncertainty. "
              "An interval containing zero permits gains and losses. The analysis measures incremental ranking performance under the frozen block scaling and regularization grid. "
              "It does not identify a mechanism or establish equivalence.", "",
              "Verification independently reconstructed fold membership, pooled and fold metrics, and all bootstrap endpoints from oof.csv. "
              "Per-fold JSON files preserve inner validation indices and scores for every candidate C."])
with (folder/"REPORT.md").open("x", encoding="utf8") as f:
    f.write("\n".join(lines)+"\n")
