"""Check manuscript inputs, main numerical quotations, references and final PDF."""
import json
import re
from pathlib import Path
from zipfile import ZipFile

import fitz

PAPER = Path(__file__).resolve().parents[1]
RESULTS = PAPER.parent / "evaluation/results"
main = (PAPER / "main.tex").read_text(encoding="utf8")
abstract = main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
files = [PAPER / "main.tex"]
for folder in ("sections", "appendices", "tables"):
    files.extend(sorted((PAPER/folder).glob("*.tex")))
source = "\n".join(f.read_text(encoding="utf8") for f in files)
cited = {key for group in re.findall(r"\\cite[tp]?\{([^}]+)\}", source) for key in group.split(",")}
entries = re.findall(r"@\w+\{([^,]+),",(PAPER/"references.bib").read_text(encoding="utf8"))
assert cited == set(entries) and len(entries) == len(cited)
labels = re.findall(r"\\label\{([^}]+)\}", source)
refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", source)
assert len(labels) == len(set(labels)) and set(refs) <= set(labels)
for name in re.findall(r"\\input\{([^}]+)\}",source):
    assert (PAPER/name).with_suffix(".tex").is_file(), name
art = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",source)
assert {PAPER/name for name in art} == set((PAPER/"figures").glob("*.pdf"))

primary_values = []
for model in ("phi","qwen","mistral"):
    if model == "phi":
        stats = json.loads((RESULTS/"K10/20261206T145045Z/summary.json").read_bytes())
    else:
        with ZipFile(RESULTS/"K13"/model/f"k13_{model}_results.zip") as archive:
            stats = json.loads(archive.read("summary.json"))
    p = stats["paired"]["full"]
    primary_values.extend([stats["metrics"][k]["raw"] for k in ("full", "full_rta")])
    primary_values.extend([p["delta"], *p["ci95"]])
assert sorted(re.findall(r"\b0\.\d{5}\b",abstract)) == sorted(f"{v:.5f}" for v in primary_values)
log = (PAPER/"output/main.log").read_text(encoding="utf8",errors="replace")
for issue in ("Overfull", "undefined references", "undefined citations", "Missing character:", "multiply defined"):
    assert issue.lower() not in log.lower(), issue
biblog = (PAPER/"output/main.blg").read_text(encoding="utf8")
assert "Warning--" not in biblog
pdf = fitz.open(PAPER/"output/main.pdf")
assert pdf.metadata["author"] == "Anonymous"
assert "Anonymous authors" in pdf[0].get_text() and "AI assistance" in pdf[0].get_text()
pages = "\n".join(page.get_text() for page in pdf)
for term in ("??", "TODO", "PLACEHOLDER", "C:\\Users\\", "/kaggle/working/", "syedj"):
    assert term.casefold() not in (source+pages).casefold(), term
for page in pdf:
    for word in page.get_text("words"):
        assert page.rect.contains(fitz.Rect(word[:4])), (page.number+1,word[4])
assert all(f"{v:.5f}" in pages for v in primary_values)
print(f"{len(pdf)} pages; {len(cited)} references; {len(art)} figure assets; "
      f"{len(labels)} unique labels; all 15 primary numerical quotations checked.")

