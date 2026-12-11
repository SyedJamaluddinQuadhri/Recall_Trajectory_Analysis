"""Recover historical question evidence without selecting a K11 sample."""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"K11"))
from manifest import ROOT, digest, norm, read, write

parser = argparse.ArgumentParser()
parser.add_argument("--history", type=Path, required=True)
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
records = {}
scanned, unreadable = Counter(), []
archive = read(ROOT/"data/processed/labeled_qa.json")
candidate = read(ROOT/"K11/candidates.json")["rows"]
upstream = {}
for row in candidate:
    upstream.setdefault((row["source"],norm(row["question"])), []).append(row)

def add(q, source, subject, entity, experiment, evidence, locator, status):
    if not isinstance(q,str) or not norm(q) or "{" in q or "}" in q:
        return
    key = (source,q.strip(),subject or "",entity or "")
    row = records.setdefault(key, dict(question=key[1], normalized_question=norm(q),
                  source=source, subject=key[2], entity_id=key[3], provenance=[]))
    item = dict(experiment=experiment, artifact=evidence, locator=str(locator), status=status)
    if not row["provenance"] or row["provenance"][-1] != item:
        row["provenance"].append(item)

def walk(obj, path, locator="$"):
    if isinstance(obj,list):
        for i,item in enumerate(obj):
            walk(item,path,f"{locator}[{i}]")
    elif isinstance(obj,dict):
        source = obj.get("source")
        if source not in ("popqa","triviaqa","sciq","halueval"):
            source = "sciq" if "sciq" in path.lower() else "unknown"
        for key,value in obj.items():
            loc = f"{locator}.{key}"
            if key in ("question","query") or key.endswith("_question"):
                if isinstance(value,str):
                    subject = obj.get(key.replace("question","subject"),obj.get("subject",""))
                    if not isinstance(subject,str):
                        subject = ""
                    entity = obj.get("entity_id","")
                    if source in ("popqa","triviaqa"):
                        matches = upstream.get((source,norm(value)),[])
                        identifiers = {m.get("entity_id","") for m in matches}
                        if norm(subject) and len(identifiers) == 1 and all(
                            norm(m.get("subject") or "") == norm(subject) for m in matches
                        ):
                            entity = identifiers.pop()
                    add(value,source,subject,str(entity),Path(path).stem,path,loc,"archived_record")
            elif isinstance(value,(dict,list)):
                walk(value,path,loc)

def literals(source,path,status):
    for match in re.finditer(r"(?:^|\\n|\n)[ \t>]*Q:[ \t]*([^?\r\n]{4,260}\?)",source,re.M):
        add(match[1],"unknown","","",Path(path).stem,path,source[:match.start()].count("\n")+1,status)

for file in sorted(ROOT.rglob("*")):
    rel = file.relative_to(ROOT)
    if not file.is_file() or set(rel.parts) & {"K11","K11B",".git","__pycache__"}:
        continue
    path = rel.as_posix()
    suffix = file.suffix.lower()
    if suffix not in {".json",".jsonl",".csv",".py",".ipynb",".md",".log",".txt"}:
        continue
    scanned[suffix] += 1
    try:
        if suffix == ".json":
            if file.name == "final_protocol_log.json":
                for i,line in enumerate(file.read_text(encoding="utf8").splitlines(),1):
                    if line.strip():
                        walk(json.loads(line),path,f"line {i}")
            else:
                walk(read(file),path)
        elif suffix == ".csv":
            with file.open(encoding="utf-8-sig",newline="") as stream:
                for i,row in enumerate(csv.DictReader(stream),2):
                    if any(k.lower() == "question" for k in row):
                        walk({k.lower():v for k,v in row.items() if k},path,f"line {i}")
        elif suffix == ".jsonl":
            for i,line in enumerate(file.read_text(encoding="utf8").splitlines(),1):
                if line.strip():
                    walk(json.loads(line),path,f"line {i}")
        else:
            literals(file.read_text(encoding="utf8"),path,"literal_or_example")
    except (UnicodeError, ValueError, OSError, csv.Error) as exc:
        unreadable.append(dict(path=path,error=str(exc)))

literals(args.history.read_text(encoding="utf8"),"historical_conversation.txt","literal_or_example")
import pyarrow as pa

cache_files = sorted(args.cache.glob("allenai___sciq/**/sciq-test.arrow"))
cache_files += sorted(args.cache.glob("pminervini___halu_eval/qa*/**/halu_eval-data.arrow"))
for file in cache_files:
    source = "sciq" if "sciq" in file.name else "halueval"
    data = pa.ipc.open_stream(str(file)).read_all()
    for i,q in enumerate(data["question"].to_pylist()):
        add(q,source,"","",source,"hf_cache/"+file.relative_to(args.cache).as_posix(),i,
            "conservatively_excluded_cache")

historical_keys = {(r["source"],norm(r["question"])) for r in archive}
assert historical_keys <= {(r["source"],r["normalized_question"]) for r in records.values()}
rows = sorted(records.values(),key=lambda r:(r["source"],r["normalized_question"],r["question"],r["entity_id"]))
registry = dict(complete=False,attested_by="",basis="Local recovery and conservative exclusions pending author review.",
                        rows=rows)
write(args.output, registry)
write(args.output.with_suffix(".inventory.json"),dict(rows=len(rows), sources=dict(Counter(r["source"] for r in rows)),
      normalized_unique=len({r["normalized_question"] for r in rows}), scanned=dict(scanned), unreadable=unreadable,
      cache_hashes={f.relative_to(args.cache).as_posix():digest(f) for f in cache_files},
      historical_labeled_sha256=digest(ROOT/"data/processed/labeled_qa.json"),
      history_sha256=digest(args.history), registry_sha256=digest(args.output)))


