"""Build a leakage-audited manifest from frozen input snapshots."""
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT / "data/processed/labeled_qa.json"
PROTOCOL = HERE / "protocol.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def norm(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"^(the|an|a) ", "", text)
    return re.sub(r"[^\w\s]", "", text).strip()


def construct(pool, prior, *, audit_only=False):
    cfg = read(PROTOCOL)
    if not audit_only:
        assert prior["complete"] is True and prior["attested_by"] and prior["basis"]
    for source, metadata in pool["sources"].items():
        assert re.fullmatch(r"[0-9a-f]{40}", metadata["revision"])
    assert set(pool["sources"]) == set(cfg["targets"])
    candidates = sorted(pool["rows"], key=lambda r: (r["source"], r["id"]))
    assert len({(r["source"], r["id"]) for r in candidates}) == len(candidates)
    hist = read(HISTORY) + prior["rows"]
    rows = hist + candidates
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    keys = {}
    postings = defaultdict(list)
    tokens = []
    for i, row in enumerate(rows):
        question = norm(row["question"])
        assert question
        for key in (("question", question), ("subject", norm(row.get("subject") or "")),
                    ("entity", row.get("entity_id") or "")):
            if key[1]:
                join(i, keys.setdefault(key, i))
        words = set(question.split())
        matches = Counter(j for word in words for j in postings[word])
        for j, overlap in matches.items():
            if overlap / (len(words) + len(tokens[j]) - overlap) >= cfg["jaccard_threshold"]:
                join(i, j)
        for word in words:
            postings[word].append(i)
        tokens.append(words)

    rng = random.Random(cfg["sample_seed"])
    selected, audit = [], {}
    for source, quota in cfg["targets"].items():
        indexed = [(i, row) for i, row in enumerate(candidates, len(hist)) if row["source"] == source]
        eligible = [dict(row, group=find(i)) for i, row in indexed if find(i) >= len(hist)]
        audit[source] = dict(candidates=len(indexed), overlap=len(indexed)-len(eligible), eligible=len(eligible))
        if not audit_only and len(eligible) >= quota:
            selected.extend(rng.sample(eligible, quota))
    return selected, audit


def main():
    pool, history, out = map(Path, sys.argv[1:])
    data = read(pool)
    selected, audit = construct(data, read(history))
    out.mkdir(parents=True)
    write(out/"overlap.json", audit)
    if len(selected) != sum(read(PROTOCOL)["targets"].values()):
        raise SystemExit("Insufficient eligible rows. See overlap.json.")
    write(out/"manifest.json", dict(rows=selected, sources=data["sources"], input_sha256={
        "pool":digest(pool), "prior":digest(history), "historical_qa":digest(HISTORY),
        "protocol":digest(PROTOCOL)}))
    (out/"manifest.sha256").write_text(digest(out/"manifest.json")+"\n")


if __name__ == "__main__":
    main()

