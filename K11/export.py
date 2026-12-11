"""Export pinned upstream candidates without generation or detector scoring."""
import ast
import re
import sys
from pathlib import Path

from datasets import load_dataset
from manifest import write

pop, trivia, output = sys.argv[1:]
assert all(re.fullmatch(r"[a-f0-9]{40}", rev) for rev in (pop, trivia))
sources = {
    "popqa": dict(path="akariasai/PopQA", split="test", revision=pop),
    "triviaqa": dict(path="mandarjoshi/trivia_qa", name="unfiltered.nocontext",
                     split="validation", revision=trivia),
}
rows = []
for source, spec in sources.items():
    for row in load_dataset(**spec):
        if source == "popqa":
            aliases = row["possible_answers"]
            record = dict(id=str(row["id"]), subject=row["subj"], entity_id=str(row["subj_id"]),
                          gold_answers=ast.literal_eval(aliases) if isinstance(aliases, str) else aliases)
        else:
            a = row["answer"]
            record = dict(id=str(row["question_id"]), subject="", gold_answers=[a["value"], *a["aliases"]])
        rows.append(dict(record, question=row["question"], source=source))
write(Path(output), dict(rows=rows, sources=sources))
