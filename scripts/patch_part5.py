import re

with open("scripts/run_final_part5_knowledge.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """# ── Exact match (same normalization as src/dataset/build_factual_qa.py) ──────
def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    for prefix in ["the ", "a ", "an "]:
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = re.sub(r"[^\\w\\s]", "", text)
    return text.strip()


def exact_match(pred: str, gold_answers_raw) -> bool:
    if isinstance(gold_answers_raw, str):
        try:
            golds = ast.literal_eval(gold_answers_raw)
        except Exception:
            golds = [gold_answers_raw]
    else:
        golds = list(gold_answers_raw)
    pred_n = _normalize(pred)
    for gold in golds:
        gold_n = _normalize(str(gold))
        if pred_n in gold_n or gold_n in pred_n:
            return True
    return False"""

replacement = """# ── Exact match (same normalization as src/dataset/build_factual_qa.py) ──────
def normalize_answer(text: str) -> str:
    \"\"\"Lowercase, strip punctuation and articles for exact-match comparison.\"\"\"
    text = text.lower().strip()
    text = re.sub(r\"\\b(a|an|the)\\b\", \" \", text)
    text = re.sub(r\"[^\\w\\s]\", \"\", text)
    text = re.sub(r\"\\s+\", \" \", text).strip()
    return text


def exact_match(predicted: str, gold_answers_raw) -> bool:
    \"\"\"Check if predicted answer matches any of the gold answer aliases.\"\"\"
    if isinstance(gold_answers_raw, str):
        try:
            golds = ast.literal_eval(gold_answers_raw)
        except Exception:
            golds = [gold_answers_raw]
    else:
        golds = list(gold_answers_raw)
    flat_golds = []
    for g in golds:
        if isinstance(g, list):
            flat_golds.extend(str(item) for item in g)
        else:
            flat_golds.append(str(g))
    pred_norm = normalize_answer(predicted)
    for gold in flat_golds:
        gold_norm = normalize_answer(gold)
        if gold_norm and (gold_norm in pred_norm or pred_norm in gold_norm):
            return True
    return False"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
repl_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, repl_norm)
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/run_final_part5_knowledge.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Successfully patched run_final_part5_knowledge.py")
else:
    print("Target not found in run_final_part5_knowledge.py")

