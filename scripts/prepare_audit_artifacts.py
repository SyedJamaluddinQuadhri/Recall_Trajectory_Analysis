"""
prepare_audit_artifacts.py — Precompute answer token counts and lenient-flagged IDs.

Generates:
1. data/processed/answer_token_counts.json
2. data/processed/lenient_flagged_ids.json
and copies them to evaluation/results/ for standalone accessibility.
"""

import json
import re
import unicodedata
from pathlib import Path
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def strip_diacritics(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))

def normalize_text(text: str) -> str:
    text = strip_diacritics(text).lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def token_f1(pred_str: str, gold_str: str) -> float:
    p_toks = set(pred_str.split())
    g_toks = set(gold_str.split())
    if not p_toks or not g_toks:
        return 0.0
    common = p_toks & g_toks
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)

def main():
    qa_path = PROJECT_ROOT / "data" / "processed" / "labeled_qa.json"
    with open(qa_path, "r", encoding="utf-8") as f:
        qa = json.load(f)

    # 1. Tokenizer for answer token counts
    print("Loading cached Phi-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True, local_files_only=True)

    terminal_punct = {'.', '!', '?', ';', ':'}

    token_counts = []
    hit_cap_exact = []
    hit_cap_proxy = []

    for i, ex in enumerate(qa):
        ans = ex.get("model_answer", "")
        # Tokenizer count
        toks = tokenizer.encode(ans)
        n_toks = len(toks)
        token_counts.append(n_toks)
        hit_cap_exact.append(bool(n_toks >= 12))

        # Proxy 2: no terminal punctuation and >= 8 words
        ans_s = ans.strip()
        words = ans_s.split()
        no_term = len(ans_s) > 0 and ans_s[-1] not in terminal_punct
        ge_8 = len(words) >= 8
        hit_cap_proxy.append(bool(no_term and ge_8))

    n_exact = sum(hit_cap_exact)
    n_proxy = sum(hit_cap_proxy)
    n_overlap = sum(1 for a, b in zip(hit_cap_exact, hit_cap_proxy) if a and b)

    print(f"Total QA examples: {len(qa)}")
    print(f"hit_token_cap (exact >= 12 tokens): {n_exact} / {len(qa)} ({n_exact/len(qa)*100:.2f}%)")
    print(f"hit_token_cap proxy (no term punct & >= 8 words): {n_proxy} / {len(qa)} ({n_proxy/len(qa)*100:.2f}%)")
    print(f"Overlap: {n_overlap}")

    token_counts_data = {
        "n_total": len(qa),
        "token_cap": 12,
        "token_counts": token_counts,
        "hit_token_cap": hit_cap_exact,
        "hit_token_cap_proxy": hit_cap_proxy,
        "summary": {
            "hit_token_cap_exact_count": n_exact,
            "hit_token_cap_proxy_count": n_proxy,
            "overlap_count": n_overlap,
        }
    }

    out_tc_1 = PROJECT_ROOT / "data" / "processed" / "answer_token_counts.json"
    out_tc_2 = PROJECT_ROOT / "evaluation" / "results" / "answer_token_counts.json"
    with open(out_tc_1, "w", encoding="utf-8") as f:
        json.dump(token_counts_data, f, indent=2)
    with open(out_tc_2, "w", encoding="utf-8") as f:
        json.dump(token_counts_data, f, indent=2)
    print(f"Saved answer_token_counts.json to {out_tc_1} and {out_tc_2}")

    # 2. Lenient-flagged IDs from Prompt 2 matcher
    print("\nComputing Prompt 2 lenient matcher flags...")
    flagged_ids = []
    pop_flagged = 0
    triv_flagged = 0

    for i, ex in enumerate(qa):
        if ex.get("label") != "confabulated":
            continue
        p = normalize_text(ex.get("model_answer", ""))
        if not p:
            continue

        golds = ex.get("gold_answers", [])
        if isinstance(golds, str):
            try:
                import ast
                golds = ast.literal_eval(golds)
            except Exception:
                golds = [golds]

        matched = False
        for g in golds:
            gn = normalize_text(str(g))
            if not gn:
                continue
            # Substring with diacritics stripped
            if gn in p or p in gn:
                matched = True
                break
            # Token F1 >= 0.5
            if token_f1(p, gn) >= 0.5:
                matched = True
                break

        if matched:
            flagged_ids.append(i)
            if ex.get("source") == "popqa":
                pop_flagged += 1
            else:
                triv_flagged += 1

    print(f"Flagged IDs count: {len(flagged_ids)} (PopQA={pop_flagged}, TriviaQA={triv_flagged})")

    flagged_data = {
        "n_flagged": len(flagged_ids),
        "popqa_flagged": pop_flagged,
        "triviaqa_flagged": triv_flagged,
        "flagged_indices": flagged_ids,
    }

    out_lf_1 = PROJECT_ROOT / "data" / "processed" / "lenient_flagged_ids.json"
    out_lf_2 = PROJECT_ROOT / "evaluation" / "results" / "lenient_flagged_ids.json"
    with open(out_lf_1, "w", encoding="utf-8") as f:
        json.dump(flagged_data, f, indent=2)
    with open(out_lf_2, "w", encoding="utf-8") as f:
        json.dump(flagged_data, f, indent=2)
    print(f"Saved lenient_flagged_ids.json to {out_lf_1} and {out_lf_2}")


if __name__ == "__main__":
    main()

