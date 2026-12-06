"""
recompute_variantb.py — Task 1: Fix Variant B labels and AUROC.

The original reproduce_auroc.py used strict case-folded equality vs stored
model_answer (generated.strip().lower() == model_answer.strip().lower()) to
compute "match_rate" and wrote it to 'n_answer_matches_gold' (misleading name)
with a note claiming "Generated answers match stored gold model_answer for most
examples" (false: 44.47% strict match, because Stage 2 used max_new_tokens=12
while deployment used max_new_tokens=8).

This script (CPU-only, from saved checkpoint):
  1. Loads all 1,185 Variant B checkpoint entries and data/processed/labeled_qa.json.
  2. Recomputes Variant B labels from the saved fresh answers using Stage 2's
     exact matcher (src.dataset.build_factual_qa.exact_match: strips punctuation
     and articles a/an/the, checks gold_norm in pred_norm or pred_norm in gold_norm).
  3. Reports AUROC with 95% bootstrap CI (B=2000) on BOTH:
       - recomputed Variant B labels (from fresh generated_answer vs gold_answers)
       - fixed K5b stored-answer labels (v1 reference: 0.7703)
  4. Reports fresh_correct_rate, fraction_identical_strict, and
     fraction_identical_normalized (Stage 2 normalize_answer + whitespace norm),
     plus prefix-match rate (explaining the 8-token vs 12-token truncation).
  5. Renames misleading field 'n_answer_matches_gold' -> 'n_strict_match_model_answer'
     and replaces the false note.
  6. Writes evaluation/results/reproduce_auroc_v2.json (preserves v1).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.build_factual_qa import exact_match, normalize_answer

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CKPT_PATH = OUT_DIR / "reproduce_auroc_checkpoint.json"
V1_PATH = OUT_DIR / "reproduce_auroc_v1.json"
V2_PATH = OUT_DIR / "reproduce_auroc_v2.json"

KAGGLE_AUROC = 0.8233358283612704


def ws_normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def compute_auroc_and_ci(y_true, scores, B=2000, seed=42):
    auroc = float(roc_auc_score(y_true, scores))
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        yt_b = np.array(y_true)[idx]
        sc_b = np.array(scores)[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        boot.append(roc_auc_score(yt_b, sc_b))
    return auroc, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    print("=" * 70)
    print("Task 1: Recompute Variant B labels with Stage 2 exact_match (CPU only)")
    print("=" * 70)

    if not CKPT_PATH.exists():
        print(f"[ERROR] Checkpoint not found: {CKPT_PATH}")
        sys.exit(1)

    ckpt = json.loads(CKPT_PATH.read_bytes())
    vb = ckpt.get("variant_b", [])
    if not vb:
        print("[ERROR] variant_b is empty in checkpoint.")
        sys.exit(1)
    print(f"Loaded {len(vb)} Variant B checkpoint entries.")

    labeled = json.loads((DATA_DIR / "labeled_qa.json").read_bytes())
    gold_map = {i: item.get("gold_answers", []) for i, item in enumerate(labeled)}
    model_answer_map = {i: item.get("model_answer", "") for i, item in enumerate(labeled)}

    y_true_k5b = []
    y_true_recomputed = []
    scores = []
    fresh_correct_flags = []
    strict_match_flags = []
    stage2_norm_eq_flags = []
    ws_norm_eq_flags = []
    prefix_match_flags = []

    for r in vb:
        ei = r["example_idx"]
        gen = r.get("generated_answer", "")
        scores.append(r["score"])
        y_true_k5b.append(r["y_true"])

        # Recompute Variant B correctness using Stage 2 exact_match()
        gold_answers = gold_map.get(ei, [])
        fresh_correct = exact_match(gen, gold_answers)
        fresh_correct_flags.append(fresh_correct)
        y_true_recomputed.append(0 if fresh_correct else 1)

        # Identicality vs stored model_answer
        stored = model_answer_map.get(ei, "")
        strict_match_flags.append(gen.strip().lower() == stored.strip().lower())
        ws_norm_eq_flags.append(ws_normalize(gen) == ws_normalize(stored))
        stage2_norm_eq_flags.append(normalize_answer(gen) == normalize_answer(stored))
        g_lc = gen.strip().lower()
        s_lc = stored.strip().lower()
        prefix_match_flags.append(s_lc.startswith(g_lc) or g_lc.startswith(s_lc))

    auroc_recomp, ci_lo_r, ci_hi_r = compute_auroc_and_ci(y_true_recomputed, scores)
    auroc_k5blbl, ci_lo_k, ci_hi_k = compute_auroc_and_ci(y_true_k5b, scores)

    n = len(vb)
    n_fresh_correct = sum(fresh_correct_flags)
    n_fresh_confab = n - n_fresh_correct
    n_strict = sum(strict_match_flags)
    n_ws_norm = sum(ws_norm_eq_flags)
    n_stage2_norm = sum(stage2_norm_eq_flags)
    n_prefix = sum(prefix_match_flags)

    fresh_correct_rate = n_fresh_correct / n
    strict_rate = n_strict / n
    ws_norm_rate = n_ws_norm / n
    stage2_norm_rate = n_stage2_norm / n
    prefix_rate = n_prefix / n

    n_fresh_correct_ytrue1 = sum(1 for r, fc in zip(vb, fresh_correct_flags) if fc and r["y_true"] == 1)
    n_fresh_wrong_ytrue0 = sum(1 for r, fc in zip(vb, fresh_correct_flags) if not fc and r["y_true"] == 0)

    print(f"\n--- Variant B Results (n={n}) ---")
    print(f"AUROC (recomputed Stage 2 labels) = {auroc_recomp:.6f}  CI [{ci_lo_r:.4f}, {ci_hi_r:.4f}]")
    print(f"AUROC (fixed K5b stored labels)   = {auroc_k5blbl:.6f}  CI [{ci_lo_k:.4f}, {ci_hi_k:.4f}]")
    print(f"fresh_correct_rate (Stage 2 exact_match) = {fresh_correct_rate:.4f} ({n_fresh_correct}/{n})")
    print(f"stored_correct_rate (K5b y_true==0)      = {sum(1 for y in y_true_k5b if y==0)/n:.4f} ({sum(1 for y in y_true_k5b if y==0)}/{n})")
    print(f"fraction_identical_strict                = {strict_rate:.4f} ({n_strict}/{n})")
    print(f"fraction_identical_normalized (Stage 2)  = {stage2_norm_rate:.4f} ({n_stage2_norm}/{n})")
    print(f"fraction_identical_ws_normalized         = {ws_norm_rate:.4f} ({n_ws_norm}/{n})")
    print(f"fraction_prefix_match (8tok vs 12tok)    = {prefix_rate:.4f} ({n_prefix}/{n})")
    print(f"Label shifts: fresh_correct&y1={n_fresh_correct_ytrue1}, fresh_wrong&y0={n_fresh_wrong_ytrue0}")

    v1 = json.loads(V1_PATH.read_bytes()) if V1_PATH.exists() else {}
    v2 = dict(v1)
    v2["variant_b_fresh_generation"] = {
        "n": n,
        "auroc": auroc_recomp,
        "auroc_ci_lo": ci_lo_r,
        "auroc_ci_hi": ci_hi_r,
        "auroc_label_source": "recomputed from saved generated_answer via src.dataset.build_factual_qa.exact_match(generated_answer, gold_answers)",
        "auroc_diff_vs_kaggle": abs(auroc_recomp - KAGGLE_AUROC),
        "auroc_vs_stored_k5b_labels": auroc_k5blbl,
        "auroc_vs_stored_k5b_labels_ci_lo": ci_lo_k,
        "auroc_vs_stored_k5b_labels_ci_hi": ci_hi_k,
        "class_counts_recomputed": {
            "n_correct (label=0)": n_fresh_correct,
            "n_confabulation (label=1)": n_fresh_confab,
            "confabulation_rate": round(n_fresh_confab / n, 6),
        },
        "fresh_correct_rate": round(fresh_correct_rate, 6),
        "n_fresh_correct": n_fresh_correct,
        "fresh_correct_definition": "src.dataset.build_factual_qa.exact_match(generated_answer, gold_answers): strip punctuation and articles (a/an/the), lowercase, check gold_norm in pred_norm or pred_norm in gold_norm",
        "fraction_identical_strict": round(strict_rate, 6),
        "n_strict_match_model_answer": n_strict,
        "fraction_identical_normalized": round(stage2_norm_rate, 6),
        "n_normalized_match_model_answer": n_stage2_norm,
        "fraction_identical_ws_normalized": round(ws_norm_rate, 6),
        "n_ws_normalized_match_model_answer": n_ws_norm,
        "fraction_prefix_match_8tok_vs_12tok": round(prefix_rate, 6),
        "n_prefix_match": n_prefix,
        "_v1_misleading_field_renamed": "v1 named strict equality vs stored model_answer 'n_answer_matches_gold' (527/1185 = 44.47%), which actually measured string equality against stored 12-token model_answer, NOT Stage 2 exact_match against gold_answers[]. Renamed to n_strict_match_model_answer.",
        "note": (
            "Labels recomputed from fresh 8-token generated answers using Stage 2 exact_match() against gold_answers[]. "
            "In v1, only 44.47% (527/1185) strictly matched stored model_answer (NOT 'most examples') because Stage 2 generated "
            "up to max_new_tokens=12 while deployment Variant B stopped at max_new_tokens=8; 99.41% (1178/1185) are an exact prefix "
            "of stored model_answer (the other 7 truncate mid-UTF-8 curly apostrophe). Truncation drops fresh_correct_rate from "
            "27.17% (322/1185) to 21.94% (260/1185) and shifts the last-answer-token position."
        ),
        "n_fresh_correct_ytrue1": n_fresh_correct_ytrue1,
        "n_fresh_wrong_ytrue0": n_fresh_wrong_ytrue0,
    }

    with open(V2_PATH, "w", encoding="utf-8") as f:
        json.dump(v2, f, indent=2)
    print(f"\nSaved -> {V2_PATH}")


if __name__ == "__main__":
    main()
