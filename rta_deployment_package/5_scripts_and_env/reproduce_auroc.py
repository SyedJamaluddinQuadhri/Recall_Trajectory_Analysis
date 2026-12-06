"""
reproduce_auroc.py — Step 3: Reproduction Check (RTX 2050)

Two variants on all 1,185 held-out examples:

Variant A — Teacher-forced (K1-identical):
  Build teacher-forced input from stored gold model_answer,
  one forward pass, extract 40,960-dim feature,
  apply deployment probe.
  Expected AUROC ≈ 0.8233 ± 0.002.

Variant B — Fresh-generation:
  Greedy generate new answer,
  one cached forward pass for last-answer-token states,
  apply same probe.
  AUROC may differ when generated ≠ gold answer.

Checkpoint every 100 examples (restartable).
Output: evaluation/results/reproduce_auroc_v1.json
"""

import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.deploy_phi2_detector import (
    extract_hidden_states_generation,
    extract_hidden_states_teacher_forced,
    load_probe,
    LAYERS,
    MAX_NEW_TOKENS,
)
from src.instrumentation.model_loader import load_phi2

from src.dataset.build_factual_qa import exact_match, normalize_answer

K5B_DIR    = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
DATA_DIR   = PROJECT_ROOT / "data" / "processed"
OUT_DIR    = PROJECT_ROOT / "evaluation" / "results"
CKPT_PATH  = OUT_DIR / "reproduce_auroc_checkpoint.json"
RESULT_PATH = OUT_DIR / "reproduce_auroc_v1.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KAGGLE_AUROC = 0.8233358283612704
CHECKPOINT_EVERY = 100

# ---------------------------------------------------------------------------
def load_held_out():
    heldout = json.load(open(K5B_DIR / "k5b_heldout_predictions.json"))["m14_full_40k"]
    labeled = json.load(open(DATA_DIR / "labeled_qa.json", encoding="utf-8"))
    # Sort by example_idx for reproducibility
    heldout = sorted(heldout, key=lambda x: x["example_idx"])
    items = []
    for p in heldout:
        item = labeled[p["example_idx"]]
        items.append({
            "example_idx":  p["example_idx"],
            "y_true":       p["y_true"],
            "k5b_score":    p["score"],
            "question":     item["question"],
            "model_answer": item.get("model_answer", ""),
            "gold_answers": item.get("gold_answers", []),
            "source":       item.get("source", ""),
        })
    return items


def load_checkpoint():
    if CKPT_PATH.exists():
        return json.load(open(CKPT_PATH))
    return {"variant_a": [], "variant_b": []}


def save_checkpoint(state):
    with open(CKPT_PATH, "w") as f:
        json.dump(state, f)


# ---------------------------------------------------------------------------
def compute_auroc_and_ci(y_true, scores, B=2000, seed=42):
    auroc = float(roc_auc_score(y_true, scores))
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        if len(np.unique(np.array(y_true)[idx])) < 2:
            continue
        boot.append(roc_auc_score(np.array(y_true)[idx], np.array(scores)[idx]))
    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    return auroc, ci_lo, ci_hi


# ---------------------------------------------------------------------------
def run_variant_a(model, tokenizer, probe, scaler, items, state, device):
    """Teacher-forced — K1-identical."""
    done_idxs = {r["example_idx"] for r in state["variant_a"]}
    to_do = [x for x in items if x["example_idx"] not in done_idxs]
    if not to_do:
        print("Variant A already complete (checkpoint found).")
        return

    print(f"\n--- Variant A (teacher-forced): {len(to_do)} remaining ---")
    t_start = time.perf_counter()
    for i, x in enumerate(to_do):
        prompt = f"Q: {x['question']}\nA:"
        gold_ids = tokenizer(x["model_answer"], add_special_tokens=False).input_ids
        if not gold_ids:
            gold_ids = [tokenizer.eos_token_id]

        feat = extract_hidden_states_teacher_forced(model, tokenizer, prompt, gold_ids, device)
        feat_sc = scaler.transform(feat.reshape(1, -1))
        score = float(probe.predict_proba(feat_sc)[0, 1])

        state["variant_a"].append({
            "example_idx": x["example_idx"],
            "y_true":      x["y_true"],
            "score":       score,
            "k5b_score":   x["k5b_score"],
            "source":      x["source"],
        })

        if (i + 1) % CHECKPOINT_EVERY == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  Variant A: {i+1}/{len(to_do)}  ({elapsed:.0f}s elapsed)")
            save_checkpoint(state)

    save_checkpoint(state)
    print("Variant A complete.")


def run_variant_b(model, tokenizer, probe, scaler, items, state, device, feature_cap=8):
    """Fresh-generation."""
    done_idxs = {r["example_idx"] for r in state["variant_b"]}
    to_do = [x for x in items if x["example_idx"] not in done_idxs]
    if not to_do:
        print("Variant B already complete (checkpoint found).")
        return

    print(f"\n--- Variant B (fresh-generation, max_new_tokens={MAX_NEW_TOKENS}, feature_cap={feature_cap}): {len(to_do)} remaining ---")
    t_start = time.perf_counter()
    for i, x in enumerate(to_do):
        prompt = f"Q: {x['question']}\nA:"
        gen_answer, feat, feat_ids = extract_hidden_states_generation(
            model, tokenizer, prompt, device, max_new_tokens=MAX_NEW_TOKENS, feature_cap=feature_cap
        )
        feat_sc = scaler.transform(feat.reshape(1, -1))
        score = float(probe.predict_proba(feat_sc)[0, 1])
        answer_matches = (gen_answer.strip().lower() == x["model_answer"].strip().lower())
        fresh_correct = exact_match(gen_answer, x.get("gold_answers", []))

        state["variant_b"].append({
            "example_idx":        x["example_idx"],
            "y_true":             x["y_true"],
            "y_true_recomputed":  0 if fresh_correct else 1,
            "fresh_correct":      fresh_correct,
            "score":              score,
            "k5b_score":          x["k5b_score"],
            "source":             x["source"],
            "answer_matches":     answer_matches,
            "generated_answer":   gen_answer,
            "n_feat_tokens":      len(feat_ids),
        })

        if (i + 1) % CHECKPOINT_EVERY == 0:
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed
            remaining = (len(to_do) - i - 1) / rate
            print(f"  Variant B: {i+1}/{len(to_do)}  ({elapsed:.0f}s elapsed, "
                  f"~{remaining/60:.0f} min remaining)")
            save_checkpoint(state)

    save_checkpoint(state)
    print("Variant B complete.")


# ---------------------------------------------------------------------------
def compile_results(state, feature_cap=None):
    out = {"kaggle_auroc": KAGGLE_AUROC, "feature_cap": feature_cap}

    # Variant A
    va = state.get("variant_a", [])
    if va:
        y_a    = [r["y_true"] for r in va]
        sc_a   = [r["score"]  for r in va]
        k5b_a  = [r["k5b_score"] for r in va]
        auroc_a, ci_a_lo, ci_a_hi = compute_auroc_and_ci(y_a, sc_a)
        score_mae_a = float(np.mean(np.abs(np.array(sc_a) - np.array(k5b_a))))
        out["variant_a_teacher_forced"] = {
            "n": len(va),
            "auroc": auroc_a,
            "auroc_ci_lo": ci_a_lo,
            "auroc_ci_hi": ci_a_hi,
            "auroc_diff_vs_kaggle": abs(auroc_a - KAGGLE_AUROC),
            "score_mae_vs_k5b": score_mae_a,
            "note": (
                "AUROC matches Kaggle" if abs(auroc_a - KAGGLE_AUROC) <= 0.002
                else f"Discrepancy {abs(auroc_a - KAGGLE_AUROC):.4f} > 0.002; "
                     "likely caused by single-model vs 5-fold nested-CV score differences"
            ),
        }

    # Variant B
    vb = state.get("variant_b", [])
    if vb:
        items_map = {it["example_idx"]: it for it in load_held_out()}
        y_b_k5b = [r["y_true"] for r in vb]
        sc_b    = [r["score"]  for r in vb]
        y_b_recomp = []
        n_strict = 0
        n_norm   = 0
        n_prefix = 0
        for r in vb:
            it = items_map[r["example_idx"]]
            fc = exact_match(r["generated_answer"], it["gold_answers"])
            y_b_recomp.append(0 if fc else 1)
            stored = it["model_answer"]
            if r["generated_answer"].strip().lower() == stored.strip().lower():
                n_strict += 1
            if normalize_answer(r["generated_answer"]) == normalize_answer(stored):
                n_norm += 1
            g_lc = r["generated_answer"].strip().lower()
            s_lc = stored.strip().lower()
            if s_lc.startswith(g_lc) or g_lc.startswith(s_lc):
                n_prefix += 1
        n_vb = len(vb)
        n_fresh_correct = sum(1 for y in y_b_recomp if y == 0)
        auroc_b_recomp, ci_r_lo, ci_r_hi = compute_auroc_and_ci(y_b_recomp, sc_b)
        auroc_b_k5b,    ci_k_lo, ci_k_hi = compute_auroc_and_ci(y_b_k5b, sc_b)
        sc_arr = np.array(sc_b, dtype=np.float64)
        k5b_arr = np.array([r["k5b_score"] for r in vb], dtype=np.float64)
        y_rec_arr = np.array(y_b_recomp)
        diff_arr = sc_arr - k5b_arr
        taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        cov_by_tau, acc_by_tau, n_ans_by_tau = {}, {}, {}
        for t in taus:
            mask = sc_arr < t
            cov_by_tau[str(t)] = round(float(np.mean(mask)), 4)
            n_ans_by_tau[str(t)] = int(mask.sum())
            acc_by_tau[str(t)] = round(float(np.mean(y_rec_arr[mask] == 0)), 4) if mask.sum() > 0 else None
        out["max_new_tokens"] = MAX_NEW_TOKENS
        out["variant_b_fresh_generation"] = {
            "n": n_vb,
            "max_new_tokens": MAX_NEW_TOKENS,
            "feature_cap": feature_cap,
            "auroc": auroc_b_recomp,
            "auroc_ci_lo": ci_r_lo,
            "auroc_ci_hi": ci_r_hi,
            "auroc_label_source": "recomputed via src.dataset.build_factual_qa.exact_match(generated_answer, gold_answers)",
            "auroc_diff_vs_kaggle": abs(auroc_b_recomp - KAGGLE_AUROC),
            "auroc_vs_stored_k5b_labels": auroc_b_k5b,
            "auroc_vs_stored_k5b_labels_ci_lo": ci_k_lo,
            "auroc_vs_stored_k5b_labels_ci_hi": ci_k_hi,
            "score_shift_vs_k5b": {
                "mean_shift_local_minus_k5b": round(float(np.mean(diff_arr)), 6),
                "mae": round(float(np.mean(np.abs(diff_arr))), 6),
                "rmse": round(float(np.sqrt(np.mean(diff_arr ** 2))), 6),
                "std": round(float(np.std(diff_arr)), 6),
                "max_abs_shift": round(float(np.max(np.abs(diff_arr))), 6),
                "pearson_r": round(float(np.corrcoef(sc_arr, k5b_arr)[0, 1]), 6),
            },
            "coverage_accuracy_by_tau": {
                "taus": taus,
                "coverage": cov_by_tau,
                "accuracy": acc_by_tau,
                "n_answered": n_ans_by_tau,
            },
            "class_counts_recomputed": {
                "n_correct (label=0)": n_fresh_correct,
                "n_confabulation (label=1)": n_vb - n_fresh_correct,
                "confabulation_rate": round((n_vb - n_fresh_correct) / n_vb, 6),
            },
            "fresh_correct_rate": round(n_fresh_correct / n_vb, 6),
            "n_fresh_correct": n_fresh_correct,
            "fraction_identical_strict": round(n_strict / n_vb, 6),
            "n_strict_match_model_answer": n_strict,
            "fraction_identical_normalized": round(n_norm / n_vb, 6),
            "n_normalized_match_model_answer": n_norm,
            "fraction_prefix_match": round(n_prefix / n_vb, 6),
            "n_prefix_match": n_prefix,
        }
    return out


# ---------------------------------------------------------------------------
def main():
    global CKPT_PATH, RESULT_PATH
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["a", "b", "both"], default="both",
                   help="Which variant to run (default: both)")
    p.add_argument("--feature-cap", type=int, default=8,
                   help="Max answer tokens used for hidden-state extraction (default: 8, matches K1 stored ids; <=0 uncapped)")
    p.add_argument("--tag", type=str, default="12tok_cap8",
                   help="Output tag (default 12tok_cap8 -> _v4_12tok_cap8; preserves v1/v2/v3 appendices)")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    cap = args.feature_cap if (args.feature_cap is not None and args.feature_cap > 0) else None

    if args.tag == "12tok_cap8":
        CKPT_PATH   = OUT_DIR / "reproduce_auroc_12tok_cap8_checkpoint.json"
        RESULT_PATH = OUT_DIR / "reproduce_auroc_v4_12tok_cap8.json"
    elif args.tag == "12tok":
        CKPT_PATH   = OUT_DIR / "reproduce_auroc_12tok_checkpoint.json"
        RESULT_PATH = OUT_DIR / "reproduce_auroc_v3.json"
    elif args.tag != "v1":
        CKPT_PATH   = OUT_DIR / f"reproduce_auroc_{args.tag}_checkpoint.json"
        RESULT_PATH = OUT_DIR / f"reproduce_auroc_{args.tag}.json"

    probe, scaler, tau, cfg = load_probe()
    items = load_held_out()
    state = load_checkpoint()

    print(f"Loaded {len(items)} held-out examples. max_new_tokens={MAX_NEW_TOKENS}, feature_cap={cap}")
    print(f"Checkpoint: Variant A done={len(state.get('variant_a', []))}, "
          f"Variant B done={len(state.get('variant_b', []))}")

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2(device=args.device, use_4bit=True)
    model.eval()
    device = next(model.parameters()).device

    if args.variant in ("a", "both"):
        run_variant_a(model, tokenizer, probe, scaler, items, state, device)

    if args.variant in ("b", "both"):
        run_variant_b(model, tokenizer, probe, scaler, items, state, device, feature_cap=cap)

    # Save and display compiled results for whatever variants have run
    results = compile_results(state, feature_cap=cap)
    with open(RESULT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {RESULT_PATH}")

    if "variant_a_teacher_forced" in results:
        res_a = results["variant_a_teacher_forced"]
        print(f"\n=== Variant A (Teacher-Forced Reproduction) ===")
        print(f"  Examples evaluated: {res_a['n']}/1185")
        print(f"  AUROC:              {res_a['auroc']:.6f}  (95% CI: [{res_a['auroc_ci_lo']:.4f}, {res_a['auroc_ci_hi']:.4f}])")
        print(f"  Kaggle reference:   {KAGGLE_AUROC:.6f}")
        print(f"  Absolute diff:      {res_a['auroc_diff_vs_kaggle']:.6f} (target <= 0.002)")
        print(f"  Score MAE vs K5b:   {res_a['score_mae_vs_k5b']:.6f}")
        print(f"  Gate Status:        {'PASSED' if res_a['auroc_diff_vs_kaggle'] <= 0.002 else 'FLAGGED'}")

    if "variant_b_fresh_generation" in results:
        res_b = results["variant_b_fresh_generation"]
        print(f"\n=== Variant B (Fresh-Generation Evaluation, max_new_tokens={MAX_NEW_TOKENS}) ===")
        print(f"  Examples evaluated:         {res_b['n']}/1185")
        print(f"  AUROC (Stage 2 exact_match):{res_b['auroc']:.6f}  (95% CI: [{res_b['auroc_ci_lo']:.4f}, {res_b['auroc_ci_hi']:.4f}])")
        print(f"  AUROC (K5b stored labels):  {res_b['auroc_vs_stored_k5b_labels']:.6f}  (95% CI: [{res_b['auroc_vs_stored_k5b_labels_ci_lo']:.4f}, {res_b['auroc_vs_stored_k5b_labels_ci_hi']:.4f}])")
        print(f"  Fresh correct rate:         {res_b['fresh_correct_rate']*100:.2f}% ({res_b['n_fresh_correct']}/{res_b['n']})")
        print(f"  Identical strict / norm:    {res_b['fraction_identical_strict']*100:.2f}% ({res_b['n_strict_match_model_answer']}) / {res_b['fraction_identical_normalized']*100:.2f}% ({res_b['n_normalized_match_model_answer']})")


if __name__ == "__main__":
    main()
