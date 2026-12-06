"""
ood_eval.py — Step 6: OOD Evaluation on SciQ (all 1,000 test examples)

Loads SciQ test split, runs Phi-2 4-bit (greedy generate, Stage-2 prompt),
applies the deployment probe, and reports AUROC and AURC with pseudo-labels
derived from exact-match of the generated answer against the gold answer.

Pseudo-label definition:
  correct    (label=0) : gold_answer is an exact substring of generated answer
                         (both lowercased + stripped)
  confabulation (label=1) : otherwise

Usage:
  python ood_eval.py               # full 1000 examples
  python ood_eval.py --smoke 10    # smoke test on 10 examples
  python ood_eval.py --device cpu  # CPU mode (slow but useful for testing)

Output:
  evaluation/results/ood_sciq_v1.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Suppress Hugging Face network ping retries when local weights are cached
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.deploy_phi2_detector import (
    extract_hidden_states_generation,
    load_probe,
    MAX_NEW_TOKENS,
)
from src.instrumentation.model_loader import load_phi2

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_EVERY = 50
CKPT_PATH  = OUT_DIR / "ood_sciq_checkpoint.json"
RESULT_PATH = OUT_DIR / "ood_sciq_v1.json"


# ---------------------------------------------------------------------------
def load_sciq(max_examples: int = 1000):
    """Load SciQ test split from pre-exported JSON or local cache."""
    json_path = OUT_DIR / "sciq_test.json"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        return items[:max_examples]

    # Fallback to local cache if JSON not present
    from datasets import Dataset
    cache_root = Path.home() / ".cache" / "huggingface" / "datasets" / "allenai___sciq"
    arrow_files = list(cache_root.glob("**/sciq-test.arrow")) if cache_root.exists() else []
    if arrow_files:
        ds = Dataset.from_file(str(arrow_files[0]))
        items = [{"question": ex["question"], "correct_answer": ex["correct_answer"], "support": ex.get("support", "")} for ex in ds]
        return items[:max_examples]
    raise FileNotFoundError("SciQ test dataset not found in evaluation/results/sciq_test.json or HF cache")


def pseudo_label(generated: str, gold: str) -> int:
    """0 = correct, 1 = confabulation (by exact-substring match)."""
    gen_lc  = generated.strip().lower()
    gold_lc = gold.strip().lower()
    return 0 if gold_lc in gen_lc else 1


def compute_aurc(y_true, scores):
    """Area under risk-coverage curve (selective prediction metric)."""
    # Sort by ascending score (most confident first → answer)
    order = np.argsort(scores)
    y_sorted = np.array(y_true)[order]
    n = len(y_sorted)
    coverages = []
    risks = []
    for k in range(1, n + 1):
        coverages.append(k / n)
        risks.append(float(np.mean(y_sorted[:k])))
    return float(np.trapz(risks, coverages))


def compute_auroc_and_ci(y_true, scores, B=2000, seed=42):
    from sklearn.metrics import roc_auc_score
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


# ---------------------------------------------------------------------------
def main():
    global CKPT_PATH, RESULT_PATH
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", type=int, default=None,
                   help="Restrict to N examples for a smoke test")
    p.add_argument("--feature-cap", type=int, default=8,
                   help="Max answer tokens used for hidden-state extraction (default: 8; <=0 uncapped)")
    p.add_argument("--tag", type=str, default="12tok_cap8",
                   help="Output tag (default 12tok_cap8 -> ood_sciq_v3_12tok_cap8.json; preserves v1/v2)")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    cap = args.feature_cap if (args.feature_cap is not None and args.feature_cap > 0) else None

    if args.tag == "12tok_cap8":
        CKPT_PATH = OUT_DIR / "ood_sciq_12tok_cap8_checkpoint.json"
        RESULT_PATH = OUT_DIR / "ood_sciq_v3_12tok_cap8.json"
    elif args.tag == "12tok":
        CKPT_PATH = OUT_DIR / "ood_sciq_12tok_checkpoint.json"
        RESULT_PATH = OUT_DIR / "ood_sciq_v2.json"
    elif args.tag != "v1":
        CKPT_PATH = OUT_DIR / f"ood_sciq_{args.tag}_checkpoint.json"
        RESULT_PATH = OUT_DIR / f"ood_sciq_{args.tag}.json"

    max_ex = args.smoke if args.smoke else 1000
    mode   = f"smoke ({max_ex})" if args.smoke else f"full (1000, max_new_tokens={MAX_NEW_TOKENS}, feature_cap={cap})"
    print("=" * 60)
    print(f"Step 6: OOD Evaluation — SciQ test  [{mode}]")
    print("=" * 60)

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2(device=args.device, use_4bit=True)
    model.eval()
    device = next(model.parameters()).device

    probe, scaler, tau, cfg = load_probe()

    print("Loading SciQ test split ...")
    items = load_sciq(max_ex)
    print(f"Loaded {len(items)} SciQ examples.")

    # Load checkpoint
    state = {"results": []}
    if CKPT_PATH.exists() and not args.smoke:
        with open(CKPT_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
        print(f"Checkpoint: {len(state['results'])} already done.")

    done_q = {r["question"] for r in state["results"]}
    to_do  = [x for x in items if x["question"] not in done_q]

    t_start = time.perf_counter()
    for i, x in enumerate(to_do):
        prompt = f"Q: {x['question']}\nA:"
        t0 = time.perf_counter()
        gen_answer, feat, feat_ids = extract_hidden_states_generation(
            model, tokenizer, prompt, device, max_new_tokens=MAX_NEW_TOKENS, feature_cap=cap
        )
        lat = time.perf_counter() - t0

        feat_sc    = scaler.transform(feat.reshape(1, -1))
        risk_score = float(probe.predict_proba(feat_sc)[0, 1])
        label      = pseudo_label(gen_answer, x["correct_answer"])

        state["results"].append({
            "question":       x["question"],
            "correct_answer": x["correct_answer"],
            "generated":      gen_answer,
            "label":          label,
            "risk_score":     risk_score,
            "latency_s":      lat,
            "n_feat_tokens":  len(feat_ids),
        })

        if (i + 1) % CHECKPOINT_EVERY == 0 and not args.smoke:
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed
            print(f"  {i+1}/{len(to_do)}  ({elapsed:.0f}s elapsed, "
                  f"~{(len(to_do)-i-1)/rate/60:.0f} min remaining)")
            with open(CKPT_PATH, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)

    if not args.smoke and to_do:
        with open(CKPT_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    # --- Report ---
    res = state["results"][:max_ex]
    y_true = [r["label"]      for r in res]
    scores = [r["risk_score"] for r in res]
    lats   = [r["latency_s"]  for r in res]

    n_confab  = sum(y_true)
    n_correct = len(y_true) - n_confab
    confab_rate = n_confab / len(y_true)

    if len(set(y_true)) < 2:
        print("[WARN] Only one class in pseudo-labels — AUROC undefined.")
        auroc = ci_lo = ci_hi = None
    else:
        auroc, ci_lo, ci_hi = compute_auroc_and_ci(y_true, scores)

    aurc = compute_aurc(y_true, scores) if len(set(y_true)) >= 2 else None

    out = {
        "dataset": "SciQ test split (allenai/sciq)",
        "hardware": "RTX 2050 (4 GB)" if args.device != "cpu" else "CPU",
        "max_new_tokens": MAX_NEW_TOKENS,
        "feature_cap": cap,
        "n_examples": len(res),
        "class_counts": {
            "n_correct (label=0)":      n_correct,
            "n_confabulation (label=1)": n_confab,
            "confabulation_rate":        round(confab_rate, 4),
        },
        "auroc":       auroc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
        "auroc_ci_width": round(ci_hi - ci_lo, 4) if ci_hi and ci_lo else None,
        "aurc":        aurc,
        "mean_latency_s": float(np.mean(lats)),
        "sd_latency_s":   float(np.std(lats, ddof=1)),
        "pseudo_label_method": (
            "correct_answer (lowercased) is an exact substring of generated answer (lowercased)"
        ),
        "limitations": [
            "Pseudo-labels are noisy: SciQ answers may be phrased differently from generated text.",
            "Domain shift: SciQ is science QA; Phi-2 was not fine-tuned on this domain.",
            "Probe was trained on TriviaQA + PopQA (factoid recall); transfer to SciQ is unvalidated.",
            "No ground-truth confabulation annotation; label noise may bias AUROC.",
            "CI width may be wide due to class imbalance in pseudo-labels.",
        ],
        "note": "smoke test" if args.smoke else "full evaluation",
    }

    path = RESULT_PATH if not args.smoke else OUT_DIR / "ood_sciq_smoke.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n--- Results ---")
    print(f"n={len(res)}  confab_rate={confab_rate:.3f}  "
          f"(n_confab={n_confab}, n_correct={n_correct})")
    print(f"AUROC:  {auroc:.4f}  CI: [{ci_lo:.4f}, {ci_hi:.4f}]  "
          f"width={ci_hi-ci_lo:.4f}" if auroc else "AUROC: undefined")
    print(f"AURC:   {aurc:.4f}" if aurc else "AURC: undefined")
    print(f"Latency: {np.mean(lats):.2f}±{np.std(lats,ddof=1):.2f} s/ex")
    print(f"\nSaved → {path}")


if __name__ == "__main__":
    main()
