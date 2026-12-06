"""
k7_sensitivity.py — Task 4: K7 normalized clustering sensitivity analysis.

Reads the K7 checkpoint (which contains sample_answers for all 1185 examples)
and recomputes cluster entropy with TWO clustering methods:

  Primary (original): raw greedy decoded strings, case-folded + stripped.
  Sensitivity (new):  normalized clustering — group answers by their first
                      word(s) after lowercasing and removing punctuation.
                      This collapses minor surface variation while preserving
                      semantically distinct answers.

Also:
  - Runs local sampling latency benchmark on 100 queries (instead of 10).
  - Writes evaluation/results/k7_sensitivity.json

Usage:
  python k7_sensitivity.py               # sensitivity from checkpoint + 100-query latency
  python k7_sensitivity.py --no-latency  # skip GPU latency (checkpoint analysis only)
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
K5B_DIR = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
K7_CKPT  = PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_checkpoint.json"

N_LATENCY_EXAMPLES = 100
K_SAMPLES           = 5
TEMPERATURE         = 0.8
MAX_TOKENS          = 8
RANDOM_SEED         = 42


# ---------------------------------------------------------------------------
def cluster_entropy_raw(decoded_list):
    """Original K7 method: strip + lowercase."""
    counts = Counter(s.strip().lower() for s in decoded_list)
    n = sum(counts.values())
    return -sum((c / n) * math.log(c / n + 1e-12) for c in counts.values())


def normalize_first_3_words(text: str) -> str:
    """First-3-words prefix clustering: lowercase, remove punctuation, collapse whitespace,
    take first 3 words (collapses trailing words/surface variations beyond word 3)."""
    t = text.strip().lower()
    t = re.sub(r"[^\w\s]", "", t)       # remove punctuation
    t = re.sub(r"\s+", " ", t).strip()  # collapse whitespace
    words = t.split()[:3]               # first 3 words
    return " ".join(words) if words else "<empty>"


def normalize_for_containment(text: str) -> str:
    """Normalize text for containment clustering: lowercase, strip punctuation, collapse whitespace."""
    t = text.strip().lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def cluster_entropy_normalized(decoded_list):
    """First-3-words prefix clustering: group by normalize_first_3_words()."""
    counts = Counter(normalize_first_3_words(s) for s in decoded_list)
    n = sum(counts.values())
    return -sum((c / n) * math.log(c / n + 1e-12) for c in counts.values())


def cluster_entropy_containment(decoded_list):
    """Containment-based clustering: group two non-empty normalized sample answers into
    the same cluster if one is a substring of the other (connected components via union-find)."""
    norms = [normalize_for_containment(s) for s in decoded_list]
    n = len(norms)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = norms[i], norms[j]
            if not ni and not nj:
                union(i, j)
            elif ni and nj and (ni in nj or nj in ni):
                union(i, j)

    counts = Counter(find(i) for i in range(n))
    return -sum((c / n) * math.log(c / n + 1e-12) for c in counts.values())


def compute_auroc_and_ci(y_true, scores, B=2000, seed=42):
    from sklearn.metrics import roc_auc_score
    if len(set(y_true)) < 2:
        return None, None, None
    auroc = float(roc_auc_score(y_true, scores))
    rng   = np.random.RandomState(seed)
    n     = len(y_true)
    boot  = []
    for _ in range(B):
        idx  = rng.randint(0, n, n)
        yt_b = np.array(y_true)[idx]
        sc_b = np.array(scores)[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        boot.append(roc_auc_score(yt_b, sc_b))
    return auroc, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ---------------------------------------------------------------------------
def run_sensitivity():
    """Recompute cluster entropy from saved sample_answers in K7 checkpoint."""
    print("Loading K7 checkpoint ...")
    if not K7_CKPT.exists():
        print(f"[ERROR] K7 checkpoint not found: {K7_CKPT}")
        return None

    ckpt = json.loads(K7_CKPT.read_bytes())
    results = ckpt.get("results", [])
    if not results:
        print("[ERROR] No results in K7 checkpoint.")
        return None
    print(f"Loaded {len(results)} K7 entries.")

    y_true       = []
    entropy_raw  = []
    entropy_3w   = []
    entropy_cont = []

    for r in results:
        samples = r.get("sample_answers", [])
        if not samples:
            v = r.get("cluster_entropy", 0.0)
            entropy_raw.append(v)
            entropy_3w.append(v)
            entropy_cont.append(v)
        else:
            entropy_raw.append(cluster_entropy_raw(samples))
            entropy_3w.append(cluster_entropy_normalized(samples))
            entropy_cont.append(cluster_entropy_containment(samples))
        y_true.append(r["y_true"])

    auroc_raw,  ci_lo_raw,  ci_hi_raw  = compute_auroc_and_ci(y_true, entropy_raw)
    auroc_3w,   ci_lo_3w,   ci_hi_3w   = compute_auroc_and_ci(y_true, entropy_3w)
    auroc_cont, ci_lo_cont, ci_hi_cont = compute_auroc_and_ci(y_true, entropy_cont)

    print(f"\n--- Sensitivity: Cluster Entropy ---")
    print(f"Primary   (raw strip+lower):             AUROC={auroc_raw:.4f}  CI [{ci_lo_raw:.4f}, {ci_hi_raw:.4f}]")
    print(f"Variant 1 (first-3-words prefix clust.): AUROC={auroc_3w:.4f}  CI [{ci_lo_3w:.4f}, {ci_hi_3w:.4f}]")
    print(f"Variant 2 (containment-based clust.):    AUROC={auroc_cont:.4f}  CI [{ci_lo_cont:.4f}, {ci_hi_cont:.4f}]")

    corr_3w   = float(np.corrcoef(entropy_raw, entropy_3w)[0, 1])
    corr_cont = float(np.corrcoef(entropy_raw, entropy_cont)[0, 1])
    print(f"Pearson correlation vs primary: first-3-words={corr_3w:.4f}, containment={corr_cont:.4f}")

    return {
        "primary_auroc":    auroc_raw,
        "primary_ci_lo":    ci_lo_raw,
        "primary_ci_hi":    ci_hi_raw,
        "primary_method":   "cluster_entropy_raw: strip().lower() on each sample answer (k7_runner.py max_new_tokens=8)",
        "first_3_words_prefix_clustering": {
            "auroc": auroc_3w,
            "ci_lo": ci_lo_3w,
            "ci_hi": ci_hi_3w,
            "method": "first-3-words prefix clustering: lowercase, strip punctuation, collapse whitespace, take first 3 words",
            "correlation_vs_primary": corr_3w,
        },
        "containment_based_clustering": {
            "auroc": auroc_cont,
            "ci_lo": ci_lo_cont,
            "ci_hi": ci_hi_cont,
            "method": "containment-based clustering: connected components over normalized (lowercase, punctuation-stripped) sample pairs where one is a substring of the other",
            "correlation_vs_primary": corr_cont,
        },
        "sensitivity_name":   "first-3-words prefix clustering",
        "sensitivity_auroc":  auroc_3w,
        "sensitivity_ci_lo":  ci_lo_3w,
        "sensitivity_ci_hi":  ci_hi_3w,
        "sensitivity_method": "first-3-words prefix clustering: lowercase, remove punctuation, collapse whitespace, take first 3 words",
        "correlation_raw_vs_normalized": corr_3w,
        "n": len(results),
        "k7_token_setting": 8,
        "k7_8_vs_12_token_cost_note": (
            "K7 (k7_runner.py line 29) and local calibration (k7_local_measure.py, k7_sensitivity.py) ran greedy + k=5 stochastic samples at max_new_tokens=8 "
            "(Kaggle T4: 3.007 s/ex = 62 min total; RTX 2050 n=100: 3.995 s/ex). Raising max_new_tokens from 8 to 12 increases the per-sample token cap by 1.5x across "
            "6 generation calls per query (~44.5% of greedy answers already stop within <=8 tokens, while longer answers use up to 12), yielding an expected cost increase of "
            "~1.2x-1.5x (~3.6-4.5 s/ex or ~75-93 min on Kaggle T4; ~4.8-6.0 s/ex on RTX 2050). Ready to rerun K7 at 12 tokens on Kaggle upon user approval."
        ),
        "note": (
            "Primary is the K7 original (raw strip+lower); sensitivity variants test first-3-words prefix clustering and containment-based clustering on saved k7_checkpoint.json samples."
        ),
    }


# ---------------------------------------------------------------------------
def run_local_latency():
    """Measure sampling latency on 100 examples (task 4 requirement)."""
    import torch
    from src.instrumentation.model_loader import load_phi2

    print(f"\n--- Local Sampling Latency (n={N_LATENCY_EXAMPLES}, k={K_SAMPLES}) ---")

    labeled  = json.loads((DATA_DIR / "labeled_qa.json").read_bytes())
    heldout  = json.loads((K5B_DIR / "k5b_heldout_predictions.json").read_bytes())["m14_full_40k"]
    heldout  = sorted(heldout, key=lambda x: x["example_idx"])

    rng    = np.random.RandomState(RANDOM_SEED)
    sample = [heldout[i] for i in rng.choice(len(heldout), N_LATENCY_EXAMPLES, replace=False)]

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2()
    model.eval()
    device = next(model.parameters()).device
    print(f"Device: {device}")

    rows = []
    for i, h in enumerate(sample):
        item   = labeled[h["example_idx"]]
        prompt = f"Q: {item['question']}\nA:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        # Greedy
        with torch.no_grad():
            g_out = model.generate(
                **inputs, max_new_tokens=MAX_TOKENS,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        g_text = tokenizer.decode(
            g_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).split("\n")[0].strip()

        # K stochastic samples
        sample_texts = []
        for _ in range(K_SAMPLES):
            with torch.no_grad():
                s_out = model.generate(
                    **inputs, max_new_tokens=MAX_TOKENS,
                    do_sample=True, temperature=TEMPERATURE,
                    pad_token_id=tokenizer.eos_token_id,
                )
            s_text = tokenizer.decode(
                s_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).split("\n")[0].strip()
            sample_texts.append(s_text)

        lat = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None

        rows.append({
            "example_idx":     h["example_idx"],
            "latency_s":       lat,
            "peak_vram_mb":    peak_vram,
            "cluster_entropy_raw":         cluster_entropy_raw(sample_texts),
            "cluster_entropy_3w_prefix":   cluster_entropy_normalized(sample_texts),
            "cluster_entropy_containment": cluster_entropy_containment(sample_texts),
        })

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{N_LATENCY_EXAMPLES}  lat={lat:.2f}s  "
                  f"vram={peak_vram:.0f}MB" if peak_vram else
                  f"  {i+1}/{N_LATENCY_EXAMPLES}  lat={lat:.2f}s")

    lats = [r["latency_s"] for r in rows]
    vrms = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] is not None]

    result = {
        "hardware":              "RTX 2050 (4 GB)",
        "n_examples":            N_LATENCY_EXAMPLES,
        "k_samples":             K_SAMPLES,
        "temperature":           TEMPERATURE,
        "latency_per_example_s": float(np.mean(lats)),
        "latency_sd":            float(np.std(lats, ddof=1)),
        "latency_min_s":         float(np.min(lats)),
        "latency_max_s":         float(np.max(lats)),
        "peak_vram_mean_mb":     float(np.mean(vrms)) if vrms else None,
        "per_example":           rows,
        "note": f"100-query latency benchmark on RTX 2050; k={K_SAMPLES}, T={TEMPERATURE}",
    }

    print(f"\nLatency: {result['latency_per_example_s']:.3f} +/- {result['latency_sd']:.3f} s/ex")
    print(f"Range: [{result['latency_min_s']:.2f}, {result['latency_max_s']:.2f}] s")

    return result


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-latency", action="store_true",
                   help="Skip GPU latency benchmark (sensitivity analysis only)")
    args = p.parse_args()

    print("=" * 70)
    print("Task 4: K7 Normalized Clustering Sensitivity + Local Latency (100q)")
    print("=" * 70)

    sensitivity = run_sensitivity()
    out_path = OUT_DIR / "k7_sensitivity.json"
    latency_100q = None

    if args.no_latency:
        # Preserve existing 100q latency benchmark if already measured
        if out_path.exists():
            prev = json.loads(out_path.read_bytes())
            latency_100q = prev.get("k7_latency_100q")
    else:
        try:
            latency_100q = run_local_latency()
        except Exception:
            import traceback
            traceback.print_exc()
            print("[WARN] Latency benchmark failed; sensitivity results still saved.")

    out = {
        "k7_sensitivity": sensitivity,
        "k7_latency_100q": latency_100q,
    }

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    main()
