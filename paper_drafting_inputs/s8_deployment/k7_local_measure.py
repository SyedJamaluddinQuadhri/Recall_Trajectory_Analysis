"""
k7_local_measure.py — RTX 2050 latency measurement cell for K7.

Runs 10 held-out examples × 5 samples on the local GPU and writes
evaluation/results/k7_rtx2050_latency.json for the cost figure.

Usage:
  python scripts/deployment/k7_local_measure.py
"""

import json
import math
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.instrumentation.model_loader import load_phi2
from transformers import AutoTokenizer

K5B_DIR  = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR  = PROJECT_ROOT / "evaluation" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_EXAMPLES   = 10
K_SAMPLES    = 5
TEMPERATURE  = 0.8
MAX_TOKENS   = 8
RANDOM_SEED  = 42


def cluster_entropy(decoded_list):
    counts = Counter(s.strip().lower() for s in decoded_list)
    n = sum(counts.values())
    return -sum((c / n) * math.log(c / n + 1e-12) for c in counts.values())


@torch.no_grad()
def compute_nll(model, tokenizer, prompt, answer_text, device):
    p_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    a_ids = tokenizer(answer_text, add_special_tokens=False).input_ids
    if not a_ids:
        return 0.0
    full_ids = torch.tensor([p_ids + a_ids], device=device)
    labels = full_ids.clone()
    labels[0, :len(p_ids)] = -100
    out = model(input_ids=full_ids, labels=labels)
    return float(out.loss.item())


def main():
    print("K7 Local Measurement — RTX 2050 latency")
    print(f"n_examples={N_EXAMPLES}, k_samples={K_SAMPLES}, temperature={TEMPERATURE}")

    labeled  = json.load(open(DATA_DIR / "labeled_qa.json"))
    heldout  = json.load(open(K5B_DIR / "k5b_heldout_predictions.json"))["m14_full_40k"]
    heldout  = sorted(heldout, key=lambda x: x["example_idx"])

    rng = np.random.RandomState(RANDOM_SEED)
    sample = [heldout[i] for i in rng.choice(len(heldout), N_EXAMPLES, replace=False)]

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2()
    model.eval()
    device = next(model.parameters()).device
    print(f"Device: {device}")

    rows = []
    for h in sample:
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
            g_out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).split("\n")[0].strip()

        # 5 stochastic samples
        sample_texts = []
        for _ in range(K_SAMPLES):
            with torch.no_grad():
                s_out = model.generate(
                    **inputs, max_new_tokens=MAX_TOKENS,
                    do_sample=True, temperature=TEMPERATURE,
                    pad_token_id=tokenizer.eos_token_id,
                )
            s_text = tokenizer.decode(
                s_out[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).split("\n")[0].strip()
            sample_texts.append(s_text)

        lat = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None

        rows.append({
            "example_idx": h["example_idx"],
            "latency_s":   lat,
            "peak_vram_mb": peak_vram,
            "cluster_entropy": cluster_entropy(sample_texts),
        })
        print(f"  ex={h['example_idx']:5d}  lat={lat:.2f}s  "
              f"vram={peak_vram:.0f}MB  entropy={rows[-1]['cluster_entropy']:.3f}")

    lats  = [r["latency_s"]   for r in rows]
    vrms  = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] is not None]

    out = {
        "hardware":              "RTX 2050 (4 GB)",
        "n_examples":            N_EXAMPLES,
        "k_samples":             K_SAMPLES,
        "temperature":           TEMPERATURE,
        "latency_per_example_s": float(np.mean(lats)),
        "latency_sd":            float(np.std(lats, ddof=1)),
        "peak_vram_mean_mb":     float(np.mean(vrms)) if vrms else None,
        "per_example":           rows,
        "note": (
            f"Extrapolated to 1185 examples: ~{np.mean(lats)*1185/60:.0f} min on RTX 2050"
        ),
    }

    path = OUT_DIR / "k7_rtx2050_latency.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {path}")
    print(f"Mean latency: {out['latency_per_example_s']:.2f}±{out['latency_sd']:.2f} s/ex")
    print(f"Extrapolated full run: ~{out['latency_per_example_s']*1185/60:.0f} min")


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
