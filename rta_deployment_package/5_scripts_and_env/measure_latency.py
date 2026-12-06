"""
measure_latency.py — Step 2: Latency / VRAM / CPU-RAM benchmark (RTX 2050)

Runs 100 held-out queries under three modes and records per-query metrics.

Modes (run sequentially on the SAME 100 examples):
  baseline  — Phi-2 4-bit generate only
  detector  — generate + 1 cached forward + probe inference
  rta       — generate + tuned-lens trajectory + Stage 3 classifier

Output:
  evaluation/results/latency_v1.csv           (per-query)
  evaluation/results/latency_summary_v1.json  (mean ± SD table)
"""

import csv
import json
import os
import pickle
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
from typing import List

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.deploy_phi2_detector import (
    extract_hidden_states_generation,
    load_probe,
    LAYERS,
    MAX_NEW_TOKENS,
)
from src.instrumentation.model_loader import load_phi2, get_model_structure
from src.instrumentation.trajectory_extractor import extract_trajectory
from src.instrumentation.tuned_lens import load_tuned_lens
from src.features.shape_descriptors import extract_all_descriptors
from src.classifier.trajectory_classifier import TrajectoryClassifier, FEATURE_ORDER

# ---------------------------------------------------------------------------
N_QUERIES   = 100
RANDOM_SEED = 42
OUT_DIR     = PROJECT_ROOT / "evaluation" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEPLOY_DIR  = PROJECT_ROOT / "models" / "deployment"
K5B_DIR     = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
MODEL_DIR   = PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def cpu_ram_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def sample_held_out(n: int) -> List[dict]:
    """Stratified sample: 50 TriviaQA + 50 PopQA from the 1,185 held-out set."""
    heldout = json.load(open(K5B_DIR / "k5b_heldout_predictions.json"))["m14_full_40k"]
    labeled = json.load(open(PROJECT_ROOT / "data" / "processed" / "labeled_qa.json"))

    rng = np.random.RandomState(RANDOM_SEED)
    per_source = {"triviaqa": [], "popqa": []}
    for p in heldout:
        item = labeled[p["example_idx"]]
        src = item["source"]
        if src in per_source:
            per_source[src].append({**p, **item})

    sampled = []
    per_n = n // 2
    for src, items in per_source.items():
        idx = rng.choice(len(items), per_n, replace=False)
        sampled.extend([items[i] for i in idx])
    rng.shuffle(sampled)
    return sampled


# ---------------------------------------------------------------------------
def run_mode_baseline(model, tokenizer, samples, device):
    rows = []
    for s in samples:
        prompt = f"Q: {s['question']}\nA:"
        reset_vram()
        ram_before = cpu_ram_mb()
        t0 = time.perf_counter()

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        lat = time.perf_counter() - t0
        rows.append({
            "mode": "baseline",
            "example_idx": s["example_idx"],
            "source": s.get("source", ""),
            "latency_s": lat,
            "peak_vram_mb": peak_vram_mb(),
            "cpu_ram_delta_mb": cpu_ram_mb() - ram_before,
        })
        print(f"  [baseline] ex={s['example_idx']:5d}  lat={lat:.2f}s  "
              f"vram={rows[-1]['peak_vram_mb']:.0f}MB")
    return rows


def run_mode_detector(model, tokenizer, probe, scaler, samples, device, feature_cap=8):
    rows = []
    for s in samples:
        prompt = f"Q: {s['question']}\nA:"
        reset_vram()
        ram_before = cpu_ram_mb()
        t0 = time.perf_counter()

        answer_text, feat, _ = extract_hidden_states_generation(
            model, tokenizer, prompt, device, max_new_tokens=MAX_NEW_TOKENS, feature_cap=feature_cap
        )
        feat_sc = scaler.transform(feat.reshape(1, -1))
        risk = float(probe.predict_proba(feat_sc)[0, 1])

        lat = time.perf_counter() - t0
        rows.append({
            "mode": "detector",
            "example_idx": s["example_idx"],
            "source": s.get("source", ""),
            "latency_s": lat,
            "peak_vram_mb": peak_vram_mb(),
            "cpu_ram_delta_mb": cpu_ram_mb() - ram_before,
            "risk_score": risk,
        })
        print(f"  [detector] ex={s['example_idx']:5d}  lat={lat:.2f}s  risk={risk:.3f}  "
              f"vram={rows[-1]['peak_vram_mb']:.0f}MB")
    return rows


def run_mode_rta(model, tokenizer, lens, structure, classifier, clf_scaler, baseline_norms, samples, device):
    rows = []
    for s in samples:
        prompt = f"Q: {s['question']}\nA:"
        reset_vram()
        ram_before = cpu_ram_mb()
        t0 = time.perf_counter()

        traj = extract_trajectory(
            model, tokenizer, lens, structure, prompt, max_answer_tokens=MAX_NEW_TOKENS
        )
        feats_dict = extract_all_descriptors(traj, baseline_norms)
        feat_arr = np.array([feats_dict[k] for k in FEATURE_ORDER], dtype=np.float32).reshape(1, -1)
        feat_sc = clf_scaler.transform(feat_arr)

        with torch.no_grad():
            inp = torch.from_numpy(feat_sc).float().to(device)
            logit = classifier(inp)
            prob = float(torch.sigmoid(logit).item())

        lat = time.perf_counter() - t0
        rows.append({
            "mode": "rta",
            "example_idx": s["example_idx"],
            "source": s.get("source", ""),
            "latency_s": lat,
            "peak_vram_mb": peak_vram_mb(),
            "cpu_ram_delta_mb": cpu_ram_mb() - ram_before,
            "risk_score": prob,
        })
        print(f"  [rta]      ex={s['example_idx']:5d}  lat={lat:.2f}s  risk={prob:.3f}  "
              f"vram={rows[-1]['peak_vram_mb']:.0f}MB")
    return rows


# ---------------------------------------------------------------------------
def summarize(rows, mode: str) -> dict:
    lats  = [r["latency_s"]     for r in rows]
    vrms  = [r["peak_vram_mb"]  for r in rows]
    rams  = [r["cpu_ram_delta_mb"] for r in rows]
    return {
        "mode": mode,
        "n": len(lats),
        "latency_mean_s": float(np.mean(lats)),
        "latency_sd_s":   float(np.std(lats, ddof=1)),
        "latency_min_s":  float(np.min(lats)),
        "latency_max_s":  float(np.max(lats)),
        "peak_vram_mean_mb": float(np.mean(vrms)),
        "peak_vram_sd_mb":   float(np.std(vrms, ddof=1)),
        "cpu_ram_delta_mean_mb": float(np.mean(rams)),
        "cpu_ram_delta_sd_mb":   float(np.std(rams, ddof=1)),
    }


# ---------------------------------------------------------------------------
def main():
    import argparse
    p = argparse.ArgumentParser(description="Latency benchmark")
    p.add_argument("--n-queries", type=int, default=N_QUERIES, help="Number of queries to benchmark (default 100)")
    p.add_argument("--smoke", action="store_true", help="Run 2 queries to smoke test pipeline")
    p.add_argument("--feature-cap", type=int, default=8, help="Max answer tokens for detector feature extraction (default 8; <=0 uncapped)")
    p.add_argument("--suffix", type=str, default="_v3_12tok_cap8", help="Output filename suffix (default _v3_12tok_cap8; preserves _v1/_v2)")
    args = p.parse_args()
    cap = args.feature_cap if (args.feature_cap is not None and args.feature_cap > 0) else None

    n_queries = 2 if args.smoke else args.n_queries

    print("=" * 70)
    print(f"Step 2: Latency Benchmark  (RTX 2050, {n_queries} queries × 3 modes)")
    print("=" * 70)

    if not (DEPLOY_DIR / "probe.pkl").exists():
        print("[ERROR] Run fit_deployment_probe.py first.")
        sys.exit(1)

    probe, scaler, tau, cfg = load_probe()
    samples = sample_held_out(n_queries)
    print(f"Sampled {len(samples)} held-out examples.")

    # --- Load model once ---
    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2()
    model.eval()
    device = next(model.parameters()).device

    # --- Load tuned lens for RTA mode ---
    structure = get_model_structure(model)
    lens = load_tuned_lens(structure["hidden_dim"], structure["n_layers"], device=str(device))
    norms_path = PROJECT_ROOT / "data" / "trajectories" / "baseline_norms.json"
    baseline_norms = json.load(open(norms_path, "r", encoding="utf-8"))

    # Load Stage 3 classifier and its scaler
    clf_scaler = pickle.load(open(MODEL_DIR / "trajectory_classifier" / "scaler.pkl", "rb"))
    clf_state = torch.load(MODEL_DIR / "trajectory_classifier" / "classifier.pt", map_location="cpu")
    n_features = clf_scaler.n_features_in_
    classifier = TrajectoryClassifier(n_features=n_features).to(device)
    classifier.load_state_dict(clf_state)
    classifier.eval()

    # ------- Run modes -------
    print("\n--- Mode: baseline ---")
    rows_b = run_mode_baseline(model, tokenizer, samples, device)
    print("\n--- Mode: detector ---")
    rows_d = run_mode_detector(model, tokenizer, probe, scaler, samples, device, feature_cap=cap)
    print("\n--- Mode: rta ---")
    rows_r = run_mode_rta(model, tokenizer, lens, structure, classifier, clf_scaler, baseline_norms, samples, device)

    all_rows = rows_b + rows_d + rows_r

    # --- Write CSV ---
    suffix = "_smoke" if args.smoke else args.suffix
    csv_path = OUT_DIR / f"latency{suffix}.csv"
    fieldnames = ["mode", "example_idx", "source", "latency_s", "peak_vram_mb",
                  "cpu_ram_delta_mb", "risk_score"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nPer-query CSV saved → {csv_path}")

    # --- Write summary ---
    summary = {
        "hardware": "RTX 2050 (4 GB)",
        "max_new_tokens": MAX_NEW_TOKENS,
        "feature_cap": cap,
        "n_queries": n_queries,
        "modes": [
            summarize(rows_b, "baseline"),
            summarize(rows_d, "detector"),
            summarize(rows_r, "rta"),
        ]
    }
    json_path = OUT_DIR / f"latency_summary{suffix}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary JSON saved  → {json_path}")

    for s in summary["modes"]:
        print(f"\n  {s['mode']:10s}  lat={s['latency_mean_s']:.2f}±{s['latency_sd_s']:.2f}s  "
              f"vram={s['peak_vram_mean_mb']:.0f}±{s['peak_vram_sd_mb']:.0f}MB  "
              f"ram_delta={s['cpu_ram_delta_mean_mb']:.0f}MB")


if __name__ == "__main__":
    main()
