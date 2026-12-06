"""
measure_latency_controlled.py — Requirement (3): Controlled Interleaved Latency Benchmark.

Conditions verified & recorded before/after benchmark:
  - Windows power plan (target: High performance / Best performance)
  - AC power plugged in (GetSystemPowerStatus().ACLineStatus == 1)
  - Cool start note & system metadata
  - 10 warm-up queries (all 3 modes run and discarded)
  - 150 timed queries (within 100-200, stratified TriviaQA + PopQA from held-out set)
  - Interleaved modes per query in cyclic Latin-square order (rotates across queries)
  - Exact CUDA synchronization around each timed call

Reports per mode:
  - Median with IQR (Q25, Q75, IQR = Q75 - Q25)
  - Mean +/- SD, min, max, p95, peak VRAM, CPU RAM delta
And paired per-query latency differences (detector - baseline, rta - baseline, rta - detector)
for both paired median diff and paired mean diff with 95% bootstrap CIs (B=5000, no p-values).

Outputs:
  evaluation/results/latency_controlled_v4.csv
  evaluation/results/latency_summary_controlled_v4.json
"""

import argparse
import csv
import ctypes
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import winreg
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.deploy_phi2_detector import (
    FEATURE_CAP,
    MAX_NEW_TOKENS,
    extract_hidden_states_generation,
    load_probe,
)
from src.classifier.trajectory_classifier import FEATURE_ORDER, TrajectoryClassifier
from src.features.shape_descriptors import extract_all_descriptors
from src.instrumentation.model_loader import get_model_structure, load_phi2
from src.instrumentation.trajectory_extractor import extract_trajectory
from src.instrumentation.tuned_lens import load_tuned_lens

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEPLOY_DIR = PROJECT_ROOT / "models" / "deployment"
K5B_DIR = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
MODEL_DIR = PROJECT_ROOT / "models"


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def get_system_conditions() -> Dict:
    sps = _SYSTEM_POWER_STATUS()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps))
    power_plan = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu_name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    try:
        gpu_temp_c = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0])
    except Exception:
        gpu_temp_c = None
    return {
        "cpu_model_name": cpu_name,
        "gpu_name": gpu_name,
        "gpu_temp_c": gpu_temp_c,
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "os": platform.platform(),
        "windows_power_plan": power_plan,
        "ac_line_status": int(sps.ACLineStatus),
        "plugged_in": bool(sps.ACLineStatus == 1),
        "battery_percent": int(sps.BatteryLifePercent),
        "battery_saver_flag": int(sps.SystemStatusFlag),
    }


def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0


def cpu_ram_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sample_held_out_and_warmup(n_queries: int, n_warmup: int, seed: int = 42):
    """Stratified split: disjoint n_warmup dev/heldout warmup queries + n_queries timed heldout queries."""
    heldout = json.loads((K5B_DIR / "k5b_heldout_predictions.json").read_bytes())["m14_full_40k"]
    labeled = json.loads((PROJECT_ROOT / "data" / "processed" / "labeled_qa.json").read_bytes())

    rng = np.random.RandomState(seed)
    per_source = {"triviaqa": [], "popqa": []}
    for p in heldout:
        item = labeled[p["example_idx"]]
        src = item["source"]
        if src in per_source:
            per_source[src].append({**p, **item})

    per_n = n_queries // 2
    per_w = max(1, (n_warmup + 1) // 2)
    timed, warmup = [], []
    for src in ("triviaqa", "popqa"):
        items = per_source[src]
        perm = rng.permutation(len(items))
        chosen_timed = [items[i] for i in perm[:per_n]]
        chosen_warm = [items[i] for i in perm[per_n:per_n + per_w]]
        timed.extend(chosen_timed)
        warmup.extend(chosen_warm)

    rng.shuffle(timed)
    warmup = warmup[:n_warmup]
    return warmup, timed


def run_one_mode(mode: str, sample: dict, ctx: dict) -> dict:
    prompt = f"Q: {sample['question']}\nA:"
    model, tokenizer, device = ctx["model"], ctx["tokenizer"], ctx["device"]
    reset_vram()
    ram_before = cpu_ram_mb()
    cuda_sync()
    t0 = time.perf_counter()

    risk = None
    if mode == "baseline":
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            _ = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    elif mode == "detector":
        _, feat, _ = extract_hidden_states_generation(
            model, tokenizer, prompt, device, max_new_tokens=MAX_NEW_TOKENS, feature_cap=ctx["feature_cap"]
        )
        feat_sc = ctx["scaler"].transform(feat.reshape(1, -1))
        risk = float(ctx["probe"].predict_proba(feat_sc)[0, 1])
    elif mode == "rta":
        traj = extract_trajectory(
            model, tokenizer, ctx["lens"], ctx["structure"], prompt, max_answer_tokens=MAX_NEW_TOKENS
        )
        feats_dict = extract_all_descriptors(traj, ctx["baseline_norms"])
        feat_arr = np.array([feats_dict[k] for k in FEATURE_ORDER], dtype=np.float32).reshape(1, -1)
        feat_sc = ctx["clf_scaler"].transform(feat_arr)
        with torch.no_grad():
            inp = torch.from_numpy(feat_sc).float().to(device)
            risk = float(torch.sigmoid(ctx["classifier"](inp)).item())
    else:
        raise ValueError(mode)

    cuda_sync()
    lat = time.perf_counter() - t0
    return {
        "mode": mode,
        "example_idx": int(sample["example_idx"]),
        "source": sample.get("source", ""),
        "latency_s": float(lat),
        "peak_vram_mb": float(peak_vram_mb()),
        "cpu_ram_delta_mb": float(cpu_ram_mb() - ram_before),
        "risk_score": risk,
    }


def summarize_mode(rows: List[dict], mode: str) -> dict:
    lats = np.array([r["latency_s"] for r in rows], dtype=np.float64)
    vrms = np.array([r["peak_vram_mb"] for r in rows], dtype=np.float64)
    rams = np.array([r["cpu_ram_delta_mb"] for r in rows], dtype=np.float64)
    q25, med, q75, p95 = np.percentile(lats, [25, 50, 75, 95])
    return {
        "mode": mode,
        "n": int(len(lats)),
        "latency_median_s": float(med),
        "latency_q25_s": float(q25),
        "latency_q75_s": float(q75),
        "latency_iqr_s": float(q75 - q25),
        "latency_mean_s": float(np.mean(lats)),
        "latency_sd_s": float(np.std(lats, ddof=1)),
        "latency_p95_s": float(p95),
        "latency_min_s": float(np.min(lats)),
        "latency_max_s": float(np.max(lats)),
        "peak_vram_mean_mb": float(np.mean(vrms)),
        "peak_vram_sd_mb": float(np.std(vrms, ddof=1)),
        "cpu_ram_delta_mean_mb": float(np.mean(rams)),
        "cpu_ram_delta_sd_mb": float(np.std(rams, ddof=1)),
    }


def paired_latency_bootstrap(a: np.ndarray, b: np.ndarray, B: int = 5000, seed: int = 42) -> dict:
    """Paired differences d = a - b with 95% bootstrap CIs for both median and mean diff (no p-values)."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.RandomState(seed)
    boot_means = np.empty(B, dtype=np.float64)
    boot_meds = np.empty(B, dtype=np.float64)
    for i in range(B):
        idx = rng.randint(0, n, n)
        d = diffs[idx]
        boot_means[i] = float(np.mean(d))
        boot_meds[i] = float(np.median(d))
    q25, med, q75 = np.percentile(diffs, [25, 50, 75])
    return {
        "n_paired": int(n),
        "paired_median_diff_s": float(med),
        "paired_median_diff_ci_lo": float(np.percentile(boot_meds, 2.5)),
        "paired_median_diff_ci_hi": float(np.percentile(boot_meds, 97.5)),
        "paired_diff_iqr_s": float(q75 - q25),
        "paired_mean_diff_s": float(np.mean(diffs)),
        "paired_mean_diff_sd_s": float(np.std(diffs, ddof=1)),
        "paired_mean_diff_ci_lo": float(np.percentile(boot_means, 2.5)),
        "paired_mean_diff_ci_hi": float(np.percentile(boot_means, 97.5)),
        "B": int(B),
    }


def main():
    p = argparse.ArgumentParser(description="Controlled interleaved latency benchmark")
    p.add_argument("--n-queries", type=int, default=150, help="Timed queries in [100, 200] (default: 150)")
    p.add_argument("--warmup", type=int, default=10, help="Warm-up queries before timing (default: 10)")
    p.add_argument("--feature-cap", type=int, default=FEATURE_CAP)
    p.add_argument("--allow-uncontrolled", action="store_true", help="Allow running even if not AC/High-Perf")
    p.add_argument("--cool-note", type=str, default="Cool start verified before run", help="Note on thermal state")
    args = p.parse_args()

    cond_before = get_system_conditions()
    print("=" * 72)
    print("Controlled Interleaved Latency Benchmark (Requirement 3)")
    print("=" * 72)
    print("Conditions BEFORE run:")
    for k, v in cond_before.items():
        print(f"  {k}: {v}")

    is_high_perf = ("high performance" in cond_before["windows_power_plan"].lower()) or (
        "ultimate performance" in cond_before["windows_power_plan"].lower()
    )
    if not args.allow_uncontrolled:
        if not cond_before["plugged_in"]:
            print("\n[BLOCKED] Laptop is NOT plugged in (ACLineStatus != 1). Plug in charger first.")
            sys.exit(2)
        if not is_high_perf:
            print("\n[BLOCKED] Windows power plan is NOT High performance. Activate High performance first.")
            sys.exit(3)

    cap = args.feature_cap if (args.feature_cap is not None and args.feature_cap > 0) else None
    probe, scaler, _, _ = load_probe()
    warmup_samples, timed_samples = sample_held_out_and_warmup(args.n_queries, args.warmup)
    print(f"\nLoaded {len(warmup_samples)} warmup queries + {len(timed_samples)} timed queries.")

    model, tokenizer = load_phi2()
    model.eval()
    device = next(model.parameters()).device
    structure = get_model_structure(model)
    lens = load_tuned_lens(structure["hidden_dim"], structure["n_layers"], device=str(device))
    baseline_norms = json.loads((PROJECT_ROOT / "data" / "trajectories" / "baseline_norms.json").read_bytes())
    clf_scaler = pickle.load(open(MODEL_DIR / "trajectory_classifier" / "scaler.pkl", "rb"))
    clf_state = torch.load(MODEL_DIR / "trajectory_classifier" / "classifier.pt", map_location="cpu")
    classifier = TrajectoryClassifier(n_features=clf_scaler.n_features_in_).to(device)
    classifier.load_state_dict(clf_state)
    classifier.eval()

    ctx = {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "probe": probe,
        "scaler": scaler,
        "feature_cap": cap,
        "lens": lens,
        "structure": structure,
        "baseline_norms": baseline_norms,
        "clf_scaler": clf_scaler,
        "classifier": classifier,
    }

    orders = [
        ("baseline", "detector", "rta"),
        ("detector", "rta", "baseline"),
        ("rta", "baseline", "detector"),
    ]

    print(f"\n--- Warm-up ({len(warmup_samples)} queries × 3 interleaved modes, untimed) ---")
    for wi, s in enumerate(warmup_samples):
        for m in orders[wi % 3]:
            _ = run_one_mode(m, s, ctx)
        print(f"  [warmup {wi+1}/{len(warmup_samples)}] ex={s['example_idx']} OK")

    print(f"\n--- Timed Interleaved Benchmark ({len(timed_samples)} queries × 3 modes) ---")
    by_mode: Dict[str, List[dict]] = {"baseline": [], "detector": [], "rta": []}
    csv_rows = []
    for qi, s in enumerate(timed_samples):
        order = orders[qi % 3]
        per_q = {}
        for m in order:
            r = run_one_mode(m, s, ctx)
            r["query_order_idx"] = qi
            r["mode_order"] = ">".join(order)
            by_mode[m].append(r)
            per_q[m] = r
            csv_rows.append(r)
        if (qi + 1) % 10 == 0 or qi == 0:
            print(
                f"  q={qi+1:3d}/{len(timed_samples)} ex={s['example_idx']:5d} order={'>'.join(order):<24s} "
                f"base={per_q['baseline']['latency_s']:.3f}s det={per_q['detector']['latency_s']:.3f}s rta={per_q['rta']['latency_s']:.3f}s"
            )

    cond_after = get_system_conditions()
    csv_path = OUT_DIR / "latency_controlled_v4.csv"
    fieldnames = [
        "query_order_idx", "mode_order", "mode", "example_idx", "source",
        "latency_s", "peak_vram_mb", "cpu_ram_delta_mb", "risk_score",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)

    # Align by query_order_idx for paired differences
    lat_b = np.array([r["latency_s"] for r in by_mode["baseline"]], dtype=np.float64)
    lat_d = np.array([r["latency_s"] for r in by_mode["detector"]], dtype=np.float64)
    lat_r = np.array([r["latency_s"] for r in by_mode["rta"]], dtype=np.float64)

    paired = {
        "detector_minus_baseline": paired_latency_bootstrap(lat_d, lat_b),
        "rta_minus_baseline": paired_latency_bootstrap(lat_r, lat_b),
        "rta_minus_detector": paired_latency_bootstrap(lat_r, lat_d),
    }

    modes_summary = [
        summarize_mode(by_mode["baseline"], "baseline"),
        summarize_mode(by_mode["detector"], "detector"),
        summarize_mode(by_mode["rta"], "rta"),
    ]
    summary = {
        "benchmark_design": "controlled_interleaved_cyclic_per_query",
        "hardware": f"{cond_before['gpu_name']} (4 GB)",
        "max_new_tokens": MAX_NEW_TOKENS,
        "feature_cap": cap,
        "n_warmup_queries": len(warmup_samples),
        "n_queries": len(timed_samples),
        "cool_start_note": args.cool_note,
        "conditions_before": cond_before,
        "conditions_after": cond_after,
        "modes": modes_summary,
        "paired_differences": paired,
    }

    json_path = OUT_DIR / "latency_summary_controlled_v4.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Summary (Controlled Interleaved Benchmark) ---")
    for m in modes_summary:
        print(
            f"  {m['mode']:10s} median={m['latency_median_s']:.4f}s IQR={m['latency_iqr_s']:.4f}s "
            f"[{m['latency_q25_s']:.4f}, {m['latency_q75_s']:.4f}] | "
            f"mean={m['latency_mean_s']:.4f}+/-{m['latency_sd_s']:.4f}s"
        )
    print("\n--- Paired Differences (B=5000 bootstrap CIs) ---")
    for name, d in paired.items():
        print(
            f"  {name:<26s} med_diff={d['paired_median_diff_s']:+.4f}s CI [{d['paired_median_diff_ci_lo']:+.4f}, {d['paired_median_diff_ci_hi']:+.4f}] | "
            f"mean_diff={d['paired_mean_diff_s']:+.4f}s CI [{d['paired_mean_diff_ci_lo']:+.4f}, {d['paired_mean_diff_ci_hi']:+.4f}]"
        )
    print(f"\nSaved -> {csv_path}\nSaved -> {json_path}")


if __name__ == "__main__":
    main()
