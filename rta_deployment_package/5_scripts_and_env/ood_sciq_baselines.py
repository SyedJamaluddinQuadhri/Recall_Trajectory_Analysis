"""
ood_sciq_baselines.py — Task 8: Raw-confidence and RTA baselines on SciQ.

Evaluates baselines on the exact same 1,000 SciQ test examples and pseudo-labels
from ood_sciq_checkpoint.json (primary RTX 2050 OOD run):
  1. Raw-confidence baselines (Mean Token NLL, Max Token NLL / Min Prob,
     First-Token NLL, Sum NLL) computed in one forward pass per saved greedy
     answer using Stage-2 leading-space tokenization (" " + answer.strip()).
  2. Stage-3 RTA Trajectory Baseline (rta_6feat): TunedLens + 6 trajectory shape
     descriptors + models/trajectory_classifier/classifier.pt.
  3. Random baseline: uniform[0,1] scores (expected AUROC ~ 0.5).
  4. Optional Greedy-agreement sampling baseline (k=3, T=0.8) if not --no-sampling.
  5. Primary RTA Probe (RTX 2050, ood_sciq_v1.json) and Secondary K7b (Kaggle CPU).

Writes evaluation/results/ood_sciq_baselines.json (or _smoke.json for --smoke).
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
MODEL_DIR = PROJECT_ROOT / "models"
OOD_CKPT = OUT_DIR / "ood_sciq_checkpoint.json"
CKPT_BASE = OUT_DIR / "ood_sciq_baselines_checkpoint.json"

MAX_NEW_TOKENS = 8
TEMPERATURE = 0.8
K_SAMPLING = 3


def compute_aurc(y_true, scores):
    order = np.argsort(scores)
    y_sorted = np.array(y_true)[order]
    n = len(y_sorted)
    coverages = [k / n for k in range(1, n + 1)]
    risks = [float(np.mean(y_sorted[:k])) for k in range(1, n + 1)]
    return float(np.trapz(risks, coverages))


def compute_auroc_and_ci(y_true, scores, B=2000, seed=42):
    from sklearn.metrics import roc_auc_score
    if len(set(y_true)) < 2:
        return None, None, None
    auroc = float(roc_auc_score(y_true, scores))
    rng = np.random.RandomState(seed)
    n = len(y_true)
    yt_arr = np.array(y_true)
    sc_arr = np.array(scores)
    boot = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        if len(np.unique(yt_arr[idx])) < 2:
            continue
        boot.append(roc_auc_score(yt_arr[idx], sc_arr[idx]))
    return auroc, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


@torch.no_grad()
def compute_raw_confidence_scores(model, tokenizer, prompt: str, answer_text: str, device):
    """Compute token NLL statistics using natural leading-space continuation (' ' + answer)."""
    from src.instrumentation.trajectory_extractor import tokenize_answer
    p_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    a_ids = tokenize_answer(tokenizer, answer_text)
    if not a_ids:
        a_ids = [tokenizer.eos_token_id]
    full_ids = torch.tensor([p_ids + a_ids], device=device)
    out = model(input_ids=full_ids)
    logits = out.logits[0]
    start = len(p_ids) - 1
    ans_logits = logits[start : start + len(a_ids)]
    target = torch.tensor(a_ids, device=device)
    tok_nll = torch.nn.functional.cross_entropy(ans_logits, target, reduction="none")
    return (
        float(tok_nll.mean().item()),
        float(tok_nll.max().item()),
        float(tok_nll[0].item()),
        float(tok_nll.sum().item()),
    )


@torch.no_grad()
def compute_greedy_agreement(model, tokenizer, prompt: str, greedy_answer: str, device, k: int = K_SAMPLING) -> float:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    matches = 0
    for _ in range(k):
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
        if text.lower() == greedy_answer.lower():
            matches += 1
    return matches / k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", type=int, default=None)
    p.add_argument("--no-sampling", action="store_true")
    p.add_argument("--no-rta", action="store_true")
    p.add_argument("--tag", type=str, default="12tok", help="8tok or 12tok (default 12tok)")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    global OOD_CKPT, CKPT_BASE
    if args.tag == "12tok":
        OOD_CKPT = OUT_DIR / "ood_sciq_12tok_checkpoint.json"
        CKPT_BASE = OUT_DIR / "ood_sciq_baselines_12tok_checkpoint.json"
        ood_summary_path = OUT_DIR / "ood_sciq_v2.json"
    else:
        ood_summary_path = OUT_DIR / "ood_sciq_v1.json"

    max_ex = args.smoke or 1000
    mode_str = f"smoke ({max_ex}, tag={args.tag})" if args.smoke else f"full (1000, tag={args.tag})"
    print("=" * 65)
    print(f"Task 8: SciQ OOD Baselines [{mode_str}]")
    print("=" * 65)

    if not OOD_CKPT.exists():
        raise FileNotFoundError(f"Primary checkpoint not found: {OOD_CKPT}")
    ood_rows = json.loads(OOD_CKPT.read_bytes())["results"][:max_ex]
    print(f"Loaded {len(ood_rows)} paired SciQ items from ood_sciq_checkpoint.json.")

    from src.instrumentation.model_loader import load_phi2, get_model_structure
    from src.instrumentation.tuned_lens import load_tuned_lens
    from src.instrumentation.trajectory_extractor import extract_trajectory
    from src.features.shape_descriptors import extract_all_descriptors
    from src.classifier.trajectory_classifier import TrajectoryClassifier, FEATURE_ORDER

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_phi2(device=args.device, use_4bit=True)
    model.eval()
    device = next(model.parameters()).device
    print(f"Device: {device}")

    lens = structure = classifier = clf_scaler = baseline_norms = None
    if not args.no_rta:
        print("Loading TunedLens + Stage 3 RTA 6-feature classifier ...")
        structure = get_model_structure(model)
        lens = load_tuned_lens(structure["hidden_dim"], structure["n_layers"], device=str(device))
        baseline_norms = json.loads((PROJECT_ROOT / "data" / "trajectories" / "baseline_norms.json").read_bytes())
        with open(MODEL_DIR / "trajectory_classifier" / "scaler.pkl", "rb") as f:
            clf_scaler = pickle.load(f)
        clf_state = torch.load(MODEL_DIR / "trajectory_classifier" / "classifier.pt", map_location="cpu")
        classifier = TrajectoryClassifier(n_features=clf_scaler.n_features_in_).to(device)
        classifier.load_state_dict(clf_state)
        classifier.eval()

    state = {"nll": [], "rta_6feat": [], "sampling": []}
    if CKPT_BASE.exists() and not args.smoke:
        state = json.loads(CKPT_BASE.read_bytes())
        print(f"Checkpoint: nll={len(state.get('nll', []))}, rta_6feat={len(state.get('rta_6feat', []))}, sampling={len(state.get('sampling', []))}")

    # --- Baseline 1: Raw-Confidence NLL ---
    done_nll = {r["question"] for r in state.get("nll", [])}
    todo_nll = [x for x in ood_rows if x["question"] not in done_nll]
    print(f"\n--- Baseline 1: Raw-Confidence NLL ({len(todo_nll)} remaining) ---")
    t0_all = time.perf_counter()
    for i, x in enumerate(todo_nll):
        prompt = f"Q: {x['question']}\nA:"
        t0 = time.perf_counter()
        mean_nll, max_nll, first_nll, sum_nll = compute_raw_confidence_scores(
            model, tokenizer, prompt, x["generated"], device
        )
        lat = time.perf_counter() - t0
        state["nll"].append({
            "question": x["question"],
            "label": x["label"],
            "mean_nll": mean_nll,
            "max_nll": max_nll,
            "first_nll": first_nll,
            "sum_nll": sum_nll,
            "latency_s": lat,
        })
        if (i + 1) % 200 == 0 and not args.smoke:
            print(f"  NLL {i+1}/{len(todo_nll)} ({time.perf_counter()-t0_all:.1f}s)")
            CKPT_BASE.write_text(json.dumps(state), encoding="utf-8")
    if not args.smoke and todo_nll:
        CKPT_BASE.write_text(json.dumps(state), encoding="utf-8")

    # --- Baseline 2: Stage 3 RTA 6-feature Trajectory Baseline ---
    if not args.no_rta:
        done_rta = {r["question"] for r in state.get("rta_6feat", [])}
        todo_rta = [x for x in ood_rows if x["question"] not in done_rta]
        print(f"\n--- Baseline 2: Stage 3 RTA 6-feat Trajectory ({len(todo_rta)} remaining) ---")
        t0_r = time.perf_counter()
        for i, x in enumerate(todo_rta):
            prompt = f"Q: {x['question']}\nA:"
            t0 = time.perf_counter()
            traj = extract_trajectory(
                model, tokenizer, lens, structure, prompt,
                answer_text=x["generated"] if x["generated"] else None,
            )
            feats_dict = extract_all_descriptors(traj, baseline_norms)
            feat_arr = np.array([feats_dict[k] for k in FEATURE_ORDER], dtype=np.float32).reshape(1, -1)
            feat_sc = clf_scaler.transform(feat_arr)
            with torch.no_grad():
                prob = float(torch.sigmoid(classifier(torch.from_numpy(feat_sc).float().to(device))).item())
            lat = time.perf_counter() - t0
            state["rta_6feat"].append({
                "question": x["question"],
                "label": x["label"],
                "risk_score": prob,
                "latency_s": lat,
            })
            if (i + 1) % 100 == 0 and not args.smoke:
                print(f"  RTA-6feat {i+1}/{len(todo_rta)} ({time.perf_counter()-t0_r:.1f}s)")
                CKPT_BASE.write_text(json.dumps(state), encoding="utf-8")
        if not args.smoke and todo_rta:
            CKPT_BASE.write_text(json.dumps(state), encoding="utf-8")

    # --- Baseline 3: Optional Greedy Agreement ---
    if not args.no_sampling:
        done_s = {r["question"] for r in state.get("sampling", [])}
        todo_s = [x for x in ood_rows if x["question"] not in done_s]
        print(f"\n--- Baseline 3: Greedy Agreement (k={K_SAMPLING}, {len(todo_s)} remaining) ---")
        for i, x in enumerate(todo_s):
            prompt = f"Q: {x['question']}\nA:"
            t0 = time.perf_counter()
            agreement = compute_greedy_agreement(model, tokenizer, prompt, x["generated"], device)
            lat = time.perf_counter() - t0
            state["sampling"].append({
                "question": x["question"],
                "label": x["label"],
                "risk_score": 1.0 - agreement,
                "latency_s": lat,
            })
        if not args.smoke and todo_s:
            CKPT_BASE.write_text(json.dumps(state), encoding="utf-8")

    # --- Compute Metrics ---
    nll_res = state["nll"][:max_ex]
    y_true = [r["label"] for r in nll_res]

    def summarize_metric(scores, lats=None):
        auc, lo, hi = compute_auroc_and_ci(y_true, scores)
        aurc = compute_aurc(y_true, scores)
        d = {
            "auroc": auc,
            "auroc_ci_lo": lo,
            "auroc_ci_hi": hi,
            "aurc": aurc,
        }
        if lats is not None:
            d["mean_forward_latency_s"] = float(np.mean(lats))
            d["sd_forward_latency_s"] = float(np.std(lats, ddof=1)) if len(lats) > 1 else 0.0
        return d

    lats_nll = [r["latency_s"] for r in nll_res]
    mean_nll_stats = summarize_metric([r["mean_nll"] for r in nll_res], lats_nll)
    max_nll_stats = summarize_metric([r["max_nll"] for r in nll_res])
    first_nll_stats = summarize_metric([r["first_nll"] for r in nll_res])
    sum_nll_stats = summarize_metric([r["sum_nll"] for r in nll_res])

    rng = np.random.RandomState(99)
    rand_stats = summarize_metric(rng.rand(len(nll_res)).tolist())

    rta_res = state.get("rta_6feat", [])[:max_ex]
    rta_stats = None
    if rta_res:
        y_r = [r["label"] for r in rta_res]
        sc_r = [r["risk_score"] for r in rta_res]
        auc_r, lo_r, hi_r = compute_auroc_and_ci(y_r, sc_r)
        rta_stats = {
            "label": "Stage 3 RTA 6-feature MLP (TunedLens)",
            "auroc": auc_r,
            "auroc_ci_lo": lo_r,
            "auroc_ci_hi": hi_r,
            "aurc": compute_aurc(y_r, sc_r),
            "n_examples": len(rta_res),
            "mean_forward_latency_s": float(np.mean([r["latency_s"] for r in rta_res])),
        }

    samp_res = state.get("sampling", [])[:max_ex] if not args.no_sampling else []
    samp_stats = None
    if samp_res:
        y_s = [r["label"] for r in samp_res]
        sc_s = [r["risk_score"] for r in samp_res]
        auc_s, lo_s, hi_s = compute_auroc_and_ci(y_s, sc_s)
        samp_stats = {
            "label": f"Greedy-agreement sampling (k={K_SAMPLING}, T={TEMPERATURE})",
            "auroc": auc_s,
            "auroc_ci_lo": lo_s,
            "auroc_ci_hi": hi_s,
            "aurc": compute_aurc(y_s, sc_s),
            "n_examples": len(samp_res),
            "mean_sampling_latency_s": float(np.mean([r["latency_s"] for r in samp_res])),
        }

    primary = json.loads(ood_summary_path.read_bytes()) if ood_summary_path.exists() else {}
    kaggle_ood = json.loads((OUT_DIR / "sciq_ood_kaggle.json").read_bytes()) if (OUT_DIR / "sciq_ood_kaggle.json").exists() else {}

    n_confab = sum(y_true)
    n_correct = len(y_true) - n_confab

    out = {
        "dataset": "SciQ test split (allenai/sciq)",
        "tag": args.tag,
        "n_examples": len(nll_res),
        "paired_with": str(OOD_CKPT.relative_to(PROJECT_ROOT)),
        "pseudo_label_method": "correct_answer (lowercased) is exact substring of generated (lowercased)",
        "tokenization_note": "Raw-confidence NLL and RTA trajectories use natural leading-space continuation (' ' + generated.strip()) matching Phi-2 prompt 'Q: ...\\nA:'.",
        "class_counts": {
            "n_correct": n_correct,
            "n_confabulation": n_confab,
            "confabulation_rate": round(n_confab / len(nll_res), 4),
        },
        "primary_rta_probe_rtx2050": {
            "label": f"RTA Probe 40k (RTX 2050, {args.tag}) — PRIMARY",
            "is_primary": True,
            "auroc": primary.get("auroc"),
            "auroc_ci_lo": primary.get("auroc_ci_lo"),
            "auroc_ci_hi": primary.get("auroc_ci_hi"),
            "aurc": primary.get("aurc"),
            "mean_latency_s": primary.get("mean_latency_s"),
            "hardware": "RTX 2050 (4 GB)",
            "source": str(ood_summary_path.relative_to(PROJECT_ROOT)),
        },
        "secondary_rta_probe_k7b_cpu": {
            "label": "RTA Probe 40k (Kaggle CPU K7b) — SECONDARY",
            "is_primary": False,
            "auroc": kaggle_ood.get("auroc"),
            "auroc_ci_lo": kaggle_ood.get("auroc_ci_lo"),
            "auroc_ci_hi": kaggle_ood.get("auroc_ci_hi"),
            "aurc": kaggle_ood.get("aurc"),
            "mean_latency_s": kaggle_ood.get("mean_latency_s"),
            "hardware": "Kaggle CPU",
            "source": "evaluation/results/sciq_ood_kaggle.json",
        },
        "baseline_raw_confidence_mean_nll": {"label": "Raw Confidence (Mean Token NLL)", **mean_nll_stats},
        "baseline_raw_confidence_max_nll": {"label": "Raw Confidence (Max Token NLL / Min Prob)", **max_nll_stats},
        "baseline_raw_confidence_first_nll": {"label": "Raw Confidence (First-Token NLL)", **first_nll_stats},
        "baseline_raw_confidence_sum_nll": {"label": "Raw Confidence (Sequence Sum NLL)", **sum_nll_stats},
        "baseline_rta_6feat_tuned_lens": rta_stats,
        "baseline_random": {"label": "Random baseline (seed=99)", **rand_stats},
        "baseline_greedy_agreement": samp_stats if samp_stats else {"note": "Skipped via --no-sampling"},
        "note": f"smoke ({max_ex})" if args.smoke else "full (1000)",
    }

    print(f"\n--- Results (n={len(nll_res)}) ---")
    print(f"Primary RTA Probe (RTX 2050): AUROC={primary.get('auroc'):.4f} AURC={primary.get('aurc'):.4f}")
    print(f"Mean Token NLL:               AUROC={mean_nll_stats['auroc']:.4f} [{mean_nll_stats['auroc_ci_lo']:.4f}, {mean_nll_stats['auroc_ci_hi']:.4f}] AURC={mean_nll_stats['aurc']:.4f}")
    print(f"Max Token NLL:                AUROC={max_nll_stats['auroc']:.4f} [{max_nll_stats['auroc_ci_lo']:.4f}, {max_nll_stats['auroc_ci_hi']:.4f}] AURC={max_nll_stats['aurc']:.4f}")
    print(f"First-Token NLL:              AUROC={first_nll_stats['auroc']:.4f} [{first_nll_stats['auroc_ci_lo']:.4f}, {first_nll_stats['auroc_ci_hi']:.4f}] AURC={first_nll_stats['aurc']:.4f}")
    if rta_stats:
        print(f"RTA 6-feat (TunedLens MLP):   AUROC={rta_stats['auroc']:.4f} [{rta_stats['auroc_ci_lo']:.4f}, {rta_stats['auroc_ci_hi']:.4f}] AURC={rta_stats['aurc']:.4f} lat={rta_stats['mean_forward_latency_s']:.3f}s/ex")
    print(f"Random baseline:              AUROC={rand_stats['auroc']:.4f} [{rand_stats['auroc_ci_lo']:.4f}, {rand_stats['auroc_ci_hi']:.4f}] AURC={rand_stats['aurc']:.4f}")

    if args.tag == "12tok":
        fname = "ood_sciq_baselines_12tok_smoke.json" if args.smoke else "ood_sciq_baselines_12tok.json"
    else:
        fname = "ood_sciq_baselines_smoke.json" if args.smoke else "ood_sciq_baselines.json"
    out_path = OUT_DIR / fname
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    main()
