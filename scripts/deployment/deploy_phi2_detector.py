"""
deploy_phi2_detector.py — Step 1: RTA Prototype Detector (RTX 2050 / GPU)

Loads Phi-2 in 4-bit (via the existing load_phi2()), generates an answer
using Stage-2-identical greedy decoding, then runs ONE cached single-token
forward pass to capture the last-answer-token hidden state at 8 layers,
applies the saved K5b logistic-regression probe, and returns the answer plus
a risk score.

Also exposes:

  extract_hidden_states_generation(model, tokenizer, prompt, device)
      -> (answer_text, feature_vec_40960, generated_token_ids)

  compare_tf_vs_generation(model, tokenizer, examples, k1_X, indices, device)
      -> alignment report for 20 examples (Step 1a)

Usage (CLI):
  python deploy_phi2_detector.py --prompt "Q: Who wrote Hamlet?\nA:"
  python deploy_phi2_detector.py --prompt "Q: What is the capital of France?\nA:" --threshold 0.6
  python deploy_phi2_detector.py --align-check    # run 20-example alignment check
"""

import argparse
import json
import os
import pickle
import sys
import time

# Suppress Hugging Face network ping retries when local weights are cached
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DEPLOY_DIR = PROJECT_ROOT / "models" / "deployment"
HS_DIR     = PROJECT_ROOT / "evaluation" / "kaggle results" / "K1_hidden_states" / "hidden-states"
K5B_DIR    = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"

LAYERS          = [3, 7, 11, 15, 19, 23, 27, 31]
MAX_NEW_TOKENS  = 12  # Stage 2 setting (matches src/dataset/build_factual_qa.py)
FEATURE_CAP     = 8   # Stage 2 / K1 stored answer_token_ids cap (all_trajectories.pkl)
HIDDEN_DIM      = 2560  # Phi-2 residual stream dimension

# ---------------------------------------------------------------------------
# 0. Load probe and scaler
# ---------------------------------------------------------------------------
def load_probe():
    cfg  = json.load(open(DEPLOY_DIR / "config.json"))
    with open(DEPLOY_DIR / "probe.pkl",  "rb") as f: probe  = pickle.load(f)
    with open(DEPLOY_DIR / "scaler.pkl", "rb") as f: scaler = pickle.load(f)
    tau = cfg["tau_primary"]
    return probe, scaler, tau, cfg


# ---------------------------------------------------------------------------
# 1. Load Phi-2  (reuses existing load_phi2 from model_loader.py)
# ---------------------------------------------------------------------------
def load_model(device: Optional[str] = None):
    """Reuse project's load_phi2(), which checks local HF cache automatically."""
    from src.instrumentation.model_loader import load_phi2
    model, tokenizer = load_phi2(device=device, use_4bit=True)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 2. Feature extraction — fresh-generation path (Plan Step 1b)
#
#    Protocol (matches K1 teacher-forced semantics via build_teacher_forced_input):
#      a) Greedy generate answer (do_sample=False, max_new_tokens=12)  [Stage 2]
#      b) Tokenize answer with leading space (tokenize_answer), cap at feature_cap=8
#      c) Build (prompt + answer) input & predict_positions via build_teacher_forced_input()
#      d) One forward pass with output_hidden_states=True
#      e) Extract K1's exact positions (predict_positions[0]-1, predict_positions[-1]):
#         - last_prompt_pos = predict_positions[0] - 1  (= len(prompt_ids) - 2)
#         - last_answer_pos = predict_positions[-1]     (= len(prompt_ids) + len(ans_ids) - 2)
#      f) Concatenate in K5b order: [l3_prompt, l3_answer, l7_prompt, ...] → 40,960 dims
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_hidden_states_generation(
    model,
    tokenizer,
    prompt: str,
    device,
    max_new_tokens: int = MAX_NEW_TOKENS,
    feature_cap: Optional[int] = FEATURE_CAP,
) -> Tuple[str, np.ndarray, List[int]]:
    """
    Returns
    -------
    answer_text : str
    feature_vec : np.ndarray  shape (40960,) float32
    feat_token_ids : list of int
    """
    # --- a) Greedy generation ---
    prompt_inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = prompt_inputs["input_ids"].shape[1]

    gen_out = model.generate(
        **prompt_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_token_ids = gen_out[0][prompt_len:].tolist()
    if not gen_token_ids:
        gen_token_ids = [tokenizer.eos_token_id]

    # Stage 2 stop handling (build_factual_qa.py line 76): cut at first newline
    raw_decoded = tokenizer.decode(gen_token_ids, skip_special_tokens=True)
    answer_text = raw_decoded.split("\n")[0].strip()

    # Clean answer tokens up to max_new_tokens, then apply feature_cap (first 8 answer tokens matching K1)
    from src.instrumentation.trajectory_extractor import tokenize_answer, build_teacher_forced_input
    clean_token_ids = tokenize_answer(tokenizer, answer_text)[:max_new_tokens]
    if not clean_token_ids:
        clean_token_ids = gen_token_ids[:1] if gen_token_ids else [tokenizer.eos_token_id]
    feat_token_ids = clean_token_ids[:feature_cap] if (feature_cap is not None and feature_cap > 0) else clean_token_ids

    # --- b+c) Reuse build_teacher_forced_input & K1's exact position rule ---
    full_ids, predict_positions = build_teacher_forced_input(
        tokenizer, prompt, feat_token_ids, device
    )

    out = model(input_ids=full_ids, output_hidden_states=True)
    hidden_states = out.hidden_states  # tuple len 33: [embed, layer1, ..., layer32]

    prompt_last_pos = predict_positions[0] - 1
    answer_last_pos = predict_positions[-1]

    # --- d+e+f) Build feature vector in K5b column order ---
    parts = []
    for l in LAYERS:
        hs = hidden_states[l + 1]  # (1, seq_len, 2560)
        p_vec = hs[0, prompt_last_pos, :].cpu().float().numpy()   # (2560,)
        a_vec = hs[0, answer_last_pos, :].cpu().float().numpy()   # (2560,)
        parts.extend([p_vec, a_vec])  # [prompt_L, answer_L] per layer

    feature_vec = np.concatenate(parts).astype(np.float32)  # (40960,)
    assert feature_vec.shape == (40960,), f"Feature shape {feature_vec.shape} != (40960,)"
    return answer_text, feature_vec, feat_token_ids


# ---------------------------------------------------------------------------
# 3. Teacher-forced extraction (plan Step 1a — alignment check)
#    Matches K1 / run_final_hidden_states.py exactly.
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_hidden_states_teacher_forced(
    model,
    tokenizer,
    prompt: str,
    answer_token_ids: List[int],
    device,
) -> np.ndarray:
    """Return 40,960-dim feature from teacher-forced forward (K1-identical)."""
    from src.instrumentation.trajectory_extractor import build_teacher_forced_input
    input_ids, predict_positions = build_teacher_forced_input(
        tokenizer, prompt, answer_token_ids, device
    )
    out = model(input_ids=input_ids, output_hidden_states=True)
    hidden_states = out.hidden_states

    prompt_last_pos = predict_positions[0] - 1
    answer_last_pos = predict_positions[-1]

    parts = []
    for l in LAYERS:
        hs = hidden_states[l + 1]
        p_vec = hs[0, prompt_last_pos, :].cpu().float().numpy()
        a_vec = hs[0, answer_last_pos, :].cpu().float().numpy()
        parts.extend([p_vec, a_vec])

    return np.concatenate(parts).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Alignment check — 20 examples (Plan Step 1a)
# ---------------------------------------------------------------------------
def run_alignment_check(model, tokenizer, device) -> dict:
    """
    For 20 dev examples:
      - Load K1 reference features (from .npy)
      - Compute teacher-forced features locally (should match K1 exactly)
      - Compute fresh-generation features (may differ at answer position if
        generated answer != gold model_answer)
    Report L2 distances between all pairs.
    """
    import json as _json
    from pathlib import Path as _Path

    print("=== Step 1a: 20-example alignment check ===")
    labeled = _json.load(open(PROJECT_ROOT / "data" / "processed" / "labeled_qa.json"))
    k1_index = _json.load(open(PROJECT_ROOT / "rta_results_for_review" / "k1_index.json"))
    oof_preds = _json.load(open(K5B_DIR / "k5b_oof_predictions.json"))["m14_full_40k"]
    dev_indices = [p["example_idx"] for p in oof_preds][:20]  # first 20 dev examples

    # Load K1 npy reference
    K1_X_parts = []
    for l in LAYERS:
        hp = np.load(HS_DIR / f"hidden_layer_{l}_prompt.npy").astype(np.float32)
        ha = np.load(HS_DIR / f"hidden_layer_{l}_answer.npy").astype(np.float32)
        K1_X_parts.append(np.concatenate([hp, ha], axis=1))
    K1_X = np.concatenate(K1_X_parts, axis=1)  # (6000, 40960)

    results = []
    for ex_idx in dev_indices:
        item = labeled[ex_idx]
        prompt = f"Q: {item['question']}\nA:"
        gold_answer = item.get("model_answer", "")

        # Tokenise gold answer
        gold_ids = tokenizer(gold_answer, add_special_tokens=False).input_ids
        if not gold_ids:
            gold_ids = [tokenizer.eos_token_id]

        # K1 reference feature
        k1_feat = K1_X[ex_idx]

        # Teacher-forced local feature
        tf_feat = extract_hidden_states_teacher_forced(model, tokenizer, prompt, gold_ids, device)

        # Fresh-generation feature
        gen_answer, gen_feat, gen_ids = extract_hidden_states_generation(model, tokenizer, prompt, device)
        answer_matches = (gen_answer.strip().lower() == gold_answer.strip().lower())

        # L2 distances
        d_k1_tf  = float(np.linalg.norm(k1_feat  - tf_feat))
        d_k1_gen = float(np.linalg.norm(k1_feat  - gen_feat))
        d_tf_gen = float(np.linalg.norm(tf_feat  - gen_feat))

        results.append({
            "example_idx": ex_idx,
            "answer_matches_gold": answer_matches,
            "l2_k1_vs_tf":  d_k1_tf,
            "l2_k1_vs_gen": d_k1_gen,
            "l2_tf_vs_gen": d_tf_gen,
        })
        print(f"  ex={ex_idx:4d}  match={answer_matches}  "
              f"L2(K1,TF)={d_k1_tf:.4f}  L2(K1,gen)={d_k1_gen:.4f}  L2(TF,gen)={d_tf_gen:.4f}")

    # Summary
    d_k1_tf_arr  = np.array([r["l2_k1_vs_tf"]  for r in results])
    d_k1_gen_arr = np.array([r["l2_k1_vs_gen"] for r in results])
    d_tf_gen_arr = np.array([r["l2_tf_vs_gen"] for r in results])
    n_match = sum(r["answer_matches_gold"] for r in results)

    summary = {
        "n_examples": 20,
        "n_answer_matches_gold": n_match,
        "l2_k1_vs_tf_mean":  float(d_k1_tf_arr.mean()),
        "l2_k1_vs_tf_max":   float(d_k1_tf_arr.max()),
        "l2_k1_vs_gen_mean": float(d_k1_gen_arr.mean()),
        "l2_k1_vs_gen_max":  float(d_k1_gen_arr.max()),
        "l2_tf_vs_gen_mean": float(d_tf_gen_arr.mean()),
        "l2_tf_vs_gen_max":  float(d_tf_gen_arr.max()),
        "per_example": results,
    }
    out_path = PROJECT_ROOT / "evaluation" / "results" / "feature_alignment_check.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAlignment check saved → {out_path}")
    print(f"L2(K1, teacher-forced) mean={summary['l2_k1_vs_tf_mean']:.4f}  "
          f"max={summary['l2_k1_vs_tf_max']:.4f}")
    print(f"L2(K1, fresh-gen)      mean={summary['l2_k1_vs_gen_mean']:.4f}  "
          f"max={summary['l2_k1_vs_gen_max']:.4f}")
    return summary


# ---------------------------------------------------------------------------
# 5. Full inference pipeline
# ---------------------------------------------------------------------------
def infer(
    prompt: str,
    model,
    tokenizer,
    probe,
    scaler,
    tau: float,
    device,
    max_new_tokens: int = MAX_NEW_TOKENS,
    feature_cap: Optional[int] = FEATURE_CAP,
) -> dict:
    t0 = time.perf_counter()
    answer_text, feature_vec, _ = extract_hidden_states_generation(
        model, tokenizer, prompt, device, max_new_tokens=max_new_tokens, feature_cap=feature_cap
    )
    feat_sc = scaler.transform(feature_vec.reshape(1, -1))
    risk_score = float(probe.predict_proba(feat_sc)[0, 1])
    abstain = risk_score >= tau
    latency = time.perf_counter() - t0
    return {
        "answer": answer_text,
        "risk_score": risk_score,
        "abstain": abstain,
        "threshold": tau,
        "latency_s": latency,
    }


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="RTA Prototype Detector")
    p.add_argument("--prompt", type=str, default=None,
                   help='Prompt string, e.g. "Q: Who wrote Hamlet?\\nA:"')
    p.add_argument("--threshold", type=float, default=None,
                   help="Abstention threshold (default: from config.json)")
    p.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS,
                   help=f"Max new tokens to generate (default: {MAX_NEW_TOKENS}, Stage 2 short-answer setting)")
    p.add_argument("--feature-cap", type=int, default=FEATURE_CAP,
                   help=f"Max answer tokens used for hidden-state feature extraction (default: {FEATURE_CAP}; <=0 for uncapped)")
    p.add_argument("--align-check", action="store_true",
                   help="Run 20-example K1 alignment check then exit")
    p.add_argument("--device", type=str, default=None,
                   help="cuda or cpu (default: auto)")
    return p.parse_args()


def main():
    args = parse_args()

    if not (DEPLOY_DIR / "probe.pkl").exists():
        print("[ERROR] models/deployment/probe.pkl not found.")
        print("Run scripts/deployment/fit_deployment_probe.py first.")
        sys.exit(1)

    probe, scaler, tau_cfg, cfg = load_probe()
    tau = args.threshold if args.threshold is not None else tau_cfg

    print("Loading Phi-2 (4-bit) ...")
    model, tokenizer = load_model(device=args.device)
    device = next(model.parameters()).device

    if args.align_check:
        run_alignment_check(model, tokenizer, device)
        return

    if args.prompt is None:
        print("[ERROR] Supply --prompt or --align-check.")
        sys.exit(1)

    prompt = args.prompt.replace("\\n", "\n")
    print(f"\nPrompt: {prompt!r}")
    cap = args.feature_cap if (args.feature_cap is not None and args.feature_cap > 0) else None
    result = infer(
        prompt, model, tokenizer, probe, scaler, tau, device,
        max_new_tokens=args.max_tokens, feature_cap=cap
    )
    print(f"\nAnswer:     {result['answer']}")
    print(f"Risk score: {result['risk_score']:.4f}  (threshold={result['threshold']:.2f})")
    print(f"Decision:   {'ABSTAIN' if result['abstain'] else 'RESPOND'}")
    print(f"Latency:    {result['latency_s']:.2f} s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
