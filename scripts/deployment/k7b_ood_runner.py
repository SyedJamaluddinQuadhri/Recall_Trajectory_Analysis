RUNNER_CODE = '''
"""
k7b_ood_runner.py — Standalone runner for SciQ OOD evaluation.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
MAX_NEW_TOKENS = 8
CHECKPOINT_EVERY = 50

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hs-dir", default=None)
    p.add_argument("--splits-path", default=None)
    p.add_argument("--qa-path", default=None)
    p.add_argument("--work-dir", default="/kaggle/working")
    p.add_argument("--smoke", type=int, default=None)
    return p.parse_args()

def fit_probe_from_k1(hs_dir: Path, splits_path: Path, qa_path: Path):
    print("Fitting deployment probe on dev hidden states...")
    splits = json.load(open(splits_path))
    qa = json.load(open(qa_path))

    dev_indices = set()
    for fold in splits["dev_folds"]:
        dev_indices.update(fold["train_indices"])
        dev_indices.update(fold["test_indices"])
    dev_indices = sorted(dev_indices)

    dev_labels = np.array([
        1 if qa[idx].get("label") in (1, "1", "confabulated", "confabulation") else 0
        for idx in dev_indices
    ], dtype=np.int32)

    arrays = []
    for l in LAYERS:
        hp = np.load(hs_dir / f"hidden_layer_{l}_prompt.npy")[dev_indices].astype(np.float32)
        ha = np.load(hs_dir / f"hidden_layer_{l}_answer.npy")[dev_indices].astype(np.float32)
        arrays.append(np.concatenate([hp, ha], axis=1))
    X_dev = np.concatenate(arrays, axis=1)
    print(f"X_dev shape: {X_dev.shape}")

    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)

    clf = LogisticRegression(
        C=1e-4, max_iter=2000, class_weight="balanced",
        random_state=42, solver="lbfgs"
    )
    clf.fit(X_dev_s, dev_labels)
    print("Probe fitted successfully on dev.")
    return clf, scaler

def load_sciq(n_samples=None):
    from datasets import load_dataset
    print("Loading SciQ test split...")
    ds = load_dataset("allenai/sciq", split="test", trust_remote_code=True)
    items = []
    for ex in ds:
        items.append({
            "question": ex["question"],
            "correct_answer": ex["correct_answer"],
            "support": ex.get("support", ""),
        })
        if n_samples and len(items) >= n_samples:
            break
    print(f"Loaded {len(items)} SciQ examples.")
    return items

def compute_bootstrap_ci(y_true, scores, B=2000, seed=42):
    auc = float(roc_auc_score(y_true, scores))
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boots = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        yt, sc = np.array(y_true)[idx], np.array(scores)[idx]
        if len(np.unique(yt)) < 2: continue
        boots.append(roc_auc_score(yt, sc))
    if boots:
        return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return auc, auc, auc

def compute_aurc(y_true, scores):
    order = np.argsort(scores)
    y_s = np.array(y_true)[order]
    n = len(y_s)
    return float(np.trapz([np.mean(y_s[:k+1]) for k in range(n)], [k/n for k in range(n)]))

def main():
    args = parse_args()
    work_dir = Path(args.work_dir)
    ckpt_path = work_dir / "sciq_ood_checkpoint.json"
    out_path = work_dir / ("sciq_ood_smoke_results.json" if args.smoke else "sciq_ood_results.json")

    items = load_sciq(args.smoke)

    # Load/fit probe
    if args.hs_dir and args.splits_path and args.qa_path:
        probe, scaler = fit_probe_from_k1(Path(args.hs_dir), Path(args.splits_path), Path(args.qa_path))
    else:
        raise ValueError("Must supply --hs-dir, --splits-path, and --qa-path to fit deployment probe.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Phi-2 on {device} (4-bit NF4)...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    ) if device == "cuda" else None

    MODEL_ID = "microsoft/phi-2"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        output_hidden_states=True,
    )
    model.eval()

    state = {"results": []}
    if ckpt_path.exists() and not args.smoke:
        state = json.load(open(ckpt_path))
        print(f"Resuming from checkpoint: {len(state[\"results\"])} already evaluated.")

    done_q = {r["question"] for r in state["results"]}
    to_do = [x for x in items if x["question"] not in done_q]

    t_start = time.perf_counter()
    for i, ex in enumerate(to_do):
        prompt = f"Q: {ex[\"question\"]}\\nA:"
        t0 = time.perf_counter()

        prompt_inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = prompt_inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen_out = model.generate(
                **prompt_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_token_ids = gen_out[0][prompt_len:].tolist()
            if not gen_token_ids:
                gen_token_ids = [tokenizer.eos_token_id]
            gen_text = tokenizer.decode(gen_token_ids, skip_special_tokens=True).split("\\n")[0].strip()

            full_ids = torch.cat([
                prompt_inputs["input_ids"],
                torch.tensor([gen_token_ids], device=device),
            ], dim=1)
            out = model(input_ids=full_ids, output_hidden_states=True)
            hidden_states = out.hidden_states

            prompt_last_pos = prompt_len - 1
            answer_last_pos = full_ids.shape[1] - 1

            parts = []
            for l in LAYERS:
                hs = hidden_states[l + 1]
                p_vec = hs[0, prompt_last_pos, :].cpu().float().numpy()
                a_vec = hs[0, answer_last_pos, :].cpu().float().numpy()
                parts.extend([p_vec, a_vec])
            feature_vec = np.concatenate(parts).astype(np.float32)

        feat_sc = scaler.transform(feature_vec.reshape(1, -1))
        risk = float(probe.predict_proba(feat_sc)[0, 1])

        # Pseudo-label: 0 if correct_answer is exact substring of generated text, else 1
        gold_ans = ex["correct_answer"].strip().lower()
        label = 0 if gold_ans in gen_text.strip().lower() else 1
        lat = time.perf_counter() - t0

        state["results"].append({
            "question": ex["question"],
            "correct_answer": ex["correct_answer"],
            "generated": gen_text,
            "label": label,
            "risk_score": risk,
            "latency_s": lat,
        })

        if (i + 1) % CHECKPOINT_EVERY == 0 and not args.smoke:
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed
            rem = (len(to_do) - i - 1) / rate
            print(f"  {i+1}/{len(to_do)}  {elapsed:.0f}s elapsed  ~{rem/60:.0f} min remaining")
            json.dump(state, open(ckpt_path, "w"))

    if not args.smoke:
        json.dump(state, open(ckpt_path, "w"))

    # Metrics
    res = state["results"]
    y_true = [r["label"] for r in res]
    scores = [r["risk_score"] for r in res]
    lats   = [r["latency_s"] for r in res]

    n_confab = sum(y_true)
    n_correct = len(y_true) - n_confab
    confab_rate = n_confab / len(y_true)

    if len(set(y_true)) >= 2:
        auroc, ci_lo, ci_hi = compute_bootstrap_ci(y_true, scores, B=2000)
        aurc = compute_aurc(y_true, scores)
    else:
        auroc = ci_lo = ci_hi = aurc = None

    final_data = {
        "dataset": "SciQ test split (allenai/sciq)",
        "hardware": "Kaggle T4 GPU" if device == "cuda" else "CPU",
        "n_examples": len(res),
        "class_counts": {
            "n_correct": n_correct,
            "n_confabulation": n_confab,
            "confabulation_rate": round(confab_rate, 4),
        },
        "auroc": auroc,
        "auroc_ci_lo": ci_lo,
        "auroc_ci_hi": ci_hi,
        "auroc_ci_width": round(ci_hi - ci_lo, 4) if (ci_hi and ci_lo) else None,
        "aurc": aurc,
        "mean_latency_s": float(np.mean(lats)),
        "sd_latency_s": float(np.std(lats, ddof=1)),
        "pseudo_label_method": "exact substring match of correct_answer in generated text (lowercased)",
        "limitations": [
            "Domain Shift: Science QA domain differs substantially from factoid recall (TriviaQA/PopQA).",
            "Label Noise: Substring pseudo-labels do not capture semantic paraphrases.",
            "Zero-shot Model: Phi-2 is tested without domain-specific fine-tuning.",
            "CI Width: Reflects sample variation and class imbalance under pseudo-labeling.",
        ],
    }

    json.dump(final_data, open(out_path, "w"), indent=2)
    print(f"\nSaved final results to {out_path}")
    print(f"n={len(res)}  Confabulation Rate={confab_rate:.3f}")
    if auroc:
        print(f"AUROC: {auroc:.4f}  95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]  (width={ci_hi-ci_lo:.4f})")
        print(f"AURC:  {aurc:.4f}")
    print(f"Latency: {np.mean(lats):.2f}+/-{np.std(lats,ddof=1):.2f} s/ex")

if __name__ == "__main__":
    main()
'''

