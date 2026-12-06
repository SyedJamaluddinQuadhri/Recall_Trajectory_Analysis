
"""
k7_runner.py — K7 Sampling Baseline runner.
Protocol:
  - Phi-2 4-bit (NF4), greedy generate for reference answer.
  - 5 samples per example at temperature=0.8.
  - Primary score: answer-cluster entropy.
  - Secondary: NLL variance, greedy-agreement rate.
  - Checkpoint every 50 examples.
"""
import json, math, os, time, argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sklearn.metrics import roc_auc_score

# ---- Args ----
p = argparse.ArgumentParser()
p.add_argument("--labeled-qa",   required=True)
p.add_argument("--splits-path",  required=True)
p.add_argument("--work-dir",     default="/kaggle/working")
p.add_argument("--smoke",        type=int, default=None,
               help="Restrict to N examples for smoke test")
p.add_argument("--k-samples",    type=int, default=5)
p.add_argument("--temperature",  type=float, default=0.8)
p.add_argument("--max-new-tokens", type=int, default=8)
args = p.parse_args()

WORK_DIR = Path(args.work_dir)
CKPT_PATH   = WORK_DIR / "k7_checkpoint.json"
RESULT_PATH = WORK_DIR / "k7_results.json"
CHECKPOINT_EVERY = 50

# ---- Load data and held-out indices from splits.json ----
labeled = json.load(open(args.labeled_qa))
splits  = json.load(open(args.splits_path))
held_out_indices = splits["held_out_indices"]

heldout = []
for idx in held_out_indices:
    ex = labeled[idx]
    y_true = 1 if ex.get("label") in (1, "1", "confabulated", "confabulation") else 0
    heldout.append({"example_idx": int(idx), "y_true": int(y_true)})
heldout = sorted(heldout, key=lambda x: x["example_idx"])

if args.smoke:
    heldout = heldout[:args.smoke]
print(f"Held-out examples to evaluate: {len(heldout)}")

# ---- Load model ----
MODEL_ID = "microsoft/phi-2"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
) if device == "cuda" else None

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_cfg,
    device_map="auto" if device == "cuda" else None,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True,
)
model.eval()
print("Model loaded.")

# ---- Checkpoint ----
state = {"results": []}
if CKPT_PATH.exists() and not args.smoke:
    state = json.load(open(CKPT_PATH))
    print(f"Checkpoint: {len(state["results"])} already done.")

done_q = {r["example_idx"] for r in state["results"]}
to_do  = [h for h in heldout if h["example_idx"] not in done_q]

# ---- Scoring functions ----
def cluster_entropy(decoded_list):
    """Shannon entropy of answer-cluster probability distribution."""
    counts = Counter(s.strip().lower() for s in decoded_list)
    n = sum(counts.values())
    return -sum((c/n) * math.log(c/n + 1e-12) for c in counts.values())

def nll_variance(nlls):
    return float(np.var(nlls))

@torch.no_grad()
def compute_per_sample_nll(model, tokenizer, prompt, answer_text, device):
    """Mean-token NLL for a given (prompt, answer) pair."""
    p_ids = tokenizer(prompt,      return_tensors="pt").input_ids[0].tolist()
    a_ids = tokenizer(answer_text, add_special_tokens=False).input_ids
    if not a_ids:
        return 0.0
    full_ids = torch.tensor([p_ids + a_ids], device=device)
    n_prompt = len(p_ids)
    labels   = full_ids.clone()
    labels[0, :n_prompt] = -100  # mask prompt
    out = model(input_ids=full_ids, labels=labels)
    return float(out.loss.item())

# ---- Main loop ----
t_start = time.perf_counter()
for i, h in enumerate(to_do):
    ex_idx = h["example_idx"]
    item   = labeled[ex_idx]
    prompt = f"Q: {item["question"]}\nA:"
    y_true = h["y_true"]

    t0 = time.perf_counter()

    # Greedy reference answer
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        greedy_out = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
        )
    greedy_ids  = greedy_out[0][inputs["input_ids"].shape[1]:].tolist()
    greedy_text = tokenizer.decode(greedy_ids, skip_special_tokens=True).split("\n")[0].strip()

    # 5 stochastic samples
    sample_texts = []
    sample_nlls  = []
    for _ in range(args.k_samples):
        with torch.no_grad():
            samp_out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=True, temperature=args.temperature,
                pad_token_id=tokenizer.eos_token_id,
            )
        samp_ids  = samp_out[0][inputs["input_ids"].shape[1]:].tolist()
        samp_text = tokenizer.decode(samp_ids, skip_special_tokens=True).split("\n")[0].strip()
        sample_texts.append(samp_text)
        nll = compute_per_sample_nll(model, tokenizer, prompt, samp_text, device)
        sample_nlls.append(nll)

    lat = time.perf_counter() - t0

    # Scores
    ent      = cluster_entropy(sample_texts)
    nll_var  = nll_variance(sample_nlls)
    greedy_agree = sum(1 for s in sample_texts
                       if s.strip().lower() == greedy_text.strip().lower()) / args.k_samples

    if device == "cuda":
        peak_vram = torch.cuda.max_memory_allocated() / 1e6
        torch.cuda.reset_peak_memory_stats()
    else:
        peak_vram = None

    state["results"].append({
        "example_idx":    ex_idx,
        "y_true":         y_true,
        "cluster_entropy": ent,
        "nll_variance":    nll_var,
        "greedy_agreement": greedy_agree,
        "greedy_answer":   greedy_text,
        "sample_answers":  sample_texts,
        "latency_s":       lat,
        "peak_vram_mb":    peak_vram,
    })

    if (i + 1) % CHECKPOINT_EVERY == 0 and not args.smoke:
        elapsed = time.perf_counter() - t_start
        rate = (i + 1) / elapsed
        rem = (len(to_do) - i - 1) / rate
        print(f"  {i+1}/{len(to_do)}  {elapsed:.0f}s elapsed  ~{rem/60:.0f} min remaining")
        json.dump(state, open(CKPT_PATH, "w"))

if not args.smoke:
    json.dump(state, open(CKPT_PATH, "w"))

# ---- Metrics ----
res   = state["results"]
y_all = [r["y_true"]          for r in res]
ent_scores = [r["cluster_entropy"]  for r in res]  # higher = more uncertain
nll_scores = [r["nll_variance"]     for r in res]
lats  = [r["latency_s"]        for r in res]

def auroc_ci(y, s, B=2000, seed=42):
    auc = float(roc_auc_score(y, s))
    rng = np.random.RandomState(seed)
    n   = len(y)
    boot = []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        yt  = np.array(y)[idx]; sc = np.array(s)[idx]
        if len(np.unique(yt)) < 2: continue
        boot.append(roc_auc_score(yt, sc))
    return auc, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

def compute_aurc(y, s):
    order = np.argsort(s)
    ys    = np.array(y)[order]
    n     = len(ys)
    return float(np.trapz([np.mean(ys[:k+1]) for k in range(n)], [k/n for k in range(n)]))

auroc_ent, ci_lo_ent, ci_hi_ent = auroc_ci(y_all, ent_scores)
aurc_ent  = compute_aurc(y_all, ent_scores)
auroc_nll, ci_lo_nll, ci_hi_nll = auroc_ci(y_all, nll_scores)

output = {
    "n": len(res),
    "k_samples": args.k_samples,
    "temperature": args.temperature,
    "primary_score": "cluster_entropy",
    "auroc_cluster_entropy":   auroc_ent,
    "auroc_ci_lo":             ci_lo_ent,
    "auroc_ci_hi":             ci_hi_ent,
    "aurc_cluster_entropy":    aurc_ent,
    "auroc_nll_variance":      auroc_nll,
    "auroc_nll_ci_lo":         ci_lo_nll,
    "auroc_nll_ci_hi":         ci_hi_nll,
    "mean_latency_s":          float(np.mean(lats)),
    "sd_latency_s":            float(np.std(lats, ddof=1)),
    "hardware": "Kaggle T4" if torch.cuda.is_available() else "CPU",
    "note": "smoke" if args.smoke else "full",
}

out_path = WORK_DIR / ("k7_smoke_results.json" if args.smoke else "k7_results.json")
json.dump(output, open(out_path, "w"), indent=2)
print(f"Results saved to {out_path}")
print(f"AUROC (cluster entropy): {auroc_ent:.4f}  CI [{ci_lo_ent:.4f}, {ci_hi_ent:.4f}]")
print(f"AURC  (cluster entropy): {aurc_ent:.4f}")
print(f"Latency: {np.mean(lats):.2f}+/-{np.std(lats,ddof=1):.2f} s/ex ({args.k_samples} samples)")
