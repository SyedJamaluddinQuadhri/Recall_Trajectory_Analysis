"""
extended_alignment_check.py — Task 5: Extended alignment check.

Computes and saves to evaluation/results/extended_alignment_check.json:
  1. Cosine similarity (K1 vs TF, K1 vs gen, TF vs gen) and Relative L2
     (L2 / ||K1||) for the 20 aligned dev examples from feature_alignment_check.json.
     Uses K1 .npy files in evaluation/kaggle results/K1_hidden_states/hidden-states/
     and extracts TF & fresh-gen features locally on GPU for those 20 examples.
  2. Local-vs-Kaggle score-shift analysis on the 20 aligned dev examples
     (local TF & local gen probe scores vs K1 refitted probe vs K5b OOF scores)
     AND across all 1,185 held-out examples (K1 refitted, local Variant A 4-bit TF,
     local Variant B 4-bit fresh-gen vs K5b held-out ensemble).
  3. Coverage and accuracy by tau (0.3..0.9) on local held-out features
     (Variant A 4-bit TF, Variant B 4-bit fresh-gen with recomputed labels, and
     K1 refitted probe).
  4. Explicit abstention rule from models/deployment/config.json.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

HS_DIR     = PROJECT_ROOT / "evaluation" / "kaggle results" / "K1_hidden_states" / "hidden-states"
K5B_DIR    = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"
DEPLOY_DIR = PROJECT_ROOT / "models" / "deployment"
OUT_DIR    = PROJECT_ROOT / "evaluation" / "results"
DATA_DIR   = PROJECT_ROOT / "data" / "processed"
ALIGN_PATH = OUT_DIR / "feature_alignment_check.json"
CKPT_PATH  = OUT_DIR / "reproduce_auroc_checkpoint.json"

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    na = np.linalg.norm(a64)
    nb = np.linalg.norm(b64)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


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


def load_k1_features():
    """Load K1 hidden-state arrays -> (6000, 40960) float32."""
    all_exist = all(
        (HS_DIR / f"hidden_layer_{l}_{t}.npy").exists()
        for l in LAYERS for t in ("prompt", "answer")
    )
    if not all_exist:
        raise FileNotFoundError(f"Missing K1 .npy arrays in {HS_DIR}")
    print(f"Loading K1 hidden-state arrays from {HS_DIR} ...")
    parts = []
    for l in LAYERS:
        hp = np.load(HS_DIR / f"hidden_layer_{l}_prompt.npy").astype(np.float32)
        ha = np.load(HS_DIR / f"hidden_layer_{l}_answer.npy").astype(np.float32)
        parts.append(np.concatenate([hp, ha], axis=1))
    X = np.concatenate(parts, axis=1)
    print(f"K1 feature matrix: {X.shape}")
    return X


def compute_tau_sweep(scores: np.ndarray, y_true: np.ndarray, taus):
    cov_map = {}
    acc_map = {}
    n_ans_map = {}
    for tau in taus:
        answered = scores < tau
        cov = float(np.mean(answered))
        n_ans = int(answered.sum())
        acc = float(np.mean(y_true[answered] == 0)) if n_ans > 0 else None
        cov_map[str(tau)] = round(cov, 4)
        acc_map[str(tau)] = round(acc, 4) if acc is not None else None
        n_ans_map[str(tau)] = n_ans
    return cov_map, acc_map, n_ans_map


def shift_stats(local_scores: np.ndarray, ref_scores: np.ndarray):
    diff = local_scores - ref_scores
    return {
        "mean_shift_local_minus_k5b": round(float(np.mean(diff)), 6),
        "mae": round(float(np.mean(np.abs(diff))), 6),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 6),
        "std": round(float(np.std(diff)), 6),
        "max_abs_shift": round(float(np.max(np.abs(diff))), 6),
        "pearson_r": round(float(np.corrcoef(local_scores, ref_scores)[0, 1]), 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gpu", action="store_true", help="Skip 20-example GPU extraction")
    args = parser.parse_args()

    print("=" * 72)
    print("Task 5: Extended alignment check (cosine, rel-L2, score shift, tau sweep)")
    print("=" * 72)

    if not ALIGN_PATH.exists():
        print(f"[ERROR] {ALIGN_PATH} not found")
        sys.exit(1)
    align = json.loads(ALIGN_PATH.read_bytes())
    per_ex = align.get("per_example", [])
    ex_indices = [r["example_idx"] for r in per_ex]
    print(f"Loaded {len(per_ex)} alignment examples: {ex_indices}")

    # IMPORTANT on Windows: load torch / Phi-2 BEFORE sklearn to avoid OpenMP conflict
    model = tokenizer = device = None
    if not args.no_gpu:
        import torch
        from scripts.deployment.deploy_phi2_detector import (
            extract_hidden_states_generation,
            extract_hidden_states_teacher_forced,
            load_model,
        )
        print("Loading Phi-2 (4-bit) for 20-example cosine & local score extraction ...")
        model, tokenizer = load_model()
        device = next(model.parameters()).device
        print(f"Loaded Phi-2 on {device}")

    from src.dataset.build_factual_qa import exact_match
    from src.instrumentation.trajectory_extractor import tokenize_answer

    # Load K1 features and deployment probe
    K1_X = load_k1_features()
    cfg = json.loads((DEPLOY_DIR / "config.json").read_bytes())
    with open(DEPLOY_DIR / "probe.pkl", "rb") as f:
        probe = pickle.load(f)
    with open(DEPLOY_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    tau_primary = cfg["tau_primary"]
    tau_80cov = cfg.get("tau_80pct_coverage", 0.9)

    labeled = json.loads((DATA_DIR / "labeled_qa.json").read_bytes())
    oof_preds = json.loads((K5B_DIR / "k5b_oof_predictions.json").read_bytes())["m14_full_40k"]
    oof_map = {p["example_idx"]: p for p in oof_preds}

    # Load stored token IDs from data/trajectories/all_trajectories.pkl (Stage 2 / K1 exact IDs)
    from src.instrumentation.trajectory_extractor import LayerTrajectory  # ensures unpickling works without importing sklearn
    traj_path = PROJECT_ROOT / "data" / "trajectories" / "all_trajectories.pkl"
    with open(traj_path, "rb") as f:
        trajectories = pickle.load(f)["trajectories"]
    print(f"Loaded {len(trajectories)} trajectories from all_trajectories.pkl")

    # --- Section 1 & 2: 20 aligned examples ---
    print("\n--- 1 & 2. 20 Aligned Dev Examples: Cosine, Relative L2, Score Shift ---")
    extended_per_ex = []
    for r in per_ex:
        ei = r["example_idx"]
        item = labeled[ei]
        prompt = f"Q: {item['question']}\nA:"
        stored_ans = item.get("model_answer", "")
        k1_feat = K1_X[ei].astype(np.float32)
        k1_norm = float(np.linalg.norm(k1_feat))
        k1_score = float(probe.predict_proba(scaler.transform(k1_feat.reshape(1, -1)))[0, 1])
        k5b_entry = oof_map.get(ei)
        k5b_oof_score = float(k5b_entry["score"]) if k5b_entry else None
        y_true_ex = int(k5b_entry["y_true"]) if k5b_entry else None

        # Stored L2 from original run
        orig_rel_k1_tf = float(r["l2_k1_vs_tf"] / k1_norm)
        orig_rel_k1_gen = float(r["l2_k1_vs_gen"] / k1_norm)
        orig_rel_tf_gen = float(r["l2_tf_vs_gen"] / k1_norm)

        entry = {
            "example_idx": ei,
            "y_true": y_true_ex,
            "stored_answer_matches_gen_orig": r["answer_matches_gold"],
            "k1_feature_norm": round(k1_norm, 4),
            "l2_orig_k1_vs_tf": round(float(r["l2_k1_vs_tf"]), 4),
            "l2_orig_k1_vs_gen": round(float(r["l2_k1_vs_gen"]), 4),
            "l2_orig_tf_vs_gen": round(float(r["l2_tf_vs_gen"]), 4),
            "rel_l2_orig_k1_vs_tf": round(orig_rel_k1_tf, 6),
            "rel_l2_orig_k1_vs_gen": round(orig_rel_k1_gen, 6),
            "rel_l2_orig_tf_vs_gen": round(orig_rel_tf_gen, 6),
            "k1_refitted_probe_score": round(k1_score, 6),
            "k5b_oof_score": round(k5b_oof_score, 6) if k5b_oof_score is not None else None,
        }

        if model is not None:
            # 1) Stored token IDs from all_trajectories.pkl (K1-identical tokenization & truncation)
            stored_ids = list(trajectories[ei].answer_token_ids) or [tokenizer.eos_token_id]
            tf_stored_ids_feat = extract_hidden_states_teacher_forced(model, tokenizer, prompt, stored_ids, device)
            # 2) Teacher-forced full model_answer WITHOUT leading space (reproduce_auroc Variant A)
            ids_nospace = tokenizer(stored_ans, add_special_tokens=False).input_ids or [tokenizer.eos_token_id]
            tf_feat = extract_hidden_states_teacher_forced(model, tokenizer, prompt, ids_nospace, device)
            # 3) Teacher-forced full model_answer WITH leading space (tokenize_answer without 8-tok cap)
            ids_space = tokenize_answer(tokenizer, stored_ans) or [tokenizer.eos_token_id]
            tf_space_feat = extract_hidden_states_teacher_forced(model, tokenizer, prompt, ids_space, device)
            # 4) Fresh generation (current MAX_NEW_TOKENS, Stage 2 setting = 12)
            gen_ans, gen_feat, _ = extract_hidden_states_generation(model, tokenizer, prompt, device)

            d_k1_stored_ids = float(np.linalg.norm(k1_feat - tf_stored_ids_feat))
            d_k1_tf = float(np.linalg.norm(k1_feat - tf_feat))
            d_k1_tf_sp = float(np.linalg.norm(k1_feat - tf_space_feat))
            d_k1_gen = float(np.linalg.norm(k1_feat - gen_feat))
            d_tf_gen = float(np.linalg.norm(tf_feat - gen_feat))

            cos_k1_stored_ids = cosine_sim(k1_feat, tf_stored_ids_feat)
            cos_k1_tf = cosine_sim(k1_feat, tf_feat)
            cos_k1_tf_sp = cosine_sim(k1_feat, tf_space_feat)
            cos_k1_gen = cosine_sim(k1_feat, gen_feat)
            cos_tf_gen = cosine_sim(tf_feat, gen_feat)

            tf_stored_ids_score = float(probe.predict_proba(scaler.transform(tf_stored_ids_feat.reshape(1, -1)))[0, 1])
            tf_score = float(probe.predict_proba(scaler.transform(tf_feat.reshape(1, -1)))[0, 1])
            tf_sp_score = float(probe.predict_proba(scaler.transform(tf_space_feat.reshape(1, -1)))[0, 1])
            gen_score = float(probe.predict_proba(scaler.transform(gen_feat.reshape(1, -1)))[0, 1])

            entry.update({
                "n_stored_traj_tokens": len(stored_ids),
                "n_full_model_ans_tokens_space": len(ids_space),
                "tf_stored_ids_feature_norm": round(float(np.linalg.norm(tf_stored_ids_feat)), 4),
                "tf_feature_norm": round(float(np.linalg.norm(tf_feat)), 4),
                "gen_feature_norm": round(float(np.linalg.norm(gen_feat)), 4),
                "cos_k1_vs_tf_stored_ids": round(cos_k1_stored_ids, 6),
                "cos_k1_vs_tf": round(cos_k1_tf, 6),
                "cos_k1_vs_tf_leading_space": round(cos_k1_tf_sp, 6),
                "cos_k1_vs_gen": round(cos_k1_gen, 6),
                "cos_tf_vs_gen": round(cos_tf_gen, 6),
                "l2_k1_vs_tf_stored_ids": round(d_k1_stored_ids, 4),
                "l2_measured_k1_vs_tf": round(d_k1_tf, 4),
                "l2_measured_k1_vs_tf_leading_space": round(d_k1_tf_sp, 4),
                "l2_measured_k1_vs_gen": round(d_k1_gen, 4),
                "l2_measured_tf_vs_gen": round(d_tf_gen, 4),
                "rel_l2_k1_vs_tf_stored_ids": round(d_k1_stored_ids / k1_norm, 6),
                "rel_l2_k1_vs_tf": round(d_k1_tf / k1_norm, 6),
                "rel_l2_k1_vs_tf_leading_space": round(d_k1_tf_sp / k1_norm, 6),
                "rel_l2_k1_vs_gen": round(d_k1_gen / k1_norm, 6),
                "rel_l2_tf_vs_gen": round(d_tf_gen / k1_norm, 6),
                "local_tf_stored_ids_score": round(tf_stored_ids_score, 6),
                "local_tf_score": round(tf_score, 6),
                "local_tf_leading_space_score": round(tf_sp_score, 6),
                "local_gen_score": round(gen_score, 6),
                "shift_tf_stored_ids_minus_k5b_oof": round(tf_stored_ids_score - k5b_oof_score, 6) if k5b_oof_score is not None else None,
                "shift_local_tf_minus_k5b_oof": round(tf_score - k5b_oof_score, 6) if k5b_oof_score is not None else None,
                "shift_local_gen_minus_k5b_oof": round(gen_score - k5b_oof_score, 6) if k5b_oof_score is not None else None,
                "shift_k1_probe_minus_k5b_oof": round(k1_score - k5b_oof_score, 6) if k5b_oof_score is not None else None,
            })
            print(
                f"  ex={ei:3d} ||K1||={k1_norm:.1f} "
                f"cos(K1,stored_ids)={cos_k1_stored_ids:.5f} relL2={d_k1_stored_ids/k1_norm:.4f} | "
                f"cos(K1,TF_full)={cos_k1_tf:.4f} cos(K1,gen12)={cos_k1_gen:.4f} | "
                f"k5b={k5b_oof_score:.3f} stored_ids={tf_stored_ids_score:.3f} gen12={gen_score:.3f}"
            )
        else:
            print(f"  ex={ei:3d} ||K1||={k1_norm:.1f} relL2_orig(K1,TF)={orig_rel_k1_tf:.4f} k5b={k5b_oof_score:.3f} k1_probe={k1_score:.3f}")

        extended_per_ex.append(entry)

    # Summarize 20 examples
    sec1_summary = {
        "n_examples": len(extended_per_ex),
        "k1_features_path": str(HS_DIR),
        "rel_l2_from_stored_alignment": {
            "k1_vs_tf_mean": round(float(np.mean([e["rel_l2_orig_k1_vs_tf"] for e in extended_per_ex])), 6),
            "k1_vs_tf_max": round(float(np.max([e["rel_l2_orig_k1_vs_tf"] for e in extended_per_ex])), 6),
            "k1_vs_gen_mean": round(float(np.mean([e["rel_l2_orig_k1_vs_gen"] for e in extended_per_ex])), 6),
            "k1_vs_gen_max": round(float(np.max([e["rel_l2_orig_k1_vs_gen"] for e in extended_per_ex])), 6),
            "tf_vs_gen_mean": round(float(np.mean([e["rel_l2_orig_tf_vs_gen"] for e in extended_per_ex])), 6),
            "tf_vs_gen_max": round(float(np.max([e["rel_l2_orig_tf_vs_gen"] for e in extended_per_ex])), 6),
        },
    }
    if model is not None:
        sec1_summary["cosine_similarity_summary"] = {
            "cos_k1_vs_tf_stored_ids_mean": round(float(np.mean([e["cos_k1_vs_tf_stored_ids"] for e in extended_per_ex])), 6),
            "cos_k1_vs_tf_stored_ids_min": round(float(np.min([e["cos_k1_vs_tf_stored_ids"] for e in extended_per_ex])), 6),
            "cos_k1_vs_tf_mean": round(float(np.mean([e["cos_k1_vs_tf"] for e in extended_per_ex])), 6),
            "cos_k1_vs_tf_min": round(float(np.min([e["cos_k1_vs_tf"] for e in extended_per_ex])), 6),
            "cos_k1_vs_tf_leading_space_mean": round(float(np.mean([e["cos_k1_vs_tf_leading_space"] for e in extended_per_ex])), 6),
            "cos_k1_vs_tf_leading_space_min": round(float(np.min([e["cos_k1_vs_tf_leading_space"] for e in extended_per_ex])), 6),
            "cos_k1_vs_gen_mean": round(float(np.mean([e["cos_k1_vs_gen"] for e in extended_per_ex])), 6),
            "cos_k1_vs_gen_min": round(float(np.min([e["cos_k1_vs_gen"] for e in extended_per_ex])), 6),
            "cos_tf_vs_gen_mean": round(float(np.mean([e["cos_tf_vs_gen"] for e in extended_per_ex])), 6),
            "cos_tf_vs_gen_min": round(float(np.min([e["cos_tf_vs_gen"] for e in extended_per_ex])), 6),
        }
        sec1_summary["rel_l2_measured_summary"] = {
            "k1_vs_tf_stored_ids_mean": round(float(np.mean([e["rel_l2_k1_vs_tf_stored_ids"] for e in extended_per_ex])), 6),
            "k1_vs_tf_stored_ids_max": round(float(np.max([e["rel_l2_k1_vs_tf_stored_ids"] for e in extended_per_ex])), 6),
            "k1_vs_tf_mean": round(float(np.mean([e["rel_l2_k1_vs_tf"] for e in extended_per_ex])), 6),
            "k1_vs_tf_leading_space_mean": round(float(np.mean([e["rel_l2_k1_vs_tf_leading_space"] for e in extended_per_ex])), 6),
            "k1_vs_gen_mean": round(float(np.mean([e["rel_l2_k1_vs_gen"] for e in extended_per_ex])), 6),
            "tf_vs_gen_mean": round(float(np.mean([e["rel_l2_tf_vs_gen"] for e in extended_per_ex])), 6),
        }

    k5b_20 = np.array([e["k5b_oof_score"] for e in extended_per_ex])
    k1p_20 = np.array([e["k1_refitted_probe_score"] for e in extended_per_ex])
    sec2_shift = {
        "n_examples": len(extended_per_ex),
        "k1_refitted_vs_k5b_oof": shift_stats(k1p_20, k5b_20),
    }
    if model is not None:
        tf_s_20 = np.array([e["local_tf_stored_ids_score"] for e in extended_per_ex])
        tf_20 = np.array([e["local_tf_score"] for e in extended_per_ex])
        tf_sp_20 = np.array([e["local_tf_leading_space_score"] for e in extended_per_ex])
        gen_20 = np.array([e["local_gen_score"] for e in extended_per_ex])
        sec2_shift["local_tf_stored_ids_vs_k5b_oof"] = shift_stats(tf_s_20, k5b_20)
        sec2_shift["local_tf_vs_k5b_oof"] = shift_stats(tf_20, k5b_20)
        sec2_shift["local_tf_leading_space_vs_k5b_oof"] = shift_stats(tf_sp_20, k5b_20)
        sec2_shift["local_gen_vs_k5b_oof"] = shift_stats(gen_20, k5b_20)

    # --- Section 3 & 4: Full held-out (n=1,185) score shift & tau sweep ---
    print("\n--- 3. Full Held-Out Score-Shift (n=1185) ---")
    heldout_preds = sorted(
        json.loads((K5B_DIR / "k5b_heldout_predictions.json").read_bytes())["m14_full_40k"],
        key=lambda x: x["example_idx"],
    )
    h_indices = [p["example_idx"] for p in heldout_preds]
    h_true = np.array([p["y_true"] for p in heldout_preds])
    h_k5b_scores = np.array([p["score"] for p in heldout_preds])

    X_held_k1 = K1_X[h_indices]
    h_k1_refitted_scores = probe.predict_proba(scaler.transform(X_held_k1))[:, 1]

    ckpt = json.loads(CKPT_PATH.read_bytes())
    va_map = {r["example_idx"]: r for r in ckpt["variant_a"]}
    vb_map_8 = {r["example_idx"]: r for r in ckpt["variant_b"]}
    h_local_tf_scores = np.array([va_map[ei]["score"] for ei in h_indices])
    h_local_gen_scores_8 = np.array([vb_map_8[ei]["score"] for ei in h_indices])
    h_true_vb_recomp_8 = np.array([
        0 if exact_match(vb_map_8[ei]["generated_answer"], labeled[ei].get("gold_answers", [])) else 1
        for ei in h_indices
    ])

    ckpt12_path = OUT_DIR / "reproduce_auroc_12tok_checkpoint.json"
    vb12_present = ckpt12_path.exists() and len(json.loads(ckpt12_path.read_bytes()).get("variant_b", [])) == len(h_indices)
    if vb12_present:
        vb_map_12 = {r["example_idx"]: r for r in json.loads(ckpt12_path.read_bytes())["variant_b"]}
        h_local_gen_scores_12 = np.array([vb_map_12[ei]["score"] for ei in h_indices])
        h_true_vb_recomp_12 = np.array([
            0 if exact_match(vb_map_12[ei]["generated_answer"], labeled[ei].get("gold_answers", [])) else 1
            for ei in h_indices
        ])

    ckpt12_cap8_path = OUT_DIR / "reproduce_auroc_12tok_cap8_checkpoint.json"
    vb12_cap8_present = ckpt12_cap8_path.exists() and len(json.loads(ckpt12_cap8_path.read_bytes()).get("variant_b", [])) == len(h_indices)
    if vb12_cap8_present:
        vb_map_12c8 = {r["example_idx"]: r for r in json.loads(ckpt12_cap8_path.read_bytes())["variant_b"]}
        h_local_gen_scores_12c8 = np.array([vb_map_12c8[ei]["score"] for ei in h_indices])
        h_true_vb_recomp_12c8 = np.array([
            0 if exact_match(vb_map_12c8[ei]["generated_answer"], labeled[ei].get("gold_answers", [])) else 1
            for ei in h_indices
        ])

    ckpt12_pf_path = OUT_DIR / "reproduce_auroc_12tok_cap8_posfixed_checkpoint.json"
    vb12_pf_present = ckpt12_pf_path.exists() and len(json.loads(ckpt12_pf_path.read_bytes()).get("variant_b", [])) == len(h_indices)
    if vb12_pf_present:
        vb_map_12pf = {r["example_idx"]: r for r in json.loads(ckpt12_pf_path.read_bytes())["variant_b"]}
        h_local_gen_scores_12pf = np.array([vb_map_12pf[ei]["score"] for ei in h_indices])
        h_true_vb_recomp_12pf = np.array([
            0 if exact_match(vb_map_12pf[ei]["generated_answer"], labeled[ei].get("gold_answers", [])) else 1
            for ei in h_indices
        ])

    auc_k5b, lo_k, hi_k = compute_auroc_and_ci(h_true.tolist(), h_k5b_scores.tolist())
    auc_k1p, lo_1, hi_1 = compute_auroc_and_ci(h_true.tolist(), h_k1_refitted_scores.tolist())
    auc_va, lo_a, hi_a = compute_auroc_and_ci(h_true.tolist(), h_local_tf_scores.tolist())
    auc_vb_rec8, lo_b8, hi_b8 = compute_auroc_and_ci(h_true_vb_recomp_8.tolist(), h_local_gen_scores_8.tolist())

    sec3_shift = {
        "n": len(h_indices),
        "auroc_k5b_ensemble": {"auroc": round(auc_k5b, 6), "ci": [round(lo_k, 4), round(hi_k, 4)]},
        "auroc_k1_refitted_probe": {"auroc": round(auc_k1p, 6), "ci": [round(lo_1, 4), round(hi_1, 4)]},
        "auroc_local_4bit_tf_variant_a": {"auroc": round(auc_va, 6), "ci": [round(lo_a, 4), round(hi_a, 4)]},
        "auroc_local_4bit_gen_8tok_appendix": {"auroc": round(auc_vb_rec8, 6), "ci": [round(lo_b8, 4), round(hi_b8, 4)]},
        "k1_refitted_vs_k5b": shift_stats(h_k1_refitted_scores, h_k5b_scores),
        "local_4bit_tf_vs_k5b": shift_stats(h_local_tf_scores, h_k5b_scores),
        "local_4bit_gen_8tok_vs_k5b": shift_stats(h_local_gen_scores_8, h_k5b_scores),
        "local_4bit_tf_vs_k1_refitted": shift_stats(h_local_tf_scores, h_k1_refitted_scores),
    }
    if vb12_pf_present:
        auc_vb_pf, lo_pf, hi_pf = compute_auroc_and_ci(h_true_vb_recomp_12pf.tolist(), h_local_gen_scores_12pf.tolist())
        sec3_shift["auroc_local_4bit_gen_12tok_cap8_posfixed_primary"] = {"auroc": round(auc_vb_pf, 6), "ci": [round(lo_pf, 4), round(hi_pf, 4)]}
        sec3_shift["local_4bit_gen_12tok_cap8_posfixed_vs_k5b"] = shift_stats(h_local_gen_scores_12pf, h_k5b_scores)
    if vb12_cap8_present:
        auc_vb_c8, lo_c8, hi_c8 = compute_auroc_and_ci(h_true_vb_recomp_12c8.tolist(), h_local_gen_scores_12c8.tolist())
        sec3_shift["auroc_local_4bit_gen_12tok_cap8_posoffset1_appendix"] = {"auroc": round(auc_vb_c8, 6), "ci": [round(lo_c8, 4), round(hi_c8, 4)]}
        sec3_shift["local_4bit_gen_12tok_cap8_posoffset1_vs_k5b"] = shift_stats(h_local_gen_scores_12c8, h_k5b_scores)
    if vb12_present:
        auc_vb_rec12, lo_b12, hi_b12 = compute_auroc_and_ci(h_true_vb_recomp_12.tolist(), h_local_gen_scores_12.tolist())
        sec3_shift["auroc_local_4bit_gen_12tok_uncapped_posoffset1_appendix"] = {"auroc": round(auc_vb_rec12, 6), "ci": [round(lo_b12, 4), round(hi_b12, 4)]}
        sec3_shift["local_4bit_gen_12tok_uncapped_posoffset1_vs_k5b"] = shift_stats(h_local_gen_scores_12, h_k5b_scores)

    print(f"  K5b AUROC={auc_k5b:.4f}, K1-refit={auc_k1p:.4f} (MAE vs K5b={sec3_shift['k1_refitted_vs_k5b']['mae']})")
    print(f"  Local 4-bit TF AUROC={auc_va:.4f} (MAE vs K5b={sec3_shift['local_4bit_tf_vs_k5b']['mae']}, r={sec3_shift['local_4bit_tf_vs_k5b']['pearson_r']})")
    if vb12_pf_present:
        print(f"  Local 4-bit Gen 12tok (cap=8 posfixed PRIMARY) AUROC={auc_vb_pf:.4f} (MAE vs K5b={sec3_shift['local_4bit_gen_12tok_cap8_posfixed_vs_k5b']['mae']}, r={sec3_shift['local_4bit_gen_12tok_cap8_posfixed_vs_k5b']['pearson_r']})")
    if vb12_cap8_present:
        print(f"  Local 4-bit Gen 12tok (cap=8 pos+1 appendix) AUROC={auc_vb_c8:.4f} (MAE vs K5b={sec3_shift['local_4bit_gen_12tok_cap8_posoffset1_vs_k5b']['mae']}, r={sec3_shift['local_4bit_gen_12tok_cap8_posoffset1_vs_k5b']['pearson_r']})")
    if vb12_present:
        print(f"  Local 4-bit Gen 12tok (uncapped appendix) AUROC={auc_vb_rec12:.4f} (MAE vs K5b={sec3_shift['local_4bit_gen_12tok_uncapped_posoffset1_vs_k5b']['mae']}, r={sec3_shift['local_4bit_gen_12tok_uncapped_posoffset1_vs_k5b']['pearson_r']})")
    print(f"  Local 4-bit Gen 8tok (appendix) AUROC(recomp)={auc_vb_rec8:.4f}")

    # --- Section 4: Coverage and accuracy by tau ---
    print("\n--- 4. Coverage and Accuracy by tau (local held-out features, n=1185) ---")
    taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    cov_va, acc_va, n_va = compute_tau_sweep(h_local_tf_scores, h_true, taus)
    cov_vb8, acc_vb8, n_vb8 = compute_tau_sweep(h_local_gen_scores_8, h_true_vb_recomp_8, taus)
    cov_k1, acc_k1, n_k1 = compute_tau_sweep(h_k1_refitted_scores, h_true, taus)
    cov_vb12pf = acc_vb12pf = n_vb12pf = None
    if vb12_pf_present:
        cov_vb12pf, acc_vb12pf, n_vb12pf = compute_tau_sweep(h_local_gen_scores_12pf, h_true_vb_recomp_12pf, taus)
    cov_vb12c8 = acc_vb12c8 = n_vb12c8 = None
    if vb12_cap8_present:
        cov_vb12c8, acc_vb12c8, n_vb12c8 = compute_tau_sweep(h_local_gen_scores_12c8, h_true_vb_recomp_12c8, taus)
    cov_vb12 = acc_vb12 = n_vb12 = None
    if vb12_present:
        cov_vb12, acc_vb12, n_vb12 = compute_tau_sweep(h_local_gen_scores_12, h_true_vb_recomp_12, taus)
    for t in taus:
        pf_s = f"Gen12c8PF cov={cov_vb12pf[str(t)]:.3f} acc={acc_vb12pf[str(t)]:.3f} | " if vb12_pf_present else ""
        c8_s = f"Gen12c8(+1) cov={cov_vb12c8[str(t)]:.3f} acc={acc_vb12c8[str(t)]:.3f} | " if vb12_cap8_present else ""
        g12_s = f"Gen12 cov={cov_vb12[str(t)]:.3f} acc={acc_vb12[str(t)]:.3f} | " if vb12_present else ""
        print(f"  tau={t}: TF cov={cov_va[str(t)]:.3f} acc={acc_va[str(t)]:.3f} | {pf_s}{c8_s}{g12_s}Gen8 cov={cov_vb8[str(t)]:.3f} acc={acc_vb8[str(t)]:.3f} | K1 cov={cov_k1[str(t)]:.3f} acc={acc_k1[str(t)]:.3f}")

    # --- Section 5: Abstention rule ---
    abstention_rule = {
        "rule": "Answer if risk_score < tau; Abstain (refuse/flag confabulation) if risk_score >= tau",
        "score_definition": "risk_score = probe.predict_proba(scaler.transform(feature_40960))[0, 1] (P(confabulation), logistic regression C=1e-4)",
        "tau_primary": tau_primary,
        "tau_80pct_coverage": tau_80cov,
        "dev_calibration_note": (
            f"Thresholds chosen on dev OOF scores (n=4,815, never held-out) in fit_deployment_probe.py: "
            f"tau_primary={tau_primary} (default decision boundary, dev coverage={cfg['dev_coverage_by_tau']['0.5']:.4f}) "
            f"and tau_80pct_coverage={tau_80cov} (smallest threshold in grid achieving >=80% dev coverage)."
        ),
        "source": "models/deployment/config.json",
    }

    sec4_out = {
        "taus": taus,
        "local_4bit_tf_variant_a": {"coverage": cov_va, "accuracy": acc_va, "n_answered": n_va},
        "local_4bit_fresh_gen_8tok_appendix": {"coverage": cov_vb8, "accuracy": acc_vb8, "n_answered": n_vb8},
        "k1_refitted_heldout": {"coverage": cov_k1, "accuracy": acc_k1, "n_answered": n_k1},
        "note": "Coverage = fraction with risk_score < tau (answered). Accuracy = fraction correct (y_true=0) among answered.",
    }
    if vb12_pf_present:
        sec4_out["local_4bit_fresh_gen_12tok_cap8_posfixed_primary"] = {"coverage": cov_vb12pf, "accuracy": acc_vb12pf, "n_answered": n_vb12pf}
    if vb12_cap8_present:
        sec4_out["local_4bit_fresh_gen_12tok_cap8_posoffset1_appendix"] = {"coverage": cov_vb12c8, "accuracy": acc_vb12c8, "n_answered": n_vb12c8}
    if vb12_present:
        sec4_out["local_4bit_fresh_gen_12tok_uncapped_appendix"] = {"coverage": cov_vb12, "accuracy": acc_vb12, "n_answered": n_vb12}

    out_path = OUT_DIR / "extended_alignment_check.json"
    if args.no_gpu and out_path.exists():
        prev_out = json.loads(out_path.read_bytes())
        if "cosine_similarity_summary" in prev_out.get("section_1_per_example_extended", {}):
            sec1_out = prev_out["section_1_per_example_extended"]
            sec2_out = prev_out["section_2_score_shift_20ex"]
        else:
            sec1_out = {**sec1_summary, "per_example": extended_per_ex}
            sec2_out = sec2_shift
    else:
        sec1_out = {**sec1_summary, "per_example": extended_per_ex}
        sec2_out = sec2_shift

    output = {
        "section_1_per_example_extended": sec1_out,
        "section_2_score_shift_20ex": sec2_out,
        "section_3_full_heldout_shift": sec3_shift,
        "section_4_coverage_accuracy_by_tau": sec4_out,
        "section_5_abstention_rule": abstention_rule,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    main()
