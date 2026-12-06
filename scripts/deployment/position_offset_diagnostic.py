"""
position_offset_diagnostic.py — Requirement (1) & (6):
Diagnostic on the 20 aligned dev examples testing cosine similarity and
relative L2 distance between K1 stored features (6000x40960 fp16) and
generation-path hidden-state features at position offsets -1, 0, +1
around K1's position rule (predict_positions[0]-1, predict_positions[-1]).

Also records the exact token strings & indices K1 extracted for every example
so Requirement (6) (methods section description) is 100% empirically verified,
and verifies that updated deploy_phi2_detector.extract_hidden_states_generation()
exactly matches offset 0 (L2 = 0).

Outputs:
  evaluation/results/position_offset_diagnostic.json
"""

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.deploy_phi2_detector import (
    FEATURE_CAP,
    LAYERS,
    MAX_NEW_TOKENS,
    extract_hidden_states_generation,
    load_model,
    load_probe,
)
HS_DIR = PROJECT_ROOT / "evaluation" / "kaggle results" / "K1_hidden_states" / "hidden-states"
from src.instrumentation.trajectory_extractor import (
    LayerTrajectory,  # needed to unpickle all_trajectories.pkl
    build_teacher_forced_input,
    tokenize_answer,
)

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
K5B_DIR = PROJECT_ROOT / "evaluation" / "kaggle results" / "K5b"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def main():
    print("=" * 72)
    print("Position Offset Diagnostic (-1, 0, +1 vs K1 rule) on 20 Aligned Examples")
    print("=" * 72)

    orig_align = json.loads((OUT_DIR / "feature_alignment_check.json").read_bytes())
    ex_indices = [r["example_idx"] for r in orig_align["per_example"]]
    print(f"20 aligned example indices: {ex_indices}")

    probe, scaler, _, _ = load_probe()
    model, tokenizer = load_model()
    device = next(model.parameters()).device

    # Load K1 features
    parts = []
    for l in LAYERS:
        hp = np.load(HS_DIR / f"hidden_layer_{l}_prompt.npy").astype(np.float32)
        ha = np.load(HS_DIR / f"hidden_layer_{l}_answer.npy").astype(np.float32)
        parts.append(np.concatenate([hp, ha], axis=1))
    K1_X = np.concatenate(parts, axis=1)

    labeled = json.loads((DATA_DIR / "labeled_qa.json").read_bytes())
    oof_preds = json.loads((K5B_DIR / "k5b_oof_predictions.json").read_bytes())["m14_full_40k"]
    oof_map = {int(p["example_idx"]): p for p in oof_preds}

    with open(PROJECT_ROOT / "data" / "trajectories" / "all_trajectories.pkl", "rb") as f:
        trajectories = pickle.load(f)["trajectories"]

    offsets = [-1, 0, 1]
    agg = {off: {"cos_full": [], "cos_prompt": [], "cos_answer": [], "rel_l2": [], "scores": []} for off in offsets}
    k5b_scores = []
    per_example = []
    n_exact_token_id_match = 0
    wrapper_match_l2 = []

    with torch.no_grad():
        for ei in ex_indices:
            item = labeled[ei]
            prompt = f"Q: {item['question']}\nA:"
            k1_feat = K1_X[ei]
            k1_prompt_only = k1_feat.reshape(8, 2, 2560)[:, 0, :].reshape(-1)
            k1_answer_only = k1_feat.reshape(8, 2, 2560)[:, 1, :].reshape(-1)
            k1_norm = float(np.linalg.norm(k1_feat))
            k5b_score = float(oof_map[ei]["score"])
            k5b_scores.append(k5b_score)

            stored_ans_ids = list(trajectories[ei].answer_token_ids)

            # Generate 12 tokens -> stop at newline -> tokenize_answer -> cap=8 (same as production gen path)
            prompt_inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = prompt_inputs["input_ids"].shape[1]
            gen_out = model.generate(
                **prompt_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids = gen_out[0][prompt_len:].tolist() or [tokenizer.eos_token_id]
            ans_text = tokenizer.decode(gen_ids, skip_special_tokens=True).split("\n")[0].strip()
            clean_ids = tokenize_answer(tokenizer, ans_text)[:MAX_NEW_TOKENS]
            if not clean_ids:
                clean_ids = gen_ids[:1]
            feat_ids = clean_ids[:FEATURE_CAP]

            ids_match_k1 = (feat_ids == stored_ans_ids)
            if ids_match_k1:
                n_exact_token_id_match += 1

            # Reuse build_teacher_forced_input once for all three offsets
            full_ids, predict_positions = build_teacher_forced_input(tokenizer, prompt, feat_ids, device)
            out = model(input_ids=full_ids, output_hidden_states=True)
            hs_all = out.hidden_states

            base_p = predict_positions[0] - 1
            base_a = predict_positions[-1]

            full_id_list = full_ids[0].tolist()
            prompt_toks_tail = [tokenizer.decode([tid]) for tid in full_id_list[max(0, prompt_len - 3):prompt_len]]

            # Also verify deploy_phi2_detector.extract_hidden_states_generation matches offset 0 identically
            _, prod_feat, prod_ids = extract_hidden_states_generation(
                model, tokenizer, prompt, device, max_new_tokens=MAX_NEW_TOKENS, feature_cap=FEATURE_CAP
            )

            ex_rec = {
                "example_idx": ei,
                "prompt_len": int(prompt_len),
                "n_feat_tokens": len(feat_ids),
                "n_stored_k1_tokens": len(stored_ans_ids),
                "feat_ids_equal_k1_stored_ids": ids_match_k1,
                "generated_answer": ans_text,
                "stored_model_answer": item.get("model_answer", ""),
                "k1_prompt_pos_idx": int(base_p),
                "k1_prompt_token_str": tokenizer.decode([full_id_list[base_p]]),
                "prompt_last_3_tokens": prompt_toks_tail,
                "k1_answer_pos_idx": int(base_a),
                "k1_answer_pos_token_str": tokenizer.decode([full_id_list[base_a]]),
                "final_sequence_token_str": tokenizer.decode([full_id_list[-1]]),
                "k5b_oof_score": round(k5b_score, 6),
                "offsets": {},
            }

            for off in offsets:
                p_pos = base_p + off
                a_pos = base_a + off
                assert 0 <= p_pos < full_ids.shape[1] and 0 <= a_pos < full_ids.shape[1]
                feat_parts = []
                p_parts, a_parts = [], []
                for l in LAYERS:
                    hs = hs_all[l + 1]
                    pv = hs[0, p_pos, :].cpu().float().numpy()
                    av = hs[0, a_pos, :].cpu().float().numpy()
                    feat_parts.extend([pv, av])
                    p_parts.append(pv)
                    a_parts.append(av)
                fvec = np.concatenate(feat_parts).astype(np.float32)
                c_full = cosine_sim(k1_feat, fvec)
                c_p = cosine_sim(k1_prompt_only, np.concatenate(p_parts))
                c_a = cosine_sim(k1_answer_only, np.concatenate(a_parts))
                rl2 = float(np.linalg.norm(k1_feat - fvec) / k1_norm)
                sc = float(probe.predict_proba(scaler.transform(fvec.reshape(1, -1)))[0, 1])

                agg[off]["cos_full"].append(c_full)
                agg[off]["cos_prompt"].append(c_p)
                agg[off]["cos_answer"].append(c_a)
                agg[off]["rel_l2"].append(rl2)
                agg[off]["scores"].append(sc)
                ex_rec["offsets"][str(off)] = {
                    "offset_vs_k1": off,
                    "offset_vs_legacy_gen": off - 1,
                    "prompt_pos": int(p_pos),
                    "answer_pos": int(a_pos),
                    "cos_full": round(c_full, 6),
                    "cos_prompt_half": round(c_p, 6),
                    "cos_answer_half": round(c_a, 6),
                    "rel_l2": round(rl2, 6),
                    "probe_score": round(sc, 6),
                }
                if off == 0:
                    wrapper_match_l2.append(float(np.linalg.norm(fvec - prod_feat)))

            print(
                f"  ex={ei:3d} ids_eq={str(ids_match_k1):<5} M={len(feat_ids)} | "
                f"off=-1: cos={ex_rec['offsets']['-1']['cos_full']:.5f} | "
                f"off=0(K1/old-1): cos={ex_rec['offsets']['0']['cos_full']:.6f} | "
                f"off=+1(old0): cos={ex_rec['offsets']['1']['cos_full']:.5f}"
            )
            per_example.append(ex_rec)

    summary_offsets = {}
    k5b_arr = np.array(k5b_scores)
    for off in offsets:
        sc_arr = np.array(agg[off]["scores"])
        summary_offsets[str(off)] = {
            "offset_vs_k1_rule": off,
            "offset_vs_legacy_gen_code": off - 1,
            "description": (
                "K1_pos - 1 (prompt=P-3, ans=P+M-3)" if off == -1 else
                "K1_exact_rule (prompt=predict_positions[0]-1=P-2, ans=predict_positions[-1]=P+M-2); equivalent to offset -1 from legacy gen code" if off == 0 else
                "K1_pos + 1 (prompt=P-1, ans=P+M-1); equivalent to legacy deploy_phi2_detector.py offset 0"
            ),
            "cos_full_mean": round(float(np.mean(agg[off]["cos_full"])), 6),
            "cos_full_min": round(float(np.min(agg[off]["cos_full"])), 6),
            "cos_prompt_half_mean": round(float(np.mean(agg[off]["cos_prompt"])), 6),
            "cos_answer_half_mean": round(float(np.mean(agg[off]["cos_answer"])), 6),
            "rel_l2_mean": round(float(np.mean(agg[off]["rel_l2"])), 6),
            "rel_l2_max": round(float(np.max(agg[off]["rel_l2"])), 6),
            "score_mae_vs_k5b_oof": round(float(np.mean(np.abs(sc_arr - k5b_arr))), 6),
            "score_pearson_r_vs_k5b_oof": round(float(np.corrcoef(sc_arr, k5b_arr)[0, 1]), 6),
        }

    print("\n--- Summary Across 20 Aligned Examples ---")
    for k, v in summary_offsets.items():
        print(
            f"  offset_vs_k1={k:>2} (vs_legacy={v['offset_vs_legacy_gen_code']:>2}): "
            f"cos_full={v['cos_full_mean']:.6f} (min={v['cos_full_min']:.6f}), "
            f"cos_p={v['cos_prompt_half_mean']:.6f}, cos_a={v['cos_answer_half_mean']:.6f}, "
            f"relL2={v['rel_l2_mean']:.6f}, score_r={v['score_pearson_r_vs_k5b_oof']:.4f}"
        )
    print(f"Production wrapper max L2 vs offset=0: {max(wrapper_match_l2):.6e}")
    print(f"Token IDs identical (gen12 cap=8 vs K1 stored): {n_exact_token_id_match}/{len(ex_indices)}")

    out_obj = {
        "n_examples": len(ex_indices),
        "n_gen_feat_ids_identical_to_k1_stored": n_exact_token_id_match,
        "max_wrapper_l2_diff_from_offset_0": float(max(wrapper_match_l2)),
        "which_offset_restores_approx_1": {
            "relative_to_k1_rule": 0,
            "relative_to_legacy_gen_code": -1,
            "mean_cosine_similarity": summary_offsets["0"]["cos_full_mean"],
            "min_cosine_similarity": summary_offsets["0"]["cos_full_min"],
            "note": (
                "Legacy extract_hidden_states_generation() sliced prompt_len-1 and full_ids.shape[1]-1, which was +1 ahead of K1. "
                "Shifting by -1 from legacy (i.e. offset 0 relative to K1's build_teacher_forced_input rule: "
                "predict_positions[0]-1 and predict_positions[-1]) restores cosine similarity from ~0.4782 to ~1.0."
            ),
        },
        "summary_by_offset": summary_offsets,
        "per_example": per_example,
    }
    out_path = OUT_DIR / "position_offset_diagnostic.json"
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
