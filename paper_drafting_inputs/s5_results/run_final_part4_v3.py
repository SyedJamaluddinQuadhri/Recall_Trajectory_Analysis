"""
run_final_part4_v3.py
Protocol V3: Answer-Side Confound Analysis & Label-Noise Sensitivity Bounds.

Evaluates across all primary V3 models:
- rta_6feat (K6 union-grid)
- rta_128feat (K6 union-grid)
- final_layer_only (K6 union-grid)
- confounds_plus_rta6 (K6 union-grid)
- confounds_plus_rta128 (K6 union-grid)
- all_confounds (M10 extended-C)
- m13_layer31 (K5 extended-C)
- m14_full_40k (K5b extended-C)
- m14_fold_strict_pca (K5 extended-C)
- m14_k3_baseline (K3 baseline)

Outputs:
- evaluation/results/part4_answer_side_v3.json
- evaluation/results/part4_audit_v3.json
- evaluation/results/part4_label_noise_bounds_v3.json
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata, beta
from typing import Dict, List, Tuple

TOKEN_CAP = 12
B = 2000
EXPECTED_SHA256 = "ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb"

def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r_pos = np.sum(ranks[y_true == 1])
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high

def rank_normalize_by_fold(indices: np.ndarray, scores_map: Dict[int, float], example_to_fold: Dict[int, int]) -> np.ndarray:
    ranks_out = np.zeros(len(indices), dtype=np.float64)
    for f in range(5):
        f_pos = [i for i, idx in enumerate(indices) if example_to_fold[idx] == f]
        f_scores = np.array([scores_map[indices[i]] for i in f_pos])
        r = (rankdata(f_scores) - 0.5) / len(f_scores)
        for pos, rank_val in zip(f_pos, r):
            ranks_out[pos] = rank_val
    return ranks_out

MODEL_DESCRIPTIONS = {
    "rta_128feat": "M2: 128-Feature RTA Trajectory MLP (K6 Union Grid)",
    "rta_6feat": "M1: 6-Feature RTA Trajectory MLP (K6 Union Grid)",
    "final_layer_only": "M7: Final-Layer Trajectory MLP (K6 Union Grid)",
    "confounds_plus_rta6": "M11: Confounds + RTA 6-feat MLP (K6 Union Grid)",
    "confounds_plus_rta128": "M12: Confounds + RTA 128-feat MLP (K6 Union Grid)",
    "m14_full_40k": "M14 Full-40k Concatenated Hidden Probe (K5b Extended-C)",
    "m14_fold_strict_pca": "M14 Fold-Strict PCA(256) Hidden Probe (K5 Extended-C)",
    "m13_layer31": "M13 Layer-31 Hidden Probe (K5 Extended-C)",
    "all_confounds": "M10: All Surface Confounds Baseline (Extended-C)",
    "m14_k3_baseline": "M14 K3 Baseline (Global PCA-256)",
}

def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "evaluation" / "results"
    base_kag = root / "evaluation" / "kaggle results"

    print("=" * 100)
    print("PROTOCOL V3: PART 4 ANSWER-SIDE CONFOUNDS & LABEL-NOISE BOUNDS")
    print("=" * 100)
    sys.stdout.flush()

    # 1. Load QA, splits, groups, token counts, lenient flags
    with open(root / "data" / "processed" / "labeled_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    with open(results_dir / "splits.json", "r", encoding="utf-8") as f:
        sp = json.load(f)
    with open(results_dir / "group_ids.json", "r", encoding="utf-8") as f:
        raw_g = json.load(f)
    group_ids_list = raw_g["group_ids"] if isinstance(raw_g, dict) and "group_ids" in raw_g else raw_g
    groups_all = np.array(group_ids_list, dtype=np.int64)

    with open(results_dir / "answer_token_counts.json", "r", encoding="utf-8") as f:
        tc_data = json.load(f)
    hit_cap = np.array(tc_data["hit_token_cap"], dtype=int)

    with open(results_dir / "lenient_flagged_ids.json", "r", encoding="utf-8") as f:
        lf_data = json.load(f)
    flagged_set = set(lf_data["flagged_indices"])

    held_out_idx = set(sp["held_out_indices"])
    dev_idx = np.array([i for i in range(len(qa_data)) if i not in held_out_idx], dtype=np.int64)
    n_dev = len(dev_idx)

    y_all = np.array([1 if item["label"] == "confabulated" else 0 for item in qa_data], dtype=np.int32)
    y_dev = y_all[dev_idx]
    groups_dev = groups_all[dev_idx]
    hit_cap_dev = hit_cap[dev_idx]
    is_lenient_dev = np.array([i in flagged_set for i in dev_idx], dtype=bool)

    non_trunc_mask_dev = (hit_cap_dev == 0)
    trunc_mask_dev = (hit_cap_dev == 1)
    drop_lenient_mask_dev = ~is_lenient_dev

    tot_trunc = int(np.sum(hit_cap == 1))
    dev_trunc = int(np.sum(trunc_mask_dev))
    dev_nontrunc = int(np.sum(non_trunc_mask_dev))
    trunc_confab_rate = float(np.mean(y_dev[trunc_mask_dev]))
    nontrunc_confab_rate = float(np.mean(y_dev[non_trunc_mask_dev]))

    print(f"Total dataset: N={len(qa_data)}, Truncated (>=12 tokens)={tot_trunc} ({tot_trunc/len(qa_data)*100:.2f}%)")
    print(f"Dev OOF: N={n_dev}, Truncated={dev_trunc} ({dev_trunc/n_dev*100:.2f}%), Non-truncated={dev_nontrunc}")
    print(f"Confabulation rate: Non-truncated = {nontrunc_confab_rate*100:.2f}%, Truncated = {trunc_confab_rate*100:.2f}%")
    sys.stdout.flush()

    # Precompute 2,000 bootstrap index draws once for the dev set
    print("\nPrecomputing 2,000 group-bootstrap draws...")
    rng = np.random.RandomState(42)
    unique_groups = np.unique(groups_dev)
    g2idx = {g: np.where(groups_dev == g)[0] for g in unique_groups}

    boot_indices_list = []
    for _ in range(B):
        sg = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        boot_indices_list.append(np.concatenate([g2idx[g] for g in sg]))
    print("Done precomputing bootstrap draws.")
    sys.stdout.flush()

    # Load dev predictions from K6, K5b, K5, and K3
    k6a = json.load(open(base_kag / "K6_part1" / "k6a_mlp_part1_results.json", "r", encoding="utf-8"))
    k6b = json.load(open(base_kag / "K6_part2" / "k6b_mlp_part2_results.json", "r", encoding="utf-8"))
    k5b_oof = json.load(open(base_kag / "K5b" / "k5b_oof_predictions.json", "r", encoding="utf-8"))
    k5_oof = json.load(open(base_kag / "K5" / "k5_oof_predictions.json", "r", encoding="utf-8"))
    k3_oof = json.load(open(base_kag / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json", "r", encoding="utf-8"))

    dev_scores = {}
    dev_scores["rta_128feat"] = {p["idx"]: p["score"] for p in k6a["rta_128feat"]["oof_predictions"]}
    dev_scores["rta_6feat"] = {p["idx"]: p["score"] for p in k6a["rta_6feat"]["oof_predictions"]}
    dev_scores["final_layer_only"] = {p["idx"]: p["score"] for p in k6a["final_layer_only"]["oof_predictions"]}
    dev_scores["confounds_plus_rta6"] = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta6"]["oof_predictions"]}
    dev_scores["confounds_plus_rta128"] = {p["idx"]: p["score"] for p in k6b["confounds_plus_rta128"]["oof_predictions"]}

    dev_scores["m14_full_40k"] = {p["example_idx"]: p["score"] for p in k5b_oof["m14_full_40k"]}
    dev_scores["m14_fold_strict_pca"] = {p["example_idx"]: p["score"] for p in k5_oof["m14_fold_strict_pca"]}
    dev_scores["m13_layer31"] = {p["example_idx"]: p["score"] for p in k5_oof["m13_layer31"]}
    dev_scores["all_confounds"] = {p["example_idx"]: p["score"] for p in k3_oof["all_confounds"]}
    dev_scores["m14_k3_baseline"] = {p["example_idx"]: p["score"] for p in k3_oof.get("hidden_probe_concat", k3_oof.get("m14_k3_baseline", []))}

    # Map each dev example to its outer fold index (0..4)
    example_to_fold = {}
    for f_idx, f_data in enumerate(sp["dev_folds"]):
        for i in f_data["test_indices"]:
            example_to_fold[i] = f_idx

    # Run answer-side confound analysis with per-fold rank-normalized scores
    answer_side_models = {}
    for mid, s_map in dev_scores.items():
        if len(s_map) < n_dev:
            print(f"Skipping {mid}: insufficient dev scores ({len(s_map)} vs {n_dev})")
            continue
        scores = rank_normalize_by_fold(dev_idx, s_map, example_to_fold)

        base_pt = fast_auc(y_dev, scores)
        nt_pt = fast_auc(y_dev[non_trunc_mask_dev], scores[non_trunc_mask_dev])
        d_nt = nt_pt - base_pt

        tr_pt = fast_auc(y_dev[trunc_mask_dev], scores[trunc_mask_dev])

        dl_pt = fast_auc(y_dev[drop_lenient_mask_dev], scores[drop_lenient_mask_dev])
        d_dl = dl_pt - base_pt

        boot_base = []
        boot_nt = []
        boot_d_nt = []
        boot_tr = []
        boot_dl = []
        boot_d_dl = []

        for b_idx in boot_indices_list:
            y_b = y_dev[b_idx]
            s_b = scores[b_idx]
            m_nt = non_trunc_mask_dev[b_idx]
            m_tr = trunc_mask_dev[b_idx]
            m_dl = drop_lenient_mask_dev[b_idx]

            if len(np.unique(y_b)) < 2:
                continue

            auc_base_b = fast_auc(y_b, s_b)
            boot_base.append(auc_base_b)

            if len(np.unique(y_b[m_nt])) > 1:
                auc_nt_b = fast_auc(y_b[m_nt], s_b[m_nt])
                boot_nt.append(auc_nt_b)
                boot_d_nt.append(auc_nt_b - auc_base_b)

            if len(np.unique(y_b[m_tr])) > 1:
                boot_tr.append(fast_auc(y_b[m_tr], s_b[m_tr]))

            if len(np.unique(y_b[m_dl])) > 1:
                auc_dl_b = fast_auc(y_b[m_dl], s_b[m_dl])
                boot_dl.append(auc_dl_b)
                boot_d_dl.append(auc_dl_b - auc_base_b)

        base_lo, base_hi = float(np.percentile(boot_base, 2.5)), float(np.percentile(boot_base, 97.5))
        nt_lo, nt_hi = float(np.percentile(boot_nt, 2.5)), float(np.percentile(boot_nt, 97.5))
        d_nt_lo, d_nt_hi = float(np.percentile(boot_d_nt, 2.5)), float(np.percentile(boot_d_nt, 97.5))
        tr_lo, tr_hi = float(np.percentile(boot_tr, 2.5)), float(np.percentile(boot_tr, 97.5))
        dl_lo, dl_hi = float(np.percentile(boot_dl, 2.5)), float(np.percentile(boot_dl, 97.5))
        d_dl_lo, d_dl_hi = float(np.percentile(boot_d_dl, 2.5)), float(np.percentile(boot_d_dl, 97.5))

        answer_side_models[mid] = {
            "model_id": mid,
            "model_description": MODEL_DESCRIPTIONS.get(mid, mid),
            "score_normalization": "per_fold_rank_normalized",
            "all_dev_baseline": {
                "n": n_dev,
                "auroc": base_pt,
                "ci_95": [base_lo, base_hi],
                "display": f"{base_pt:.4f} [{base_lo:.4f}, {base_hi:.4f}]"
            },
            "non_truncated_subset": {
                "n": dev_nontrunc,
                "n_excluded": dev_trunc,
                "auroc": nt_pt,
                "ci_95": [nt_lo, nt_hi],
                "delta_from_baseline": d_nt,
                "delta_ci_95": [d_nt_lo, d_nt_hi],
                "display": f"{nt_pt:.4f} [{nt_lo:.4f}, {nt_hi:.4f}] (Delta: {d_nt:+.4f} [{d_nt_lo:+.4f}, {d_nt_hi:+.4f}])"
            },
            "truncated_subset_alone": {
                "n": dev_trunc,
                "auroc": tr_pt,
                "ci_95": [tr_lo, tr_hi],
                "display": f"{tr_pt:.4f} [{tr_lo:.4f}, {tr_hi:.4f}]"
            },
            "drop_recomputed_lenient_flags": {
                "n": int(np.sum(drop_lenient_mask_dev)),
                "n_dropped": int(np.sum(is_lenient_dev)),
                "auroc": dl_pt,
                "ci_95": [dl_lo, dl_hi],
                "delta_from_baseline": d_dl,
                "delta_ci_95": [d_dl_lo, d_dl_hi],
                "display": f"{dl_pt:.4f} [{dl_lo:.4f}, {dl_hi:.4f}] (Delta: {d_dl:+.4f} [{d_dl_lo:+.4f}, {d_dl_hi:+.4f}])"
            }
        }
        print(f"[{mid:<24}] Base: {base_pt:.4f} | Non-Trunc: {nt_pt:.4f} (Delta: {d_nt:+.4f}) | Trunc Alone: {tr_pt:.4f} | Drop Lenient: {dl_pt:.4f}")
        sys.stdout.flush()

    answer_side_out = {
        "metadata": {
            "description": "Part 4 Answer-Side Confound Analysis (Truncation and Lenient Matching Flags) - Protocol V3",
            "n_dev": n_dev,
            "token_cap": TOKEN_CAP,
            "n_bootstraps": B,
            "truncation_summary": {
                "total_dataset_n": len(qa_data),
                "total_truncated": tot_trunc,
                "dev_truncated": dev_trunc,
                "dev_nontruncated": dev_nontrunc,
                "truncated_confab_rate": trunc_confab_rate,
                "nontruncated_confab_rate": nontrunc_confab_rate
            },
            "lenient_flags_summary": {
                "total_flagged": len(flagged_set),
                "dev_flagged": int(np.sum(is_lenient_dev)),
                "dev_nonflagged": int(np.sum(drop_lenient_mask_dev)),
                "note": "Recomputed lenient flags based on regex token containment in source reference."
            }
        },
        "models": answer_side_models
    }

    out_ans_path = results_dir / "part4_answer_side_v3.json"
    with open(out_ans_path, "w", encoding="utf-8") as f:
        json.dump(answer_side_out, f, indent=2)
    print(f"\nSaved answer-side analysis to: {out_ans_path}")
    sys.stdout.flush()

    # 2. Audit Sheet Integration
    audit_path = results_dir / "label_audit_sheet_reviewed.csv"
    if not audit_path.exists():
        audit_path = results_dir / "label_audit_sheet.csv"
    with open(audit_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()
    assert file_hash == EXPECTED_SHA256, f"Hash mismatch: expected {EXPECTED_SHA256}, got {file_hash}"
    print(f"\nAudit sheet hash verified: {file_hash}")

    df_rev = pd.read_csv(audit_path, encoding="utf-8-sig")
    s1 = df_rev[(df_rev["label"] == "confabulated") & (df_rev["lenient_match_flag"] == True)]
    s2 = df_rev[(df_rev["label"] == "confabulated") & (df_rev["lenient_match_flag"] == False)]
    s3 = df_rev[df_rev["label"] == "correct"]
    n1, n2, n3 = len(s1), len(s2), len(s3)
    assert n1 == 25 and n2 == 55 and n3 == 20

    N1, N2, N3 = 95, 4383, 1522
    N_confab = N1 + N2
    N_tot = 6000
    w1_confab = N1 / N_confab
    w2_confab = N2 / N_confab

    np.random.seed(42)
    boot_confab = {"incorrect": [], "ambiguous": [], "correct": []}
    for _ in range(B):
        b1 = s1.sample(n=n1, replace=True)
        b2 = s2.sample(n=n2, replace=True)
        for cat in ["incorrect", "ambiguous", "correct"]:
            p = w1_confab * (b1["human_label"] == cat).mean() + w2_confab * (b2["human_label"] == cat).mean()
            boot_confab[cat].append(p)

    confab_class_rates = {}
    for cat in ["incorrect", "ambiguous", "correct"]:
        p_pt = w1_confab * (s1["human_label"] == cat).mean() + w2_confab * (s2["human_label"] == cat).mean()
        lo = float(np.percentile(boot_confab[cat], 2.5))
        hi = float(np.percentile(boot_confab[cat], 97.5))
        confab_class_rates[cat] = {
            "point": float(p_pt),
            "ci_95": [lo, hi],
            "display": f"{p_pt*100:.1f}% [{lo*100:.1f}%, {hi*100:.1f}%]"
        }

    k_corr = int((s3["human_label"] == "correct").sum())
    k_inc = int((s3["human_label"] == "incorrect").sum())
    k_amb = int((s3["human_label"] == "ambiguous").sum())
    lo_corr, hi_corr = clopper_pearson(k_corr, n3)
    lo_inc, hi_inc = clopper_pearson(k_inc, n3)
    lo_amb, hi_amb = clopper_pearson(k_amb, n3)

    correct_class_rates = {
        "correct": {"count": k_corr, "total": n3, "point": float(k_corr/n3), "ci_95": [lo_corr, hi_corr], "display": f"{k_corr/n3*100:.1f}% [{lo_corr*100:.1f}%, {hi_corr*100:.1f}%]"},
        "incorrect": {"count": k_inc, "total": n3, "point": float(k_inc/n3), "ci_95": [lo_inc, hi_inc], "display": f"{k_inc/n3*100:.1f}% [{lo_inc*100:.1f}%, {hi_inc*100:.1f}%]"},
        "ambiguous": {"count": k_amb, "total": n3, "point": float(k_amb/n3), "ci_95": [lo_amb, hi_amb], "display": f"{k_amb/n3*100:.1f}% [{lo_amb*100:.1f}%, {hi_amb*100:.1f}%]"},
    }

    w1_pop = N1 / N_tot
    w2_pop = N2 / N_tot
    w3_pop = N3 / N_tot
    boot_pop = {"incorrect": [], "ambiguous": [], "correct": []}
    for _ in range(B):
        b1 = s1.sample(n=n1, replace=True)
        b2 = s2.sample(n=n2, replace=True)
        b3 = s3.sample(n=n3, replace=True)
        for cat in ["incorrect", "ambiguous", "correct"]:
            p = (w1_pop * (b1["human_label"] == cat).mean() +
                 w2_pop * (b2["human_label"] == cat).mean() +
                 w3_pop * (b3["human_label"] == cat).mean())
            boot_pop[cat].append(p)

    whole_dataset_shares = {}
    for cat in ["incorrect", "ambiguous", "correct"]:
        p_pt = (w1_pop * (s1["human_label"] == cat).mean() +
                w2_pop * (s2["human_label"] == cat).mean() +
                w3_pop * (s3["human_label"] == cat).mean())
        lo = float(np.percentile(boot_pop[cat], 2.5))
        hi = float(np.percentile(boot_pop[cat], 97.5))
        whole_dataset_shares[cat] = {
            "point": float(p_pt),
            "ci_95": [lo, hi],
            "display": f"{p_pt*100:.2f}% [{lo*100:.2f}%, {hi*100:.2f}%]"
        }

    audit_results = {
        "metadata": {
            "dataset_description": "LLM-drafted and human-reviewed label audit sheet - Protocol V3",
            "file_sha256": file_hash,
            "sample_size": 100,
            "agreement_with_llm_draft": "84/100",
            "cohen_kappa": 0.7440,
        },
        "stratum_sizes": {
            "stratum_1_flagged_confab": {"population_N": N1, "sample_n": n1},
            "stratum_2_unflagged_confab": {"population_N": N2, "sample_n": n2},
            "stratum_3_correct_baseline": {"population_N": N3, "sample_n": n3},
            "total_population": N_tot,
        },
        "class_level_rates": {
            "confabulated_class": {"rates": confab_class_rates},
            "correct_class": {"rates": correct_class_rates}
        },
        "whole_dataset_population_shares": {
            "shares": whole_dataset_shares
        }
    }
    out_audit_path = results_dir / "part4_audit_v3.json"
    with open(out_audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print(f"Saved audit results to: {out_audit_path}")
    sys.stdout.flush()

    # 3. Label-Noise Sensitivity Bounds (50 Monte Carlo Draws)
    dev_strata = {}
    for i in dev_idx:
        lbl = qa_data[i]["label"]
        if lbl == "confabulated":
            dev_strata[i] = 1 if i in flagged_set else 2
        else:
            dev_strata[i] = 3

    strata_arr = np.array([dev_strata[i] for i in dev_idx])

    N_DRAWS = 50
    bounds_results = {
        "metadata": {
            "description": "Label-Noise Sensitivity Bounds (Predictions Frozen, Targets Perturbed) - Protocol V3",
            "n_draws": N_DRAWS,
            "models_evaluated": list(answer_side_models.keys()),
            "bounds_definitions": {
                "conservative": "Ambiguous instances treated as non-confabulated (acceptable paraphrase/correct: y=0)",
                "strict": "Ambiguous instances remain confabulated (y=1; only human-verified correct cases flip to y=0)",
                "drop_ambiguous": "Ambiguous instances are dropped entirely from evaluation sample"
            }
        },
        "models": {}
    }

    print("\n--- Computing Label-Noise Sensitivity Bounds (50 Monte Carlo draws) ---")
    sys.stdout.flush()

    # Pre-sample perturbation draws
    mc_draws_data = []
    np.random.seed(42)
    for _ in range(N_DRAWS):
        b1 = s1.sample(n=n1, replace=True)
        b2 = s2.sample(n=n2, replace=True)
        b3 = s3.sample(n=n3, replace=True)

        p_s1_corr = (b1["human_label"] == "correct").mean()
        p_s1_amb = (b1["human_label"] == "ambiguous").mean()
        p_s2_corr = (b2["human_label"] == "correct").mean()
        p_s2_amb = (b2["human_label"] == "ambiguous").mean()
        p_s3_inc = (b3["human_label"] == "incorrect").mean()

        u = np.random.uniform(0, 1, size=len(y_dev))
        y_cons = y_dev.copy()
        y_strict = y_dev.copy()
        is_ambiguous = np.zeros(len(y_dev), dtype=bool)

        for idx in range(len(y_dev)):
            st = strata_arr[idx]
            r = u[idx]
            if st == 1:
                if r < p_s1_corr:
                    y_cons[idx] = 0
                    y_strict[idx] = 0
                elif r < p_s1_corr + p_s1_amb:
                    y_cons[idx] = 0
                    y_strict[idx] = 1
                    is_ambiguous[idx] = True
            elif st == 2:
                if r < p_s2_corr:
                    y_cons[idx] = 0
                    y_strict[idx] = 0
                elif r < p_s2_corr + p_s2_amb:
                    y_cons[idx] = 0
                    y_strict[idx] = 1
                    is_ambiguous[idx] = True
            elif st == 3:
                if r < p_s3_inc:
                    y_cons[idx] = 1
                    y_strict[idx] = 1

        mc_draws_data.append((y_cons, y_strict, ~is_ambiguous))

    for mid, s_map in dev_scores.items():
        if len(s_map) < n_dev:
            continue
        scores = rank_normalize_by_fold(dev_idx, s_map, example_to_fold)
        orig_auc = float(fast_auc(y_dev, scores))

        aurocs_conservative = []
        aurocs_strict = []
        aurocs_drop_ambiguous = []

        for (y_cons, y_strict, keep_mask) in mc_draws_data:
            aurocs_conservative.append(float(fast_auc(y_cons, scores)))
            aurocs_strict.append(float(fast_auc(y_strict, scores)))
            aurocs_drop_ambiguous.append(float(fast_auc(y_strict[keep_mask], scores[keep_mask])))

        bounds_results["models"][mid] = {
            "model_id": mid,
            "model_description": MODEL_DESCRIPTIONS.get(mid, mid),
            "score_normalization": "per_fold_rank_normalized",
            "original_rank_norm_auroc": orig_auc,
            "conservative_bound": {
                "mean": float(np.mean(aurocs_conservative)),
                "min": float(np.min(aurocs_conservative)),
                "max": float(np.max(aurocs_conservative)),
                "ci_95": [float(np.percentile(aurocs_conservative, 2.5)), float(np.percentile(aurocs_conservative, 97.5))]
            },
            "strict_bound": {
                "mean": float(np.mean(aurocs_strict)),
                "min": float(np.min(aurocs_strict)),
                "max": float(np.max(aurocs_strict)),
                "ci_95": [float(np.percentile(aurocs_strict, 2.5)), float(np.percentile(aurocs_strict, 97.5))]
            },
            "drop_ambiguous_bound": {
                "mean": float(np.mean(aurocs_drop_ambiguous)),
                "min": float(np.min(aurocs_drop_ambiguous)),
                "max": float(np.max(aurocs_drop_ambiguous)),
                "ci_95": [float(np.percentile(aurocs_drop_ambiguous, 2.5)), float(np.percentile(aurocs_drop_ambiguous, 97.5))]
            }
        }
        print(f"[{mid:<24}] Orig: {orig_auc:.4f} | Strict: {np.mean(aurocs_strict):.4f} | Drop-Amb: {np.mean(aurocs_drop_ambiguous):.4f} | Cons: {np.mean(aurocs_conservative):.4f}")
        sys.stdout.flush()

    out_bounds_path = results_dir / "part4_label_noise_bounds_v3.json"
    with open(out_bounds_path, "w", encoding="utf-8") as f:
        json.dump(bounds_results, f, indent=2)
    print(f"\nSaved label-noise bounds to: {out_bounds_path}")
    print("[ALL DONE] Part 4 processing complete.")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
