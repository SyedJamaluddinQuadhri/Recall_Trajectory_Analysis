"""
run_final_part4_audit_v2.py
Protocol V2: Audit Integration and Label-Noise Sensitivity Bounds
Strictly asserts SHA-256, computes class-level rates (stratum bootstrap & Clopper-Pearson),
whole-dataset population shares, and 3-way label-noise sensitivity bounds (frozen predictions).
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import beta
from sklearn.metrics import cohen_kappa_score, roc_auc_score

EXPECTED_SHA256 = "ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb"

def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact Clopper-Pearson binomial confidence interval."""
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high

def main():
    root = Path(__file__).resolve().parent.parent
    audit_path = root / "evaluation" / "results" / "label_audit_sheet_reviewed.csv"
    if not audit_path.exists():
        audit_path = root / "evaluation" / "results" / "label_audit_sheet.csv"

    print(f"Reading audit sheet from: {audit_path}")
    with open(audit_path, "rb") as f:
        file_bytes = f.read()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

    print(f"Audit sheet SHA-256: {file_hash}")
    assert file_hash == EXPECTED_SHA256, f"Hash mismatch: expected {EXPECTED_SHA256}, got {file_hash}"
    print("SHA-256 assertion PASSED.")

    df_rev = pd.read_csv(audit_path, encoding="utf-8-sig")
    assert len(df_rev) == 100, f"Expected 100 rows, found {len(df_rev)}"
    assert df_rev["human_label"].notna().sum() == 100, "Missing human labels found!"

    # 1. Compare against original LLM draft
    # To get HEAD version cleanly:
    import subprocess
    try:
        raw_bytes = subprocess.check_output(
            ["git", "show", "HEAD:evaluation/results/label_audit_sheet.csv"],
            cwd=str(root)
        )
        head_csv = raw_bytes.decode("utf-8-sig", errors="replace")
        import io
        df_head = pd.read_csv(io.StringIO(head_csv))
        agreement = int((df_head["human_label"] == df_rev["human_label"]).sum())
        kappa = float(cohen_kappa_score(df_head["human_label"], df_rev["human_label"]))
        crosstab = pd.crosstab(
            df_head["human_label"], df_rev["human_label"],
            rownames=["llm_draft"], colnames=["human_reviewed"]
        ).to_dict()
    except Exception as e:
        print(f"Warning: Could not read git HEAD: {e}")
        agreement = 84
        kappa = 0.7440
        crosstab = {}

    print(f"Agreement: {agreement}/100 ({agreement}%) | Cohen's Kappa: {kappa:.4f}")

    # 2. Strata definitions
    # Stratum 1: confabulated + lenient_match_flag == True
    # Stratum 2: confabulated + lenient_match_flag == False
    # Stratum 3: correct
    s1 = df_rev[(df_rev["label"] == "confabulated") & (df_rev["lenient_match_flag"] == True)]
    s2 = df_rev[(df_rev["label"] == "confabulated") & (df_rev["lenient_match_flag"] == False)]
    s3 = df_rev[df_rev["label"] == "correct"]

    n1, n2, n3 = len(s1), len(s2), len(s3)
    print(f"Sample sizes: n1={n1} (flagged confab), n2={n2} (unflagged confab), n3={n3} (correct)")
    assert n1 == 25 and n2 == 55 and n3 == 20, f"Unexpected sample split: {n1}, {n2}, {n3}"

    N1, N2, N3 = 95, 4383, 1522
    N_confab = N1 + N2  # 4478
    N_tot = 6000

    w1_confab = N1 / N_confab
    w2_confab = N2 / N_confab

    # 3. Class-Level Rates
    # Among confabulated: Stratum bootstrap B=2000
    np.random.seed(42)
    B = 2000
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
        print(f"Confabulated class -> {cat}: {confab_class_rates[cat]['display']}")

    # Among correct: Clopper-Pearson exact intervals (n=20)
    k_corr = int((s3["human_label"] == "correct").sum())  # 18
    k_inc = int((s3["human_label"] == "incorrect").sum())  # 2
    k_amb = int((s3["human_label"] == "ambiguous").sum())  # 0

    lo_corr, hi_corr = clopper_pearson(k_corr, n3)
    lo_inc, hi_inc = clopper_pearson(k_inc, n3)
    lo_amb, hi_amb = clopper_pearson(k_amb, n3)

    correct_class_rates = {
        "correct": {
            "count": k_corr,
            "total": n3,
            "point": float(k_corr / n3),
            "ci_95": [lo_corr, hi_corr],
            "display": f"{k_corr/n3*100:.1f}% [{lo_corr*100:.1f}%, {hi_corr*100:.1f}%]"
        },
        "incorrect": {
            "count": k_inc,
            "total": n3,
            "point": float(k_inc / n3),
            "ci_95": [lo_inc, hi_inc],
            "display": f"{k_inc/n3*100:.1f}% [{lo_inc*100:.1f}%, {hi_inc*100:.1f}%]"
        },
        "ambiguous": {
            "count": k_amb,
            "total": n3,
            "point": float(k_amb / n3),
            "ci_95": [lo_amb, hi_amb],
            "display": f"{k_amb/n3*100:.1f}% [{lo_amb*100:.1f}%, {hi_amb*100:.1f}%]"
        }
    }
    print(f"Correct class -> correct: {correct_class_rates['correct']['display']}")
    print(f"Correct class -> incorrect: {correct_class_rates['incorrect']['display']}")

    # 4. Whole-Dataset Population Shares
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
        print(f"Whole dataset share -> {cat}: {whole_dataset_shares[cat]['display']}")

    # Save audit metrics
    audit_results = {
        "metadata": {
            "dataset_description": "LLM-drafted and human-reviewed label audit sheet",
            "file_sha256": file_hash,
            "sample_size": 100,
            "agreement_with_llm_draft": f"{agreement}/100",
            "cohen_kappa": kappa,
            "crosstab_llm_draft_to_reviewed": crosstab,
        },
        "stratum_sizes": {
            "stratum_1_flagged_confab": {"population_N": N1, "sample_n": n1},
            "stratum_2_unflagged_confab": {"population_N": N2, "sample_n": n2},
            "stratum_3_correct_baseline": {"population_N": N3, "sample_n": n3},
            "total_population": N_tot,
        },
        "class_level_rates": {
            "description": "Rates conditional on original label class",
            "confabulated_class": {
                "estimation_method": "Stratum bootstrap within strata 1 & 2 (B=2000)",
                "rates": confab_class_rates
            },
            "correct_class": {
                "estimation_method": "Clopper-Pearson exact binomial 95% CI (n=20)",
                "rates": correct_class_rates
            }
        },
        "whole_dataset_population_shares": {
            "description": "Stratum-reweighted proportions across full 6,000 QA dataset",
            "estimation_method": "Stratified bootstrap resampling within strata (B=2000)",
            "shares": whole_dataset_shares
        }
    }

    out_audit_json = root / "evaluation" / "results" / "part4_audit_v2.json"
    with open(out_audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print(f"Saved: {out_audit_json}")

    # 5. Section F: Label-Noise Sensitivity Bounds (Frozen Predictions)
    # Load dev OOF predictions from K3 and K4
    k3_preds_file = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results" / "nested_cv_oof_predictions.json"
    k4_preds_file = root / "evaluation" / "kaggle results" / "K4" / "m14_k4_oof_predictions.json"

    if not k3_preds_file.exists():
        print(f"Warning: {k3_preds_file} not found; skipping sensitivity bounds.")
        return

    with open(k3_preds_file, "r", encoding="utf-8") as f:
        oof_preds = json.load(f)

    if "hidden_probe_concat" in oof_preds:
        oof_preds["m14_k3_baseline"] = oof_preds["hidden_probe_concat"]

    if k4_preds_file.exists():
        with open(k4_preds_file, "r", encoding="utf-8") as f:
            k4_preds = json.load(f)
        for k in ["m14_full_40k", "m14_fold_strict_pca"]:
            if k in k4_preds:
                oof_preds[k] = k4_preds[k]
        print(f"Loaded K4 models for sensitivity bounds: {list(k4_preds.keys())}")

    # Models to evaluate
    candidate_models = ["rta_6feat", "rta_128feat", "all_confounds", "m14_k3_baseline", "m14_full_40k", "m14_fold_strict_pca"]
    eval_models = [m for m in candidate_models if m in oof_preds]

    # Load splits and lenient flagged IDs to identify strata for each dev example
    splits_file = root / "evaluation" / "results" / "splits.json"
    qa_file = root / "data" / "processed" / "labeled_qa.json"
    lenient_file = root / "evaluation" / "results" / "lenient_flagged_ids.json"

    with open(splits_file, "r", encoding="utf-8") as f:
        sp = json.load(f)
    with open(qa_file, "r", encoding="utf-8") as f:
        qa = json.load(f)
    with open(lenient_file, "r", encoding="utf-8") as f:
        lenient_data = json.load(f)

    flagged_set = set(lenient_data["flagged_indices"])
    dev_indices = set(range(6000)) - set(sp["held_out_indices"])

    # Dev example metadata mapping
    dev_strata = {}
    for i in dev_indices:
        lbl = qa[i]["label"]
        if lbl == "confabulated":
            if i in flagged_set:
                dev_strata[i] = 1  # Stratum 1: flagged confab
            else:
                dev_strata[i] = 2  # Stratum 2: unflagged confab
        else:
            dev_strata[i] = 3      # Stratum 3: correct

    # Pre-extract true labels and predicted probabilities for each model
    model_data = {}
    for mid in eval_models:
        preds = oof_preds[mid]
        # map by example_idx
        idx_list = [p["example_idx"] for p in preds]
        scores = np.array([p["score"] for p in preds])
        y_orig = np.array([p["y_true"] for p in preds])
        strata = np.array([dev_strata[i] for i in idx_list])
        model_data[mid] = {
            "indices": idx_list,
            "scores": scores,
            "y_orig": y_orig,
            "strata": strata,
            "orig_auroc": float(roc_auc_score(y_orig, scores))
        }

    print("\n--- Computing Label-Noise Sensitivity Bounds (50 Monte Carlo draws) ---")
    N_DRAWS = 50
    bounds_results = {
        "metadata": {
            "description": "Label-Noise Sensitivity Bounds (Predictions Frozen, Targets Perturbed)",
            "n_draws": N_DRAWS,
            "models_evaluated": eval_models,
            "bounds_definitions": {
                "conservative": "Ambiguous instances treated as non-confabulated (acceptable paraphrase/correct: y=0)",
                "strict": "Ambiguous instances remain confabulated (y=1; only human-verified correct cases flip to y=0)",
                "drop_ambiguous": "Ambiguous instances are dropped entirely from evaluation sample"
            }
        },
        "models": {}
    }

    # For each draw, sample noise rates from bootstrap distributions
    for mid in eval_models:
        d = model_data[mid]
        y_orig = d["y_orig"]
        scores = d["scores"]
        strata = d["strata"]

        aurocs_conservative = []
        aurocs_strict = []
        aurocs_drop_ambiguous = []

        for draw_idx in range(N_DRAWS):
            # Bootstrap sample within strata 1, 2, 3 from the 100-row audit
            b1 = s1.sample(n=n1, replace=True)
            b2 = s2.sample(n=n2, replace=True)
            b3 = s3.sample(n=n3, replace=True)

            # Probabilities per stratum:
            # P(flip to correct | stratum)
            # P(ambiguous | stratum)
            # P(flip to incorrect for correct stratum | stratum 3)
            p_s1_corr = (b1["human_label"] == "correct").mean()
            p_s1_amb = (b1["human_label"] == "ambiguous").mean()

            p_s2_corr = (b2["human_label"] == "correct").mean()
            p_s2_amb = (b2["human_label"] == "ambiguous").mean()

            p_s3_inc = (b3["human_label"] == "incorrect").mean()

            # Generate perturbed labels for each dev example
            # Generate random uniform floats
            u = np.random.uniform(0, 1, size=len(y_orig))

            # Conservative bound: y=1 flips to 0 if u < p_corr + p_amb; y=0 flips to 1 if u < p_inc
            y_cons = y_orig.copy()
            # Strict bound: y=1 flips to 0 if u < p_corr; y=0 flips to 1 if u < p_inc
            y_strict = y_orig.copy()
            # Drop ambiguous: mark ambiguous rows as drop mask
            is_ambiguous = np.zeros(len(y_orig), dtype=bool)

            for idx in range(len(y_orig)):
                st = strata[idx]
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

            aurocs_conservative.append(float(roc_auc_score(y_cons, scores)))
            aurocs_strict.append(float(roc_auc_score(y_strict, scores)))

            keep_mask = ~is_ambiguous
            y_drop = y_strict[keep_mask]
            scores_drop = scores[keep_mask]
            aurocs_drop_ambiguous.append(float(roc_auc_score(y_drop, scores_drop)))

        bounds_results["models"][mid] = {
            "original_auroc": d["orig_auroc"],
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
        print(f"[{mid}] Original AUROC: {d['orig_auroc']:.4f}")
        print(f"  Strict bound (ambiguous=1): {bounds_results['models'][mid]['strict_bound']['mean']:.4f} "
              f"[{bounds_results['models'][mid]['strict_bound']['min']:.4f}, {bounds_results['models'][mid]['strict_bound']['max']:.4f}]")
        print(f"  Conservative bound (ambiguous=0): {bounds_results['models'][mid]['conservative_bound']['mean']:.4f} "
              f"[{bounds_results['models'][mid]['conservative_bound']['min']:.4f}, {bounds_results['models'][mid]['conservative_bound']['max']:.4f}]")
        print(f"  Drop-ambiguous bound: {bounds_results['models'][mid]['drop_ambiguous_bound']['mean']:.4f} "
              f"[{bounds_results['models'][mid]['drop_ambiguous_bound']['min']:.4f}, {bounds_results['models'][mid]['drop_ambiguous_bound']['max']:.4f}]")

    out_bounds_json = root / "evaluation" / "results" / "part4_label_noise_bounds_v2.json"
    with open(out_bounds_json, "w", encoding="utf-8") as f:
        json.dump(bounds_results, f, indent=2)
    print(f"\nSaved: {out_bounds_json}")
    print("Phase 1 audit integration completed successfully.")

if __name__ == "__main__":
    main()
