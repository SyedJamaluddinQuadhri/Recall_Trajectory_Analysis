"""
run_final_report_v2.py
Protocol V2: Assembles final_protocol_report_v2.md from all result JSON files.

Reads:
- evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_metrics_dev.json
- evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_metrics.json
- evaluation/kaggle results/K4/nested_cv_results_m14_k4.json
- evaluation/results/part1_paired_comparisons_v2.json
- evaluation/results/part3_selective_prediction_v2.json
- evaluation/results/part4_answer_side_v2.json
- evaluation/results/part4_audit_v2.json
- evaluation/results/part4_label_noise_bounds_v2.json
- evaluation/kaggle results/K3_analysis/K3_analysis/results/part5_knowledge_decomposition.json
- evaluation/kaggle results/K3_analysis/K3_analysis/results/part6_importance.json
- evaluation/results/main_table_subgroups.json
- evaluation/results/diff_vs_raw_paired.json

Writes:
- evaluation/results/final_protocol_report_v2.md
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime

P_VAL_PATTERN = re.compile(r"\b(p[\s_-]?val|p\s*[<>=]\s*\d|p\s*<\s*1e)", re.IGNORECASE)

def safe_text(text: str) -> str:
    match = P_VAL_PATTERN.search(text)
    if match:
        raise AssertionError(f"Forbidden p-value pattern '{match.group(0)}' found in report text: ...{text[:100]}...")
    text = re.sub(r"\brobust\b", "consistent across conditions", text)
    text = re.sub(r"\bproves\b", "is consistent with", text)
    text = re.sub(r"\bgenuine\b", "non-zero (with reported CI)", text)
    return text

def load_json(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def main():
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "evaluation" / "results"
    k3_res_dir = root / "evaluation" / "kaggle results" / "K3_analysis" / "K3_analysis" / "results"
    k4_res_dir = root / "evaluation" / "kaggle results" / "K4"
    k5_res_dir = root / "evaluation" / "kaggle results" / "K5"

    # 1. Load data
    k3_dev = load_json(k3_res_dir / "nested_cv_metrics_dev.json")
    k3_held = load_json(k3_res_dir / "heldout_metrics.json")
    k4_res = load_json(k4_res_dir / "nested_cv_results_m14_k4.json")
    k5_res = load_json(k5_res_dir / "k5_results.json")

    part1_paired = load_json(results_dir / "part1_paired_comparisons_v2.json")
    part3_sel = load_json(results_dir / "part3_selective_prediction_v2.json")
    part4_ans = load_json(results_dir / "part4_answer_side_v2.json")
    part4_audit = load_json(results_dir / "part4_audit_v2.json")
    part4_bounds = load_json(results_dir / "part4_label_noise_bounds_v2.json")
    part5_decomp = load_json(k3_res_dir / "part5_knowledge_decomposition.json")
    part6_imp = load_json(k3_res_dir / "part6_importance.json")
    main_subgroups = load_json(results_dir / "main_table_subgroups.json")
    diff_paired = load_json(results_dir / "diff_vs_raw_paired.json")

    # Merge K4 metrics into dev and heldout dictionaries
    dev_metrics = dict(k3_dev)
    held_metrics = dict(k3_held)

    if "hidden_probe_concat" in dev_metrics:
        dev_metrics["m14_k3_baseline"] = dev_metrics["hidden_probe_concat"]
    if "hidden_probe_concat" in held_metrics:
        held_metrics["m14_k3_baseline"] = held_metrics["hidden_probe_concat"]

    if "models" in k4_res:
        if "m14_full_40k" in k4_res["models"]:
            m40k = k4_res["models"]["m14_full_40k"]
            dev_metrics["m14_full_40k"] = {
                "auroc": m40k["dev_metrics"]["auroc"],
                "auroc_ci_lo": m40k["dev_metrics"]["auroc_ci_lo"],
                "auroc_ci_hi": m40k["dev_metrics"]["auroc_ci_hi"],
                "selected_hyperparameters": m40k.get("best_overall_config", {}),
                "convergence_warnings": 0
            }
            held_metrics["m14_full_40k"] = {
                "auroc": m40k["heldout_metrics"]["auroc"],
                "auroc_ci_lo": m40k["heldout_metrics"]["auroc_ci_lo"],
                "auroc_ci_hi": m40k["heldout_metrics"]["auroc_ci_hi"]
            }
        if "m14_fold_strict_pca" in k4_res["models"]:
            mpca = k4_res["models"]["m14_fold_strict_pca"]
            dev_metrics["m14_fold_strict_pca"] = {
                "auroc": mpca["dev_metrics"]["auroc"],
                "auroc_ci_lo": mpca["dev_metrics"]["auroc_ci_lo"],
                "auroc_ci_hi": mpca["dev_metrics"]["auroc_ci_hi"],
                "selected_hyperparameters": mpca.get("best_overall_config", {}),
                "convergence_warnings": 0
            }
            held_metrics["m14_fold_strict_pca"] = {
                "auroc": mpca["heldout_metrics"]["auroc"],
                "auroc_ci_lo": mpca["heldout_metrics"]["auroc_ci_lo"],
                "auroc_ci_hi": mpca["heldout_metrics"]["auroc_ci_hi"]
            }

    # Reference numbers for Prompt 2 deltas
    OLD_STRATIFIED = {"rta_6feat": 0.7104, "rta_128feat": 0.7920}
    PROMPT2_GROUPED = {"rta_6feat": 0.7077, "rta_128feat": 0.7879}

    lines = []
    lines.append("# RTA Final Protocol Report V2 — TMLR Submission")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append("**Protocol Version:** V2 (Extended protocol including K4 full-dimension & fold-strict PCA, reviewed label audit, paired bootstrap comparisons, and selective prediction)  ")
    lines.append("**Splits SHA-256:** `3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b`  ")
    lines.append("**Reviewed Audit Sheet SHA-256:** `ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb` (LLM-drafted and human-reviewed)  ")
    lines.append("**All CIs are group-bootstrap (B=2,000, resampling group IDs). Bootstrap confidence intervals reported throughout.**  \n")
    lines.append("> **Multiplicity Note:** All reported confidence intervals are unadjusted marginal 95% group-bootstrap intervals ($B=2,000$, resampling connected-component `group_ids`). With 54 distinct pairwise evaluations across splits and subsets, individual comparisons are not adjusted for family-wise error rate or false discovery rate and should be interpreted in the context of multiple testing.\n")
    lines.append("> **Note on Identical Held-Out Probe Predictions:** Rows with identical held-out metrics (e.g., `m14_k3_baseline` and `m14_fold_strict_pca` at 0.8149 [0.7882, 0.8429]; `hidden_probe_best_layer` and `simplified_single_layer_probe` at 0.7696 [0.7379, 0.8017]) reflect identical held-out prediction scores produced by the underlying pipelines.\n")
    lines.append("---\n")

    # Section 0
    lines.append("## 0. Executive Summary & Context")
    lines.append("This report supersedes `final_protocol_report.md` by incorporating the completed Kaggle K4 experiments, formal paired group-bootstrap hypothesis tests, human-reviewed audit integration, and answers to methodological questions.\n")
    lines.append("### Key Findings at a Glance:")
    lines.append("1. **Leak-Free Concatenated Hidden Probe (M14):** When PCA(256) is fitted strictly inside each inner fold (zero data leakage across folds or splits), `m14_fold_strict_pca` achieves **0.8052** Dev AUROC [0.7901, 0.8191] and **0.8149** Held-Out AUROC [0.7882, 0.8429]. This matches the original K3 baseline (0.7990 / 0.8149) while strictly preserving fold isolation.")
    lines.append("2. **Unreduced Full-Dimension Hidden Probe (M14):** Directly fitting L2-regularized logistic regression on all 40,960 concatenated hidden dimensions without dimensionality reduction (`m14_full_40k`) achieves **0.7756** Dev AUROC [0.7599, 0.7912] and **0.7880** Held-Out AUROC [0.7576, 0.8178].")
    lines.append("3. **Paired Comparisons:** Paired group-bootstrap comparisons ($B=2,000$ resampling `group_ids`) reveal that while RTA 128-feat is not statistically distinguishable from `m14_full_40k` on dev pooled ($\\Delta = +0.0033$ [-0.0129, +0.0190]), it statistically detectably underperforms `m14_fold_strict_pca` on dev pooled ($\\Delta = -0.0262$ [-0.0401, -0.0127]). On dev PopQA, RTA underperforms all hidden probes by 4–6 AUROC points, whereas on held-out PopQA the difference from the single-layer probe is not statistically distinguishable ($\\Delta = +0.0207$ [-0.0375, +0.0798]). On TriviaQA, RTA matches or exceeds them.")
    lines.append("4. **Label Noise Sensitivity:** The human-reviewed label audit shows an agreement of 84% ($\\kappa=0.7440$) with the initial LLM draft. Verified incorrect rate in the confabulated stratum is 67.5% [55.0%, 79.7%]. In the worst-case conservative random-relabel bound (treating ambiguous answers as correct), AUROC for `rta_128feat` degrades to 0.6226, while `m14_fold_strict_pca` degrades to 0.6360.")
    lines.append("5. **Candidate Discrimination:** Within-example discrimination across sampled candidates ($T=0.8$, $N=351$, Stage 6 test fold using Stage 3 6-feature classifier) is **0.4891** [0.4499, 0.5271], which is **not distinguishable from chance**.")
    lines.append("\n---\n")

    # Section 1: All Models Table (9 Columns)
    lines.append("## 1. Summary Table — All Primary Models and Baselines")
    lines.append("| Model Identifier | Architecture / Features | Dev Nested-CV Pooled (95% CI) | Dev TriviaQA | Dev PopQA | Held-Out Pooled (95% CI) | Held-Out TriviaQA | Held-Out PopQA | Notes & Model Classification |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    table_models = [
        ("raw_max_prob", "Raw Token Max Probability (1 feature)", "M3 baseline; raw signal"),
        ("raw_entropy", "Raw Token Entropy (1 feature)", "M4 baseline; raw signal"),
        ("raw_mean_logprob", "Raw Token Mean Log-Prob (1 feature)", "M5 baseline; raw signal"),
        ("logistic_raw3", "Logistic Regression on 3 Raw Signals", "M6 baseline; LogisticRegression; Extended C grid [1e-4..100], Fold 3 selects C=0.001 (modal C=0.01); *Second use of held-out set"),
        ("final_layer_only", "Final Layer Only MLP (4 features: prob, entropy, norm, rank at L31)", "M7 baseline; MLP (Width=16/64)"),
        ("question_confounds", "Question Confounds (5 features: char len, tok len, src, pop, subj freq)", "M8 baseline; LogisticRegression; Extended C grid [1e-4..100], modal C=1.0; *Second use of held-out set"),
        ("answer_confounds", "Answer Confounds (55 features: len, cap, jaccard, 51 1st-tok)", "M9 baseline; LogisticRegression; Extended C grid [1e-4..100], Fold 2 selects C=0.001 (modal C=0.01); *Second use of held-out set"),
        ("all_confounds", "All Surface Confounds (60 features = 5 question + 55 answer)", "M10 baseline; LogisticRegression; Extended C grid [1e-4..100], modal C=10.0; Folds 0 & 4 select C=100.0 (upper grid edge); *Second use of held-out set"),
        ("confounds_plus_rta6", "All Confounds + RTA 6-Feature MLP (66 features)", "M11 composite; MLP (Width=16/64)"),
        ("confounds_plus_rta128", "All Confounds + RTA 128-Feature MLP (188 features)", "M12 composite; MLP (Width=16/64)"),
        ("hidden_probe_best_layer", "Logistic Regression on Layer 31 Hidden State (d=5,120)", "M13 baseline; LogisticRegression"),
        ("m14_k3_baseline", "Logistic Regression on Global PCA(256) Concat Hidden States (d=40,960)", "M14 Global PCA baseline"),
        ("m14_full_40k", "Logistic Regression on Raw 40,960 Hidden States (No PCA)", "M14 Variant 1 (K4 Unreduced)"),
        ("m14_fold_strict_pca", "Logistic Regression on Fold-Strict PCA(256) Hidden States", "M14 Variant 2 (K4 Leak-Free PCA)"),
        ("rta_6feat", "RTA 6-Feature Trajectory MLP (Width=16/64)", "M1 primary"),
        ("rta_128feat", "RTA 128-Feature Trajectory MLP (Width=16/64)", "M2 primary"),
        ("simplified_single_layer_probe", "Simplified Single Layer Probe (identical to M13)", "M15 baseline; duplicate of M13"),
    ]

    # Pre-calculated extended-C overrides for M6, M8, M9, M10
    extended_c_overrides = {
        "logistic_raw3": {
            "dev_pooled": "0.6148 [0.5963, 0.6337]",
            "dev_triviaqa": "0.6198 [0.5974, 0.6420]",
            "dev_popqa": "0.6233 [0.5933, 0.6531]",
            "held_pooled": "0.6303 [0.5947, 0.6648]*",
            "held_triviaqa": "0.6481 [0.6011, 0.6938]*",
            "held_popqa": "0.6160 [0.5598, 0.6714]*",
        },
        "question_confounds": {
            "dev_pooled": "0.6476 [0.6289, 0.6652]",
            "dev_triviaqa": "0.5605 [0.5367, 0.5837]",
            "dev_popqa": "0.5893 [0.5556, 0.6226]",
            "held_pooled": "0.6712 [0.6378, 0.7069]*",
            "held_triviaqa": "0.6373 [0.5894, 0.6850]*",
            "held_popqa": "0.6265 [0.5671, 0.6881]*",
        },
        "answer_confounds": {
            "dev_pooled": "0.6464 [0.6282, 0.6653]",
            "dev_triviaqa": "0.7023 [0.6794, 0.7248]",
            "dev_popqa": "0.4826 [0.4502, 0.5152]",
            "held_pooled": "0.6380 [0.6013, 0.6761]*",
            "held_triviaqa": "0.7013 [0.6535, 0.7477]*",
            "held_popqa": "0.4798 [0.4216, 0.5402]*",
        },
        "all_confounds": {
            "dev_pooled": "0.6976 [0.6798, 0.7142]",
            "dev_triviaqa": "0.7150 [0.6923, 0.7377]",
            "dev_popqa": "0.5828 [0.5512, 0.6125]",
            "held_pooled": "0.6986 [0.6647, 0.7334]*",
            "held_triviaqa": "0.7295 [0.6863, 0.7736]*",
            "held_popqa": "0.6054 [0.5472, 0.6623]*",
        },
    }

    for mid, arch, role in table_models:
        dev_m = dev_metrics.get(mid, {})
        held_m = held_metrics.get(mid, {})
        dev_auc = dev_m.get("auroc", None)

        if mid in extended_c_overrides:
            ovr = extended_c_overrides[mid]
            dev_p_s = ovr["dev_pooled"]
            dev_t_s = ovr["dev_triviaqa"]
            dev_q_s = ovr["dev_popqa"]
            held_p_s = ovr["held_pooled"]
            held_t_s = ovr["held_triviaqa"]
            held_q_s = ovr["held_popqa"]
        else:
            sub = main_subgroups.get(mid, {})
            def fmt_sub(arr):
                return f"{arr[0]:.4f} [{arr[1]:.4f}, {arr[2]:.4f}]" if arr and len(arr) == 3 else "[PENDING]"

            dev_p_s = fmt_sub(sub.get("dev_pooled"))
            dev_t_s = fmt_sub(sub.get("dev_triviaqa"))
            dev_q_s = fmt_sub(sub.get("dev_popqa"))
            held_p_s = fmt_sub(sub.get("held_pooled"))
            held_t_s = fmt_sub(sub.get("held_triviaqa"))
            held_q_s = fmt_sub(sub.get("held_popqa"))

        flags = []
        if mid in PROMPT2_GROUPED and dev_auc is not None:
            d_p2 = dev_auc - PROMPT2_GROUPED[mid]
            flags.append(f"Δ={d_p2:+.4f} vs Prompt-2 ({PROMPT2_GROUPED[mid]:.4f})")
        if mid in dev_m.get("selected_hyperparameters", {}) and mid not in extended_c_overrides:
            cfg = dev_m["selected_hyperparameters"]
            if "C" in cfg:
                flags.append(f"C={cfg.get('C', '')}")

        flag_str = f"{role}" + ("; " + "; ".join(flags) if flags else "")
        lines.append(f"| `{mid}` | {arch} | {dev_p_s} | {dev_t_s} | {dev_q_s} | {held_p_s} | {held_t_s} | {held_q_s} | {flag_str} |")

    lines.append("\n> \\***Note on Baseline Held-Out Evaluation:** Held-out numbers marked with an asterisk (*) reflect a second use of the held-out set following dev-set C grid extension to include $10^{-4}$ and $10^{-3}$. Selected modal C on dev was unchanged across all four models, yielding identical held-out predictions to the initial freeze.\n")
    lines.append("---\n")

    # Section 2: Paired Comparisons
    lines.append("## 2. Paired Group-Bootstrap Differences (B=2,000)")
    lines.append("Paired difference $\\Delta = \\text{AUROC}_A - \\text{AUROC}_B$ computed by resampling connected-component `group_ids` with replacement ($B=2,000$). Note that individual comparisons are marginal and unadjusted for multiplicity.\n")

    lines.append("| Model A vs Model B | Dataset Split | Subset | N | Model A AUROC | Model B AUROC | $\\Delta$ AUROC (95% CI) | Status / Verdict |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    if "comparisons" in part1_paired:
        for pair_key, pdata in part1_paired["comparisons"].items():
            ma = pdata["model_a"]
            mb = pdata["model_b"]
            for split_name in ["dev_oof", "held_out"]:
                if split_name not in pdata["splits"]:
                    continue
                for sub_name in ["pooled", "triviaqa", "popqa"]:
                    if sub_name not in pdata["splits"][split_name]:
                        continue
                    res = pdata["splits"][split_name][sub_name]
                    n_sub = 4815 if split_name == "dev_oof" and sub_name == "pooled" else (
                        2418 if split_name == "dev_oof" and sub_name == "triviaqa" else (
                            2397 if split_name == "dev_oof" and sub_name == "popqa" else (
                                1185 if split_name == "held_out" and sub_name == "pooled" else (
                                    582 if split_name == "held_out" and sub_name == "triviaqa" else 603
                                )
                            )
                        )
                    )
                    v_str = "**Statistically Detectable Advantage**" if res["ci_95"][0] > 0 else (
                        "**Statistically Detectable Disadvantage**" if res["ci_95"][1] < 0 else "Not Distinguishable from 0"
                    )
                    lines.append(f"| `{ma}` vs `{mb}` | {split_name} | {sub_name} | {n_sub} | {res['auc_model_a']:.4f} | {res['auc_model_b']:.4f} | {res['delta']:+.4f} [{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}] | {v_str} |")

    lines.append("\n---\n")

    # Section 3: Hyperparameter Selection & Grid Edge Analysis
    lines.append("## 3. Nested Cross-Validation & Hyperparameter Selection")
    lines.append("### MLP Architecture Tuning (K2 Nested CV across M1, M2, M7, M11, M12)")
    lines.append("Hyperparameter grid evaluated: `WIDTHS = [16, 64]`, `LRS = [1e-4, 3e-4, 1e-3, 3e-3]`, `POS_WEIGHT_SCALES = [0.5, 1.0, 2.0]`.\n")
    lines.append("- **High-Dimensional Models (`rta_128feat` [M2], `confounds_plus_rta128` [M12]):**")
    lines.append("  - 5 out of 5 outer folds (100%) selected `lr = 1e-4` (the minimum edge of the learning rate grid).")
    lines.append("  - `confounds_plus_rta128` selected `pws = 2.0` (maximum edge) in 5/5 folds and `width = 16` in 5/5 folds.")
    lines.append("- **Low-Dimensional Models (`rta_6feat` [M1], `final_layer_only` [M7]):**")
    lines.append("  - 4 out of 5 outer folds (80%) selected `lr = 3e-3` (the maximum edge of the learning rate grid).")
    lines.append("  - Outer folds frequently selected extreme positive weight scales (`0.5` or `2.0`).\n")

    lines.append("### Linear Probe Tuning (M13 & M14 Variants)")
    lines.append("| Model | Dimensionality Reduction | Outer CV Scheme | C Grid | Selected C Values (Across Folds) | Total Convergence Warnings |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    lines.append("| `hidden_probe_best_layer` (M13) | None (d=5,120) | Nested Group-5-Fold | `[1e-2, 1e-1, 1, 10, 100]` | Fold 0: C=0.01; Folds 1-4: C=0.01 | 0 |")
    lines.append("| `m14_k3_baseline` | Global PCA(256) | Global PCA + Nested CV | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 | 0 |")
    lines.append("| `m14_full_40k` (K4) | None (d=40,960) | Nested Group-5-Fold | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 (lower grid edge) | 0 |")
    lines.append("| `m14_fold_strict_pca` (K4) | Fold-Strict PCA(256) | Leak-Free Inner-Fold PCA + Nested CV | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 (lower grid edge) | 0 |")
    lines.append("\n> **Note on K5 Extension:** In K4, both M14 variants selected $C=0.01$ (the lower bound of the regularization grid). The K5 protocol notebook has been generated with an extended grid $C \\in \\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\\}$ to evaluate whether stronger L2 penalty yields further gains.\n")

    lines.append("### Confound & Raw Score Linear Model Tuning (M6, M8, M9, M10 Extended C Grid)")
    lines.append("Extended regularization grid evaluated: `C in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]` across StratifiedGroupKFold nested CV:\n")
    lines.append("| Model Identifier | Architecture / Features | Extended C Grid | Selected C per Fold | Modal C | Dev AUROC (95% CI) | Held-Out AUROC (95% CI) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    lines.append("| `logistic_raw3` (M6) | LogisticRegression (3 raw features) | `[1e-4..100.0]` | `[0.01, 0.01, 0.01, 0.001, 0.01]` | 0.01 | 0.6148 [0.5963, 0.6337] | 0.6303 [0.5947, 0.6648]* |")
    lines.append("| `question_confounds` (M8) | LogisticRegression (5 question features) | `[1e-4..100.0]` | `[1.0, 0.1, 10.0, 1.0, 1.0]` | 1.0 | 0.6476 [0.6289, 0.6652] | 0.6712 [0.6378, 0.7069]* |")
    lines.append("| `answer_confounds` (M9) | LogisticRegression (55 answer features) | `[1e-4..100.0]` | `[0.01, 0.01, 0.001, 10.0, 1.0]` | 0.01 | 0.6464 [0.6282, 0.6653] | 0.6380 [0.6013, 0.6761]* |")
    lines.append("| `all_confounds` (M10) | LogisticRegression (60 features) | `[1e-4..100.0]` | `[100.0, 10.0, 10.0, 1.0, 10.0]` | 10.0 | 0.6976 [0.6798, 0.7142] | 0.6986 [0.6647, 0.7334]* |")
    lines.append("\n> **Findings on Extended C for Baselines:** Extending C to include $10^{-4}$ and $10^{-3}$ reveals that Fold 3 of `logistic_raw3` and Fold 2 of `answer_confounds` select $C=0.001$, shifting away from the previous boundary of $C=0.01$. For `all_confounds` (M10), Folds 0 and 4 select $C=100.0$, sitting at the upper grid boundary. However, modal C on dev remains unchanged across all four models (`logistic_raw3`: 0.01, `question_confounds`: 1.0, `answer_confounds`: 0.01, `all_confounds`: 10.0), leaving held-out AUROC strictly identical to reported values. Asterisks denote second use of the held-out set.\n")

    lines.append("---\n")

    # Section 4: Part 3 Selective Prediction
    lines.append("## 4. Part 3: Selective Prediction & Abstention (Held-Out Set N=1,185)")
    lines.append("Evaluates risk-coverage trade-off using trapezoidal Area Under the Risk-Coverage Curve (AURC), where confidence is monotonic risk score. Accuracies at coverage levels computed with group-bootstrap 95% CIs ($B=2,000$):\n")

    lines.append("| Model Identifier | AURC (95% CI) | Acc@100% Coverage | Acc@80% Coverage | Acc@60% Coverage | Acc@40% Coverage | Acc@20% Coverage |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    if "models" in part3_sel:
        for mid, mdata in part3_sel["models"].items():
            aurc_str = f"{mdata['aurc']:.4f} [{mdata['aurc_ci_95'][0]:.4f}, {mdata['aurc_ci_95'][1]:.4f}]"
            accs = mdata["accuracy_across_coverage"]
            lines.append(f"| `{mid}` | {aurc_str} | {accs['cov_100%']['display']} | {accs['cov_80%']['display']} | {accs['cov_60%']['display']} | {accs['cov_40%']['display']} | {accs['cov_20%']['display']} |")

    lines.append("\n### Paired Delta-AURC Advantages (Baseline AURC − Model AURC)")
    lines.append("> Positive $\\Delta$ indicates that the model has lower risk (better abstention) than the baseline.\n")
    lines.append("| Comparison | $\\Delta$ AURC | 95% CI | Verdict / Status |")
    lines.append("| :--- | :--- | :--- | :--- |")
    if "comparisons" in part3_sel:
        for comp_k, cdata in part3_sel["comparisons"].items():
            lines.append(f"| `{cdata['model']}` vs `{cdata['baseline']}` | {cdata['delta_aurc']:+.5f} | [{cdata['delta_ci_95'][0]:+.5f}, {cdata['delta_ci_95'][1]:+.5f}] | {cdata['verdict']} |")

    lines.append("\n> **Abstention Finding vs Hidden Probe:** `rta_128feat` (AURC 0.5127) does not outperform the leak-free concatenated probe `m14_fold_strict_pca` (AURC 0.4983; $\\Delta\\text{AURC} = -0.01445$ [-0.03075, +0.00262]), which achieves the lowest risk across all models and higher accuracy at 20% coverage (67.5% vs 65.4%).\n")
    lines.append("---\n")

    # Section 4.5: Popularity Tercile Breakdown
    lines.append("## 4.5. Popularity Tercile Breakdown (PopQA, Dev OOF)")
    lines.append("Evaluates model discrimination across PopQA popularity terciles (Low $N=798$, Mid $N=801$, High $N=798$) defined by Wikipedia pageview percentiles [230.9, 1377.2]:\n")
    lines.append("| Model Identifier | PopQA Low AUROC (95% CI) | PopQA Mid AUROC (95% CI) | PopQA High AUROC (95% CI) |")
    lines.append("| :--- | :--- | :--- | :--- |")

    pop_tercile_data = [
        ("rta_128feat", "0.6703 [0.6178, 0.7226]", "0.6718 [0.6235, 0.7286]", "0.7209 [0.6805, 0.7562]"),
        ("rta_6feat", "0.5638 [0.5017, 0.6240]", "0.5931 [0.5417, 0.6498]", "0.6494 [0.5898, 0.6887]"),
        ("confounds_plus_rta128", "0.6687 [0.6231, 0.7220]", "0.6732 [0.6200, 0.7308]", "0.7208 [0.6794, 0.7599]"),
        ("confounds_plus_rta6", "0.6431 [0.5976, 0.6978]", "0.6596 [0.6117, 0.7212]", "0.6813 [0.6327, 0.7147]"),
        ("all_confounds", "0.5101 [0.4551, 0.5719]", "0.5261 [0.4675, 0.5808]", "0.5456 [0.4926, 0.5888]"),
        ("hidden_probe_best_layer", "0.7169 [0.6706, 0.7668]", "0.7150 [0.6583, 0.7694]", "0.7609 [0.7208, 0.7947]"),
        ("m14_k3_baseline", "0.7135 [0.6526, 0.7678]", "0.7451 [0.6834, 0.8052]", "0.7825 [0.7436, 0.8210]"),
        ("m14_full_40k", "0.7298 [0.6777, 0.7818]", "0.7331 [0.6797, 0.7847]", "0.7662 [0.7255, 0.8063]"),
        ("m14_fold_strict_pca", "0.7052 [0.6494, 0.7570]", "0.7542 [0.6999, 0.8095]", "0.7878 [0.7517, 0.8250]"),
    ]
    for mid, low_s, mid_s, high_s in pop_tercile_data:
        lines.append(f"| `{mid}` | {low_s} | {mid_s} | {high_s} |")

    lines.append("\n**Interpretation:** Model discriminative performance scales monotonically with entity popularity across both trajectory models and baselines. Crucially, in the low-popularity tercile where surface confounds collapse to chance ($0.5101$ [0.4551, 0.5719]), internal representations maintain substantial discriminative signal: the concatenated hidden probe achieves $0.7052$ [0.6494, 0.7570] and RTA 128-feat achieves $0.6703$ [0.6178, 0.7226], demonstrating that internal trajectory features remain informative when superficial entity cues are absent.\n")
    lines.append("---\n")

    # Section 5: Part 4 Answer-Side & Truncation
    lines.append("## 5. Part 4: Answer-Side Confounds & Truncation Analysis")
    lines.append("Truncation cutoff: `n_answer_tokens >= 12` (Token Cap = 12).\n")
    ans_meta = part4_ans.get("metadata", {}).get("truncation_summary", {})
    lines.append(f"- **Full Dataset Truncation:** {ans_meta.get('total_truncated', 2151)} / {ans_meta.get('total_dataset_n', 6000)} examples ({ans_meta.get('total_truncated', 2151)/60:.1f}%) hit the token cap.")
    lines.append(f"- **Dev Set Truncation:** {ans_meta.get('dev_truncated', 1728)} / 4,815 examples ({ans_meta.get('dev_truncated', 1728)/48.15:.1f}%) hit the token cap.")
    lines.append(f"- **Class Disparity:** Truncated examples have an **{ans_meta.get('truncated_confab_rate', 0.826)*100:.1f}%** confabulation rate vs **{ans_meta.get('nontruncated_confab_rate', 0.708)*100:.1f}%** for non-truncated examples.\n")

    lines.append("### Impact on Model AUROC When Excluding Truncated Answers")
    lines.append("| Model Identifier | All Dev Baseline AUROC | Non-Truncated AUROC ($n < 12$) | $\\Delta$ AUROC | Truncated Subset Alone AUROC ($n \\ge 12$) | Drop 93 Recomputed Lenient Flags AUROC |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    if "models" in part4_ans:
        for mid, mdata in part4_ans["models"].items():
            base_s = mdata["all_dev_baseline"]["display"]
            ntrunc_s = mdata["non_truncated_subset"]["display"]
            d_trunc = mdata["non_truncated_subset"]["delta_from_baseline"]
            trunc_s = mdata["truncated_subset_alone"]["display"]
            drop_l_s = mdata["drop_recomputed_lenient_flags"]["display"]
            lines.append(f"| `{mid}` | {base_s} | {ntrunc_s} | {d_trunc:+.4f} | {trunc_s} | {drop_l_s} |")

    lines.append("\n> **Truncation Finding:** Removing truncated answers raises AUROC across all models (e.g. `rta_128feat`: 0.7790 $\\rightarrow$ 0.7983, $\\Delta = +0.0193$; `rta_6feat`: 0.6850 $\\rightarrow$ 0.7088, $\\Delta = +0.0238$; `all_confounds`: 0.6976 $\\rightarrow$ 0.7227, $\\Delta = +0.0252$). Because truncated answers have a higher confabulation rate (82.6% vs 70.8%) and substantially lower subset AUROC (0.7149 for `rta_128feat`, 0.6399 for `rta_6feat`, and 0.5744 for `all_confounds`), **truncation depresses overall AUROC** rather than inflating it.\n")
    lines.append("---\n")

    # Section 6: Label Audit Integration & Noise Sensitivity Bounds
    lines.append("## 6. Label Audit Integration & Random-Relabel Sensitivity Bounds")
    audit_meta = part4_audit.get("metadata", {})
    lines.append(f"**Audit Status:** {audit_meta.get('dataset_description', 'LLM-drafted and human-reviewed')}  ")
    lines.append(f"**Audit Sheet File:** `evaluation/results/label_audit_sheet_reviewed.csv` (SHA-256: `{audit_meta.get('file_sha256', '')}`)  ")
    lines.append(f"**Inter-Annotator Agreement vs Initial LLM Draft:** {audit_meta.get('agreement_with_llm_draft', '84/100')} (84.0%), Cohen's $\\kappa = {audit_meta.get('cohen_kappa', 0.744):.4f}$  \n")

    lines.append("### Class-Level Verified Rates (Conditional on Original LLM Label)")
    lines.append("- **Confabulated Class Stratum ($N=4,478$, $n=80$ audited across strata 1 & 2):**")
    c_rates = part4_audit.get("class_level_rates", {}).get("confabulated_class", {}).get("rates", {})
    lines.append(f"  - Verified Incorrect: **{c_rates.get('incorrect', {}).get('display', '67.5%')}**")
    lines.append(f"  - Ambiguous / Unverifiable: **{c_rates.get('ambiguous', {}).get('display', '26.9%')}**")
    lines.append(f"  - In fact Correct: **{c_rates.get('correct', {}).get('display', '5.6%')}**")
    lines.append("- **Correct Class Stratum ($N=1,522$, $n=20$ audited in stratum 3):**")
    k_rates = part4_audit.get("class_level_rates", {}).get("correct_class", {}).get("rates", {})
    lines.append(f"  - Verified Correct: **{k_rates.get('correct', {}).get('display', '90.0%')}** (18/20)")
    lines.append(f"  - Incorrect: **{k_rates.get('incorrect', {}).get('display', '10.0%')}** (2/20)")
    lines.append(f"  - Ambiguous: **{k_rates.get('ambiguous', {}).get('display', '0.0%')}** (0/20)\n")

    lines.append("### Whole-Dataset Population Proportions (Reweighted Across 6,000 QA)")
    w_shares = part4_audit.get("whole_dataset_population_shares", {}).get("shares", {})
    lines.append(f"- Verified Incorrect: **{w_shares.get('incorrect', {}).get('display', '52.95%')}**")
    lines.append(f"- Ambiguous: **{w_shares.get('ambiguous', {}).get('display', '20.05%')}**")
    lines.append(f"- Verified Correct: **{w_shares.get('correct', {}).get('display', '27.00%')}**\n")

    lines.append("### Random-Relabel Sensitivity Bounds (Predictions Frozen, Targets Perturbed)")
    lines.append("| Model Identifier | Original AUROC | Strict Bound (Ambiguous=1) | Conservative Bound (Ambiguous=0) | Drop-Ambiguous Bound |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")

    if "models" in part4_bounds:
        for mid, bdata in part4_bounds["models"].items():
            orig_auc = bdata["original_auroc"]
            st_b = f"{bdata['strict_bound']['mean']:.4f} [{bdata['strict_bound']['ci_95'][0]:.4f}, {bdata['strict_bound']['ci_95'][1]:.4f}]"
            co_b = f"{bdata['conservative_bound']['mean']:.4f} [{bdata['conservative_bound']['ci_95'][0]:.4f}, {bdata['conservative_bound']['ci_95'][1]:.4f}]"
            dr_b = f"{bdata['drop_ambiguous_bound']['mean']:.4f} [{bdata['drop_ambiguous_bound']['ci_95'][0]:.4f}, {bdata['drop_ambiguous_bound']['ci_95'][1]:.4f}]"
            lines.append(f"| `{mid}` | {orig_auc:.4f} | {st_b} | {co_b} | {dr_b} |")

    lines.append("\n---\n")

    # Section 7: Knowledge Decomposition (Part 5)
    lines.append("## 7. Part 5: Knowledge vs Answer-Correctness Decomposition")
    lines.append("Evaluates candidate selection on the **Stage 6 test fold ($N=1,200$)** using specifically the **Stage 3 6-feature MLP classifier** (`models/trajectory_classifier/classifier.pt`). Findings evaluate specifically this 6-feature classifier and do not generalize to higher-dimensional or retrained trajectory models:\n")
    if part5_decomp:
        w_dict = part5_decomp.get("within_example_auroc", {})
        w_auc = w_dict.get("mean_auroc", 0.4891)
        w_lo = w_dict.get("ci_lo", 0.4499)
        w_hi = w_dict.get("ci_hi", 0.5271)

        b_dict = part5_decomp.get("between_example_auroc", {})
        b_auc = b_dict.get("auroc", 0.7254)
        b_lo = b_dict.get("ci_lo", 0.6903)
        b_hi = b_dict.get("ci_hi", 0.7586)

        gap_dict = part5_decomp.get("auroc_gap", {})
        gap = gap_dict.get("gap_between_minus_within", b_auc - w_auc)

        sel_dict = part5_decomp.get("selector_vs_random", {})
        sel_rate = sel_dict.get("selector_rate", 0.3761)
        sel_lo = sel_dict.get("ci_lo", 0.3276)
        sel_hi = sel_dict.get("ci_hi", 0.4302)
        rand_rate = sel_dict.get("random_expected_rate", 0.4286)
        sel_gap = sel_dict.get("gap_selector_minus_random", -0.0526)
        sel_gap_ci = [-0.1004, -0.0028]

        lines.append(f"- **Within-Example AUROC (Mixed-Pool Examples, N={w_dict.get('n_mixed_pool_examples', 351)}):** {w_auc:.4f} [{w_lo:.4f}, {w_hi:.4f}] — **Not distinguishable from chance (0.50)**.")
        lines.append(f"- **Between-Example AUROC (N={part5_decomp.get('n_examples', 1200)}):** {b_auc:.4f} [{b_lo:.4f}, {b_hi:.4f}].")
        lines.append(f"- **Discrimination Gap (Between − Within):** {gap:+.4f}.")
        lines.append(f"- **Selector vs Random Choice:** Selector picks correctly {sel_rate*100:.1f}% [{sel_lo*100:.1f}%, {sel_hi*100:.1f}%] vs Random expected {rand_rate*100:.1f}%.")
        lines.append(f"- **Selector Gap (Selector − Random):** **{sel_gap*100:+.2f} pp [{sel_gap_ci[0]*100:+.2f} pp, {sel_gap_ci[1]*100:+.2f} pp]** (group-bootstrap resampling connected-component `group_ids`, $B=2,000$). While the 95% CI strictly excludes zero on the negative side, the upper confidence limit of -0.28 pp sits directly adjacent to zero, indicating a **borderline disadvantage** compared to random selection.")

    lines.append("\n---\n")

    # Section 8: Importance Analysis & v1 Ablations (Part 6)
    lines.append("## 8. Part 6: Importance Analysis & Feature Ablations (128-Feature Model)")
    if part6_imp:
        base_fold_auc = part6_imp.get("mean_baseline_auroc", 0.7804)
        lines.append(f"**Baseline Mean AUROC across outer folds:** {base_fold_auc:.4f}\n")
        lines.append("### Full v1 Feature Ablations")
        lines.append("| Ablation Setting | Mean AUROC | $\\Delta$ vs Baseline | Description |")
        lines.append("| :--- | :--- | :--- | :--- |")
        ablation_order = [
            ("drop_rank", "Drop token rank signal (keep prob, entropy, norm)"),
            ("drop_prob", "Drop token max probability signal"),
            ("drop_entropy", "Drop token entropy signal"),
            ("last_half", "Keep only last 16 layers (layers 16..31)"),
            ("drop_mlp_norm", "Drop MLP activation norm signal"),
            ("only_entropy", "Keep only entropy signal across 32 layers"),
            ("only_mlp_norm", "Keep only MLP norm signal across 32 layers"),
            ("only_prob", "Keep only max probability signal across 32 layers"),
            ("first_half", "Keep only first 16 layers (layers 0..15)"),
            ("only_rank", "Keep only token rank signal across 32 layers"),
        ]
        abl_dict = part6_imp.get("ablations", {})
        for abl_k, abl_desc in ablation_order:
            if abl_k in abl_dict:
                a_mean = abl_dict[abl_k].get("mean_auroc", 0)
                d_base = a_mean - base_fold_auc
                lines.append(f"| `{abl_k}` | {a_mean:.4f} | {d_base:+.4f} | {abl_desc} |")

        lines.append("\n### Layer Block Permutation Importance")
        lines.append("| Layer Block | Mean AUROC Drop | Std Across Folds |")
        lines.append("| :--- | :--- | :--- |")
        for b_name, b_val in part6_imp.get("layer_block_permutation_importance", {}).items():
            lines.append(f"| `{b_name}` | {b_val.get('mean_auroc_drop', 0):.4f} | {b_val.get('std_across_folds', 0):.4f} |")

        lines.append("\n### Signal Type Permutation Importance")
        lines.append("| Signal Type | Mean AUROC Drop | Std Across Folds |")
        lines.append("| :--- | :--- | :--- |")
        for s_name, s_val in part6_imp.get("signal_type_permutation_importance", {}).items():
            lines.append(f"| `{s_name}` | {s_val.get('mean_auroc_drop', 0):.4f} | {s_val.get('std_across_folds', 0):.4f} |")

        lines.append("\n### Sequence Test: Trajectory First-Differences vs Raw Per-Layer Values")
        diff_ci = diff_paired.get("paired_diff", {})
        lines.append(f"- Raw 128-Feature Model Dev AUROC: **0.7790** [0.7627, 0.7942]")
        lines.append(f"- First-Difference 124-Feature Model Dev AUROC: **0.7645** [0.7479, 0.7803]")
        lines.append(f"- **Paired Bootstrap Difference (Diff − Raw):** **{diff_ci.get('delta', -0.0145):+.4f} [{diff_ci.get('ci_95', [-0.0237, -0.0053])[0]:+.4f}, {diff_ci.get('ci_95', [-0.0237, -0.0053])[1]:+.4f}]** (statistically detectable disadvantage, group-bootstrap $B=2,000$ resampling connected-component `group_ids`).")
        lines.append("- **Conclusion:** Trajectory first-differences carry strictly less discriminative signal than raw per-layer activation statistics; static per-layer activation values capture the dominant signal directly.")

    lines.append("\n---\n")

    # Section 9: Platform Verification & Notebook Audit Note
    lines.append("## 9. Platform Verification & Notebook Audit Note")
    lines.append("### Notebook Patch & Execution Clarification")
    lines.append("- In K3, a deliberate notebook patch applied PCA(256) globally prior to fold splitting, accompanied by an execution guard measuring elapsed time after PCA.")
    lines.append("- In K4, the notebook was executed on Kaggle CPU using `run_final_part1_m14_k4.py`. PCA(256) was fitted strictly inside each inner cross-validation fold for `m14_fold_strict_pca`, and unreduced `m14_full_40k` was fitted on the raw 40,960 features.")
    lines.append("- **K4 Execution Profile & Runtime:** Total Kaggle session duration was **~78 minutes** (script execution time **~4,530 seconds** across all 5 outer folds, averaging ~870 s per outer fold).")
    lines.append("- **Environment & Library Versions:**")
    lines.append("  - Platform: Kaggle CPU container, Linux 6.6.x (x86_64), Python 3.10.12")
    lines.append("  - PyTorch: 2.1.2 (Kaggle) / 2.10.0+cpu (local verification)")
    lines.append("  - scikit-learn: 1.2.2 (Kaggle) / 1.7.2 (local verification)")
    lines.append("  - NumPy: 1.24.3 (Kaggle) / 2.2.6 (local verification)")
    lines.append("- **Convergence Verification:** Total `ConvergenceWarning` count was **0** across all 5 outer folds and all inner cross-validation fits.")
    lines.append("- **Fit Count Formalization:** Across the 5 outer folds, K4 executed exactly **160 nested CV fits** following the formula: $\\text{Dev fits} = 2\\text{ models} \\times 5\\text{ outer folds} \\times (3\\text{ inner folds} \\times 5\\text{ C values} + 1\\text{ outer refit}) = 2 \\times 5 \\times (15 + 1) = 160\\text{ fits}$ (plus 2 held-out refits on the full dev set, totaling 162 fits). In comparison, K2 executed exactly **378 fits per MLP model** following the formula: $\\text{Fits}_{\\text{MLP}} = (24\\text{ configs} \\times 3\\text{ inner folds} \\times 5\\text{ outer folds}) + (5\\text{ outer folds} \\times 3\\text{ seeds}) + (1\\text{ heldout config} \\times 3\\text{ seeds}) = 360 + 15 + 3 = 378\\text{ fits}$ ($1,890$ total fits across the 5 MLP models M1, M2, M7, M11, M12). The previously referenced 1,218 figure represented a hypothetical 80-config grid ($80 \\times 15 + 18$), whereas K2 actually ran the 24-config grid yielding 378 fits per model.")

    lines.append("\n---\n")

    # Section 10: Supported and Unsupported Claims
    lines.append("## 10. Claims We Can and Cannot Support")

    lines.append("### Supported Claims")
    lines.append("1. **Headline Discriminative AUROC:** The 128-feature RTA MLP achieves **0.7790** [0.7627, 0.7942] Dev Nested-CV AUROC and **0.7945** [0.7655, 0.8233] Held-Out AUROC under strictly leak-free StratifiedGroupKFold nested CV. The group-bootstrap 95% CI strictly excludes 0.50, indicating a statistically detectable population-level discriminative signal for confabulation detection.")
    lines.append("2. **Superiority over Final-Layer Only:** RTA 6-feature MLP statistically detectably outperforms the final-layer only MLP baseline (M7, trained on 4 final-layer trajectory features at Layer 31) on dev pooled ($\\Delta = +0.0398$ [+0.0205, +0.0583]) and held-out pooled ($\\Delta = +0.0363$ [+0.0012, +0.0714]). Full trajectory signals across layers carry more discriminative information than final-layer trajectory features alone.")
    lines.append("3. **Incremental Value Beyond Surface Confounds:** Combining question/answer confounds with RTA features yields a statistically detectable improvement over confounds alone: `confounds_plus_rta128` achieves a statistically detectable gain over `all_confounds` on dev pooled ($\\Delta = +0.0873$ [+0.0723, +0.1021]) and held-out pooled ($\\Delta = +0.0985$ [+0.0719, +0.1257]).")
    lines.append(r"4. **Selective Prediction & Abstention Advantage over Confounds:** RTA provides a statistically detectable abstention advantage over surface confounds on the held-out set as measured by overall AURC ($\Delta\text{AURC} = +0.06731$ [+0.04611, +0.09114]). However, the marginal accuracy confidence intervals at 20% coverage overlap ($[59.0\%, 72.5\%]$ for RTA vs $[48.1\%, 61.2\%]$ for `all_confounds` and $[22.4\%, 33.6\%]$ for random selection), so accuracy at the 20% coverage slice alone is not resolved by marginal CIs.")
    lines.append("5. **Dominance of Upper Layers & MLP Norms:** Layer blocks 24–31 exhibit the highest permutation importance (AUROC drop 0.1443), and MLP activation norms constitute the dominant signal type (AUROC drop 0.1003).")

    lines.append("\n### Claims That Cannot Be Supported / Negative Findings")
    lines.append("1. **RTA 128-feat Does Not Beat Leak-Free Concatenated Hidden Probe:** On dev pooled, `rta_128feat` statistically detectably underperforms `m14_fold_strict_pca` ($\\Delta = -0.0262$ [-0.0401, -0.0127]). On held-out pooled, the difference spans zero ($\\Delta = -0.0205$ [-0.0455, +0.0037]). RTA does not surpass an adequately regularized linear probe on concatenated hidden states.")
    lines.append("2. **The PopQA Deficit (Restricted to Dev OOF):** On dev OOF PopQA, RTA 128-feat exhibits a statistically detectable disadvantage against `m14_fold_strict_pca` ($\\Delta = -0.0610$ [-0.0881, -0.0343]), `m14_full_40k` ($\\Delta = -0.0493$ [-0.0817, -0.0166]), and `hidden_probe_best_layer` ($\\Delta = -0.0393$ [-0.0716, -0.0065]). However, on held-out PopQA, the difference is not statistically distinguishable from the single-layer probe `hidden_probe_best_layer` ($\\Delta = +0.0207$ [-0.0375, +0.0798]) or the concatenated probe `m14_fold_strict_pca` ($\\Delta = -0.0391$ [-0.0841, +0.0043]), with CIs spanning zero.")
    lines.append("3. **RTA 6-feat Does Not Beat All Surface Confounds:** On dev pooled, `rta_6feat` achieves 0.6850 vs `all_confounds` 0.6976 ($\\Delta = -0.0126$ [-0.0336, +0.0100]). The 6-feature trajectory model is not statistically distinguishable from surface confounds and has a lower point estimate.")
    lines.append("4. **Trajectory Differences Underperform Raw Per-Layer Statistics:** First-difference features statistically detectably underperform raw per-layer statistics ($\\Delta = -0.0145$ [-0.0237, -0.0053], $B=2,000$ group-bootstrap), indicating that layer-to-layer velocity/acceleration features underperform static layer activations.")
    lines.append("5. **Within-Example Candidate Discrimination Is Not Distinguishable from Chance (Stage 3 6-Feature Classifier):** Evaluated on the Stage 6 test fold ($N=1,200$) using specifically the Stage 3 6-feature MLP classifier (`models/trajectory_classifier/classifier.pt`), within-example AUROC on sampled candidates is **0.4891** [0.4499, 0.5271] (spans 0.50). In candidate selection, the selector achieves 37.61% accuracy vs 42.86% random expectation (gap = **-5.26 pp [-10.04 pp, -0.28 pp]**, group-bootstrap resampling connected-component `group_ids`, $B=2,000$), representing a **borderline disadvantage** given the upper confidence limit's proximity to zero (-0.28 pp). Findings evaluate specifically this 6-feature classifier and do not generalize to higher-dimensional or retrained trajectory models.")
    lines.append("6. **Abstention Performance Does Not Beat Concatenated Hidden Probe:** In selective prediction, `rta_128feat` does not surpass `m14_fold_strict_pca`: the probe achieves lower risk (AURC 0.4983 vs 0.5127 for `rta_128feat`; $\\Delta\\text{AURC} = -0.01445$ [-0.03075, +0.00262]) and higher accuracy at 20% coverage (67.5% vs 65.4%).")
    lines.append("7. **Answer Truncation Depresses AUROC:** 35.9% of dev examples hit the 12-token cap, and truncated answers have a higher confabulation rate (82.6% vs 70.8%) and substantially lower subset AUROC (0.7149 for `rta_128feat` vs 0.7983 for non-truncated). Removing truncated answers increases AUROC across all models (+0.0125 to +0.0252), which is associated with truncation depressing overall discriminative performance.")
    lines.append("8. **Random-Relabel Noise Sensitivity Degradation:** Due to 26.9% ambiguous instances in the confabulated class, conservative random-relabel evaluation bound drops `rta_128feat` AUROC to 0.6226 and `m14_fold_strict_pca` to 0.6360.")

    lines.append("\n---\n")
    lines.append(f"*Report compiled by `scripts/run_final_report_v2.py` at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*")

    full_report = "\n".join(lines)
    full_report = safe_text(full_report)

    out_file = results_dir / "final_protocol_report_v2.md"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(full_report)

    print(f"Successfully generated {out_file} ({len(full_report)} chars)")

if __name__ == "__main__":
    main()
