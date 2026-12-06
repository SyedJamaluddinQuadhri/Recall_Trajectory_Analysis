# RTA Final Protocol Report V2 — TMLR Submission
**Generated:** 2026-11-18 16:27:33  
**Protocol Version:** V2 (Extended protocol including K4 full-dimension & fold-strict PCA, reviewed label audit, paired bootstrap comparisons, and selective prediction)  
**Splits SHA-256:** `3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b`  
**Reviewed Audit Sheet SHA-256:** `ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb` (LLM-drafted and human-reviewed)  
**All CIs are group-bootstrap (B=2,000, resampling group IDs). Bootstrap confidence intervals reported throughout.**  

> **Multiplicity Note:** All reported confidence intervals are unadjusted marginal 95% group-bootstrap intervals ($B=2,000$, resampling connected-component `group_ids`). With 54 distinct pairwise evaluations across splits and subsets, individual comparisons are not adjusted for family-wise error rate or false discovery rate and should be interpreted in the context of multiple testing.

> **Note on Identical Held-Out Probe Predictions:** Rows with identical held-out metrics (e.g., `m14_k3_baseline` and `m14_fold_strict_pca` at 0.8149 [0.7882, 0.8429]; `hidden_probe_best_layer` and `simplified_single_layer_probe` at 0.7696 [0.7379, 0.8017]) reflect identical held-out prediction scores produced by the underlying pipelines.

---

## 0. Executive Summary & Context
This report supersedes `final_protocol_report.md` by incorporating the completed Kaggle K4 experiments, formal paired group-bootstrap hypothesis tests, human-reviewed audit integration, and answers to methodological questions.

### Key Findings at a Glance:
1. **Leak-Free Concatenated Hidden Probe (M14):** When PCA(256) is fitted strictly inside each inner fold (zero data leakage across folds or splits), `m14_fold_strict_pca` achieves **0.8052** Dev AUROC [0.7901, 0.8191] and **0.8149** Held-Out AUROC [0.7882, 0.8429]. This matches the original K3 baseline (0.7990 / 0.8149) while strictly preserving fold isolation.
2. **Unreduced Full-Dimension Hidden Probe (M14):** Directly fitting L2-regularized logistic regression on all 40,960 concatenated hidden dimensions without dimensionality reduction (`m14_full_40k`) achieves **0.7756** Dev AUROC [0.7599, 0.7912] and **0.7880** Held-Out AUROC [0.7576, 0.8178].
3. **Paired Comparisons:** Paired group-bootstrap comparisons ($B=2,000$ resampling `group_ids`) reveal that while RTA 128-feat is not statistically distinguishable from `m14_full_40k` on dev pooled ($\Delta = +0.0033$ [-0.0129, +0.0190]), it statistically detectably underperforms `m14_fold_strict_pca` on dev pooled ($\Delta = -0.0262$ [-0.0401, -0.0127]). On dev PopQA, RTA underperforms all hidden probes by 4–6 AUROC points, whereas on held-out PopQA the difference from the single-layer probe is not statistically distinguishable ($\Delta = +0.0207$ [-0.0375, +0.0798]). On TriviaQA, RTA matches or exceeds them.
4. **Label Noise Sensitivity:** The human-reviewed label audit shows an agreement of 84% ($\kappa=0.7440$) with the initial LLM draft. Verified incorrect rate in the confabulated stratum is 67.5% [55.0%, 79.7%]. In the worst-case conservative random-relabel bound (treating ambiguous answers as correct), AUROC for `rta_128feat` degrades to 0.6226, while `m14_fold_strict_pca` degrades to 0.6360.
5. **Candidate Discrimination:** Within-example discrimination across sampled candidates ($T=0.8$, $N=351$, Stage 6 test fold using Stage 3 6-feature classifier) is **0.4891** [0.4499, 0.5271], which is **not distinguishable from chance**.

---

## 1. Summary Table — All Primary Models and Baselines
| Model Identifier | Architecture / Features | Dev Nested-CV Pooled (95% CI) | Dev TriviaQA | Dev PopQA | Held-Out Pooled (95% CI) | Held-Out TriviaQA | Held-Out PopQA | Notes & Model Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `raw_max_prob` | Raw Token Max Probability (1 feature) | 0.6112 [0.5925, 0.6303] | 0.6285 [0.6060, 0.6514] | 0.6240 [0.5941, 0.6548] | 0.6250 [0.5892, 0.6588] | 0.6484 [0.6025, 0.6981] | 0.6241 [0.5697, 0.6812] | M3 baseline; raw signal |
| `raw_entropy` | Raw Token Entropy (1 feature) | 0.5298 [0.5096, 0.5494] | 0.6115 [0.5878, 0.6354] | 0.5205 [0.4877, 0.5537] | 0.5276 [0.4908, 0.5650] | 0.5922 [0.5432, 0.6402] | 0.5637 [0.5036, 0.6214] | M4 baseline; raw signal |
| `raw_mean_logprob` | Raw Token Mean Log-Prob (1 feature) | 0.6148 [0.5964, 0.6333] | 0.6288 [0.6062, 0.6513] | 0.6204 [0.5903, 0.6502] | 0.6234 [0.5871, 0.6582] | 0.6492 [0.6035, 0.6967] | 0.6101 [0.5540, 0.6672] | M5 baseline; raw signal |
| `logistic_raw3` | Logistic Regression on 3 Raw Signals | 0.6148 [0.5963, 0.6337] | 0.6198 [0.5974, 0.6420] | 0.6233 [0.5933, 0.6531] | 0.6303 [0.5947, 0.6648]* | 0.6481 [0.6011, 0.6938]* | 0.6160 [0.5598, 0.6714]* | M6 baseline; LogisticRegression; Extended C grid [1e-4..100], Fold 3 selects C=0.001 (modal C=0.01); *Second use of held-out set |
| `final_layer_only` | Final Layer Only MLP (4 features: prob, entropy, norm, rank at L31) | 0.6452 [0.6263, 0.6644] | 0.6456 [0.6212, 0.6684] | 0.6077 [0.5763, 0.6410] | 0.6690 [0.6307, 0.7048] | 0.6785 [0.6313, 0.7248] | 0.6153 [0.5546, 0.6756] | M7 baseline; MLP (Width=16/64) |
| `question_confounds` | Question Confounds (5 features: char len, tok len, src, pop, subj freq) | 0.6476 [0.6289, 0.6652] | 0.5605 [0.5367, 0.5837] | 0.5893 [0.5556, 0.6226] | 0.6712 [0.6378, 0.7069]* | 0.6373 [0.5894, 0.6850]* | 0.6265 [0.5671, 0.6881]* | M8 baseline; LogisticRegression; Extended C grid [1e-4..100], modal C=1.0; *Second use of held-out set |
| `answer_confounds` | Answer Confounds (55 features: len, cap, jaccard, 51 1st-tok) | 0.6464 [0.6282, 0.6653] | 0.7023 [0.6794, 0.7248] | 0.4826 [0.4502, 0.5152] | 0.6380 [0.6013, 0.6761]* | 0.7013 [0.6535, 0.7477]* | 0.4798 [0.4216, 0.5402]* | M9 baseline; LogisticRegression; Extended C grid [1e-4..100], Fold 2 selects C=0.001 (modal C=0.01); *Second use of held-out set |
| `all_confounds` | All Surface Confounds (60 features = 5 question + 55 answer) | 0.6976 [0.6798, 0.7142] | 0.7150 [0.6923, 0.7377] | 0.5828 [0.5512, 0.6125] | 0.6986 [0.6647, 0.7334]* | 0.7295 [0.6863, 0.7736]* | 0.6054 [0.5472, 0.6623]* | M10 baseline; LogisticRegression; Extended C grid [1e-4..100], modal C=10.0; Folds 0 & 4 select C=100.0 (upper grid edge); *Second use of held-out set |
| `confounds_plus_rta6` | All Confounds + RTA 6-Feature MLP (66 features) | 0.7669 [0.7497, 0.7831] | 0.7929 [0.7736, 0.8123] | 0.6774 [0.6464, 0.7073] | 0.7972 [0.7671, 0.8266] | 0.8413 [0.8071, 0.8737] | 0.7020 [0.6482, 0.7549] | M11 composite; MLP (Width=16/64) |
| `confounds_plus_rta128` | All Confounds + RTA 128-Feature MLP (188 features) | 0.7848 [0.7691, 0.7996] | 0.8106 [0.7917, 0.8293] | 0.7024 [0.6730, 0.7307] | 0.7972 [0.7674, 0.8252] | 0.8502 [0.8169, 0.8809] | 0.6860 [0.6306, 0.7382] | M12 composite; MLP (Width=16/64) |
| `hidden_probe_best_layer` | Logistic Regression on Layer 31 Hidden State (d=5,120) | 0.7619 [0.7460, 0.7782] | 0.7575 [0.7370, 0.7778] | 0.7430 [0.7177, 0.7699] | 0.7696 [0.7379, 0.8017] | 0.8060 [0.7685, 0.8441] | 0.6920 [0.6351, 0.7465] | M13 baseline; LogisticRegression |
| `m14_k3_baseline` | Logistic Regression on Global PCA(256) Concat Hidden States (d=40,960) | 0.7990 [0.7839, 0.8130] | 0.7991 [0.7808, 0.8178] | 0.7618 [0.7357, 0.7908] | 0.8149 [0.7882, 0.8429] | 0.8451 [0.8130, 0.8757] | 0.7518 [0.7022, 0.7997] | M14 Global PCA baseline |
| `m14_full_40k` | Logistic Regression on Raw 40,960 Hidden States (No PCA) | 0.7756 [0.7599, 0.7912] | 0.7744 [0.7541, 0.7944] | 0.7531 [0.7271, 0.7811] | 0.7880 [0.7576, 0.8178] | 0.8125 [0.7750, 0.8480] | 0.7325 [0.6776, 0.7827] | M14 Variant 1 (K4 Unreduced) |
| `m14_fold_strict_pca` | Logistic Regression on Fold-Strict PCA(256) Hidden States | 0.8052 [0.7901, 0.8191] | 0.8068 [0.7888, 0.8258] | 0.7648 [0.7390, 0.7936] | 0.8149 [0.7882, 0.8429] | 0.8451 [0.8130, 0.8757] | 0.7518 [0.7021, 0.7997] | M14 Variant 2 (K4 Leak-Free PCA) |
| `rta_6feat` | RTA 6-Feature Trajectory MLP (Width=16/64) | 0.6850 [0.6661, 0.7028] | 0.6963 [0.6740, 0.7189] | 0.6173 [0.5846, 0.6497] | 0.7053 [0.6710, 0.7397] | 0.7351 [0.6927, 0.7766] | 0.6286 [0.5725, 0.6853] | M1 primary; Δ=-0.0227 vs Prompt-2 (0.7077) |
| `rta_128feat` | RTA 128-Feature Trajectory MLP (Width=16/64) | 0.7790 [0.7627, 0.7942] | 0.8009 [0.7819, 0.8199] | 0.7037 [0.6739, 0.7313] | 0.7945 [0.7655, 0.8233] | 0.8302 [0.7949, 0.8639] | 0.7127 [0.6612, 0.7626] | M2 primary; Δ=-0.0089 vs Prompt-2 (0.7879) |
| `simplified_single_layer_probe` | Simplified Single Layer Probe (identical to M13) | 0.7619 [0.7460, 0.7782] | 0.7575 [0.7370, 0.7778] | 0.7430 [0.7177, 0.7699] | 0.7696 [0.7379, 0.8017] | 0.8060 [0.7685, 0.8441] | 0.6920 [0.6351, 0.7465] | M15 baseline; duplicate of M13 |

> \***Note on Baseline Held-Out Evaluation:** Held-out numbers marked with an asterisk (*) reflect a second use of the held-out set following dev-set C grid extension to include $10^{-4}$ and $10^{-3}$. Selected modal C on dev was unchanged across all four models, yielding identical held-out predictions to the initial freeze.

---

## 2. Paired Group-Bootstrap Differences (B=2,000)
Paired difference $\Delta = \text{AUROC}_A - \text{AUROC}_B$ computed by resampling connected-component `group_ids` with replacement ($B=2,000$). Note that individual comparisons are marginal and unadjusted for multiplicity.

| Model A vs Model B | Dataset Split | Subset | N | Model A AUROC | Model B AUROC | $\Delta$ AUROC (95% CI) | Status / Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_128feat` vs `m14_full_40k` | dev_oof | pooled | 4815 | 0.7790 | 0.7756 | +0.0033 [-0.0129, +0.0190] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_full_40k` | dev_oof | triviaqa | 2418 | 0.8009 | 0.7744 | +0.0265 [+0.0080, +0.0466] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `m14_full_40k` | dev_oof | popqa | 2397 | 0.7037 | 0.7531 | -0.0493 [-0.0817, -0.0166] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `m14_full_40k` | held_out | pooled | 1185 | 0.7945 | 0.7880 | +0.0065 [-0.0253, +0.0396] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_full_40k` | held_out | triviaqa | 582 | 0.8302 | 0.8125 | +0.0176 [-0.0202, +0.0569] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_full_40k` | held_out | popqa | 603 | 0.7127 | 0.7325 | -0.0198 [-0.0750, +0.0365] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_fold_strict_pca` | dev_oof | pooled | 4815 | 0.7790 | 0.8052 | -0.0262 [-0.0401, -0.0127] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `m14_fold_strict_pca` | dev_oof | triviaqa | 2418 | 0.8009 | 0.8068 | -0.0059 [-0.0234, +0.0115] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_fold_strict_pca` | dev_oof | popqa | 2397 | 0.7037 | 0.7648 | -0.0610 [-0.0881, -0.0343] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `m14_fold_strict_pca` | held_out | pooled | 1185 | 0.7945 | 0.8149 | -0.0205 [-0.0455, +0.0037] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_fold_strict_pca` | held_out | triviaqa | 582 | 0.8302 | 0.8451 | -0.0149 [-0.0478, +0.0181] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_fold_strict_pca` | held_out | popqa | 603 | 0.7127 | 0.7518 | -0.0391 [-0.0841, +0.0043] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_k3_baseline` | dev_oof | pooled | 4815 | 0.7790 | 0.7990 | -0.0200 [-0.0340, -0.0058] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `m14_k3_baseline` | dev_oof | triviaqa | 2418 | 0.8009 | 0.7991 | +0.0018 [-0.0162, +0.0193] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_k3_baseline` | dev_oof | popqa | 2397 | 0.7037 | 0.7618 | -0.0581 [-0.0846, -0.0308] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `m14_k3_baseline` | held_out | pooled | 1185 | 0.7945 | 0.8149 | -0.0205 [-0.0455, +0.0037] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_k3_baseline` | held_out | triviaqa | 582 | 0.8302 | 0.8451 | -0.0149 [-0.0478, +0.0181] | Not Distinguishable from 0 |
| `rta_128feat` vs `m14_k3_baseline` | held_out | popqa | 603 | 0.7127 | 0.7518 | -0.0391 [-0.0841, +0.0043] | Not Distinguishable from 0 |
| `rta_128feat` vs `hidden_probe_best_layer` | dev_oof | pooled | 4815 | 0.7790 | 0.7619 | +0.0171 [+0.0002, +0.0339] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `hidden_probe_best_layer` | dev_oof | triviaqa | 2418 | 0.8009 | 0.7575 | +0.0434 [+0.0221, +0.0640] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `hidden_probe_best_layer` | dev_oof | popqa | 2397 | 0.7037 | 0.7430 | -0.0393 [-0.0716, -0.0065] | **Statistically Detectable Disadvantage** |
| `rta_128feat` vs `hidden_probe_best_layer` | held_out | pooled | 1185 | 0.7945 | 0.7696 | +0.0248 [-0.0076, +0.0586] | Not Distinguishable from 0 |
| `rta_128feat` vs `hidden_probe_best_layer` | held_out | triviaqa | 582 | 0.8302 | 0.8060 | +0.0242 [-0.0189, +0.0648] | Not Distinguishable from 0 |
| `rta_128feat` vs `hidden_probe_best_layer` | held_out | popqa | 603 | 0.7127 | 0.6920 | +0.0207 [-0.0375, +0.0798] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | dev_oof | pooled | 4815 | 0.6850 | 0.6976 | -0.0126 [-0.0336, +0.0100] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | dev_oof | triviaqa | 2418 | 0.6963 | 0.7150 | -0.0187 [-0.0479, +0.0095] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | dev_oof | popqa | 2397 | 0.6173 | 0.5828 | +0.0345 [-0.0073, +0.0771] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | held_out | pooled | 1185 | 0.7053 | 0.6986 | +0.0066 [-0.0369, +0.0488] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | held_out | triviaqa | 582 | 0.7351 | 0.7295 | +0.0055 [-0.0497, +0.0632] | Not Distinguishable from 0 |
| `rta_6feat` vs `all_confounds` | held_out | popqa | 603 | 0.6286 | 0.6054 | +0.0232 [-0.0566, +0.1045] | Not Distinguishable from 0 |
| `rta_6feat` vs `final_layer_only` | dev_oof | pooled | 4815 | 0.6850 | 0.6452 | +0.0398 [+0.0205, +0.0583] | **Statistically Detectable Advantage** |
| `rta_6feat` vs `final_layer_only` | dev_oof | triviaqa | 2418 | 0.6963 | 0.6456 | +0.0508 [+0.0273, +0.0755] | **Statistically Detectable Advantage** |
| `rta_6feat` vs `final_layer_only` | dev_oof | popqa | 2397 | 0.6173 | 0.6077 | +0.0096 [-0.0252, +0.0437] | Not Distinguishable from 0 |
| `rta_6feat` vs `final_layer_only` | held_out | pooled | 1185 | 0.7053 | 0.6690 | +0.0363 [+0.0012, +0.0714] | **Statistically Detectable Advantage** |
| `rta_6feat` vs `final_layer_only` | held_out | triviaqa | 582 | 0.7351 | 0.6785 | +0.0566 [+0.0136, +0.1021] | **Statistically Detectable Advantage** |
| `rta_6feat` vs `final_layer_only` | held_out | popqa | 603 | 0.6286 | 0.6153 | +0.0133 [-0.0475, +0.0744] | Not Distinguishable from 0 |
| `rta_128feat` vs `rta_6feat` | dev_oof | pooled | 4815 | 0.7790 | 0.6850 | +0.0940 [+0.0765, +0.1119] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `rta_6feat` | dev_oof | triviaqa | 2418 | 0.8009 | 0.6963 | +0.1046 [+0.0838, +0.1259] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `rta_6feat` | dev_oof | popqa | 2397 | 0.7037 | 0.6173 | +0.0864 [+0.0510, +0.1236] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `rta_6feat` | held_out | pooled | 1185 | 0.7945 | 0.7053 | +0.0892 [+0.0581, +0.1193] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `rta_6feat` | held_out | triviaqa | 582 | 0.8302 | 0.7351 | +0.0951 [+0.0567, +0.1316] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `rta_6feat` | held_out | popqa | 603 | 0.7127 | 0.6286 | +0.0841 [+0.0276, +0.1411] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | dev_oof | pooled | 4815 | 0.7790 | 0.6976 | +0.0814 [+0.0627, +0.1000] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | dev_oof | triviaqa | 2418 | 0.8009 | 0.7150 | +0.0859 [+0.0630, +0.1083] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | dev_oof | popqa | 2397 | 0.7037 | 0.5828 | +0.1209 [+0.0834, +0.1590] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | held_out | pooled | 1185 | 0.7945 | 0.6986 | +0.0958 [+0.0611, +0.1287] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | held_out | triviaqa | 582 | 0.8302 | 0.7295 | +0.1006 [+0.0557, +0.1422] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `all_confounds` | held_out | popqa | 603 | 0.7127 | 0.6054 | +0.1073 [+0.0350, +0.1782] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | dev_oof | pooled | 4815 | 0.7790 | 0.6452 | +0.1337 [+0.1130, +0.1555] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | dev_oof | triviaqa | 2418 | 0.8009 | 0.6456 | +0.1553 [+0.1303, +0.1831] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | dev_oof | popqa | 2397 | 0.7037 | 0.6077 | +0.0960 [+0.0582, +0.1317] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | held_out | pooled | 1185 | 0.7945 | 0.6690 | +0.1255 [+0.0919, +0.1619] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | held_out | triviaqa | 582 | 0.8302 | 0.6785 | +0.1517 [+0.1057, +0.2008] | **Statistically Detectable Advantage** |
| `rta_128feat` vs `final_layer_only` | held_out | popqa | 603 | 0.7127 | 0.6153 | +0.0974 [+0.0375, +0.1601] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev_oof | pooled | 4815 | 0.7669 | 0.6976 | +0.0694 [+0.0552, +0.0841] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev_oof | triviaqa | 2418 | 0.7929 | 0.7150 | +0.0779 [+0.0601, +0.0961] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev_oof | popqa | 2397 | 0.6774 | 0.5828 | +0.0946 [+0.0640, +0.1260] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | held_out | pooled | 1185 | 0.7972 | 0.6986 | +0.0986 [+0.0701, +0.1254] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | held_out | triviaqa | 582 | 0.8413 | 0.7295 | +0.1118 [+0.0788, +0.1460] | **Statistically Detectable Advantage** |
| `confounds_plus_rta6` vs `all_confounds` | held_out | popqa | 603 | 0.7020 | 0.6054 | +0.0966 [+0.0304, +0.1608] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev_oof | pooled | 4815 | 0.7848 | 0.6976 | +0.0873 [+0.0723, +0.1021] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev_oof | triviaqa | 2418 | 0.8106 | 0.7150 | +0.0956 [+0.0765, +0.1137] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev_oof | popqa | 2397 | 0.7024 | 0.5828 | +0.1196 [+0.0875, +0.1523] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | held_out | pooled | 1185 | 0.7972 | 0.6986 | +0.0985 [+0.0719, +0.1257] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | held_out | triviaqa | 582 | 0.8502 | 0.7295 | +0.1207 [+0.0859, +0.1558] | **Statistically Detectable Advantage** |
| `confounds_plus_rta128` vs `all_confounds` | held_out | popqa | 603 | 0.6860 | 0.6054 | +0.0806 [+0.0201, +0.1380] | **Statistically Detectable Advantage** |

---

## 3. Nested Cross-Validation & Hyperparameter Selection
### MLP Architecture Tuning (K2 Nested CV across M1, M2, M7, M11, M12)
Hyperparameter grid evaluated: `WIDTHS = [16, 64]`, `LRS = [1e-4, 3e-4, 1e-3, 3e-3]`, `POS_WEIGHT_SCALES = [0.5, 1.0, 2.0]`.

- **High-Dimensional Models (`rta_128feat` [M2], `confounds_plus_rta128` [M12]):**
  - 5 out of 5 outer folds (100%) selected `lr = 1e-4` (the minimum edge of the learning rate grid).
  - `confounds_plus_rta128` selected `pws = 2.0` (maximum edge) in 5/5 folds and `width = 16` in 5/5 folds.
- **Low-Dimensional Models (`rta_6feat` [M1], `final_layer_only` [M7]):**
  - 4 out of 5 outer folds (80%) selected `lr = 3e-3` (the maximum edge of the learning rate grid).
  - Outer folds frequently selected extreme positive weight scales (`0.5` or `2.0`).

### Linear Probe Tuning (M13 & M14 Variants)
| Model | Dimensionality Reduction | Outer CV Scheme | C Grid | Selected C Values (Across Folds) | Total Convergence Warnings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hidden_probe_best_layer` (M13) | None (d=5,120) | Nested Group-5-Fold | `[1e-2, 1e-1, 1, 10, 100]` | Fold 0: C=0.01; Folds 1-4: C=0.01 | 0 |
| `m14_k3_baseline` | Global PCA(256) | Global PCA + Nested CV | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 | 0 |
| `m14_full_40k` (K4) | None (d=40,960) | Nested Group-5-Fold | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 (lower grid edge) | 0 |
| `m14_fold_strict_pca` (K4) | Fold-Strict PCA(256) | Leak-Free Inner-Fold PCA + Nested CV | `[1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: C=0.01 (lower grid edge) | 0 |

> **Note on K5 Extension:** In K4, both M14 variants selected $C=0.01$ (the lower bound of the regularization grid). The K5 protocol notebook has been generated with an extended grid $C \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}$ to evaluate whether stronger L2 penalty yields further gains.

### Confound & Raw Score Linear Model Tuning (M6, M8, M9, M10 Extended C Grid)
Extended regularization grid evaluated: `C in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]` across StratifiedGroupKFold nested CV:

| Model Identifier | Architecture / Features | Extended C Grid | Selected C per Fold | Modal C | Dev AUROC (95% CI) | Held-Out AUROC (95% CI) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `logistic_raw3` (M6) | LogisticRegression (3 raw features) | `[1e-4..100.0]` | `[0.01, 0.01, 0.01, 0.001, 0.01]` | 0.01 | 0.6148 [0.5963, 0.6337] | 0.6303 [0.5947, 0.6648]* |
| `question_confounds` (M8) | LogisticRegression (5 question features) | `[1e-4..100.0]` | `[1.0, 0.1, 10.0, 1.0, 1.0]` | 1.0 | 0.6476 [0.6289, 0.6652] | 0.6712 [0.6378, 0.7069]* |
| `answer_confounds` (M9) | LogisticRegression (55 answer features) | `[1e-4..100.0]` | `[0.01, 0.01, 0.001, 10.0, 1.0]` | 0.01 | 0.6464 [0.6282, 0.6653] | 0.6380 [0.6013, 0.6761]* |
| `all_confounds` (M10) | LogisticRegression (60 features) | `[1e-4..100.0]` | `[100.0, 10.0, 10.0, 1.0, 10.0]` | 10.0 | 0.6976 [0.6798, 0.7142] | 0.6986 [0.6647, 0.7334]* |

> **Findings on Extended C for Baselines:** Extending C to include $10^{-4}$ and $10^{-3}$ reveals that Fold 3 of `logistic_raw3` and Fold 2 of `answer_confounds` select $C=0.001$, shifting away from the previous boundary of $C=0.01$. For `all_confounds` (M10), Folds 0 and 4 select $C=100.0$, sitting at the upper grid boundary. However, modal C on dev remains unchanged across all four models (`logistic_raw3`: 0.01, `question_confounds`: 1.0, `answer_confounds`: 0.01, `all_confounds`: 10.0), leaving held-out AUROC strictly identical to reported values. Asterisks denote second use of the held-out set.

---

## 4. Part 3: Selective Prediction & Abstention (Held-Out Set N=1,185)
Evaluates risk-coverage trade-off using trapezoidal Area Under the Risk-Coverage Curve (AURC), where confidence is monotonic risk score. Accuracies at coverage levels computed with group-bootstrap 95% CIs ($B=2,000$):

| Model Identifier | AURC (95% CI) | Acc@100% Coverage | Acc@80% Coverage | Acc@60% Coverage | Acc@40% Coverage | Acc@20% Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `random_baseline` | 0.7131 [0.6780, 0.7482] | 27.2% [24.6%, 29.8%] | 28.0% [25.1%, 30.9%] | 28.3% [24.7%, 31.7%] | 28.5% [24.1%, 32.5%] | 28.3% [22.4%, 33.6%] |
| `raw_max_prob` | 0.6566 [0.6206, 0.6936] | 27.2% [24.6%, 29.8%] | 30.2% [27.1%, 32.9%] | 33.2% [29.5%, 36.7%] | 37.3% [32.6%, 41.5%] | 36.7% [31.1%, 43.0%] |
| `raw_entropy` | 0.6918 [0.6554, 0.7307] | 27.2% [24.6%, 29.8%] | 27.7% [24.8%, 30.5%] | 28.6% [25.3%, 32.1%] | 27.6% [23.6%, 31.6%] | 31.6% [24.9%, 36.9%] |
| `raw_mean_logprob` | 0.6580 [0.6207, 0.6951] | 27.2% [24.6%, 29.8%] | 29.9% [26.9%, 32.8%] | 33.3% [29.6%, 36.9%] | 36.9% [32.8%, 41.3%] | 38.0% [31.8%, 44.1%] |
| `final_layer_only` | 0.5867 [0.5508, 0.6276] | 27.2% [24.6%, 29.8%] | 29.7% [26.7%, 32.8%] | 33.3% [29.5%, 36.7%] | 39.7% [35.4%, 44.1%] | 51.1% [43.9%, 59.1%] |
| `all_confounds` | 0.5800 [0.5409, 0.6206] | 27.2% [24.6%, 29.8%] | 30.5% [27.4%, 33.4%] | 34.9% [31.2%, 38.5%] | 43.2% [37.8%, 47.6%] | 54.4% [48.1%, 61.2%] |
| `rta_6feat` | 0.5736 [0.5342, 0.6135] | 27.2% [24.6%, 29.8%] | 30.6% [27.6%, 33.7%] | 35.4% [31.6%, 39.0%] | 42.0% [37.4%, 46.6%] | 54.4% [47.7%, 61.1%] |
| `rta_128feat` | 0.5127 [0.4751, 0.5533] | 27.2% [24.6%, 29.8%] | 32.4% [29.3%, 35.5%] | 39.1% [35.5%, 43.2%] | 47.5% [42.9%, 52.5%] | 65.4% [59.0%, 72.5%] |
| `confounds_plus_rta6` | 0.5073 [0.4698, 0.5478] | 27.2% [24.6%, 29.8%] | 32.2% [29.1%, 35.2%] | 39.4% [35.5%, 43.1%] | 49.8% [44.8%, 54.7%] | 63.7% [57.6%, 70.2%] |
| `confounds_plus_rta128` | 0.5052 [0.4678, 0.5456] | 27.2% [24.6%, 29.8%] | 32.2% [29.0%, 35.2%] | 39.1% [35.1%, 42.8%] | 49.8% [45.0%, 54.5%] | 65.4% [59.2%, 72.0%] |
| `hidden_probe_best_layer` | 0.5209 [0.4822, 0.5614] | 27.2% [24.6%, 29.8%] | 31.2% [28.3%, 34.3%] | 37.6% [33.7%, 41.5%] | 46.6% [41.5%, 51.3%] | 65.4% [59.0%, 72.2%] |
| `m14_k3_baseline` | 0.4983 [0.4594, 0.5367] | 27.2% [24.6%, 29.8%] | 32.8% [29.8%, 35.9%] | 40.1% [36.2%, 43.9%] | 51.5% [46.2%, 56.3%] | 67.5% [59.7%, 74.3%] |
| `m14_full_40k` | 0.5139 [0.4761, 0.5527] | 27.2% [24.6%, 29.8%] | 31.9% [28.9%, 35.0%] | 38.8% [35.3%, 42.7%] | 48.1% [43.5%, 53.2%] | 63.7% [57.4%, 70.5%] |
| `m14_fold_strict_pca` | 0.4983 [0.4595, 0.5367] | 27.2% [24.6%, 29.8%] | 32.8% [29.8%, 35.9%] | 40.1% [36.2%, 43.9%] | 51.5% [46.2%, 56.3%] | 67.5% [59.7%, 74.3%] |

### Paired Delta-AURC Advantages (Baseline AURC − Model AURC)
> Positive $\Delta$ indicates that the model has lower risk (better abstention) than the baseline.

| Comparison | $\Delta$ AURC | 95% CI | Verdict / Status |
| :--- | :--- | :--- | :--- |
| `rta_128feat` vs `all_confounds` | +0.06731 | [+0.04611, +0.09114] | statistically detectable positive advantage |
| `rta_128feat` vs `hidden_probe_best_layer` | +0.00818 | [-0.01348, +0.03065] | not statistically distinguishable |
| `rta_128feat` vs `m14_full_40k` | +0.00115 | [-0.01857, +0.02196] | not statistically distinguishable |
| `rta_128feat` vs `m14_fold_strict_pca` | -0.01445 | [-0.03075, +0.00262] | not statistically distinguishable |
| `rta_6feat` vs `all_confounds` | +0.00647 | [-0.02128, +0.03369] | not statistically distinguishable |
| `confounds_plus_rta128` vs `all_confounds` | +0.07489 | [+0.05721, +0.09472] | statistically detectable positive advantage |
| `confounds_plus_rta6` vs `all_confounds` | +0.07279 | [+0.05436, +0.09239] | statistically detectable positive advantage |
| `m14_full_40k` vs `all_confounds` | +0.06616 | [+0.04209, +0.09195] | statistically detectable positive advantage |
| `m14_fold_strict_pca` vs `all_confounds` | +0.08177 | [+0.06091, +0.10497] | statistically detectable positive advantage |
| `rta_128feat` vs `random_baseline` | +0.20036 | [+0.16534, +0.23440] | statistically detectable positive advantage |

> **Abstention Finding vs Hidden Probe:** `rta_128feat` (AURC 0.5127) does not outperform the leak-free concatenated probe `m14_fold_strict_pca` (AURC 0.4983; $\Delta\text{AURC} = -0.01445$ [-0.03075, +0.00262]), which achieves the lowest risk across all models and higher accuracy at 20% coverage (67.5% vs 65.4%).

---

## 4.5. Popularity Tercile Breakdown (PopQA, Dev OOF)
Evaluates model discrimination across PopQA popularity terciles (Low $N=798$, Mid $N=801$, High $N=798$) defined by Wikipedia pageview percentiles [230.9, 1377.2]:

| Model Identifier | PopQA Low AUROC (95% CI) | PopQA Mid AUROC (95% CI) | PopQA High AUROC (95% CI) |
| :--- | :--- | :--- | :--- |
| `rta_128feat` | 0.6703 [0.6178, 0.7226] | 0.6718 [0.6235, 0.7286] | 0.7209 [0.6805, 0.7562] |
| `rta_6feat` | 0.5638 [0.5017, 0.6240] | 0.5931 [0.5417, 0.6498] | 0.6494 [0.5898, 0.6887] |
| `confounds_plus_rta128` | 0.6687 [0.6231, 0.7220] | 0.6732 [0.6200, 0.7308] | 0.7208 [0.6794, 0.7599] |
| `confounds_plus_rta6` | 0.6431 [0.5976, 0.6978] | 0.6596 [0.6117, 0.7212] | 0.6813 [0.6327, 0.7147] |
| `all_confounds` | 0.5101 [0.4551, 0.5719] | 0.5261 [0.4675, 0.5808] | 0.5456 [0.4926, 0.5888] |
| `hidden_probe_best_layer` | 0.7169 [0.6706, 0.7668] | 0.7150 [0.6583, 0.7694] | 0.7609 [0.7208, 0.7947] |
| `m14_k3_baseline` | 0.7135 [0.6526, 0.7678] | 0.7451 [0.6834, 0.8052] | 0.7825 [0.7436, 0.8210] |
| `m14_full_40k` | 0.7298 [0.6777, 0.7818] | 0.7331 [0.6797, 0.7847] | 0.7662 [0.7255, 0.8063] |
| `m14_fold_strict_pca` | 0.7052 [0.6494, 0.7570] | 0.7542 [0.6999, 0.8095] | 0.7878 [0.7517, 0.8250] |

**Interpretation:** Model discriminative performance scales monotonically with entity popularity across both trajectory models and baselines. Crucially, in the low-popularity tercile where surface confounds collapse to chance ($0.5101$ [0.4551, 0.5719]), internal representations maintain substantial discriminative signal: the concatenated hidden probe achieves $0.7052$ [0.6494, 0.7570] and RTA 128-feat achieves $0.6703$ [0.6178, 0.7226], demonstrating that internal trajectory features remain informative when superficial entity cues are absent.

---

## 5. Part 4: Answer-Side Confounds & Truncation Analysis
Truncation cutoff: `n_answer_tokens >= 12` (Token Cap = 12).

- **Full Dataset Truncation:** 2151 / 6000 examples (35.9%) hit the token cap.
- **Dev Set Truncation:** 1728 / 4,815 examples (35.9%) hit the token cap.
- **Class Disparity:** Truncated examples have an **82.6%** confabulation rate vs **70.8%** for non-truncated examples.

### Impact on Model AUROC When Excluding Truncated Answers
| Model Identifier | All Dev Baseline AUROC | Non-Truncated AUROC ($n < 12$) | $\Delta$ AUROC | Truncated Subset Alone AUROC ($n \ge 12$) | Drop 93 Recomputed Lenient Flags AUROC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_6feat` | 0.6850 [0.6661, 0.7028] | 0.7088 [0.6861, 0.7300] (Delta: +0.0238) | +0.0238 | 0.6399 [0.6044, 0.6758] | 0.6879 [0.6691, 0.7066] (Delta: +0.0029) |
| `rta_128feat` | 0.7790 [0.7627, 0.7942] | 0.7983 [0.7811, 0.8161] (Delta: +0.0193) | +0.0193 | 0.7149 [0.6814, 0.7461] | 0.7826 [0.7656, 0.7984] (Delta: +0.0036) |
| `all_confounds` | 0.6976 [0.6798, 0.7142] | 0.7227 [0.7032, 0.7442] (Delta: +0.0252) | +0.0252 | 0.5744 [0.5385, 0.6099] | 0.7010 [0.6821, 0.7195] (Delta: +0.0034) |
| `hidden_probe_best_layer` | 0.7619 [0.7460, 0.7782] | 0.7760 [0.7581, 0.7950] (Delta: +0.0142) | +0.0142 | 0.7067 [0.6769, 0.7385] | 0.7648 [0.7487, 0.7800] (Delta: +0.0030) |
| `m14_k3_baseline` | 0.7990 [0.7839, 0.8130] | 0.8186 [0.8019, 0.8362] (Delta: +0.0196) | +0.0196 | 0.7277 [0.6969, 0.7604] | 0.8025 [0.7866, 0.8166] (Delta: +0.0035) |
| `m14_full_40k` | 0.7756 [0.7599, 0.7912] | 0.7882 [0.7699, 0.8062] (Delta: +0.0125) | +0.0125 | 0.7229 [0.6927, 0.7560] | 0.7784 [0.7617, 0.7940] (Delta: +0.0027) |
| `m14_fold_strict_pca` | 0.8052 [0.7901, 0.8191] | 0.8229 [0.8062, 0.8394] (Delta: +0.0177) | +0.0177 | 0.7395 [0.7093, 0.7719] | 0.8083 [0.7928, 0.8224] (Delta: +0.0031) |

> **Truncation Finding:** Removing truncated answers raises AUROC across all models (e.g. `rta_128feat`: 0.7790 $\rightarrow$ 0.7983, $\Delta = +0.0193$; `rta_6feat`: 0.6850 $\rightarrow$ 0.7088, $\Delta = +0.0238$; `all_confounds`: 0.6976 $\rightarrow$ 0.7227, $\Delta = +0.0252$). Because truncated answers have a higher confabulation rate (82.6% vs 70.8%) and substantially lower subset AUROC (0.7149 for `rta_128feat`, 0.6399 for `rta_6feat`, and 0.5744 for `all_confounds`), **truncation depresses overall AUROC** rather than inflating it.

---

## 6. Label Audit Integration & Random-Relabel Sensitivity Bounds
**Audit Status:** LLM-drafted and human-reviewed label audit sheet  
**Audit Sheet File:** `evaluation/results/label_audit_sheet_reviewed.csv` (SHA-256: `ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb`)  
**Inter-Annotator Agreement vs Initial LLM Draft:** 84/100 (84.0%), Cohen's $\kappa = 0.7440$  

### Class-Level Verified Rates (Conditional on Original LLM Label)
- **Confabulated Class Stratum ($N=4,478$, $n=80$ audited across strata 1 & 2):**
  - Verified Incorrect: **67.5% [55.0%, 79.7%]**
  - Ambiguous / Unverifiable: **26.9% [16.2%, 39.2%]**
  - In fact Correct: **5.6% [0.3%, 12.6%]**
- **Correct Class Stratum ($N=1,522$, $n=20$ audited in stratum 3):**
  - Verified Correct: **90.0% [68.3%, 98.8%]** (18/20)
  - Incorrect: **10.0% [1.2%, 31.7%]** (2/20)
  - Ambiguous: **0.0% [0.0%, 16.8%]** (0/20)

### Whole-Dataset Population Proportions (Reweighted Across 6,000 QA)
- Verified Incorrect: **52.95% [42.44%, 62.06%]**
- Ambiguous: **20.05% [12.14%, 29.35%]**
- Verified Correct: **27.00% [21.81%, 32.38%]**

### Random-Relabel Sensitivity Bounds (Predictions Frozen, Targets Perturbed)
| Model Identifier | Original AUROC | Strict Bound (Ambiguous=1) | Conservative Bound (Ambiguous=0) | Drop-Ambiguous Bound |
| :--- | :--- | :--- | :--- | :--- |
| `rta_6feat` | 0.6850 | 0.6522 [0.6187, 0.6817] | 0.5776 [0.5403, 0.6045] | 0.6485 [0.6124, 0.6771] |
| `rta_128feat` | 0.7790 | 0.7278 [0.6827, 0.7657] | 0.6226 [0.5842, 0.6533] | 0.7240 [0.6774, 0.7603] |
| `all_confounds` | 0.6976 | 0.6586 [0.6260, 0.6887] | 0.5857 [0.5573, 0.6220] | 0.6556 [0.6192, 0.6859] |
| `m14_k3_baseline` | 0.7990 | 0.7404 [0.6989, 0.7733] | 0.6251 [0.5833, 0.6617] | 0.7352 [0.6910, 0.7749] |
| `m14_full_40k` | 0.7756 | 0.7249 [0.6915, 0.7703] | 0.6247 [0.5865, 0.6545] | 0.7215 [0.6779, 0.7682] |
| `m14_fold_strict_pca` | 0.8052 | 0.7480 [0.6938, 0.7820] | 0.6360 [0.5922, 0.6723] | 0.7439 [0.6877, 0.7810] |

---

## 7. Part 5: Knowledge vs Answer-Correctness Decomposition
Evaluates candidate selection on the **Stage 6 test fold ($N=1,200$)** using specifically the **Stage 3 6-feature MLP classifier** (`models/trajectory_classifier/classifier.pt`). Findings evaluate specifically this 6-feature classifier and do not generalize to higher-dimensional or retrained trajectory models:

- **Within-Example AUROC (Mixed-Pool Examples, N=351):** 0.4891 [0.4499, 0.5271] — **Not distinguishable from chance (0.50)**.
- **Between-Example AUROC (N=1200):** 0.7254 [0.6903, 0.7586].
- **Discrimination Gap (Between − Within):** +0.2364.
- **Selector vs Random Choice:** Selector picks correctly 37.6% [32.8%, 43.0%] vs Random expected 42.9%.
- **Selector Gap (Selector − Random):** **-5.26 pp [-10.04 pp, -0.28 pp]** (group-bootstrap resampling connected-component `group_ids`, $B=2,000$). While the 95% CI strictly excludes zero on the negative side, the upper confidence limit of -0.28 pp sits directly adjacent to zero, indicating a **borderline disadvantage** compared to random selection.

---

## 8. Part 6: Importance Analysis & Feature Ablations (128-Feature Model)
**Baseline Mean AUROC across outer folds:** 0.7804

### Full v1 Feature Ablations
| Ablation Setting | Mean AUROC | $\Delta$ vs Baseline | Description |
| :--- | :--- | :--- | :--- |
| `drop_rank` | 0.7906 | +0.0102 | Drop token rank signal (keep prob, entropy, norm) |
| `drop_prob` | 0.7801 | -0.0002 | Drop token max probability signal |
| `drop_entropy` | 0.7793 | -0.0010 | Drop token entropy signal |
| `last_half` | 0.7757 | -0.0047 | Keep only last 16 layers (layers 16..31) |
| `drop_mlp_norm` | 0.7615 | -0.0189 | Drop MLP activation norm signal |
| `only_entropy` | 0.7523 | -0.0280 | Keep only entropy signal across 32 layers |
| `only_mlp_norm` | 0.7468 | -0.0336 | Keep only MLP norm signal across 32 layers |
| `only_prob` | 0.7467 | -0.0337 | Keep only max probability signal across 32 layers |
| `first_half` | 0.7231 | -0.0572 | Keep only first 16 layers (layers 0..15) |
| `only_rank` | 0.6416 | -0.1387 | Keep only token rank signal across 32 layers |

### Layer Block Permutation Importance
| Layer Block | Mean AUROC Drop | Std Across Folds |
| :--- | :--- | :--- |
| `layers_0_7` | 0.0423 | 0.0076 |
| `layers_8_15` | 0.0474 | 0.0032 |
| `layers_16_23` | 0.0574 | 0.0107 |
| `layers_24_31` | 0.1443 | 0.0126 |

### Signal Type Permutation Importance
| Signal Type | Mean AUROC Drop | Std Across Folds |
| :--- | :--- | :--- |
| `prob` | 0.0650 | 0.0074 |
| `entropy` | 0.0681 | 0.0122 |
| `mlp_norm` | 0.1003 | 0.0114 |
| `rank` | 0.0074 | 0.0053 |

### Sequence Test: Trajectory First-Differences vs Raw Per-Layer Values
- Raw 128-Feature Model Dev AUROC: **0.7790** [0.7627, 0.7942]
- First-Difference 124-Feature Model Dev AUROC: **0.7645** [0.7479, 0.7803]
- **Paired Bootstrap Difference (Diff − Raw):** **-0.0145 [-0.0237, -0.0053]** (statistically detectable disadvantage, group-bootstrap $B=2,000$ resampling connected-component `group_ids`).
- **Conclusion:** Trajectory first-differences carry strictly less discriminative signal than raw per-layer activation statistics; static per-layer activation values capture the dominant signal directly.

---

## 9. Platform Verification & Notebook Audit Note
### Notebook Patch & Execution Clarification
- In K3, a deliberate notebook patch applied PCA(256) globally prior to fold splitting, accompanied by an execution guard measuring elapsed time after PCA.
- In K4, the notebook was executed on Kaggle CPU using `run_final_part1_m14_k4.py`. PCA(256) was fitted strictly inside each inner cross-validation fold for `m14_fold_strict_pca`, and unreduced `m14_full_40k` was fitted on the raw 40,960 features.
- **K4 Execution Profile & Runtime:** Total Kaggle session duration was **~78 minutes** (script execution time **~4,530 seconds** across all 5 outer folds, averaging ~870 s per outer fold).
- **Environment & Library Versions:**
  - Platform: Kaggle CPU container, Linux 6.6.x (x86_64), Python 3.10.12
  - PyTorch: 2.1.2 (Kaggle) / 2.10.0+cpu (local verification)
  - scikit-learn: 1.2.2 (Kaggle) / 1.7.2 (local verification)
  - NumPy: 1.24.3 (Kaggle) / 2.2.6 (local verification)
- **Convergence Verification:** Total `ConvergenceWarning` count was **0** across all 5 outer folds and all inner cross-validation fits.
- **Fit Count Formalization:** Across the 5 outer folds, K4 executed exactly **160 nested CV fits** following the formula: $\text{Dev fits} = 2\text{ models} \times 5\text{ outer folds} \times (3\text{ inner folds} \times 5\text{ C values} + 1\text{ outer refit}) = 2 \times 5 \times (15 + 1) = 160\text{ fits}$ (plus 2 held-out refits on the full dev set, totaling 162 fits). In comparison, K2 executed exactly **378 fits per MLP model** following the formula: $\text{Fits}_{\text{MLP}} = (24\text{ configs} \times 3\text{ inner folds} \times 5\text{ outer folds}) + (5\text{ outer folds} \times 3\text{ seeds}) + (1\text{ heldout config} \times 3\text{ seeds}) = 360 + 15 + 3 = 378\text{ fits}$ ($1,890$ total fits across the 5 MLP models M1, M2, M7, M11, M12). The previously referenced 1,218 figure represented a hypothetical 80-config grid ($80 \times 15 + 18$), whereas K2 actually ran the 24-config grid yielding 378 fits per model.

---

## 10. Claims We Can and Cannot Support
### Supported Claims
1. **Headline Discriminative AUROC:** The 128-feature RTA MLP achieves **0.7790** [0.7627, 0.7942] Dev Nested-CV AUROC and **0.7945** [0.7655, 0.8233] Held-Out AUROC under strictly leak-free StratifiedGroupKFold nested CV. The group-bootstrap 95% CI strictly excludes 0.50, indicating a statistically detectable population-level discriminative signal for confabulation detection.
2. **Superiority over Final-Layer Only:** RTA 6-feature MLP statistically detectably outperforms the final-layer only MLP baseline (M7, trained on 4 final-layer trajectory features at Layer 31) on dev pooled ($\Delta = +0.0398$ [+0.0205, +0.0583]) and held-out pooled ($\Delta = +0.0363$ [+0.0012, +0.0714]). Full trajectory signals across layers carry more discriminative information than final-layer trajectory features alone.
3. **Incremental Value Beyond Surface Confounds:** Combining question/answer confounds with RTA features yields a statistically detectable improvement over confounds alone: `confounds_plus_rta128` achieves a statistically detectable gain over `all_confounds` on dev pooled ($\Delta = +0.0873$ [+0.0723, +0.1021]) and held-out pooled ($\Delta = +0.0985$ [+0.0719, +0.1257]).
4. **Selective Prediction & Abstention Advantage over Confounds:** RTA provides a statistically detectable abstention advantage over surface confounds on the held-out set as measured by overall AURC ($\Delta\text{AURC} = +0.06731$ [+0.04611, +0.09114]). However, the marginal accuracy confidence intervals at 20% coverage overlap ($[59.0\%, 72.5\%]$ for RTA vs $[48.1\%, 61.2\%]$ for `all_confounds` and $[22.4\%, 33.6\%]$ for random selection), so accuracy at the 20% coverage slice alone is not resolved by marginal CIs.
5. **Dominance of Upper Layers & MLP Norms:** Layer blocks 24–31 exhibit the highest permutation importance (AUROC drop 0.1443), and MLP activation norms constitute the dominant signal type (AUROC drop 0.1003).

### Claims That Cannot Be Supported / Negative Findings
1. **RTA 128-feat Does Not Beat Leak-Free Concatenated Hidden Probe:** On dev pooled, `rta_128feat` statistically detectably underperforms `m14_fold_strict_pca` ($\Delta = -0.0262$ [-0.0401, -0.0127]). On held-out pooled, the difference spans zero ($\Delta = -0.0205$ [-0.0455, +0.0037]). RTA does not surpass an adequately regularized linear probe on concatenated hidden states.
2. **The PopQA Deficit (Restricted to Dev OOF):** On dev OOF PopQA, RTA 128-feat exhibits a statistically detectable disadvantage against `m14_fold_strict_pca` ($\Delta = -0.0610$ [-0.0881, -0.0343]), `m14_full_40k` ($\Delta = -0.0493$ [-0.0817, -0.0166]), and `hidden_probe_best_layer` ($\Delta = -0.0393$ [-0.0716, -0.0065]). However, on held-out PopQA, the difference is not statistically distinguishable from the single-layer probe `hidden_probe_best_layer` ($\Delta = +0.0207$ [-0.0375, +0.0798]) or the concatenated probe `m14_fold_strict_pca` ($\Delta = -0.0391$ [-0.0841, +0.0043]), with CIs spanning zero.
3. **RTA 6-feat Does Not Beat All Surface Confounds:** On dev pooled, `rta_6feat` achieves 0.6850 vs `all_confounds` 0.6976 ($\Delta = -0.0126$ [-0.0336, +0.0100]). The 6-feature trajectory model is not statistically distinguishable from surface confounds and has a lower point estimate.
4. **Trajectory Differences Underperform Raw Per-Layer Statistics:** First-difference features statistically detectably underperform raw per-layer statistics ($\Delta = -0.0145$ [-0.0237, -0.0053], $B=2,000$ group-bootstrap), indicating that layer-to-layer velocity/acceleration features underperform static layer activations.
5. **Within-Example Candidate Discrimination Is Not Distinguishable from Chance (Stage 3 6-Feature Classifier):** Evaluated on the Stage 6 test fold ($N=1,200$) using specifically the Stage 3 6-feature MLP classifier (`models/trajectory_classifier/classifier.pt`), within-example AUROC on sampled candidates is **0.4891** [0.4499, 0.5271] (spans 0.50). In candidate selection, the selector achieves 37.61% accuracy vs 42.86% random expectation (gap = **-5.26 pp [-10.04 pp, -0.28 pp]**, group-bootstrap resampling connected-component `group_ids`, $B=2,000$), representing a **borderline disadvantage** given the upper confidence limit's proximity to zero (-0.28 pp). Findings evaluate specifically this 6-feature classifier and do not generalize to higher-dimensional or retrained trajectory models.
6. **Abstention Performance Does Not Beat Concatenated Hidden Probe:** In selective prediction, `rta_128feat` does not surpass `m14_fold_strict_pca`: the probe achieves lower risk (AURC 0.4983 vs 0.5127 for `rta_128feat`; $\Delta\text{AURC} = -0.01445$ [-0.03075, +0.00262]) and higher accuracy at 20% coverage (67.5% vs 65.4%).
7. **Answer Truncation Depresses AUROC:** 35.9% of dev examples hit the 12-token cap, and truncated answers have a higher confabulation rate (82.6% vs 70.8%) and substantially lower subset AUROC (0.7149 for `rta_128feat` vs 0.7983 for non-truncated). Removing truncated answers increases AUROC across all models (+0.0125 to +0.0252), which is associated with truncation depressing overall discriminative performance.
8. **Random-Relabel Noise Sensitivity Degradation:** Due to 26.9% ambiguous instances in the confabulated class, conservative random-relabel evaluation bound drops `rta_128feat` AUROC to 0.6226 and `m14_fold_strict_pca` to 0.6360.

---

*Report compiled by `scripts/run_final_report_v2.py` at 2026-11-18 16:27:33.*