# RTA Final Protocol Report V3 — TMLR Submission
**Generated:** 2026-11-21 17:10:08  
**Protocol Version:** V3 (Headline models: K6 Union-Grid MLPs, K5b/K5 Extended-C Probes, Extended-C Baselines; Old Reduced Grids as Sensitivity Runs)  
**Splits SHA-256:** `3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b`  
**Reviewed Audit Sheet SHA-256:** `ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb` (LLM-drafted and human-reviewed)  
**Evaluation Standard:** All confidence intervals are unadjusted marginal 95% group-bootstrap intervals ($B=2,000$, resampling connected-component `group_ids`).  

> **Multiplicity Note:** All reported confidence intervals are unadjusted marginal 95% group-bootstrap intervals ($B=2,000$, resampling connected-component `group_ids`). Across 12 pairwise model comparisons on dev (each across Pooled, TriviaQA, and PopQA: 36 comparisons), 12 pairwise comparisons on held-out (across Pooled, TriviaQA, and PopQA: 36 comparisons), 1 first-difference vs raw comparison on dev, 10 selective prediction paired $\Delta\text{AURC}$ evaluations, and 1 candidate selection gap evaluation, there are exactly **84 distinct pairwise comparisons**. Individual comparisons are not adjusted for family-wise error rate or false discovery rate and should be interpreted in the context of multiple testing.

> **Note on Model Selection and Second Use of Held-Out Set:** All model selection, hyperparameter grid search, and decision thresholds were established strictly via nested inner cross-validation on the dev set only, prior to any evaluation on the held-out set. Held-out predictions were evaluated on frozen models refitted on the full dev set using the inner-CV selected configuration. Held-out numbers marked with an asterisk (*) reflect a second evaluation of the held-out set following dev-set hyperparameter grid extensions (K6 union-grid MLPs or K5/K5b extended-C linear probes).

> **Note on Identical Held-Out Probe Predictions:** Held-out rows with identical prediction metrics (e.g. `m14_k3_baseline` and `m14_fold_strict_pca_K4` at 0.8149 [0.7882, 0.8429]; `hidden_probe_best_layer` and `simplified_single_layer_probe` at 0.7696 [0.7379, 0.8017]) reflect identical held-out score vectors produced by the underlying pipelines.

---

## 0. Executive Summary & Context
This report presents the final evaluation of the Representation Trajectory Analysis (RTA) framework (Protocol V3). It incorporates full union-grid nested CV for all MLP models (K6), extended-regularization linear probes on raw and dimension-reduced hidden representations (K5 & K5b), formal paired group-bootstrap comparisons, human-reviewed label audit bounds, selective prediction risk-coverage analysis, and answer-side confound investigations.

### Key Findings at a Glance:
1. **RTA Trajectory Model Performance (M2):** The 128-feature RTA MLP (`rta_128feat`), tuned over the expanded union hyperparameter grid, achieves **Dev Mean-Fold AUROC of 0.7858 ± 0.0163**, **Dev Rank-Normalized Pooled AUROC of 0.7858 [0.7701, 0.8011]** (raw pooled: 0.7685, deflation gap: -0.0172), and **Held-Out Pooled AUROC of 0.7952 [0.7662, 0.8238]\***. The 95% group-bootstrap CI strictly excludes 0.50, providing a statistically detectable discriminative signal for confabulation detection.
2. **Comparison with Hidden State Probes (K5/K5b Probes):**
   - **Unreduced Full-Dimension Hidden Probe (`m14_full_40k`, K5b):** Fitting L2-regularized logistic regression across all 40,960 concatenated hidden dimensions with extended regularization ($C=10^-4$ selected in 5/5 folds) achieves Dev Mean-Fold AUROC of **0.8102 ± 0.0193** (rank-norm pooled: **0.8102 [0.7963, 0.8239]**) and Held-Out AUROC of **0.8233 [0.7962, 0.8506]\***. On dev pooled, `rta_128feat` statistically detectably underperforms `m14_full_40k` ($\Delta = -0.0244$ [-0.0372, -0.0115]), and on held-out pooled underperforms it ($\Delta = -0.0281$ [-0.0536, -0.0028]).
   - **Leak-Free Fold-Strict PCA Probe (`m14_fold_strict_pca`, K5):** PCA(256) fitted strictly inside inner folds achieves Dev Mean-Fold AUROC of **0.8074 ± 0.0170** (rank-norm pooled: **0.8074 [0.7928, 0.8206]**) and Held-Out AUROC of **0.8165 [0.7896, 0.8439]\***. On dev pooled, `rta_128feat` statistically detectably underperforms this probe ($\Delta = -0.0216$ [-0.0342, -0.0086]); on held-out pooled, the difference is not statistically distinguishable ($\Delta = -0.0213$ [-0.0465, +0.0018]).
   - **Layer-31 Hidden Probe (`m13_layer31`, K5):** Single-layer probe on Layer 31 ($d=5,120$) achieves Dev Mean-Fold AUROC of **0.7963 ± 0.0166** (rank-norm pooled: **0.7963 [0.7812, 0.8103]**) and Held-Out AUROC of **0.8012 [0.7712, 0.8316]\***. The difference between `rta_128feat` and `m13_layer31` is not statistically distinguishable on dev pooled ($\Delta = -0.0105$ [-0.0249, +0.0038]) or held-out pooled ($\Delta = -0.0060$ [-0.0329, +0.0219]).
3. **Superiority over Final-Layer Trajectory Features (M7):** RTA 128-feat statistically detectably outperforms the final-layer trajectory MLP (`final_layer_only`, M7, trained on 4 final-layer trajectory features) by **$\Delta = +0.1088$ [+0.0899, +0.1272]** on dev pooled and **$\Delta = +0.1214$ [+0.0882, +0.1574]** on held-out pooled (M7 selected boundary configurations on the union grid: width=64, lr=0.01, and pos_weight=0.5). RTA 6-feat also statistically detectably outperforms M7 on dev pooled ($\Delta = +0.0394$ [+0.0223, +0.0565]) and held-out ($\Delta = +0.0332$ [+0.0011, +0.0644], lower confidence limit +0.0011 sitting adjacent to zero). Multi-layer trajectory signals carry substantially more discriminative information than final-layer trajectory statistics alone.
4. **Incremental Value Beyond Surface Confounds:** Combining question/answer confounds with RTA features yields a statistically detectable improvement over confounds alone: `confounds_plus_rta128` achieves a statistically detectable advantage over `all_confounds` on dev pooled ($\Delta = +0.0892$ [+0.0741, +0.1043]) and held-out pooled ($\Delta = +0.0915$ [+0.0619, +0.1186]). `confounds_plus_rta6` also achieves a statistically detectable gain ($\Delta = +0.0721$ [+0.0576, +0.0872] on dev, $\Delta = +0.0943$ [+0.0652, +0.1208] on held-out). Adding surface confounds to RTA 128-feat yields no statistically detectable improvement ($\Delta = +0.0015$ [-0.0062, +0.0095] on dev, $\Delta = -0.0051$ [-0.0213, +0.0104] on held-out), consistent with RTA 128-feat already subsuming surface confound signal. Conversely, adding confounds to RTA-6 yields a statistically detectable gain ($\Delta = +0.0538$ [+0.0375, +0.0688] on dev, $\Delta = +0.0859$ [+0.0589, +0.1171] on held-out).
5. **Negative Finding: RTA 6-feat Alone Does Not Beat All Surface Confounds:** On dev pooled, `rta_6feat` achieves 0.7164 vs `all_confounds` 0.6981 ($\Delta = +0.0183$ [-0.0034, +0.0415]), and on held-out pooled achieves 0.7070 vs 0.6986 ($\Delta = +0.0084$ [-0.0359, +0.0490]). In both cases the 95% group-bootstrap CI spans zero, indicating that the compact 6-feature trajectory representation alone does not statistically detectably outperform surface confounds.
6. **The PopQA Subgroup Disparity:** The underperformance of RTA relative to full hidden probes is concentrated on PopQA: on PopQA, `rta_128feat` exhibits a statistically detectable deficit against `m14_full_40k` on dev ($\Delta = -0.0621$ [-0.0870, -0.0371]) and held-out ($\Delta = -0.0523$ [-0.0988, -0.0072]), and against `m14_fold_strict_pca` on dev ($\Delta = -0.0535$ [-0.0786, -0.0284]) and held-out ($\Delta = -0.0468$ [-0.0883, -0.0038]). Relative to the single-layer probe `m13_layer31`, the held-out PopQA difference spans zero ($\Delta = -0.0178$ [-0.0669, +0.0315]). On TriviaQA, by contrast, RTA 128-feat is not statistically distinguishable from `m14_full_40k` on dev ($\Delta = -0.0039$ [-0.0202, +0.0124]) or held-out ($\Delta = -0.0196$ [-0.0533, +0.0139]).
7. **Answer Truncation Effect:** 35.89% of dev answers hit the 12-token cap. Truncated answers exhibit a substantially higher confabulation rate (82.64% vs 70.85%) and lower subset AUROC (0.7238 for `rta_128feat` vs 0.8044 for non-truncated). Removing truncated answers raises AUROC across all models (+0.0138 to +0.0312), associated with truncation depressing AUROC rather than artificially inflating it.
8. **Label Noise Sensitivity:** The human-reviewed audit records 84% agreement ($\kappa = 0.7440$) with the initial LLM draft. Verified incorrect rate in the confabulated stratum is 67.5% [55.0%, 79.7%], with 26.9% ambiguous instances. Under the conservative random-relabel bound (ambiguous treated as non-confabulated), `rta_128feat` AUROC drops to 0.6278 and `m14_full_40k` drops to 0.6401.
9. **Candidate Discrimination (Stage 3 6-Feature Classifier):** Within-example candidate discrimination ($T=0.8$, $N=351$, Stage 6 test fold using specifically the Stage 3 6-feature MLP classifier) is **0.4891** [0.4499, 0.5271], which is **not distinguishable from chance (0.50)**.

---

## 1. Headline Results — All Primary Models and Baselines
Table 1 reports headline models under their optimal validated protocols: K6 union-grid MLPs (M1, M2, M7, M11, M12), K5b extended-$C$ unreduced probe (`m14_full_40k`), K5 extended-$C$ probes (`m13_layer31`, `m14_fold_strict_pca`), and extended-$C$ linear baselines (M6, M8, M9, M10). Dev metrics include per-fold Mean ± Std, Rank-Normalized Pooled OOF AUROC with 95% group-bootstrap CIs, and Raw Pooled OOF AUROC.

| Model Identifier | Architecture / Features | Dev Mean ± Std (Per-Fold) | Dev Rank-Norm Pooled (95% CI) | Dev Raw Pooled (Gap vs Mean) | Dev TriviaQA | Dev PopQA | Held-Out Pooled (95% CI) | Held-Out TriviaQA | Held-Out PopQA | Notes & Model Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `raw_max_prob` | Raw Token Max Probability (1 feature) | 0.6111 ± 0.0227 | 0.6111 [0.5923, 0.6300] | 0.6112 (+0.0001) | 0.6283 | 0.6241 | 0.6250 [0.5892, 0.6588]* | 0.6484* | 0.6241* | M3 baseline; raw token signal |
| `raw_entropy` | Raw Token Entropy (1 feature) | 0.5297 ± 0.0118 | 0.5297 [0.5094, 0.5493] | 0.5298 (+0.0001) | 0.6113 | 0.5200 | 0.5276 [0.4908, 0.5650]* | 0.5922* | 0.5637* | M4 baseline; raw token signal |
| `raw_mean_logprob` | Raw Token Mean Log-Prob (1 feature) | 0.6146 ± 0.0217 | 0.6146 [0.5960, 0.6333] | 0.6148 (+0.0001) | 0.6288 | 0.6199 | 0.6234 [0.5871, 0.6582]* | 0.6492* | 0.6101* | M5 baseline; raw token signal |
| `logistic_raw3` | Logistic Regression on 3 Raw Signals | 0.6159 ± 0.0241 | 0.6159 [0.5972, 0.6348] | 0.6152 (-0.0007) | 0.6211 | 0.6240 | 0.6303 [0.5947, 0.6648]* | 0.6481* | 0.6160* | M6 baseline; LogisticRegression; Extended C grid [0.01..100], Folds 0-4 select C=0.01 (lower grid edge); modal C=0.01; *Second use of held-out set |
| `final_layer_only` | Final Layer Only MLP (4 features: prob, entropy, norm, rank at L31) | 0.6770 ± 0.0158 | 0.6770 [0.6579, 0.6957] | 0.6324 (-0.0446) | 0.6709 | 0.6498 | 0.6738 [0.6365, 0.7092]* | 0.6837* | 0.6281* | M7 baseline; MLP (Union grid, width=16/64, lr=1e-4..1e-2); *Second use of held-out set |
| `question_confounds` | Question Confounds (5 features: char len, tok len, src, pop, subj freq) | 0.6495 ± 0.0091 | 0.6495 [0.6311, 0.6671] | 0.6476 (-0.0019) | 0.5655 | 0.5906 | 0.6712 [0.6378, 0.7069]* | 0.6373* | 0.6265* | M8 baseline; LogisticRegression; Extended C grid [0.01..100], modal C=1.0; *Second use of held-out set |
| `answer_confounds` | Answer Confounds (55 features: len, cap, jaccard, 51 1st-tok) | 0.6501 ± 0.0350 | 0.6501 [0.6316, 0.6686] | 0.6472 (-0.0029) | 0.7069 | 0.4858 | 0.6380 [0.6013, 0.6761]* | 0.7013* | 0.4798* | M9 baseline; LogisticRegression; Extended C grid [0.01..100], Folds 0, 1, 2 select C=0.01 (lower grid edge); modal C=0.01; *Second use of held-out set |
| `all_confounds` | All Surface Confounds (60 features = 5 question + 55 answer) | 0.6981 ± 0.0262 | 0.6981 [0.6806, 0.7147] | 0.6976 (-0.0005) | 0.7156 | 0.5831 | 0.6986 [0.6647, 0.7334]* | 0.7295* | 0.6054* | M10 baseline; LogisticRegression; Extended C grid [0.01..100], modal C=10.0; Fold 0 selects C=100.0 (upper grid edge); *Second use of held-out set |
| `confounds_plus_rta6` | All Confounds + RTA 6-Feature MLP (66 features) | 0.7702 ± 0.0141 | 0.7702 [0.7535, 0.7860] | 0.7498 (-0.0203) | 0.7939 | 0.6799 | 0.7929 [0.7621, 0.8225]* | 0.8359* | 0.7025* | M11 composite; MLP (Union grid); *Second use of held-out set |
| `confounds_plus_rta128` | All Confounds + RTA 128-Feature MLP (188 features) | 0.7873 ± 0.0180 | 0.7873 [0.7721, 0.8024] | 0.7842 (-0.0031) | 0.8112 | 0.7071 | 0.7901 [0.7602, 0.8188]* | 0.8382* | 0.6857* | M12 composite; MLP (Union grid); *Second use of held-out set |
| `rta_6feat` | RTA 6-Feature Trajectory MLP (Width=8..64, LR=1e-5..1e-2) | 0.7164 ± 0.0127 | 0.7164 [0.6986, 0.7340] | 0.7048 (-0.0117) | 0.7214 | 0.6592 | 0.7070 [0.6736, 0.7411]* | 0.7402* | 0.6286* | M1 primary; MLP (Union grid); *Second use of held-out set |
| `rta_128feat` | RTA 128-Feature Trajectory MLP (Width=8..64, LR=1e-5..1e-2) | 0.7858 ± 0.0163 | 0.7858 [0.7701, 0.8011] | 0.7685 (-0.0172) | 0.8061 | 0.7127 | 0.7952 [0.7662, 0.8238]* | 0.8327* | 0.7087* | M2 primary; MLP (Union grid, width=32, lr=1e-4 strictly interior); *Second use of held-out set |
| `m13_layer31` | Logistic Regression on Layer 31 Hidden State (d=5,120) | 0.7963 ± 0.0166 | 0.7963 [0.7812, 0.8103] | 0.7961 (-0.0002) | 0.7908 | 0.7694 | 0.8012 [0.7712, 0.8316]* | 0.8367* | 0.7265* | M13 baseline; LogisticRegression (Extended C grid [1e-4..100], C=1e-3 strictly interior in 5/5 folds; modal C=1e-3); *Second use of held-out set |
| `m14_fold_strict_pca` | Logistic Regression on Fold-Strict PCA(256) Hidden States | 0.8074 ± 0.0170 | 0.8074 [0.7928, 0.8206] | 0.7827 (-0.0247) | 0.8096 | 0.7662 | 0.8165 [0.7896, 0.8439]* | 0.8452* | 0.7555* | M14 Variant 2 (Leak-Free PCA; Extended C grid [1e-4..100], folds select C=1e-4 / 1e-3); *Second use of held-out set |
| `m14_full_40k` | Logistic Regression on Raw 40,960 Hidden States (No PCA) | 0.8102 ± 0.0193 | 0.8102 [0.7963, 0.8239] | 0.8097 (-0.0004) | 0.8100 | 0.7748 | 0.8233 [0.7962, 0.8506]* | 0.8523* | 0.7610* | M14 Variant 1 (K5b Unreduced Full-40k; Extended C grid [1e-6..1e-3], C=1e-4 strictly interior in 5/5 folds); *Second use of held-out set |

> \***Note on Deflation of Raw Pooled OOF AUROC:** When hyperparameters (such as network width, learning rate, positive weight scale, or L2 penalty $C$) differ across outer folds, the calibration and threshold scale of model probability scores shift across folds. Pooling raw uncalibrated probabilities across folds creates threshold misalignment, which depresses raw pooled AUROC (e.g. `m14_fold_strict_pca`: 0.7827 raw vs 0.8074 mean-fold, gap = -0.0247; `final_layer_only`: 0.6324 raw vs 0.6770 mean-fold, gap = -0.0446; `rta_128feat`: 0.7685 raw vs 0.7858 mean-fold, gap = -0.0172). Per-fold rank normalization restores the fold-level ranking and aligns scores before pooling, matching the true mean fold discriminative performance.

---

## 1.5. Sensitivity Table — Previous Protocol Iterations (K2, K3, K4)
Table 1.5 presents results from earlier experimental phases (reduced hyperparameter grids and earlier linear probe configurations) as sensitivity comparisons to verify consistency across protocol evolutions.

| Model Identifier | Phase / Protocol | Dev Mean ± Std | Dev Rank-Norm Pooled (95% CI) | Dev Raw Pooled | Held-Out Pooled (95% CI) | Notes & Differences from Headline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_6feat` | K2/K3 Reduced Grid (W={16,64}, LR=[1e-4..3e-3]) | 0.7150 ± 0.0079 | 0.7150 [0.6963, 0.7321] | 0.6850 | 0.7053 [0.6710, 0.7397] | Headline uses union grid; K2/K3 selected upper LR boundary (3e-3) |
| `rta_128feat` | K2/K3 Reduced Grid (W={16,64}, LR=[1e-4..3e-3]) | 0.7836 ± 0.0186 | 0.7836 [0.7681, 0.7992] | 0.7790 | 0.7945 [0.7655, 0.8233] | Headline uses union grid; K2/K3 selected lower LR boundary (1e-4) |
| `final_layer_only` | K2/K3 Reduced Grid (W={16,64}, LR=[1e-4..3e-3]) | 0.6767 ± 0.0165 | 0.6767 [0.6569, 0.6952] | 0.6452 | 0.6690 [0.6307, 0.7048] | Headline uses union grid; K2/K3 selected upper LR boundary (3e-3) |
| `confounds_plus_rta6` | K2/K3 Reduced Grid (W={16,64}, LR=[1e-4..3e-3]) | 0.7733 ± 0.0146 | 0.7733 [0.7571, 0.7886] | 0.7669 | 0.7972 [0.7671, 0.8266] | Headline uses union grid; K2/K3 selected interior LR |
| `confounds_plus_rta128` | K2/K3 Reduced Grid (W={16,64}, LR=[1e-4..3e-3]) | 0.7854 ± 0.0201 | 0.7854 [0.7698, 0.8004] | 0.7848 | 0.7972 [0.7674, 0.8252] | Headline uses union grid; K2/K3 selected lower LR boundary (1e-4) |
| `hidden_probe_concat` | K3 Global PCA(256) Baseline | 0.7993 ± 0.0192 | 0.7993 [0.7840, 0.8133] | 0.7990 | 0.8149 [0.7882, 0.8429] | Global PCA fitted on full dataset before splitting (pre-K4 baseline) |
| `m14_full_40k` | K4 Full-40k (C in [1e-2..100]) | 0.7760 ± 0.0163 | 0.7760 [0.7604, 0.7916] | 0.7756 | 0.7880 [0.7576, 0.8178] | Selected lower boundary C=0.01 in K4; extended in K5b to C=1e-4 |
| `m14_fold_strict_pca` | K4 Fold-Strict PCA (C in [1e-2..100]) | 0.8055 ± 0.0167 | 0.8055 [0.7905, 0.8194] | 0.8052 | 0.8149 [0.7882, 0.8429] | Selected lower boundary C=0.01 in K4; extended in K5 to C in [1e-4..100] |
| `m14_full_40k` | K5 Full-40k (C in [1e-4..100]) | 0.8102 ± 0.0193 | 0.8102 [0.7963, 0.8239] | 0.8097 | 0.8233 [0.7962, 0.8506] | Selected lower boundary C=1e-4 in K5; extended in K5b down to 1e-6 |

---

## 2. Paired Hypothesis Tests & Confidence Intervals
Paired comparisons evaluate model differences directly on identical examples. Dev comparisons report both outer-fold paired differences (Mean ± Std and 95% $t$-interval across 5 outer folds, df=4) and rank-normalized pooled group-bootstrap 95% CIs ($B=2,000$, resampling connected-component `group_ids`). Held-out comparisons report group-bootstrap 95% CIs ($B=2,000$). All tests are reported across Pooled, TriviaQA, and PopQA.

| Comparison (Model A vs Model B) | Split | Subset | N | Dev Mean Fold $\Delta$ [95% t-CI] | Dev Rank-Norm $\Delta$ (95% CI) | Held-Out Model A | Held-Out Model B | Held-Out $\Delta$ (95% CI) | Status / Verdict (Held-Out) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_128feat` vs `m14_full_40k` | dev/held | pooled | 4815 | -0.0244 [-0.0442, -0.0045] | -0.0244 [-0.0372, -0.0115] | 0.7952 | 0.8233 | -0.0281 [-0.0536, -0.0028] | **statistically detectable negative disadvantage** |
| `rta_128feat` vs `m14_full_40k` | dev/held | triviaqa | 2418 | -0.0045 [-0.0352, +0.0263] | -0.0039 [-0.0202, +0.0124] | 0.8327 | 0.8523 | -0.0196 [-0.0533, +0.0139] | **not statistically distinguishable** |
| `rta_128feat` vs `m14_full_40k` | dev/held | popqa | 2397 | -0.0612 [-0.1167, -0.0057] | -0.0621 [-0.0870, -0.0371] | 0.7087 | 0.7610 | -0.0523 [-0.0988, -0.0072] | **statistically detectable negative disadvantage** |
| `rta_128feat` vs `m13_layer31` | dev/held | pooled | 4815 | -0.0105 [-0.0340, +0.0130] | -0.0105 [-0.0249, +0.0038] | 0.7952 | 0.8012 | -0.0060 [-0.0329, +0.0219] | **not statistically distinguishable** |
| `rta_128feat` vs `m13_layer31` | dev/held | triviaqa | 2418 | +0.0142 [-0.0223, +0.0507] | +0.0153 [-0.0033, +0.0335] | 0.8327 | 0.8367 | -0.0039 [-0.0414, +0.0312] | **not statistically distinguishable** |
| `rta_128feat` vs `m13_layer31` | dev/held | popqa | 2397 | -0.0556 [-0.1024, -0.0089] | -0.0567 [-0.0834, -0.0299] | 0.7087 | 0.7265 | -0.0178 [-0.0669, +0.0315] | **not statistically distinguishable** |
| `rta_128feat` vs `m14_fold_strict_pca` | dev/held | pooled | 4815 | -0.0216 [-0.0394, -0.0037] | -0.0216 [-0.0342, -0.0086] | 0.7952 | 0.8165 | -0.0213 [-0.0465, +0.0018] | **not statistically distinguishable** |
| `rta_128feat` vs `m14_fold_strict_pca` | dev/held | triviaqa | 2418 | -0.0041 [-0.0311, +0.0228] | -0.0035 [-0.0201, +0.0133] | 0.8327 | 0.8452 | -0.0125 [-0.0450, +0.0206] | **not statistically distinguishable** |
| `rta_128feat` vs `m14_fold_strict_pca` | dev/held | popqa | 2397 | -0.0522 [-0.1007, -0.0037] | -0.0535 [-0.0786, -0.0284] | 0.7087 | 0.7555 | -0.0468 [-0.0883, -0.0038] | **statistically detectable negative disadvantage** |
| `rta_128feat` vs `all_confounds` | dev/held | pooled | 4815 | +0.0877 [+0.0489, +0.1265] | +0.0877 [+0.0694, +0.1061] | 0.7952 | 0.6986 | +0.0966 [+0.0630, +0.1286] | **statistically detectable positive advantage** |
| `rta_128feat` vs `all_confounds` | dev/held | triviaqa | 2418 | +0.0896 [+0.0464, +0.1329] | +0.0905 [+0.0674, +0.1130] | 0.8327 | 0.7295 | +0.1032 [+0.0591, +0.1447] | **statistically detectable positive advantage** |
| `rta_128feat` vs `all_confounds` | dev/held | popqa | 2397 | +0.1312 [+0.0572, +0.2052] | +0.1296 [+0.0920, +0.1675] | 0.7087 | 0.6054 | +0.1033 [+0.0335, +0.1745] | **statistically detectable positive advantage** |
| `rta_128feat` vs `final_layer_only` | dev/held | pooled | 4815 | +0.1088 [+0.0879, +0.1297] | +0.1088 [+0.0899, +0.1272] | 0.7952 | 0.6738 | +0.1214 [+0.0882, +0.1574] | **statistically detectable positive advantage** |
| `rta_128feat` vs `final_layer_only` | dev/held | triviaqa | 2418 | +0.1351 [+0.0977, +0.1726] | +0.1352 [+0.1117, +0.1592] | 0.8327 | 0.6837 | +0.1490 [+0.1040, +0.1964] | **statistically detectable positive advantage** |
| `rta_128feat` vs `final_layer_only` | dev/held | popqa | 2397 | +0.0637 [-0.0161, +0.1436] | +0.0629 [+0.0336, +0.0913] | 0.7087 | 0.6281 | +0.0806 [+0.0249, +0.1404] | **statistically detectable positive advantage** |
| `rta_6feat` vs `all_confounds` | dev/held | pooled | 4815 | +0.0183 [-0.0283, +0.0649] | +0.0183 [-0.0034, +0.0415] | 0.7070 | 0.6986 | +0.0084 [-0.0359, +0.0490] | **not statistically distinguishable** |
| `rta_6feat` vs `all_confounds` | dev/held | triviaqa | 2418 | +0.0050 [-0.0428, +0.0528] | +0.0058 [-0.0228, +0.0331] | 0.7402 | 0.7295 | +0.0107 [-0.0460, +0.0669] | **not statistically distinguishable** |
| `rta_6feat` vs `all_confounds` | dev/held | popqa | 2397 | +0.0776 [+0.0211, +0.1342] | +0.0761 [+0.0325, +0.1195] | 0.6286 | 0.6054 | +0.0232 [-0.0578, +0.1061] | **not statistically distinguishable** |
| `rta_6feat` vs `final_layer_only` | dev/held | pooled | 4815 | +0.0394 [+0.0219, +0.0568] | +0.0394 [+0.0223, +0.0565] | 0.7070 | 0.6738 | +0.0332 [+0.0011, +0.0644] | **statistically detectable positive advantage** |
| `rta_6feat` vs `final_layer_only` | dev/held | triviaqa | 2418 | +0.0505 [+0.0123, +0.0888] | +0.0505 [+0.0296, +0.0722] | 0.7402 | 0.6837 | +0.0565 [+0.0172, +0.0957] | **statistically detectable positive advantage** |
| `rta_6feat` vs `final_layer_only` | dev/held | popqa | 2397 | +0.0102 [-0.0316, +0.0520] | +0.0094 [-0.0246, +0.0439] | 0.6286 | 0.6281 | +0.0005 [-0.0566, +0.0589] | **not statistically distinguishable** |
| `rta_128feat` vs `rta_6feat` | dev/held | pooled | 4815 | +0.0694 [+0.0418, +0.0970] | +0.0694 [+0.0540, +0.0856] | 0.7952 | 0.7070 | +0.0882 [+0.0575, +0.1168] | **statistically detectable positive advantage** |
| `rta_128feat` vs `rta_6feat` | dev/held | triviaqa | 2418 | +0.0846 [+0.0673, +0.1019] | +0.0847 [+0.0648, +0.1043] | 0.8327 | 0.7402 | +0.0925 [+0.0543, +0.1296] | **statistically detectable positive advantage** |
| `rta_128feat` vs `rta_6feat` | dev/held | popqa | 2397 | +0.0536 [-0.0048, +0.1119] | +0.0535 [+0.0235, +0.0826] | 0.7087 | 0.6286 | +0.0801 [+0.0257, +0.1370] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev/held | pooled | 4815 | +0.0721 [+0.0538, +0.0904] | +0.0721 [+0.0576, +0.0872] | 0.7929 | 0.6986 | +0.0943 [+0.0652, +0.1208] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev/held | triviaqa | 2418 | +0.0785 [+0.0583, +0.0987] | +0.0783 [+0.0606, +0.0975] | 0.8359 | 0.7295 | +0.1063 [+0.0723, +0.1411] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `all_confounds` | dev/held | popqa | 2397 | +0.0973 [+0.0716, +0.1230] | +0.0968 [+0.0654, +0.1305] | 0.7025 | 0.6054 | +0.0971 [+0.0321, +0.1630] | **statistically detectable positive advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev/held | pooled | 4815 | +0.0892 [+0.0570, +0.1215] | +0.0892 [+0.0741, +0.1043] | 0.7901 | 0.6986 | +0.0915 [+0.0619, +0.1186] | **statistically detectable positive advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev/held | triviaqa | 2418 | +0.0952 [+0.0577, +0.1326] | +0.0956 [+0.0762, +0.1148] | 0.8382 | 0.7295 | +0.1087 [+0.0720, +0.1447] | **statistically detectable positive advantage** |
| `confounds_plus_rta128` vs `all_confounds` | dev/held | popqa | 2397 | +0.1248 [+0.0590, +0.1905] | +0.1241 [+0.0914, +0.1581] | 0.6857 | 0.6054 | +0.0803 [+0.0157, +0.1487] | **statistically detectable positive advantage** |
| `confounds_plus_rta128` vs `rta_128feat` | dev/held | pooled | 4815 | +0.0015 [-0.0080, +0.0111] | +0.0015 [-0.0062, +0.0095] | 0.7901 | 0.7952 | -0.0051 [-0.0213, +0.0104] | **not statistically distinguishable** |
| `confounds_plus_rta128` vs `rta_128feat` | dev/held | triviaqa | 2418 | +0.0055 [-0.0070, +0.0181] | +0.0051 [-0.0032, +0.0135] | 0.8382 | 0.8327 | +0.0055 [-0.0144, +0.0249] | **not statistically distinguishable** |
| `confounds_plus_rta128` vs `rta_128feat` | dev/held | popqa | 2397 | -0.0064 [-0.0267, +0.0139] | -0.0056 [-0.0231, +0.0113] | 0.6857 | 0.7087 | -0.0230 [-0.0511, +0.0049] | **not statistically distinguishable** |
| `confounds_plus_rta6` vs `rta_6feat` | dev/held | pooled | 4815 | +0.0538 [+0.0215, +0.0860] | +0.0538 [+0.0375, +0.0688] | 0.7929 | 0.7070 | +0.0859 [+0.0589, +0.1171] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `rta_6feat` | dev/held | triviaqa | 2418 | +0.0735 [+0.0314, +0.1156] | +0.0725 [+0.0526, +0.0926] | 0.8359 | 0.7402 | +0.0957 [+0.0581, +0.1332] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `rta_6feat` | dev/held | popqa | 2397 | +0.0197 [-0.0179, +0.0573] | +0.0207 [-0.0116, +0.0523] | 0.7025 | 0.6286 | +0.0739 [+0.0249, +0.1260] | **statistically detectable positive advantage** |
| `first_diff_124` vs `raw_128` | dev | pooled | 4815 | N/A | -0.0145 [-0.0237, -0.0053] | N/A | N/A | N/A | **statistically detectable negative disadvantage** |

---

## 3. Hyperparameter Selection & Grid Edge Verification
### MLP Models (K6 Union-Grid Nested Cross-Validation)
The K6 union grid evaluated 112 total configurations: `WIDTHS = [8, 16, 32, 64]`, `LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]`, and `POS_WEIGHT_SCALES = [0.5, 1.0, 2.0, 3.0]`. Table 3.1 details the inner-CV selected parameters per outer fold and for the held-out refit model:

| Model Identifier | Outer Fold 0 | Outer Fold 1 | Outer Fold 2 | Outer Fold 3 | Outer Fold 4 | Held-Out Refit Model | Edge Status & Analysis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_6feat` | w=32, lr=0.003, pw=2.0 | w=8, lr=0.01, pw=1.0 (EDGE) | w=16, lr=0.01, pw=1.0 (EDGE) | w=32, lr=0.003, pw=2.0 | w=16, lr=0.003, pw=1.0 | w=32, lr=0.003, pw=3.0 (EDGE) | Hits grid edges: Fold 1 width=8 (min) & lr=0.01 (max); Fold 2 lr=0.01 (max); Held-out pos_weight=3.0 (max). |
| `rta_128feat` | w=32, lr=0.0001, pw=2.0 | w=32, lr=0.0001, pw=1.0 | w=32, lr=0.0001, pw=0.5 (EDGE) | w=32, lr=0.0001, pw=2.0 | w=32, lr=0.0001, pw=2.0 | w=32, lr=0.0001, pw=2.0 | Fold 2 hits pos_weight=0.5 (min); all other folds and held-out refit strictly interior (w=32, lr=1e-4, pw=2.0). |
| `final_layer_only` | w=64, lr=0.003, pw=3.0 (EDGE) | w=64, lr=0.001, pw=1.0 (EDGE) | w=16, lr=0.01, pw=0.5 (EDGE) | w=16, lr=0.01, pw=0.5 (EDGE) | w=16, lr=0.01, pw=0.5 (EDGE) | w=16, lr=0.01, pw=0.5 (EDGE) | Hits grid edges: Folds 0 & 1 width=64 (max); Folds 2, 3, 4 lr=0.01 (max) & pw=0.5 (min); Held-out lr=0.01 & pw=0.5. |
| `confounds_plus_rta6` | w=64, lr=0.0003, pw=3.0 (EDGE) | w=64, lr=0.0003, pw=1.0 (EDGE) | w=64, lr=0.0003, pw=1.0 (EDGE) | w=64, lr=0.0003, pw=3.0 (EDGE) | w=64, lr=0.0003, pw=3.0 (EDGE) | w=64, lr=0.0003, pw=3.0 (EDGE) | Hits grid edges: Folds 0-4 width=64 (max); Folds 0, 3, 4 pos_weight=3.0 (max); Held-out width=64 & pw=3.0. |
| `confounds_plus_rta128` | w=64, lr=3e-05, pw=2.0 (EDGE) | w=32, lr=3e-05, pw=3.0 (EDGE) | w=16, lr=0.0001, pw=2.0 | w=16, lr=0.0001, pw=2.0 | w=16, lr=0.0001, pw=3.0 (EDGE) | w=32, lr=3e-05, pw=3.0 (EDGE) | Fold 0 hits width=64 (max); Folds 1 & 4 hit pos_weight=3.0 (max); Held-out hits pw=3.0; interior for LR (3e-5 to 1e-4). |

**Key MLP Grid Findings & Edge Analysis:**
- **Models That Hit Grid Edges:** Four MLP models hit boundary hyperparameters on the union grid: M1 (`rta_6feat`), M7 (`final_layer_only`), M11 (`confounds_plus_rta6`), and M12 (`confounds_plus_rta128`). Specifically: M1 hits boundary configurations in Fold 1 (`width=8, lr=0.01`), Fold 2 (`lr=0.01`), and Held-Out (`pos_weight=3.0`); M7 hits boundary configurations in Folds 0 & 1 (`width=64`), Folds 2, 3, 4 (`lr=0.01, pos_weight=0.5`), and Held-Out (`lr=0.01, pos_weight=0.5`); M11 hits `width=64` across all 5 folds, `pos_weight=3.0` in Folds 0, 3, 4, and both in Held-Out; M12 hits `width=64` in Fold 0, and `pos_weight=3.0` in Folds 1, 4, and Held-Out.
- **Headline Model `rta_128feat` (M2):** In all 5 outer folds (100%), the model selects `width = 32` (interior to [8, 64]) and `lr = 1e-4` (strictly interior to [1e-5, 1e-2]). Positive weight scale is interior (2.0 or 1.0) in 4 of 5 folds, with Fold 2 selecting 0.5 (lower boundary). The final refit model evaluated on the held-out set selected `width = 32, lr = 1e-4, pos_weight = 2.0`, which sits **strictly in the interior across all three hyperparameter dimensions**.
- **Low-Dimensional Models (`rta_6feat`, `final_layer_only`):** Settle on higher learning rates (`lr = 0.003` or `0.01`) and lower positive weight scale (`0.5`).
- **Composite Models (`confounds_plus_rta6`, `confounds_plus_rta128`):** Select larger widths (`width = 64`) to accommodate the expanded 66- and 188-feature spaces, with interior learning rates (`3e-5` to `3e-4`).

### Linear Probes Regularization Tuning (K5 & K5b Probes)
| Model Identifier | Representation (Dimension) | Extended Regularization Grid ($C$) | Selected $C$ Across Outer Folds | Held-Out Refit $C$ | Edge Status & Convergence Warnings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `m14_full_40k (K5b)` | Raw Hidden States ($d=40,960$) | `[1e-6, 1e-5, 1e-4, 1e-3]` | Folds 0-4: $C=10^{-4}$ | $C=10^{-4}$ | Strictly interior to $[10^{-6}, 10^{-3}]$; zero grid edges; 0 ConvergenceWarnings |
| `m13_layer31 (K5)` | Layer 31 Hidden State ($d=5,120$) | `[1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]` | Folds 0-4: $C=10^{-3}$ | $C=10^{-3}$ | Strictly interior; modal $C=10^{-3}$; 0 ConvergenceWarnings |
| `m14_fold_strict_pca (K5)` | Fold-Strict PCA ($d=256$) | `[1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]` | Folds 1, 2, 3: $C=10^{-4}$; Folds 0, 4: $C=10^{-3}$ | $C=10^{-4}$ | Folds 1-3 sit at lower boundary ($10^{-4}$); Folds 0 & 4 interior; 0 ConvergenceWarnings |
| `logistic_raw3 (M6)` | 3 Raw Signals ($d=3$) | `[0.01, 0.1, 1, 10, 100]` | Folds 0-4: $C=0.01$ | $C=0.01$ | Folds 0-4 sit at lower boundary ($0.01$); modal $C=0.01$; 0 ConvergenceWarnings |
| `question_confounds (M8)` | Question Confounds ($d=5$) | `[0.01, 0.1, 1, 10, 100]` | Folds 0, 3, 4: $C=1.0$; Fold 1: $C=0.1$; Fold 2: $C=10.0$ | $C=1.0$ | Strictly interior ($0.1$ to $10.0$); modal $C=1.0$; 0 ConvergenceWarnings |
| `answer_confounds (M9)` | Answer Confounds ($d=55$) | `[0.01, 0.1, 1, 10, 100]` | Folds 0, 1, 2: $C=0.01$; Fold 3: $C=10.0$; Fold 4: $C=1.0$ | $C=0.01$ | Folds 0, 1, 2 sit at lower boundary ($0.01$); modal $C=0.01$; 0 ConvergenceWarnings |
| `all_confounds (M10)` | All Surface Confounds ($d=60$) | `[0.01, 0.1, 1, 10, 100]` | Fold 0: $C=100.0$; Folds 1, 2, 4: $C=10.0$; Fold 3: $C=1.0$ | $C=10.0$ | Fold 0 sits at upper boundary ($C=100.0$); modal $C=10.0$ is interior; 0 ConvergenceWarnings |

---

## 4. Part 3: Selective Prediction & Abstention Analysis (Held-Out Set N=1,185)
Evaluates risk-coverage trade-off using trapezoidal Area Under the Risk-Coverage Curve (AURC), where confidence is monotonic risk score. Accuracies across coverage levels computed with group-bootstrap 95% CIs ($B=2,000$):

| Model Identifier | AURC (95% CI) | Acc@100% Coverage | Acc@80% Coverage | Acc@60% Coverage | Acc@40% Coverage | Acc@20% Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_128feat` | 0.5121 [0.4745, 0.5533] | 27.2% [24.6%, 29.8%] | 32.3% [29.2%, 35.5%] | 39.4% [35.6%, 43.1%] | 48.3% [43.8%, 53.2%] | 66.2% [59.3%, 72.5%] |
| `rta_6feat` | 0.5748 [0.5362, 0.6158] | 27.2% [24.6%, 29.8%] | 31.0% [27.9%, 34.0%] | 35.3% [31.8%, 39.2%] | 40.9% [36.4%, 45.6%] | 53.2% [46.9%, 59.8%] |
| `final_layer_only` | 0.5841 [0.5474, 0.6256] | 27.2% [24.6%, 29.8%] | 29.9% [26.8%, 32.7%] | 33.3% [29.8%, 37.0%] | 40.5% [35.7%, 45.1%] | 51.9% [45.1%, 58.4%] |
| `confounds_plus_rta6` | 0.5115 [0.4720, 0.5514] | 27.2% [24.6%, 29.8%] | 32.3% [29.3%, 35.5%] | 39.2% [35.3%, 42.9%] | 48.7% [43.6%, 53.8%] | 65.0% [58.5%, 71.3%] |
| `confounds_plus_rta128` | 0.5114 [0.4732, 0.5520] | 27.2% [24.6%, 29.8%] | 32.4% [29.2%, 35.5%] | 39.4% [35.4%, 43.0%] | 48.5% [43.5%, 53.0%] | 62.4% [55.5%, 68.4%] |
| `m14_full_40k` | 0.4946 [0.4564, 0.5336] | 27.2% [24.6%, 29.8%] | 32.7% [29.6%, 35.9%] | 40.4% [36.5%, 44.4%] | 50.4% [45.4%, 55.7%] | 70.0% [62.9%, 76.1%] |
| `m14_fold_strict_pca` | 0.4980 [0.4589, 0.5368] | 27.2% [24.6%, 29.8%] | 32.8% [29.8%, 36.0%] | 40.5% [36.5%, 44.3%] | 51.1% [46.0%, 55.7%] | 66.7% [59.9%, 73.4%] |
| `m13_layer31` | 0.5052 [0.4673, 0.5448] | 27.2% [24.6%, 29.8%] | 32.3% [29.2%, 35.4%] | 39.0% [34.9%, 42.9%] | 49.6% [44.5%, 54.3%] | 67.9% [59.9%, 73.6%] |
| `all_confounds` | 0.5800 [0.5409, 0.6206] | 27.2% [24.6%, 29.8%] | 30.5% [27.4%, 33.4%] | 34.9% [31.2%, 38.5%] | 43.2% [37.8%, 47.6%] | 54.4% [48.1%, 61.2%] |
| `raw_max_prob` | 0.6566 [0.6206, 0.6936] | 27.2% [24.6%, 29.8%] | 30.2% [27.1%, 32.9%] | 33.2% [29.5%, 36.7%] | 37.3% [32.6%, 41.5%] | 36.7% [31.1%, 43.0%] |
| `random_baseline` | 0.7131 [0.6780, 0.7482] | 27.2% [24.6%, 29.8%] | 28.0% [25.1%, 30.9%] | 28.3% [24.7%, 31.7%] | 28.5% [24.1%, 32.5%] | 28.3% [22.4%, 33.6%] |

### Paired Delta-AURC Advantages (Baseline AURC − Model AURC)
> Positive $\Delta$ indicates that the model achieves lower risk (superior abstention) than the baseline.

| Comparison | $\Delta$ AURC | 95% CI | Verdict / Status |
| :--- | :--- | :--- | :--- |
| `rta_128feat` vs `raw_max_prob` | +0.14457 | [+0.11538, +0.17331] | **statistically detectable positive advantage** |
| `rta_128feat` vs `all_confounds` | +0.06797 | [+0.04707, +0.09185] | **statistically detectable positive advantage** |
| `rta_128feat` vs `m14_fold_strict_pca` | -0.01408 | [-0.03093, +0.00200] | **not statistically distinguishable** |
| `rta_128feat` vs `m14_full_40k` | -0.01746 | [-0.03471, +0.00005] | **not statistically distinguishable** |
| `rta_6feat` vs `raw_max_prob` | +0.08183 | [+0.05402, +0.10851] | **statistically detectable positive advantage** |
| `rta_6feat` vs `all_confounds` | +0.00523 | [-0.02138, +0.03268] | **not statistically distinguishable** |
| `confounds_plus_rta128` vs `all_confounds` | +0.06866 | [+0.05034, +0.08823] | **statistically detectable positive advantage** |
| `confounds_plus_rta6` vs `all_confounds` | +0.06857 | [+0.05068, +0.08915] | **statistically detectable positive advantage** |
| `m14_full_40k` vs `raw_max_prob` | +0.16203 | [+0.13336, +0.19250] | **statistically detectable positive advantage** |
| `m14_fold_strict_pca` vs `raw_max_prob` | +0.15864 | [+0.12941, +0.18852] | **statistically detectable positive advantage** |

> **Abstention Finding vs Probes:** `rta_128feat` achieves an AURC of **0.5121** [0.4745, 0.5533]. It does not statistically detectably outperform the unreduced hidden probe `m14_full_40k` (AURC 0.4946; $\Delta\text{AURC} = -0.01746$ [-0.03471, +0.00005]) or the fold-strict PCA probe `m14_fold_strict_pca` (AURC 0.4980; $\Delta\text{AURC} = -0.01408$ [-0.03093, +0.00200]). While RTA 128-feat provides a statistically detectable abstention advantage over surface confounds ($\Delta\text{AURC} = +0.06797$ [+0.04707, +0.09185]), the marginal confidence intervals for accuracy at 20% coverage overlap (66.2% [59.3%, 72.5%] for RTA vs 54.4% [48.1%, 61.2%] for `all_confounds`), so accuracy at the isolated 20% slice alone is not resolved by marginal CIs.

---

## 4.5. Popularity Tercile Breakdown (PopQA, Dev OOF)
Evaluates model discrimination across PopQA popularity terciles (Low $N=798$, Mid $N=801$, High $N=798$) defined by Wikipedia monthly pageview percentiles [230.9, 1377.2] using **per-fold rank-normalized dev OOF scores** (95% group-bootstrap CIs, $B=2,000$):

| Model Identifier | PopQA Low AUROC (95% CI) | PopQA Mid AUROC (95% CI) | PopQA High AUROC (95% CI) |
| :--- | :--- | :--- | :--- |
| `rta_128feat` | 0.6666 [0.6106, 0.7182] | 0.6846 [0.6277, 0.7410] | 0.7343 [0.6920, 0.7739] |
| `rta_6feat` | 0.6084 [0.5530, 0.6675] | 0.6552 [0.5969, 0.7145] | 0.6785 [0.6275, 0.7275] |
| `confounds_plus_rta128` | 0.6845 [0.6322, 0.7353] | 0.6813 [0.6261, 0.7376] | 0.7161 [0.6717, 0.7569] |
| `confounds_plus_rta6` | 0.6359 [0.5811, 0.6919] | 0.6646 [0.6056, 0.7270] | 0.6846 [0.6388, 0.7257] |
| `all_confounds` | 0.5091 [0.4510, 0.5697] | 0.5275 [0.4724, 0.5876] | 0.5438 [0.4979, 0.5913] |
| `m13_layer31` | 0.7513 [0.7001, 0.7980] | 0.7485 [0.6989, 0.8009] | 0.7780 [0.7385, 0.8155] |
| `m14_k3_baseline` | 0.7126 [0.6555, 0.7661] | 0.7445 [0.6897, 0.7989] | 0.7831 [0.7451, 0.8201] |
| `m14_full_40k` | 0.7371 [0.6807, 0.7897] | 0.7625 [0.7130, 0.8156] | 0.7897 [0.7520, 0.8273] |
| `m14_fold_strict_pca` | 0.7079 [0.6522, 0.7584] | 0.7513 [0.6962, 0.8074] | 0.7884 [0.7537, 0.8242] |

**Extended Tercile Interpretation:** Entity frequency directly shapes both pre-training exposure and surface text statistics. In the low-popularity tercile, surface confounds collapse to chance (AUROC **0.5091** [0.4510, 0.5697]). The compact 6-feature trajectory representation (`rta_6feat`) exhibits degraded, near-chance discriminative performance in this low-popularity subset (**0.6084** [0.5530, 0.6675] on the union grid, and under the K2 reduced grid was **0.5638** [0.5017, 0.6240], where the lower confidence limit touches chance 0.50). In contrast, full internal representations (`m14_full_40k` at **0.7371** [0.6807, 0.7897], `m13_layer31` at **0.7513** [0.7001, 0.7980]) and the 128-feature trajectory model (`rta_128feat` at **0.6666** [0.6106, 0.7182]) retain substantial discriminative signal. This indicates that internal representations and per-layer trajectories retain discriminative signal for rare or long-tail entities where superficial entity cues and frequency distributions fail.

---

## 5. Part 4: Answer-Side Confounds & Truncation Analysis
Truncation cutoff: `n_answer_tokens >= 12` (Token Cap = 12). Scores are evaluated with **per-fold rank normalization** to maintain consistency with Table 1 headline metrics.

- **Full Dataset Truncation:** 2151 / 6000 examples (35.85%) hit the token cap.
- **Dev Set Truncation:** 1728 / 4,815 examples (35.89%) hit the token cap.
- **Class Disparity:** Truncated examples have an **82.64%** confabulation rate vs **70.85%** for non-truncated examples.

### Impact on Model AUROC When Excluding Truncated Answers
| Model Identifier | Architecture / Description | All Dev Baseline AUROC (Rank-Norm) | Non-Truncated AUROC ($n < 12$) | $\Delta$ AUROC | Truncated Subset Alone AUROC ($n \ge 12$) | Drop 93 Recomputed Lenient Flags AUROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_128feat` | M2: 128-Feature RTA Trajectory MLP (K6 Union Grid) | 0.7858 [0.7701, 0.8011] | 0.8044 [0.7861, 0.8221] (Delta: +0.0186 [+0.0091, +0.0276]) | +0.0186 | 0.7238 [0.6920, 0.7554] | 0.7897 [0.7741, 0.8052] (Delta: +0.0039 [+0.0023, +0.0056]) |
| `rta_6feat` | M1: 6-Feature RTA Trajectory MLP (K6 Union Grid) | 0.7164 [0.6986, 0.7340] | 0.7387 [0.7177, 0.7593] (Delta: +0.0223 [+0.0115, +0.0328]) | +0.0223 | 0.6885 [0.6556, 0.7214] | 0.7186 [0.7008, 0.7361] (Delta: +0.0022 [+0.0007, +0.0038]) |
| `final_layer_only` | M7: Final-Layer Trajectory MLP (K6 Union Grid) | 0.6770 [0.6579, 0.6957] | 0.7082 [0.6857, 0.7286] (Delta: +0.0312 [+0.0202, +0.0417]) | +0.0312 | 0.6571 [0.6238, 0.6929] | 0.6795 [0.6601, 0.6978] (Delta: +0.0025 [+0.0009, +0.0042]) |
| `confounds_plus_rta6` | M11: Confounds + RTA 6-feat MLP (K6 Union Grid) | 0.7702 [0.7535, 0.7860] | 0.7962 [0.7776, 0.8147] (Delta: +0.0261 [+0.0163, +0.0361]) | +0.0261 | 0.6836 [0.6502, 0.7157] | 0.7734 [0.7563, 0.7891] (Delta: +0.0033 [+0.0019, +0.0048]) |
| `confounds_plus_rta128` | M12: Confounds + RTA 128-feat MLP (K6 Union Grid) | 0.7873 [0.7721, 0.8024] | 0.8055 [0.7878, 0.8231] (Delta: +0.0182 [+0.0089, +0.0276]) | +0.0182 | 0.7210 [0.6899, 0.7523] | 0.7916 [0.7766, 0.8068] (Delta: +0.0043 [+0.0027, +0.0060]) |
| `m14_full_40k` | M14 Full-40k Concatenated Hidden Probe (K5b Extended-C) | 0.8102 [0.7963, 0.8239] | 0.8240 [0.8072, 0.8401] (Delta: +0.0138 [+0.0040, +0.0233]) | +0.0138 | 0.7535 [0.7235, 0.7839] | 0.8134 [0.7996, 0.8269] (Delta: +0.0033 [+0.0018, +0.0048]) |
| `m14_fold_strict_pca` | M14 Fold-Strict PCA(256) Hidden Probe (K5 Extended-C) | 0.8074 [0.7928, 0.8206] | 0.8254 [0.8086, 0.8406] (Delta: +0.0180 [+0.0085, +0.0271]) | +0.0180 | 0.7416 [0.7110, 0.7716] | 0.8107 [0.7957, 0.8241] (Delta: +0.0033 [+0.0018, +0.0050]) |
| `m13_layer31` | M13 Layer-31 Hidden Probe (K5 Extended-C) | 0.7963 [0.7812, 0.8103] | 0.8103 [0.7925, 0.8272] (Delta: +0.0141 [+0.0047, +0.0235]) | +0.0141 | 0.7409 [0.7102, 0.7711] | 0.8000 [0.7848, 0.8144] (Delta: +0.0037 [+0.0021, +0.0054]) |
| `all_confounds` | M10: All Surface Confounds Baseline (Extended-C) | 0.6981 [0.6806, 0.7147] | 0.7229 [0.7021, 0.7424] (Delta: +0.0248 [+0.0119, +0.0383]) | +0.0248 | 0.5764 [0.5411, 0.6121] | 0.7014 [0.6837, 0.7182] (Delta: +0.0033 [+0.0019, +0.0048]) |
| `m14_k3_baseline` | M14 K3 Baseline (Global PCA-256) | 0.7993 [0.7840, 0.8133] | 0.8191 [0.8019, 0.8349] (Delta: +0.0198 [+0.0100, +0.0296]) | +0.0198 | 0.7274 [0.6950, 0.7574] | 0.8027 [0.7877, 0.8169] (Delta: +0.0034 [+0.0018, +0.0051]) |

> **Truncation Finding:** Removing truncated answers raises AUROC across all models (e.g. `rta_128feat`: 0.7858 $\rightarrow$ 0.8044, $\Delta = +0.0186$; `rta_6feat`: 0.7164 $\rightarrow$ 0.7387, $\Delta = +0.0223$; `m14_full_40k`: 0.8102 $\rightarrow$ 0.8240, $\Delta = +0.0138$; `all_confounds`: 0.6981 $\rightarrow$ 0.7229, $\Delta = +0.0248$). Because truncated answers have a higher confabulation rate (82.64% vs 70.85%) and substantially lower subset AUROC (0.7238 for `rta_128feat`, 0.6885 for `rta_6feat`, and 0.5764 for `all_confounds`), **truncation depresses overall AUROC** rather than inflating it.

---

## 6. Label Audit Integration & Random-Relabel Sensitivity Bounds
**Audit Status:** LLM-drafted and human-reviewed label audit sheet - Protocol V3  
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
> **Interpretation of Sensitivity Bounds:**
> - **Strict Bound:** Ambiguous instances ($26.9\%$ of audited confabulations) remain confabulated ($y=1$). Only the $5.6\%$ verified correct instances flip to $y=0$. Evaluates discrimination under strict labeling.
> - **Conservative Bound:** Ambiguous instances are treated as non-confabulated (acceptable paraphrases / correct: $y=0$). Only verified incorrect instances remain $y=1$. Evaluates lower-bound discrimination under lenient interpretation.
> - **Drop-Ambiguous Bound:** Ambiguous instances are excluded entirely, evaluating discrimination strictly on cleanly verifiable cases.

| Model Identifier | Architecture / Description | Original Rank-Norm AUROC | Strict Bound (Ambiguous=1) | Conservative Bound (Ambiguous=0) | Drop-Ambiguous Bound |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rta_128feat` | M2: 128-Feature RTA Trajectory MLP (K6 Union Grid) | 0.7858 | 0.7369 [0.6976, 0.7752] | 0.6278 [0.5831, 0.6610] | 0.7327 [0.6876, 0.7719] |
| `rta_6feat` | M1: 6-Feature RTA Trajectory MLP (K6 Union Grid) | 0.7164 | 0.6793 [0.6477, 0.7096] | 0.5970 [0.5575, 0.6247] | 0.6763 [0.6391, 0.7040] |
| `final_layer_only` | M7: Final-Layer Trajectory MLP (K6 Union Grid) | 0.6770 | 0.6470 [0.6201, 0.6734] | 0.5795 [0.5492, 0.6020] | 0.6445 [0.6174, 0.6682] |
| `confounds_plus_rta6` | M11: Confounds + RTA 6-feat MLP (K6 Union Grid) | 0.7702 | 0.7243 [0.6882, 0.7623] | 0.6214 [0.5747, 0.6596] | 0.7207 [0.6817, 0.7585] |
| `confounds_plus_rta128` | M12: Confounds + RTA 128-feat MLP (K6 Union Grid) | 0.7873 | 0.7383 [0.7021, 0.7771] | 0.6287 [0.5824, 0.6641] | 0.7343 [0.6916, 0.7735] |
| `m14_full_40k` | M14 Full-40k Concatenated Hidden Probe (K5b Extended-C) | 0.8102 | 0.7572 [0.7180, 0.7969] | 0.6401 [0.5962, 0.6799] | 0.7533 [0.7068, 0.7947] |
| `m14_fold_strict_pca` | M14 Fold-Strict PCA(256) Hidden Probe (K5 Extended-C) | 0.8074 | 0.7549 [0.7164, 0.7944] | 0.6386 [0.5961, 0.6786] | 0.7508 [0.7068, 0.7927] |
| `m13_layer31` | M13 Layer-31 Hidden Probe (K5 Extended-C) | 0.7963 | 0.7461 [0.7097, 0.7852] | 0.6333 [0.5924, 0.6714] | 0.7421 [0.6994, 0.7831] |
| `all_confounds` | M10: All Surface Confounds Baseline (Extended-C) | 0.6981 | 0.6639 [0.6350, 0.6917] | 0.5894 [0.5567, 0.6157] | 0.6616 [0.6346, 0.6902] |
| `m14_k3_baseline` | M14 K3 Baseline (Global PCA-256) | 0.7993 | 0.7484 [0.7100, 0.7865] | 0.6349 [0.5929, 0.6746] | 0.7443 [0.7004, 0.7847] |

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
**Model Architecture & Normalization Attribution:** All ablation settings, layer block permutation importances, and signal type permutation importances in this section were evaluated on the **K2 reduced-grid model architecture** (`rta_128feat`, `width=16`, `lr=0.001`, `pos_weight=1.0`) across 5 outer folds with 3 seeds per fold. Ablation and permutation metrics report **mean across outer folds** using raw fold scores. The Sequence Test evaluates the 124-feature first-difference MLP against the 128-feature per-layer MLP (both under the K2 reduced-grid architecture) using **per-fold rank-normalized pooled OOF AUROCs** with 95% group-bootstrap CIs ($B=2,000$).

**Baseline Mean AUROC across outer folds (K2 Reduced-Grid Model):** 0.7804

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
Evaluates the 124-feature first-difference MLP model against the 128-feature per-layer MLP model (both evaluated under the K2 architecture across 5 outer folds with 3 seeds) with per-fold rank-normalized pooled AUROCs:
- Raw 128-Feature Model Dev AUROC: **0.7790** [0.7627, 0.7942]
- First-Difference 124-Feature Model Dev AUROC: **0.7645** [0.7479, 0.7803]
- **Paired Bootstrap Difference (Diff − Raw):** **-0.0145 [-0.0237, -0.0053]** (statistically detectable disadvantage, group-bootstrap $B=2,000$ resampling connected-component `group_ids`).
- **Conclusion:** Trajectory first-differences carry strictly less discriminative signal than raw per-layer activation statistics; static per-layer activation values capture the dominant signal directly.

---

## 9. Platform Verification, Environment & Runtime Audit
### Experimental Pipeline Execution Times
Table 9.1 documents measured execution runtimes extracted directly from Kaggle execution logs across all experimental phases:

| Notebook / Pipeline Stage | Primary Target / Output | Platform / Hardware | Measured Session Duration | Total Nested CV Fits Executed |
| :--- | :--- | :--- | :--- | :--- |
| **K1: Hidden States Extraction** | Extract 32-layer hidden states ($d=40,960$) | Kaggle GPU (T4 x2) | **456.4 s** (~7.6 min) | N/A (Feature extraction) |
| **K2a: MLP Part 1** | M1 (`rta_6feat`) and M2 (`rta_128feat`) only | Kaggle CPU (4 vCPU) | **3,127.0 s** (~52.1 min) | 756 fits ($2 \times 378$) |
| **K2b: MLP Part 2** | M7 (`final_layer_only`), M11 (`confounds_plus_rta6`), M12 (`confounds_plus_rta128`) + Baselines | Kaggle CPU (4 vCPU) | **5,288.5 s** (~88.1 min) | 1,254 fits ($3 \times 378 = 1,134$ MLP fits + 120 baseline fits) |
| **K3: Baselines & Analysis** | M3–M6, M8–M10, M13, M14 baseline, Parts 5 & 6 | Kaggle CPU (4 vCPU) | **3,462.0 s** (~57.7 min) | 120 fits (linear baselines) |
| **K4: M14 Rerun** | K4 `m14_full_40k` and `m14_fold_strict_pca` | Kaggle CPU (4 vCPU) | **4,680.2 s** (~78.0 min, ~870 s / outer fold) | 160 dev fits + 2 held-out refits = 162 fits |
| **K5: Probes Extended C** | Extended $C \in [1e-4..100]$ for M13, M14-PCA, M14-full | Kaggle CPU (4 vCPU) | **7,382.4 s** (~123.0 min = ~2.05 hr) | 224 fits |
| **K5b: Full-40k Extended C** | Extended $C \in [1e-6..1e-3]$ for `m14_full_40k` | Kaggle CPU (4 vCPU) | **1,112.3 s** (~18.5 min) | 65 fits |
| **K6 Part 1 (k6a): Union MLPs** | Union grid (112 configs) for M1, M2, M7 | Kaggle CPU (4 vCPU) | **11,144.6 s** (~185.7 min = ~3.1 hr) | 3,378 fits (M2 & M7: $2 \times 1,686 = 3,372$ fits; M1 fast-forward outer refit: 6 fits) |
| **K6 Part 2 (k6b): Union MLPs** | Union grid (112 configs) for M11, M12 | Kaggle CPU (4 vCPU) | **12,589.7 s** (~209.8 min = ~3.5 hr) | 3,372 fits ($2 \times 1,686$) |

### Fit Count Formulas & Verification
- **K4 Nested CV Fit Formula (160 fits):** $\text{Dev fits} = 2\text{ models} \times 5\text{ outer folds} \times (3\text{ inner folds} \times 5\text{ C values} + 1\text{ outer refit}) = 2 \times 5 \times (15 + 1) = 160\text{ fits}$ (plus 2 held-out refits on full dev set = 162 total fits).
- **K2 Nested CV Fit Formula (378 fits per MLP model):** $\text{Fits}_{\text{MLP}} = (24\text{ configs} \times 3\text{ inner folds} \times 5\text{ outer folds}) + (5\text{ outer folds} \times 3\text{ seeds}) + (1\text{ heldout config} \times 3\text{ seeds}) = 360 + 15 + 3 = 378\text{ fits}$. K2a ran M1 and M2 ($2 \times 378 = 756$ fits); K2b ran M7, M11, and M12 ($3 \times 378 = 1,134$ fits) plus linear baselines (120 fits).
- **K6 Union Grid Fit Formula (1,686 fits per MLP model from scratch):** The 112-configuration grid ($4\text{ widths} \times 7\text{ lrs} \times 4\text{ pos_weights}$) requires: $\text{Fits}_{\text{union}} = (112\text{ configs} \times 3\text{ inner folds} \times 5\text{ outer folds}) + (5\text{ outer folds} \times 1\text{ best refit}) + (1\text{ heldout best refit}) = 1,680 + 5 + 1 = 1,686\text{ fits}$. In K6a, M2 and M7 ran full searches ($2 \times 1,686 = 3,372$ fits); M1 fast-forwarded its inner search from cached winning configurations and executed 6 fits (5 outer refits + 1 held-out refit) in 220s (total session: 3,378 fits). In K6b, M11 and M12 ran full searches ($2 \times 1,686 = 3,372$ fits).
- **M1 (`rta_6feat`) Provenance & Fast-Forward:** M1 completed its full 112-configuration inner grid search in the initial K6a session before a NumPy serialization error interrupted checkpointing. The winning hyperparameter configurations per outer fold (Fold 0: `w=16, lr=0.003, pw=2.0`; Fold 1: `w=8, lr=0.01, pw=1.0`; Fold 2: `w=16, lr=0.01, pw=1.0`; Fold 3: `w=32, lr=0.003, pw=2.0`; Fold 4: `w=16, lr=0.003, pw=1.0`; Full-dev held-out refit: `w=32, lr=0.003, pw=3.0`) were verified from that initial run and cached in `PRECOMPUTED_OUTER_CONFIGS`. During the resume execution, K6a executed the 5 outer fold refits and 1 held-out refit for M1 in **220.0 s** without repeating the 1,680 inner fits.
- **Platform Environment & Package Versions:**
  - **K4 Session (`k4-m14-rerun.log`):** Linux x86_64, Python 3.13.18 (recorded in line 380: `/usr/local/lib/python3.13/dist-packages/`), numpy 2.1.3, scikit-learn 1.6.1, scipy 1.16.3, torch 2.11.0+cpu.
  - Package versions for other Kaggle notebooks (K1, K2, K3, K5, K5b, K6) were not recorded in console output.
- **Convergence Verification & Warning Tracking Code:** Total `ConvergenceWarning` count was **0** across all scikit-learn linear probe and baseline runs across all 5 outer folds and inner cross-validation fits in K3, K4, K5, and K5b. Convergence tracking was performed with the following verified implementation (`run_final_part1_m14_k4_exact.py`, lines 212–222):
```python
with warnings.catch_warnings(record=True) as recorded_warnings:
    warnings.simplefilter('always', ConvergenceWarning)
    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        class_weight='balanced',
        random_state=42,
        solver='lbfgs'
    )
    clf.fit(X_tr_s, y_tr)
    if warn_tracker is not None:
        for w in recorded_warnings:
            if issubclass(w.category, ConvergenceWarning):
                warn_tracker.append(str(w.message))
```

---

## 10. Claims We Can and Cannot Support
### Supported Claims
1. **Headline Discriminative AUROC:** The 128-feature RTA MLP achieves **0.7858 ± 0.0163** Dev Mean-Fold AUROC, **0.7858 [0.7701, 0.8011]** Dev Rank-Normalized Pooled AUROC, and **0.7952 [0.7662, 0.8238]\*** Held-Out AUROC under strictly leak-free StratifiedGroupKFold nested CV. The group-bootstrap 95% CI strictly excludes 0.50, providing a statistically detectable population-level discriminative signal for confabulation detection.
2. **Superiority over Final-Layer Only:** Full multi-layer trajectory features statistically detectably outperform final-layer trajectory features alone: `rta_128feat` achieves a statistically detectable advantage over `final_layer_only` on dev pooled ($\Delta = +0.1088$ [+0.0899, +0.1272]) and held-out pooled ($\Delta = +0.1214$ [+0.0882, +0.1574]) (M7 selected boundary configurations on the union grid: width=64, lr=0.01, and pos_weight=0.5). RTA 6-feature MLP also statistically detectably outperforms `final_layer_only` on dev pooled ($\Delta = +0.0394$ [+0.0223, +0.0565]) and held-out pooled ($\Delta = +0.0332$ [+0.0011, +0.0644], lower confidence limit +0.0011 sitting adjacent to zero).
3. **Incremental Value Beyond Surface Confounds:** Combining question/answer confounds with RTA features yields a statistically detectable improvement over confounds alone: `confounds_plus_rta128` achieves a statistically detectable gain over `all_confounds` on dev pooled ($\Delta = +0.0892$ [+0.0741, +0.1043]) and held-out pooled ($\Delta = +0.0915$ [+0.0619, +0.1186]). `confounds_plus_rta6` also achieves a statistically detectable gain over confounds alone on dev pooled ($\Delta = +0.0721$ [+0.0576, +0.0872]) and held-out pooled ($\Delta = +0.0943$ [+0.0652, +0.1208]).
4. **Selective Prediction & Abstention Advantage over Confounds:** RTA provides a statistically detectable abstention advantage over surface confounds on the held-out set as measured by overall AURC ($\Delta\text{AURC} = +0.06797$ [+0.04707, +0.09185]). However, the marginal accuracy confidence intervals at 20% coverage overlap ($[59.3\%, 72.5\%]$ for RTA vs $[48.1\%, 61.2\%]$ for `all_confounds` and $[22.4\%, 33.6\%]$ for random selection), so accuracy at the 20% coverage slice alone is not resolved by marginal CIs.
5. **Dominance of Upper Layers & MLP Norms:** Layer blocks 24–31 exhibit the highest permutation importance (AUROC drop 0.1443), and MLP activation norms constitute the dominant signal type (AUROC drop 0.1003).

### Claims That Cannot Be Supported / Negative Findings
1. **RTA 128-feat Does Not Beat Concatenated Hidden Probes:** On dev pooled, `rta_128feat` statistically detectably underperforms the unreduced full-dimension probe `m14_full_40k` ($\Delta = -0.0244$ [-0.0372, -0.0115]) and the leak-free fold-strict PCA probe `m14_fold_strict_pca` ($\Delta = -0.0216$ [-0.0342, -0.0086]). On held-out pooled, `rta_128feat` statistically detectably underperforms `m14_full_40k` ($\Delta = -0.0281$ [-0.0536, -0.0028]), while its difference from `m14_fold_strict_pca` spans zero ($\Delta = -0.0213$ [-0.0465, +0.0018]). RTA does not surpass an adequately regularized linear probe on full concatenated hidden states.
2. **The PopQA Deficit (Concentrated on PopQA):** On PopQA, RTA 128-feat exhibits a statistically detectable disadvantage against `m14_full_40k` on both dev ($\Delta = -0.0621$ [-0.0870, -0.0371]) and held-out ($\Delta = -0.0523$ [-0.0988, -0.0072]), and against `m14_fold_strict_pca` on dev ($\Delta = -0.0535$ [-0.0786, -0.0284]) and held-out ($\Delta = -0.0468$ [-0.0883, -0.0038]). On TriviaQA, by contrast, the difference between `rta_128feat` and `m14_full_40k` is not statistically distinguishable on either dev ($\Delta = -0.0039$ [-0.0202, +0.0124]) or held-out ($\Delta = -0.0196$ [-0.0533, +0.0139]). Relative to the single-layer probe `m13_layer31`, the held-out PopQA difference spans zero ($\Delta = -0.0178$ [-0.0669, +0.0315]).
3. **RTA 6-feat Does Not Beat All Surface Confounds:** On dev pooled, `rta_6feat` achieves 0.7164 vs `all_confounds` 0.6981 ($\Delta = +0.0183$ [-0.0034, +0.0415]), and on held-out pooled achieves 0.7070 vs 0.6986 ($\Delta = +0.0084$ [-0.0359, +0.0490]). In both cases the 95% group-bootstrap CI spans zero, indicating that the compact 6-feature trajectory representation alone does not statistically detectably outperform surface confounds.
4. **Surface Confounds Add No Signal to RTA 128-feat:** Adding surface confounds to `rta_128feat` yields no statistically detectable change on dev pooled ($\Delta = +0.0015$ [-0.0062, +0.0095]) or held-out pooled ($\Delta = -0.0051$ [-0.0213, +0.0104]), consistent with `rta_128feat` already subsuming surface confound information.
5. **Trajectory Differences Underperform Raw Per-Layer Statistics:** First-difference trajectory features statistically detectably underperform raw per-layer statistics ($\Delta = -0.0145$ [-0.0237, -0.0053], $B=2,000$ group-bootstrap), indicating that layer-to-layer velocity/acceleration features carry strictly less discriminative signal than static layer activations.
6. **Within-Example Candidate Discrimination Is Not Distinguishable from Chance (Stage 3 6-Feature Classifier):** Evaluated on the Stage 6 test fold ($N=1,200$) using specifically the Stage 3 6-feature MLP classifier (`models/trajectory_classifier/classifier.pt`), within-example AUROC on sampled candidates is **0.4891** [0.4499, 0.5271] (spans 0.50). In candidate selection, the selector achieves 37.61% accuracy vs 42.86% random expectation (gap = **-5.26 pp [-10.04 pp, -0.28 pp]**, group-bootstrap resampling connected-component `group_ids`, $B=2,000$), representing a **borderline disadvantage** given the upper confidence limit's proximity to zero (-0.28 pp). Findings evaluate specifically this 6-feature classifier and do not generalize to higher-dimensional or retrained trajectory models.
7. **Abstention Performance Does Not Beat Concatenated Hidden Probe:** In selective prediction, `rta_128feat` does not surpass `m14_full_40k` or `m14_fold_strict_pca`: `m14_full_40k` achieves lower risk (AURC 0.4946 vs 0.5121 for `rta_128feat`; $\Delta\text{AURC} = -0.01746$ [-0.03471, +0.00005]) and higher accuracy at 20% coverage (70.0% vs 66.2%).
8. **Answer Truncation Depresses AUROC:** 35.89% of dev examples hit the 12-token cap. Truncated answers have a higher confabulation rate (82.64% vs 70.85%) and substantially lower subset AUROC (0.7238 for `rta_128feat` vs 0.8044 for non-truncated). Removing truncated answers increases AUROC across all models (+0.0138 to +0.0312), which is associated with truncation depressing overall discriminative performance.
9. **Random-Relabel Noise Sensitivity Degradation:** Due to 26.9% ambiguous instances in the confabulated class, conservative random-relabel evaluation bound drops `rta_128feat` AUROC to 0.6278 and `m14_full_40k` to 0.6401.

---

*Report compiled by `scripts/generate_final_protocol_report_v3.py` at 2026-11-21 17:10:08.*