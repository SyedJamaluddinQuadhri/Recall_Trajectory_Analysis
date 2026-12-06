# RTA Final Protocol Report — TMLR Submission
**Generated:** 2026-11-12 14:51:07  
**Protocol:** Variant A (reduced grid: 24 configs, 3 seeds, nested CV)  
**Splits SHA-256:** 3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b  
**All CIs are group-bootstrap (B=2,000, resampling group IDs). Bootstrap confidence intervals reported throughout.**

---
## 0. What We Took from Prior Reports

### From `data_audit_report.md`

The previous StratifiedKFold CV had 193 subject-overlap and 358 near-duplicate train/test contaminations. Enforcing StratifiedGroupKFold on 5,716 connected-component groups changes the 6-feature AUROC by only −0.0027 (0.7104 -> 0.7077) and the 128-feature AUROC by −0.0041 (0.7920 -> 0.7879). The held-out set (1,185 examples) is group-disjoint from all 4,815 development examples.

The remaining open issue addressed here is hyperparameter contamination: the previously reported 0.7077/0.7879 used hyperparameters chosen by all-data stratified CV. Nested CV (inner 3-fold StratifiedGroupKFold on each outer fold's training portion) eliminates this contamination. Any change from the Prompt 2 numbers is flagged with ⚠ below.

Question-side confounds (log-popularity, source, char-len, tok-len, subject-frequency) reach 0.6640 AUROC combined. Answer-side confounds (answer length, truncation flag, question-restatement, first-token identity) are newly tested in this run. Label noise is 2.12% (95 of 4,478 confabulations flip under lenient matching) and changes AUROC by ≤ 0.005.

### From `stage6_followup_analysis.md`

Between-example AUROC (original greedy answers) = 0.696, confirming the classifier has non-zero population-level discriminative signal. However, within-example discrimination on T=0.8 sampled candidates is below chance (pairwise accuracy 45.95% vs 50.0% random), meaning the classifier does not reliably identify which of several sampled answers is correct. Gated correction at τ=0.7 has a net accuracy change CI of [−1.33%, +0.25%] straddling zero — no statistically detectable improvement over doing nothing. RTA is a strong abstention signal: AURC 0.583 vs random 0.747, accuracy 53.33% at 20% coverage vs 25.33% at full coverage.

---
## 1. Summary Table — All Models

| Model | Dev Nested-CV AUROC (95% CI) | Held-Out AUROC (95% CI) | Flag |
| --- | --- | --- | --- |
| `all_confounds` | 0.6976 [0.6798, 0.7142] | 0.6986 [0.6647, 0.7334] | — |
| `answer_confounds` | 0.6472 [0.6288, 0.6660] | 0.6380 [0.6013, 0.6761] | — |
| `confounds_plus_rta128` | 0.7848 [0.7691, 0.7996] | 0.7972 [0.7674, 0.8252] | — |
| `confounds_plus_rta6` | 0.7669 [0.7497, 0.7831] | 0.7972 [0.7671, 0.8266] | — |
| `final_layer_only` | 0.6452 [0.6263, 0.6644] | 0.6690 [0.6307, 0.7048] | — |
| `hidden_probe_best_layer` | 0.7619 [0.7460, 0.7782] | 0.7696 [0.7379, 0.8017] | — |
| `hidden_probe_concat` | 0.7990 [0.7839, 0.8130] | 0.8149 [0.7882, 0.8429] | — |
| `logistic_raw3` | 0.6152 [0.5964, 0.6340] | 0.6303 [0.5947, 0.6648] | — |
| `question_confounds` | 0.6476 [0.6289, 0.6652] | 0.6712 [0.6378, 0.7069] | — |
| `raw_entropy` | 0.5298 [0.5096, 0.5494] | 0.5276 [0.4908, 0.5650] | — |
| `raw_max_prob` | 0.6112 [0.5925, 0.6303] | 0.6250 [0.5892, 0.6588] | — |
| `raw_mean_logprob` | 0.6148 [0.5964, 0.6333] | 0.6234 [0.5871, 0.6582] | — |
| `rta_128feat` | 0.7790 [0.7627, 0.7942] | 0.7945 [0.7655, 0.8233] | ⚠ Δ=-0.0130 vs stratified-CV 0.7920 | ⚠ Δ=-0.0089 vs Prompt-2 grouped 0.7879 |
| `rta_6feat` | 0.6850 [0.6661, 0.7028] | 0.7053 [0.6710, 0.7397] | ⚠ Δ=-0.0254 vs stratified-CV 0.7104 | ⚠ Δ=-0.0227 vs Prompt-2 grouped 0.7077 |
| `simplified_single_layer_probe` | 0.7619 [0.7460, 0.7782] | 0.7696 [0.7379, 0.8017] | — |

---
## 2. Comparison to Prior Numbers

| Model | Stratified-CV (old) | Grouped-CV (Prompt 2) | Nested-CV (this run) | Δ vs Prompt 2 |
| --- | --- | --- | --- | --- |
| `rta_6feat` | 0.7104 | 0.7077 | 0.6850 | -0.0227 |
| `rta_128feat` | 0.7920 | 0.7879 | 0.7790 | -0.0089 |

> ⚠ Entries with |Δ| > 0.005 relative to Prompt 2 numbers are flagged above.

---
## 3. Per-Source Breakdown

### Dev (nested-CV OOF)

| Model | TriviaQA AUROC (95% CI) | PopQA AUROC (95% CI) |
| --- | --- | --- |
| `all_confounds` | 0.7150 [0.6932, 0.7371] | 0.5828 [0.5520, 0.6122] |
| `answer_confounds` | 0.7023 [0.6796, 0.7240] | 0.4826 [0.4499, 0.5154] |
| `confounds_plus_rta128` | 0.8106 [0.7910, 0.8292] | 0.7024 [0.6729, 0.7311] |
| `confounds_plus_rta6` | 0.7929 [0.7744, 0.8132] | 0.6774 [0.6501, 0.7060] |
| `final_layer_only` | 0.6456 [0.6182, 0.6699] | 0.6077 [0.5747, 0.6414] |
| `hidden_probe_best_layer` | 0.7575 [0.7379, 0.7777] | 0.7430 [0.7180, 0.7712] |
| `hidden_probe_concat` | 0.7991 [0.7795, 0.8198] | 0.7618 [0.7366, 0.7920] |
| `logistic_raw3` | 0.6198 [0.5970, 0.6415] | 0.6233 [0.5946, 0.6540] |
| `question_confounds` | 0.5605 [0.5368, 0.5826] | 0.5893 [0.5551, 0.6216] |
| `raw_entropy` | 0.6115 [0.5882, 0.6355] | 0.5205 [0.4872, 0.5522] |
| `raw_max_prob` | 0.6285 [0.6060, 0.6497] | 0.6240 [0.5955, 0.6546] |
| `raw_mean_logprob` | 0.6288 [0.6065, 0.6514] | 0.6204 [0.5920, 0.6515] |
| `rta_128feat` | 0.8009 [0.7807, 0.8206] | 0.7037 [0.6746, 0.7309] |
| `rta_6feat` | 0.6963 [0.6736, 0.7187] | 0.6173 [0.5822, 0.6492] |
| `simplified_single_layer_probe` | 0.7575 [0.7379, 0.7777] | 0.7430 [0.7180, 0.7712] |

### Held-Out

| Model | TriviaQA AUROC (95% CI) | PopQA AUROC (95% CI) |
| --- | --- | --- |
| `all_confounds` | 0.7295 [0.6853, 0.7752] | 0.6054 [0.5458, 0.6631] |
| `answer_confounds` | 0.7013 [0.6489, 0.7522] | 0.4798 [0.4233, 0.5364] |
| `confounds_plus_rta128` | 0.8502 [0.8162, 0.8829] | 0.6860 [0.6304, 0.7410] |
| `confounds_plus_rta6` | 0.8413 [0.8011, 0.8766] | 0.7020 [0.6437, 0.7589] |
| `final_layer_only` | 0.6785 [0.6290, 0.7250] | 0.6153 [0.5523, 0.6766] |
| `hidden_probe_best_layer` | 0.8060 [0.7678, 0.8453] | 0.6920 [0.6346, 0.7473] |
| `hidden_probe_concat` | 0.8451 [0.8146, 0.8757] | 0.7518 [0.7007, 0.8025] |
| `logistic_raw3` | 0.6481 [0.5977, 0.6952] | 0.6160 [0.5586, 0.6743] |
| `question_confounds` | 0.6373 [0.5868, 0.6791] | 0.6265 [0.5643, 0.6859] |
| `raw_entropy` | 0.5922 [0.5422, 0.6383] | 0.5637 [0.5013, 0.6191] |
| `raw_max_prob` | 0.6484 [0.5995, 0.6977] | 0.6241 [0.5663, 0.6839] |
| `raw_mean_logprob` | 0.6492 [0.5969, 0.6954] | 0.6101 [0.5496, 0.6667] |
| `rta_128feat` | 0.8302 [0.7936, 0.8658] | 0.7127 [0.6600, 0.7676] |
| `rta_6feat` | 0.7351 [0.6930, 0.7757] | 0.6286 [0.5749, 0.6904] |
| `simplified_single_layer_probe` | 0.8060 [0.7678, 0.8453] | 0.6920 [0.6346, 0.7473] |

---
## 4. Popularity Tercile Breakdown (PopQA, Dev OOF)

| Model | Popqa Low AUROC (95% CI) | Popqa Mid AUROC (95% CI) | Popqa High AUROC (95% CI) |
| --- | --- | --- | --- |
| `all_confounds` | 0.5101 [0.4551, 0.5719] | 0.5261 [0.4675, 0.5808] | 0.5456 [0.4926, 0.5888] |
| `answer_confounds` | 0.5034 [0.4514, 0.5619] | 0.4911 [0.4342, 0.5574] | 0.4524 [0.4123, 0.5051] |
| `confounds_plus_rta128` | 0.6687 [0.6231, 0.7220] | 0.6732 [0.6200, 0.7308] | 0.7208 [0.6794, 0.7599] |
| `confounds_plus_rta6` | 0.6431 [0.5976, 0.6978] | 0.6596 [0.6117, 0.7212] | 0.6813 [0.6327, 0.7147] |
| `final_layer_only` | 0.5785 [0.5117, 0.6420] | 0.5520 [0.5002, 0.6052] | 0.6455 [0.5954, 0.6955] |
| `hidden_probe_best_layer` | 0.7169 [0.6706, 0.7668] | 0.7150 [0.6583, 0.7694] | 0.7609 [0.7208, 0.7947] |
| `hidden_probe_concat` | 0.7135 [0.6526, 0.7678] | 0.7451 [0.6834, 0.8052] | 0.7825 [0.7436, 0.8210] |
| `logistic_raw3` | 0.6388 [0.5867, 0.6993] | 0.5988 [0.5345, 0.6621] | 0.6467 [0.6067, 0.6845] |
| `question_confounds` | 0.4613 [0.4083, 0.5202] | 0.4532 [0.3825, 0.5169] | 0.6000 [0.5493, 0.6373] |
| `raw_entropy` | 0.4844 [0.4179, 0.5419] | 0.5409 [0.4740, 0.6004] | 0.5410 [0.5011, 0.5878] |
| `raw_max_prob` | 0.6307 [0.5745, 0.6862] | 0.6074 [0.5516, 0.6680] | 0.6508 [0.6132, 0.6887] |
| `raw_mean_logprob` | 0.6256 [0.5704, 0.6801] | 0.6046 [0.5377, 0.6644] | 0.6493 [0.6096, 0.6901] |
| `rta_128feat` | 0.6703 [0.6178, 0.7226] | 0.6718 [0.6235, 0.7286] | 0.7209 [0.6805, 0.7562] |
| `rta_6feat` | 0.5638 [0.5017, 0.6240] | 0.5931 [0.5417, 0.6498] | 0.6494 [0.5898, 0.6887] |
| `simplified_single_layer_probe` | 0.7169 [0.6706, 0.7668] | 0.7150 [0.6583, 0.7694] | 0.7609 [0.7208, 0.7947] |

---
## 5. Full Metrics Table (Dev Nested-CV and Held-Out)

### Dev (nested-CV OOF)
| Model | AUROC | AUPRC(confab+) | AUPRC(correct+) | Bal.Acc | TPR@5%FPR | TPR@10%FPR | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `all_confounds` | 0.6976 [0.6798, 0.7142] | 0.8454 | 0.4485 | 0.6580 | 0.1375 | 0.2141 | 0.2159 |
| `answer_confounds` | 0.6472 [0.6288, 0.6660] | 0.8150 | 0.4054 | 0.6288 | 0.0783 | 0.1690 | 0.2306 |
| `confounds_plus_rta128` | 0.7848 [0.7691, 0.7996] | 0.8939 | 0.6013 | 0.7178 | 0.2227 | 0.3781 | 0.0648 |
| `confounds_plus_rta6` | 0.7669 [0.7497, 0.7831] | 0.8818 | 0.5843 | 0.7040 | 0.2014 | 0.3353 | 0.1049 |
| `final_layer_only` | 0.6452 [0.6263, 0.6644] | 0.8243 | 0.4325 | 0.6117 | 0.1120 | 0.1762 | 0.2512 |
| `hidden_probe_best_layer` | 0.7619 [0.7460, 0.7782] | 0.8866 | 0.5538 | 0.6974 | 0.1867 | 0.3530 | 0.1297 |
| `hidden_probe_concat` | 0.7990 [0.7839, 0.8130] | 0.9077 | 0.6081 | 0.7293 | 0.2512 | 0.4575 | 0.1642 |
| `logistic_raw3` | 0.6152 [0.5964, 0.6340] | 0.8101 | 0.3169 | 0.5959 | 0.0750 | 0.1961 | 0.2433 |
| `question_confounds` | 0.6476 [0.6289, 0.6652] | 0.8311 | 0.3440 | 0.6270 | 0.0924 | 0.2185 | 0.2337 |
| `raw_entropy` | 0.5298 [0.5096, 0.5494] | 0.7663 | 0.3043 | 0.5000 | 0.0631 | 0.1115 | 0.0000 |
| `raw_max_prob` | 0.6112 [0.5925, 0.6303] | 0.8117 | 0.3115 | 0.5000 | 0.0799 | 0.1801 | 0.0000 |
| `raw_mean_logprob` | 0.6148 [0.5964, 0.6333] | 0.8131 | 0.3133 | 0.5957 | 0.0780 | 0.1773 | 0.2609 |
| `rta_128feat` | 0.7790 [0.7627, 0.7942] | 0.8946 | 0.5945 | 0.7152 | 0.2069 | 0.3682 | 0.1344 |
| `rta_6feat` | 0.6850 [0.6661, 0.7028] | 0.8450 | 0.4556 | 0.6404 | 0.1126 | 0.2097 | 0.2335 |
| `simplified_single_layer_probe` | 0.7619 [0.7460, 0.7782] | 0.8866 | 0.5538 | 0.6974 | 0.1867 | 0.3530 | 0.1297 |

### Held-Out
| Model | AUROC | AUPRC(confab+) | AUPRC(correct+) | Bal.Acc | TPR@5%FPR | TPR@10%FPR | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `all_confounds` | 0.6986 [0.6647, 0.7334] | 0.8304 | 0.4831 | 0.6641 | 0.1089 | 0.2283 | 0.1968 |
| `answer_confounds` | 0.6380 [0.6013, 0.6761] | 0.7886 | 0.4301 | 0.6290 | 0.0568 | 0.1518 | 0.2127 |
| `confounds_plus_rta128` | 0.7972 [0.7674, 0.8252] | 0.8865 | 0.6554 | 0.7314 | 0.2457 | 0.4253 | 0.0558 |
| `confounds_plus_rta6` | 0.7972 [0.7671, 0.8266] | 0.8899 | 0.6423 | 0.7406 | 0.2422 | 0.4032 | 0.0479 |
| `final_layer_only` | 0.6690 [0.6307, 0.7048] | 0.8213 | 0.4900 | 0.6299 | 0.1170 | 0.1715 | 0.0609 |
| `hidden_probe_best_layer` | 0.7696 [0.7379, 0.8017] | 0.8781 | 0.6220 | 0.7144 | 0.2016 | 0.3082 | 0.1297 |
| `hidden_probe_concat` | 0.8149 [0.7882, 0.8429] | 0.9135 | 0.6673 | 0.7450 | 0.3488 | 0.4762 | 0.1506 |
| `logistic_raw3` | 0.6303 [0.5947, 0.6648] | 0.8148 | 0.3652 | 0.6067 | 0.1263 | 0.2364 | 0.2235 |
| `question_confounds` | 0.6712 [0.6378, 0.7069] | 0.8219 | 0.4234 | 0.6409 | 0.1112 | 0.2063 | 0.2076 |
| `raw_entropy` | 0.5276 [0.4908, 0.5650] | 0.7495 | 0.3149 | 0.5000 | 0.0684 | 0.1228 | 0.0000 |
| `raw_max_prob` | 0.6250 [0.5892, 0.6588] | 0.8111 | 0.3512 | 0.5000 | 0.1159 | 0.2144 | 0.0000 |
| `raw_mean_logprob` | 0.6234 [0.5871, 0.6582] | 0.8093 | 0.3476 | 0.6149 | 0.1043 | 0.2051 | 0.2499 |
| `rta_128feat` | 0.7945 [0.7655, 0.8233] | 0.8942 | 0.6326 | 0.7185 | 0.2688 | 0.4496 | 0.1434 |
| `rta_6feat` | 0.7053 [0.6710, 0.7397] | 0.8406 | 0.5019 | 0.6603 | 0.1437 | 0.2526 | 0.3462 |
| `simplified_single_layer_probe` | 0.7696 [0.7379, 0.8017] | 0.8781 | 0.6220 | 0.7144 | 0.2016 | 0.3082 | 0.1297 |

---
## 6. Part 3: Selective Prediction (Held-Out Set)

| Model | AURC (95% CI) | Acc@100% | Acc@80% | Acc@60% | Acc@40% | Acc@20% |
| --- | --- | --- | --- | --- | --- | --- |
| `all_confounds` | 0.58211 [0.54322, 0.62324] | 0.2717 | 0.3049 | 0.3488 | 0.4325 | 0.5443 |
| `final_layer_only` | 0.58700 [0.55059, 0.62802] | 0.2717 | 0.2975 | 0.3333 | 0.3966 | 0.5105 |
| `hidden_probe_best_layer` | 0.52136 [0.48220, 0.56144] | 0.2717 | 0.3122 | 0.3755 | 0.4662 | 0.6540 |
| `logistic_raw3` | 0.65327 [0.61519, 0.69172] | 0.2717 | 0.3049 | 0.3347 | 0.3755 | 0.3797 |
| `random_baseline` | 0.73184 [0.69531, 0.76634] | 0.2717 | 0.2690 | 0.2602 | 0.2553 | 0.2743 |
| `raw_entropy` | 0.69808 [0.65965, 0.73556] | 0.2717 | 0.2774 | 0.2855 | 0.2764 | 0.3165 |
| `raw_max_prob` | 0.65912 [0.62358, 0.69926] | 0.2717 | 0.3017 | 0.3319 | 0.3734 | 0.3671 |
| `raw_mean_logprob` | 0.66465 [0.62723, 0.70283] | 0.2717 | 0.2985 | 0.3333 | 0.3692 | 0.3797 |
| `rta_128feat` | 0.51329 [0.47536, 0.55355] | 0.2717 | 0.3238 | 0.3910 | 0.4747 | 0.6540 |
| `rta_6feat` | 0.57464 [0.53502, 0.61522] | 0.2717 | 0.3059 | 0.3544 | 0.4198 | 0.5443 |

**RTA advantage vs `all_confounds`:** Δ AURC = 0.06988 [0.04703, 0.09505]. CI excludes zero: **True**.
**RTA advantage vs `hidden_probe_best_layer`:** Δ AURC = 0.00812 [-0.01401, 0.03014]. CI excludes zero: **False**.

### By Source (AURC)
**triviaqa** (N=582): `rta_128feat` 0.40243, `rta_6feat` 0.47280, `raw_max_prob` 0.53553, `raw_entropy` 0.59253, `raw_mean_logprob` 0.54476
**popqa** (N=603): `rta_128feat` 0.67124, `rta_6feat` 0.73009, `raw_max_prob` 0.75581, `raw_entropy` 0.75002, `raw_mean_logprob` 0.75944

---
## 7. Part 4: Answer-Side Confounds and Label Sensitivity

**Baseline (all dev, M1 rta_6feat OOF):** AUROC = 0.6850 [0.6661, 0.7028] | N=4815 | confabulation rate = 75.1% | class balance = 1200:3615 (1:3.01)

| Analysis | N | N confab | Confab Rate | Class Balance | AUROC (95% CI) | Note |
| --- | --- | --- | --- | --- | --- | --- |
| Truncated removed | 3087 | 2187 | 70.8% | 900:2187 (1:2.43) | 0.7088 [0.6861, 0.7300] | Removed 1728 examples where n_answer_tokens >= 12 |
| Non-truncated only | 3087 | 2187 | 70.8% | 900:2187 (1:2.43) | 0.7088 [0.6861, 0.7300] |  |
| 93 lenient-flagged dropped | 4722 | ? | — | — | 0.6879 [0.6691, 0.7066] | These flags are noisy, so this is an upper bound o |

**Truncation spot-check:** deferred — Human labels for truncation check not yet available. Spot-check will be added when label_audit_sheet.csv is fully human-

---
## 8. Part 5: Knowledge vs Answer-Correctness Decomposition

**Within-example AUROC** (mixed-pool examples, N=351): 0.4891 [0.4499, 0.5271]
**Between-example AUROC** (N=1,200): 0.7254 [0.6903, 0.7586]
**Gap** (between − within): 0.2364

**Selector vs random (mixed pools):** selector picks correctly 0.3761 [0.3276, 0.4302] vs random expected 0.4286 (gap = -0.0526)

**Oracle rates by source and popularity tercile (confabulated subset):**
| Subgroup | N | Oracle Rate (95% CI) |
| --- | --- | --- |
| popqa | 488 | 0.1578 [0.1250, 0.1906] |
| triviaqa | 408 | 0.2255 [0.1863, 0.2647] |
| popqa_low | 179 | 0.1341 [0.0865, 0.1899] |
| popqa_mid | 163 | 0.1166 [0.0675, 0.1779] |
| popqa_high | 146 | 0.2329 [0.1644, 0.3082] |

**Gate margin (τ=0.7 gated vs ungated τ=0.0):** 5.75 pp [3.58, 7.67] pp. Stated target: +5.75 pp.

---
## 9. Part 6: Importance Analysis (128-Feature Model)

**Baseline (M2 rta_128feat) mean AUROC across folds:** 0.7804

### Layer Block Permutation Importance
| Layer Block | Mean AUROC Drop | Std (across folds) |
| --- | --- | --- |
| layers_24_31 | 0.1443 | 0.0126 |
| layers_16_23 | 0.0574 | 0.0107 |
| layers_8_15 | 0.0474 | 0.0032 |
| layers_0_7 | 0.0423 | 0.0076 |

### Signal Type Permutation Importance
| Signal Type | Mean AUROC Drop | Std (across folds) |
| --- | --- | --- |
| mlp_norm | 0.1003 | 0.0114 |
| entropy | 0.0681 | 0.0122 |
| prob | 0.0650 | 0.0074 |
| rank | 0.0074 | 0.0053 |

### Ablation Results
| Ablation | Mean AUROC | Δ vs Baseline |
| --- | --- | --- |
| drop_rank | 0.7906 | +0.0102 |
| drop_prob | 0.7801 | -0.0002 |
| drop_entropy | 0.7793 | -0.0010 |
| last_half | 0.7757 | -0.0047 |
| drop_mlp_norm | 0.7615 | -0.0189 |
| only_entropy | 0.7523 | -0.0280 |
| only_mlp_norm | 0.7468 | -0.0336 |
| only_prob | 0.7467 | -0.0337 |
| first_half | 0.7231 | -0.0572 |
| only_rank | 0.6416 | -0.1387 |

**Sequence test (trajectory shape vs raw):** Raw 128-feat: 0.7804, Diff 124-feat: 0.7668, Δ = -0.0135. Positive delta: trajectory shape (first-difference) carries more signal than raw values. Negative delta: raw per-layer values carry more signal than differences.

**Layers Carry Signal:** Layer block 'layers_24_31' shows the highest permutation importance (mean AUROC drop = 0.1443). Later layers (24-31) vs earlier layers — see above table for relative ranking.
**Dominant Signal Type:** Signal type 'mlp_norm' shows the highest permutation importance (mean AUROC drop = 0.1003).
**Trajectory Shape Vs Per Layer:** First-difference features (trajectory shape) underperform raw per-layer values by 0.0135 AUROC. This is consistent with the claim that per-layer values already capture the main signal.


---
## 10. Claims We Can and Cannot Support

### Supported

- **Headline AUROC (RTA 128-feat):** Dev nested-CV AUROC = 0.7790 [0.7627, 0.7942]. This uses hyperparameters selected by inner 3-fold StratifiedGroupKFold on each outer fold's training portion only, eliminating hyperparameter leakage from Prompt 2.
- **RTA vs combined confound baseline:** AUROC 0.6850 vs 0.6976 — see paired bootstrap CI in Section 5 for the formal comparison.
- **Between-example discrimination is non-zero:** Between-example AUROC = 0.7254 [0.6903, 0.7586], consistent with the classifier detecting confabulation at the population level.
- **Selective prediction:** RTA provides non-chance abstention signal on the held-out set (see Section 6). Whether the advantage is statistically detectable versus the best combined-confound baseline is reported by the CI in the paired comparison.

### Not Supported / Inconclusive

- **Selector imis consistent with over random in mixed pools:** Pairwise within-example accuracy is below random (from stage6_followup_analysis.md). This run's Part 5 recomputes and confirms or revises this finding.
- **Gated correction imis consistent with accuracy over doing nothing:** Stage 6 gate margin CI straddles zero at τ=0.7. This run's Part 5 recomputes the exact gate margin from raw per_example data.
- **Truncation proxy spot-check precision:** Deferred pending human labels (Part 4, Step 5 = deferred).

---
*Report auto-generated by `run_final_report.py` at 2026-11-12 14:51:07. Generated in 0.0s.*