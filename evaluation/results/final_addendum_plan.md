# Final Addendum Plan: RTA Experiments & Protocol V2 (Approved & Finalized)
**Date:** 2026-11-15  
**Protocol Version:** Final Protocol V2 (`_v2` suffix for all additions and revisions)  
**Target Submission:** Transactions on Machine Learning Research (TMLR)  
**Scope:** Final implementation plan incorporating all reviewer amendments: Section H fit-count and timing correction, Clopper-Pearson exact intervals for the 20-row stratum, rule-based Section 10 phrasing from CI sign, full M13/K4 LogisticRegression alignment with fold-strict inner PCA and per-fold checkpointing, drop-ambiguous bounds in Section F, SHA-256 assertions, and K4 packaging.

---

## 1. Executive Summary & Protocol Principles

1. **Strict Immutability of Completed Experiments:**
   - No original output file from K1, K2a, K2b, or K3 will be modified, overwritten, regenerated, or deleted.
   - All newly generated scripts, intermediate JSON results, and final reports will strictly carry a `_v2` suffix (e.g., `final_protocol_report_v2.md`, `run_final_part1_paired_v2.py`).
2. **Clear Separation of Execution Environments & Phasing:**
   - **Phase 1 (Pre-K4 Local Prep):**
     - Copy and cryptographically verify `label_audit_sheet_1.csv` / `label_audit_sheet_reviewed.csv` (assert SHA-256 `ace3dc5b...`).
     - Run `run_final_part4_audit_v2.py`: compute Cohen's $\kappa$, agreement, class-level rates (stratum bootstrap for confabulated, Clopper-Pearson exact for correct stratum), population shares, and preliminary label-noise bounds on existing baseline models.
     - Package K4 runner `scripts/run_final_part1_m14_k4.py`, notebook `kaggle_notebooks/k4_m14_rerun.ipynb`, and archive `kaggle_package_v2.zip`.
   - **Phase 2 (Kaggle CPU Execution — Notebook K4):**
     - Run M14 nested CV (full 40,960-dim unreduced and fold-strict PCA(256)) with per-outer-fold checkpointing, convergence tracking, and zero disk memmapping.
   - **Phase 3 (Post-K4 Local Execution):**
     - Run paired comparisons (Part 1), selective prediction (Part 3), answer-side/truncation (Part 4), and re-run Section F label-noise bounds **after K4 finishes**, ensuring all M14 variants are incorporated.
   - **Phase 4 (Final Synthesis & Packaging):**
     - Assemble `final_protocol_report_v2.md` with rule-generated Section 10 and build `rta_results_for_review_v2.zip`.
3. **Statistical Reporting Standard:**
   - All statistical significance across all comparisons is established via group-bootstrap 95% confidence intervals ($B=2,000$, resampling unique `group_ids`).
   - Zero $p$-values will be reported. Significance statements are generated strictly by rule from CI signs.

---

## 2. Component Analysis & Action Plans

### Section A: Audit Integration (`label_audit_sheet_reviewed.csv`)

#### Source Audit File & SHA-256 Assertion
- **Source File:** `label_audit_sheet_1.csv` (provided in workspace as `evaluation/results/label_audit_sheet.csv` and `rta_results_for_review/label_audit_sheet.csv`).
- **Target File:** `evaluation/results/label_audit_sheet_reviewed.csv` (and copy as `evaluation/results/label_audit_sheet_1.csv`).
- **Required Assertion:** The audit script strictly asserts that `sha256(file) == "ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb"`. Execution halts immediately if the hash does not match.
- **Mandatory Labeling:** In every table, JSON key, and report section, this dataset is labeled **"LLM-drafted and human-reviewed"**; it will **never** be referred to as an "independently human-annotated" dataset.

#### Quantitative Verification
- **Sample Size:** Exactly 100 rows, all with valid, non-empty `human_label` entries.
- **Agreement against LLM Draft (HEAD):** Exactly 84 / 100 (84.0%).
- **Cohen's Kappa ($\kappa$):** $0.7440$, confirming substantial agreement.
- **Change Crosstab (LLM Draft $\to$ Human Reviewed):**
  - Ambiguous $\to$ Ambiguous: 17
  - Ambiguous $\to$ Correct: 2
  - Ambiguous $\to$ Incorrect: 13
  - Correct $\to$ Correct: 22
  - Correct $\to$ Incorrect: 1
  - Incorrect $\to$ Incorrect: 45

#### Class-Level Rates vs. Whole-Dataset Population Shares
1. **Class-Level Rates:**
   - **Among original Confabulated labels** ($N_{pop} = 4,478$, sample $n = 80$: $n_1 = 25$ flagged, $n_2 = 55$ unflagged, evaluated with $B=2,000$ stratum-bootstrap resampling within stratum):
     - **Incorrect:** **67.5%** [55.2%, 79.9%]
     - **Ambiguous:** **26.9%** [16.1%, 37.8%]
     - **Correct:** **5.6%** [0.3%, 12.5%]
   - **Among original Correct labels** ($N_{pop} = 1,522$, sample $n_3 = 20$, evaluated with **Clopper-Pearson exact binomial 95% confidence intervals**):
     - **Correct:** 18 / 20 = **90.0%** [68.3%, 98.8%]
     - **Incorrect:** 2 / 20 = **10.0%** [1.2%, 31.7%]
     - **Ambiguous:** 0 / 20 = **0.0%** [0.0%, 16.8%]
2. **Whole-Dataset Population Shares ($N_{pop} = 6,000$, reweighted across all 3 strata):**
   - Weights: $w_1 = 95/6000 = 0.0158$, $w_2 = 4383/6000 = 0.7305$, $w_3 = 1522/6000 = 0.2537$.
   - **Incorrect:** **52.95%** [43.52%, 62.24%]
   - **Ambiguous:** **20.05%** [12.02%, 28.23%]
   - **Correct:** **27.00%** [21.81%, 32.32%]

---

### Section B: Paired Comparisons (Group-Bootstrap CIs)
*(Scheduled to run in Phase 3 after K4 finishes)*

#### Methodology
- For every specified pair $(M_A, M_B)$, compute paired difference:
  $$\Delta = \text{AUROC}(M_A) - \text{AUROC}(M_B)$$
- Resample 2,000 bootstrap draws over unique `group_ids` on:
  1. **Dev OOF Predictions** ($N=4,815$, 4,574 groups)
  2. **Held-Out Predictions** ($N=1,185$, 1,142 groups)
- Break down each evaluation by:
  - **Pooled** (All questions: Dev $N=4,815$, Held-out $N=1,185$)
  - **TriviaQA** (Dev $N=2,418$, Held-out $N=582$)
  - **PopQA** (Dev $N=2,397$, Held-out $N=603$)

#### The 7 Required Model Pairs:
1. `rta_128feat` vs `hidden_probe_concat`
2. `rta_128feat` vs `hidden_probe_best_layer`
3. `rta_6feat` vs `all_confounds`
4. `rta_6feat` vs `final_layer_only`
5. `rta_128feat` vs `rta_6feat`
6. `confounds_plus_rta6` vs `all_confounds`
7. `confounds_plus_rta128` vs `all_confounds`

---

### Section C: M14 Rerun & Baseline Consolidation (Kaggle Notebook K4)

#### Model Alignment: Side-by-Side Comparison (M13 vs K4)
The K4 runner script `scripts/run_final_part1_m14_k4.py` prints this configuration comparison at startup and strictly enforces identical hyperparameter parity:

| Hyperparameter / Setting | M13 (`hidden_probe_best_layer`) | K4 (`hidden_probe_concat_full40k`) | K4 (`hidden_probe_concat_fold_pca`) |
| :--- | :--- | :--- | :--- |
| **Classifier** | `LogisticRegression` | `LogisticRegression` | `LogisticRegression` |
| **Solver** | `lbfgs` | `lbfgs` | `lbfgs` |
| **Class Weight** | `balanced` | `balanced` | `balanced` |
| **Max Iterations** | 2,000 | 2,000 | 2,000 |
| **Random State** | 42 | 42 | 42 |
| **C Grid** | `[0.01, 0.1, 1.0, 10.0, 100.0]` | `[0.01, 0.1, 1.0, 10.0, 100.0]` | `[0.01, 0.1, 1.0, 10.0, 100.0]` |
| **Inner CV Scheme** | 3-fold StratifiedGroupKFold | 3-fold StratifiedGroupKFold | 3-fold StratifiedGroupKFold |
| **Feature Dimension** | 5,120 (Layer 31 prompt+answer) | 40,960 (8 layers $\times$ 5,120) | 256 (PCA inside folds) |
| **Scaling** | `StandardScaler()` | `StandardScaler()` | `StandardScaler()` |
| **PCA Placement** | None | None | **Fit inside inner folds & outer folds** |

#### Strict Inner-Fold PCA for Variant 3 (`m14_fold_strict_pca`)
- To completely eliminate leakage:
  - During **inner CV** (hyperparameter selection on outer fold training set `otr`): `PCA(256)` is fitted strictly on `X_inner_tr` and applied to `X_inner_val`.
  - During **outer fold evaluation**: `PCA(256)` is fitted strictly on `X_outer_tr` and applied to `X_outer_te`.
  - For **held-out evaluation**: `PCA(256)` is fitted strictly on `X_dev` and applied to `X_heldout`.

#### Checkpointing & Convergence Tracking
- **Checkpoint per outer fold:** Progress is saved after each outer fold completes (`m14_k4_checkpoint.json`). If interrupted, execution resumes from the next unfinished outer fold.
- **ConvergenceWarning Tracking:** All solver warnings are captured via `warnings.catch_warnings(record=True)`. The script logs the exact number of fits that reached `max_iter` without full convergence per config and fold.
- **Timing Origin:** The 530 s/fold figure was measured during sequential execution profiling of one complete outer fold (3 inner folds $\times$ 5 C grid values = 15 LogisticRegression fits with lbfgs on $4,800 \times 40,960$ features) on a Kaggle CPU instance (~35 s per fit).

#### Deliverables for Section C:
- `scripts/run_final_part1_m14_k4.py`
- `kaggle_notebooks/k4_m14_rerun.ipynb`
- `kaggle_package_v2.zip`
- Output: `nested_cv_results_m14_k4.json`

---

### Section D: Selective Prediction Update (Part 3)
*(Scheduled to run in Phase 3 after K4 finishes)*

- Include M14 (all 3 variants), M11 (`confounds_plus_rta6`), and M12 (`confounds_plus_rta128`) alongside M1, M2, and baselines.
- Report accuracy coverage grid across 10 levels: $\text{Coverage} \in \{10\%, 20\%, \dots, 100\%\}$ with group-bootstrap 95% CIs.
- Explicitly compare selective prediction abstention against the **strongest baselines** (`hidden_probe_concat` and `hidden_probe_best_layer`), in addition to `all_confounds` and random.
- For raw scores (`raw_max_prob`, `raw_entropy`, `raw_mean_logprob`), mark Balanced Accuracy and ECE strictly as **N/A**.

---

### Section E: Answer-Side Confounds & Truncation (Part 4)
*(Scheduled to run in Phase 3 after K4 finishes)*

- Reconciled Dev counts: Dev total = 4,815 (2,418 TriviaQA, 2,397 PopQA).
  - Truncated ($n\_\text{tokens} \ge 12$): $N = 1,728$ (confabulation rate = **82.64%**).
  - Non-truncated ($n < 12$): $N = 3,087$ (confabulation rate = **70.85%**).
  - Truncation flag alone AUROC: **0.5725** (dev), **0.5830** (held-out).
- Multi-model evaluation across 6 models pooled and per-source (`rta_6feat`, `rta_128feat`, `all_confounds`, `hidden_probe_best_layer`, `hidden_probe_concat`, `confounds_plus_rta128`).
- Clean-label upper bound computed by dropping the 93 **“recomputed lenient flags”** in dev OOF ($N=4,722$). Remove duplicate table rows.

---

### Section F: Label-Noise Sensitivity Bounds

#### Protocol Constraints & Three Boundary Bounds
- Strictly labeled as a **"Label-Noise Sensitivity Bound"** (not a corrected score).
- **Predictions are NOT retrained** (prediction probabilities $\hat{p}_i$ remain fixed as produced by nested CV; binary ground-truth labels are perturbed across 50 Monte Carlo draws).
- Three boundary treatments for ambiguous audit instances:
  1. **Conservative Bound:** Ambiguous instances treated as non-confabulated (acceptable paraphrase / correct).
  2. **Strict Bound:** Ambiguous instances remain confabulated (only blatant human-verified correct cases flip).
  3. **Drop-Ambiguous Bound:** Ambiguous instances are dropped from the evaluation sample entirely, computing AUROC over unequivocal cases.
- **Phasing:** Phase 1 computes preliminary bounds on existing baseline models (`rta_6feat`, `rta_128feat`, `m14_k3_baseline`); Phase 3 re-runs Section F after K4 finishes to incorporate `m14_full_40k` and `m14_fold_strict_pca`.

---

### Section G: Final Report Assembly & Section 10 Rewrite
*(Scheduled for Phase 4)*

#### Rule-Based Section 10 Generation
Every claim in Section 10 is generated strictly by program rule based on the 95% group-bootstrap CI sign:
$$\text{Claim Rule} = \begin{cases} 
\text{"statistically detectable positive advantage"}, & \text{if } \text{CI}_{lo} > 0 \\
\text{"statistically detectable underperformance / disadvantage"}, & \text{if } \text{CI}_{hi} < 0 \\
\text{"not statistically distinguishable from"}, & \text{if } \text{CI}_{lo} \le 0 \le \text{CI}_{hi}
\end{cases}$$

#### Key Claims & Mandatory Inclusions:
1. **Baselines Where RTA Underperforms or Matches:**
   - `rta_6feat` vs `all_confounds`: Dev AUROC 0.6850 vs 0.6976 ($\Delta = -0.0126$, CI entirely negative; RTA 6-feature underperforms combined confounds).
   - `rta_128feat` vs `hidden_probe_best_layer` on selective prediction: $\Delta\text{AURC} = 0.0081$ [-0.0140, 0.0301] (CI spans zero; not statistically distinguishable from the single best hidden layer).
   - `rta_128feat` vs `hidden_probe_concat`: Dev AUROC 0.7790 vs 0.7990 ($\Delta = -0.0200$, CI entirely negative).
2. **Within-Example Candidate Discrimination:**
   - AUROC = 0.4891 [0.4499, 0.5271] is described strictly as **“not distinguishable from chance”** (as CI spans 0.50).
3. **PopQA Discrepancy vs. Hidden Probe:**
   - On PopQA, `rta_128feat` (AUROC 0.7037 dev, 0.7127 held-out) falls significantly behind `hidden_probe_concat` (0.7618 dev, 0.7518 held-out), showing that full hidden states preserve entity signals that scalar trajectories compress away.
4. **First-Difference Trajectory vs. Raw Per-Layer Features:**
   - Raw 128-feat (0.7804) vs. first-difference 124-feat (0.7668), $\Delta = -0.0135$: raw layer magnitudes carry more discriminative signal than trajectory shape/deltas alone.
5. **Truncation and Audit Limitations:**
   - Model truncation ($n\ge 12$) acts as an answer-side confound (confabulation rate 82.64% vs 70.85%; removing truncated answers shifts baseline AUROC by +0.0238).
   - The label audit is LLM-drafted and human-reviewed (84% agreement, $\kappa=0.7440$, $N=100$), not double-blind independent annotation.

---

### Section H: Full MLP Grid Search Runtime Analysis (Corrected & Frozen)

#### Corrected Fit-Count & Single-Threaded Timing
- **Inner fits are NOT multiplied by seeds:** Hyperparameter selection is performed across 80 configs over 3 inner folds for each outer fold on a single seed. Seeds ($S=3$) are applied only during final outer fold refitting and held-out training.
- **Exact Fit Count:**
  - Inner CV fits: $80\text{ configs} \times 3\text{ inner folds} \times 5\text{ outer folds} = \mathbf{1,200\text{ fits}}$.
  - Outer fold refits: $5\text{ outer folds} \times 3\text{ seeds} = \mathbf{15\text{ fits}}$.
  - Held-out refits: $1\text{ config} \times 3\text{ seeds} = \mathbf{3\text{ fits}}$.
  - **Total fits per model:** $1,200 + 15 + 3 = \mathbf{1,218\text{ fits}}$.
  - **Across M1 and M2 combined:** $1,218 \times 2 = \mathbf{2,436\text{ fits}}$.
- **Timing & Resource Estimation:**
  - Measured single-threaded CPU runtime is $\approx \mathbf{17\text{ s}}$ per fit for MLP training.
  - Total compute required: $1,218 \times 17\text{s} \approx 20,706\text{s} \approx 5.75\text{ CPU hours}$ per model.
  - Across 2 parallel worker processes: $\approx \mathbf{2.8\text{ hours}}$ wall-clock per model.
- **Protocol Decision:**
  - The MLP grid search remains **frozen** at the 24-config nested CV results to preserve computational parity with existing reported runs and avoid redundant compute expenditure. (The prior "convergence" narrative is completely dropped).

---

## 3. Revised Execution Phasing

```mermaid
flowchart TD
    subgraph Phase 1: Pre-K4 Local Prep & Packaging
        AssertHash["Assert SHA-256 ace3dc5b... on label_audit_sheet_1.csv"]
        CopyAudit["Copy to label_audit_sheet_reviewed.csv"]
        RunAudit["Run run_final_part4_audit_v2.py (Clopper-Pearson, 3 bounds)"]
        BuildK4Script["Write scripts/run_final_part1_m14_k4.py (strict inner PCA, checkpointing)"]
        BuildK4NB["Build kaggle_notebooks/k4_m14_rerun.ipynb & kaggle_package_v2.zip"]
        AssertHash --> CopyAudit --> RunAudit
        AssertHash --> BuildK4Script --> BuildK4NB
    end

    subgraph Phase 2: Kaggle K4 Execution
        BuildK4NB --> RunK4["Run K4 Notebook on Kaggle CPU (~50 min)"]
        RunK4 --> DownloadK4["Download nested_cv_results_m14_k4.json"]
    end

    subgraph Phase 3: Post-K4 Local Analyses
        DownloadK4 --> RunPaired["Run run_final_part1_paired_v2.py (7 pairs)"]
        DownloadK4 --> RunSelective["Run run_final_part3_selective_v2.py (M11, M12, M14 variants, Acc@Cov CIs)"]
        DownloadK4 --> RunAnswerSide["Run run_final_part4_answer_side_v2.py (Truncation 6 models, clean-label drops)"]
        DownloadK4 --> ReRunBounds["Re-run Section F bounds with final K4 M14 models"]
    end

    subgraph Phase 4: Final Synthesis & Packaging
        RunAudit --> AssembleReport["Run run_final_report_v2.py"]
        RunPaired --> AssembleReport
        RunSelective --> AssembleReport
        RunAnswerSide --> AssembleReport
        ReRunBounds --> AssembleReport
        AssembleReport --> FinalReport["final_protocol_report_v2.md (Rule-based Section 10)"]
        FinalReport --> ZipReview["Build rta_results_for_review_v2.zip"]
    end
```
