# Final Protocol Plan — RTA TMLR Submission

**Prepared:** 2026-10-31  
**Status:** AWAITING APPROVAL — do not run until approved  
**Environment:** RTX 2050 (4.29 GB VRAM total), Python 3.11 venv, Phi-2 4-bit

---

## 0. What We Took from the Prior Reports

### From `data_audit_report.md`
- **Leakage is real but negligible.** The old `StratifiedKFold` left 193 subject-overlap and 358 near-duplicate train/test contaminations. Enforcing `StratifiedGroupKFold` on 5,716 graph-connected components shifts 6-feature AUROC by only −0.0027 (0.7104 → 0.7077) and 128-feature AUROC by −0.0041 (0.7920 → 0.7879). The headline numbers are not inflated.
- **Splits are fixed.** `splits.json` (SHA-256 `3302f2f5…`) defines a held-out set of 1,185 examples (group-disjoint) and five outer dev folds of 963 examples each. This plan never touches held-out indices except in the final locked evaluation.
- **Hyperparameter contamination is unresolved.** The previously reported 0.7077 / 0.7879 used hyperparameters chosen on all-data stratified CV, so the dev-set estimate may be slightly optimistic. This plan fixes that with nested CV.
- **Question-side confounds reach 0.6640 AUROC** (combined: log-popularity, source, question-length, subject-frequency). Answer-side confounds are untested.
- **Label noise is small (2.12%)** and, when corrected, changes AUROC by ≤ 0.005 — within noise. The 95 lenient-flagged examples are kept as a sensitivity check (Part 4), not removed by default.
- **Source gap is large.** TriviaQA AUROC 0.717 vs PopQA 0.645 on dev out-of-fold. All pooled metrics must be reported broken out by source.
- **PopQA Q1 (< 130 pageviews) is near-chance (0.510 AUROC)**. RTA only works reliably in Q2–Q5.

### From `stage6_followup_analysis.md`
- **The Stage 6 selector anti-selects correct sampled candidates** in mixed pools (37.6% vs 42.9% random; pairwise accuracy 45.95%). The classifier was trained on greedy answers and does not transfer to T=0.8 sampled candidates.
- **Gated correction does not help over doing nothing.** At the best gate threshold (τ=0.7), net accuracy change CI is [−1.33%, +0.25%], straddling zero.
- **RTA is a strong abstention signal.** AURC 0.583 vs random 0.747 and final-layer 0.708. At 20% coverage, accuracy 53.33% vs 25.33% full-coverage — the strongest positive result. This motivates Part 3.
- **Within-example discriminability is below chance.** The classifier's between-example AUROC (0.696) is genuine, but its within-example discrimination for sampled candidates is not. Part 5 will quantify the gap between within-example and between-example AUROC formally.
- **Stage 6 paired gate margin:** The analysis reports "+5.75%, 69 of 1,200" as the stated target. The computed value in the existing file is "+5.79% CI [+3.75%, +7.83%]." Part 5 will recompute from raw `per_example` data and reconcile exactly.

---

## 1. Scripts to Be Created

> **Rule:** No existing file is modified. All new scripts go in `scripts/` and all new results go in `evaluation/results/`. All scripts are checkpointed (save per-fold/per-step and skip if already done).

| # | Script | Implements |
|---|--------|-----------|
| S1 | `scripts/run_final_part1_nested_cv.py` | Parts 1 & 2 — all classifiers, nested CV, metrics |
| S2 | `scripts/run_final_part3_selective.py` | Part 3 — selective prediction, AURC, risk-coverage curves |
| S3 | `scripts/run_final_part4_answer_side.py` | Part 4 — answer-side confounds, truncation, label sensitivity |
| S4 | `scripts/run_final_part5_knowledge.py` | Part 5 — knowledge vs correctness decomposition (CPU-only) |
| S5 | `scripts/run_final_part6_importance.py` | Part 6 — permutation importance, ablations, sequence test |
| S6 | `scripts/run_final_hidden_states.py` | Part 1.7 — GPU hidden-state extraction (one-off, run before S1) |
| S7 | `scripts/run_final_report.py` | Assembles `final_protocol_report.md` from all JSON logs |

All scripts append to `evaluation/results/final_protocol_log.json` (JSON-Lines format: one record per configuration tried).

---

## 2. Ordered Steps and Estimated Runtimes

### Pre-step: Timing calibration (measured on this machine)

| Measured | Value |
|---|---|
| 6-feature MLP, 150 epochs, N=3,852 | 27.9 s |
| 128-feature MLP, 150 epochs, N=3,852 | 20.6 s |
| Hidden state disk for 6,000 × 8 layers × 2 positions × fp16 | 0.492 GB |

---

### Step 0 — GPU hidden-state extraction (`run_final_hidden_states.py`)

**GPU.** One forward pass of 4-bit Phi-2 over all 6,000 examples, capturing hidden states at the last prompt token and last answer token for every 4th layer (layers 3, 7, 11, 15, 19, 23, 27, 31 — 8 layers, 0-indexed), saved as fp16 numpy arrays.

**Output:** `data/hidden_states/hidden_layer_{L}_prompt.npy` and `data/hidden_states/hidden_layer_{L}_answer.npy` for each of the 8 layers, plus `data/hidden_states/index.json` mapping row index → `example_idx`.

**VRAM budget:**
- Phi-2 4-bit: ~1.8 GB (measured from Stage 6 peak of 2,076 MB)
- Activation buffer for one batch: ~0.15 GB
- Peak: ~2.0 GB — well under 3 GB limit

**Checkpointing:** Progress saved every 100 examples to `data/hidden_states/checkpoint.json` (field: `last_completed_idx`). On restart, picks up from checkpoint.

**Disk usage:** 0.492 GB for states + ~2 MB for index files. Documented in log.

**Timing estimate:** At ~0.6 s/example (Stage 6 latency 6.99 s/example ÷ ~12 Phi-2 forward passes, scaled to single greedy pass), 6,000 examples ≈ **~1.0 h** (upper-bound). Only one tokenize-and-forward per example; no sampling overhead.

---

### Part 1+2 — All classifiers with nested CV (`run_final_part1_nested_cv.py`)

**CPU.** For each outer dev fold (5 folds × 963 test examples):
1. Runs inner 3-fold `StratifiedGroupKFold` on the outer train portion (3,852 examples).
2. Evaluates the grid on inner folds; picks best config by mean inner-fold AUROC.
3. Retrains best config with N seeds on full outer train fold.
4. Evaluates on the outer test fold (nested-CV test scores).

After all outer folds: trains one final model per seed on full dev set (4,815), evaluates on held-out (1,185).

Part 2 metrics computed from nested-CV out-of-fold predictions and from held-out predictions: AUROC, AUPRC (confabulated-positive and correct-positive), balanced accuracy at dev-optimal threshold, TPR at 5%/10% FPR, ECE. All with group-bootstrap CIs (B=2,000). Paired group-bootstrap CIs: RTA vs each baseline.

#### Feature sets

| ID | Name | Features | Tunable |
|----|------|----------|---------|
| M1 | `rta_6feat` | crystallization, smoothness, mlp_alignment, early_presence, final_entropy, final_rank_normalized | MLP grid |
| M2 | `rta_128feat` | prob×32 + entropy×32 + mlp_norm×32 + rank×32 per layer | MLP grid |
| M3 | `raw_max_prob` | max(prob_trajectory) as score, no training | — |
| M4 | `raw_entropy` | −mean(entropy_trajectory) as score, no training | — |
| M5 | `raw_mean_logprob` | mean over answer tokens of log(per_token_prob[tok][layer=-1]) | — |
| M6 | `logistic_raw3` | LogReg on M3+M4+M5, C by inner-CV | C ∈ {0.01,0.1,1,10,100} |
| M7 | `final_layer_only` | prob_traj[-1], entropy_traj[-1], mlp_norm_traj[-1], rank_traj[-1] | MLP grid |
| M8 | `question_confounds` | log(pop+1), is_popqa, char_len_q, tok_len_q, subj_freq | LogReg, C inner-CV |
| M9 | `answer_confounds` | char_len_a, tok_len_a, hit_token_cap, restates_q, first_token_top50 | LogReg, C inner-CV |
| M10 | `all_confounds` | M8 ∪ M9 | LogReg, C inner-CV |
| M11 | `confounds_plus_rta6` | M10 ∪ M1 | MLP grid |
| M12 | `confounds_plus_rta128` | M10 ∪ M2 | MLP grid |
| M13 | `hidden_probe_best_layer` | Best single layer (chosen by inner-CV), L2 LogReg | C inner-CV |
| M14 | `hidden_probe_concat` | Concatenated 8-layer hidden states, L2 LogReg | C inner-CV |
| M15 | `simplified_single_layer_probe` | Reproduced SEP logic on best inner-CV layer, labeled "simplified single-layer probe, not the original SEP method" | C inner-CV |

**Answer-side confound definitions for M9 (exact computation):**
- `char_len_a`: `len(model_answer)` in Unicode characters, no normalization.
- `tok_len_a`: `trajectory.n_answer_tokens` (stored in `LayerTrajectory` dataclass, always available).
- `hit_token_cap`: `int(trajectory.n_answer_tokens >= 12)`. The cap is 12 from `configs/config.yaml: max_new_tokens: 12`. No proxy needed — all examples have stored token counts.
- `restates_q`: `int(jaccard(set(model_answer.lower().split()), set(question.lower().split())) >= 0.4)`. Jaccard computed on whitespace-split token sets.
- `first_token_top50`: one-hot of length 51. Top-50 first-token IDs computed from `trajectory.answer_token_ids[0]` over the 4,815 dev-set examples only. Held-out first tokens outside the top-50 map to bucket 51 ("other").

#### MLP training grid (same budget for every model with tunable parameters)

```
width          ∈ {8, 16, 32, 64}      (4 values)
lr             ∈ {1e-4, 3e-4, 1e-3, 3e-3}  (4 values)
pos_weight_scale ∈ {0.5, 1.0, 1.5, 2.0, 3.0}  (5 values)
→ 4 × 4 × 5 = 80 configurations
```

`pos_weight` = `scale × (n_neg_train / n_pos_train)` computed per inner-fold split.

Training: 150 epochs, Adam, BCEWithLogitsLoss, batch_size=64.

#### Nested-CV training count (MLP models: M1, M2, M7, M11, M12, M15)

```
Inner CV: 5 outer folds × 3 inner folds × 80 grid configs = 1,200 runs per model
Final:    5 outer folds × 5 seeds                         =    25 runs per model
Total:                                                     = 1,225 runs per model
```

#### Timing estimate — FULL protocol (6 MLP models)

| Model | Runs | ~s/run | Subtotal |
|-------|------|--------|---------|
| M1 rta_6feat | 1,225 | 28 s | 9.5 h |
| M2 rta_128feat | 1,225 | 21 s | 7.1 h |
| M7 final_layer_only | 1,225 | 22 s | 7.5 h |
| M11 confounds+rta6 | 1,225 | 25 s | 8.5 h |
| M12 confounds+rta128 | 1,225 | 22 s | 7.5 h |
| M15 simplified_probe | 1,225 | 22 s | 7.5 h |
| LogReg models (M6,M8–M10,M13–M14) | ~155 each × 6 | <1 s | <0.1 h |
| **FULL total (Part 1+2):** | | | **~48.7 h** |

> **This exceeds 8 hours.** See reduced variant below.

---

### Part 3 — Selective prediction (`run_final_part3_selective.py`)

**CPU.** Uses nested-CV out-of-fold confabulation scores from Part 1. Computes:
- Risk-coverage curves (100 threshold steps) for 7 methods on held-out set
- AURC, accuracy at 100/80/60/40/20% coverage, group-bootstrap CIs (B=2,000)
- Breakdowns: TriviaQA, PopQA, PopQA popularity terciles (tercile boundaries computed on dev)

**Runtime: ~15 min.** CPU.

---

### Part 4 — Answer-side and label sensitivity (`run_final_part4_answer_side.py`)

**CPU.** Recomputes AUROC under three conditions using M1 (rta_6feat) nested-CV predictions:
1. Drop examples where `hit_token_cap == 1`. Report N removed, class balance after.
2. Evaluate on the subset with `hit_token_cap == 0`.
3. Drop 95 lenient-flagged examples (from `data_audit_results.json`). Note: "upper bound on label-noise effect, not a corrected-label scenario."

Spot-check: For 20 `label_audit_sheet.csv` rows with `lenient_match_flag == TRUE` and a non-empty `human_label`, compute truncation-proxy precision (how many are true truncations per human label).

**Runtime: ~10 min.** CPU.

---

### Part 5 — Knowledge vs correctness (`run_final_part5_knowledge.py`)

**CPU only.** Uses `stage6_gated_correction.json` already on disk.

1. **Within-example AUROC**: For each example with ≥1 correct and ≥1 incorrect candidate, compute AUROC over its k=5 candidates using `confab_prob` as score. Report mean over such examples with cluster-bootstrap CI (resampling examples, B=2,000).
2. **Between-example AUROC**: Compute per-example mean `confab_prob` and per-example mean candidate accuracy; compute AUROC over examples. Report with example-level bootstrap CI.
3. **Gap**: between-example minus within-example AUROC, with paired CI.
4. **Selector-vs-random gap** in mixed-pool examples, with cluster-bootstrap CI.
5. **Original-in-pool**: Count confabulated examples where `original_confab_prob < min(candidate confab_probs)` (original greedy answer scored lower = less confabulated than best sampled). Report whether fix counts match published table.
6. **Oracle rates by source and popularity tercile** (confabulated subset only), with CIs.
7. **Gate margin**: Recompute paired-bootstrap margin (tau=0.7 gated vs ungated) from raw `per_example` data. Fix to exact value (+5.75 pp, 69 of 1,200) and report separate CI. Reconcile with computed +5.79 pp in the existing file.

**Runtime: ~20 min.** CPU.

---

### Part 6 — Importance analysis (`run_final_part6_importance.py`)

**CPU.** Uses M2 (rta_128feat) models saved from Part 1 (one per outer fold × seed).

1. **Grouped permutation importance by layer block**: Permute features for layers 0–7 as block, 8–15, 16–23, 24–31 (4 blocks of 32 features each). B=200 permutation shuffles per block. Report drop in AUROC per block, with std.
2. **Grouped permutation importance by signal type**: Permute all 32 layers of one signal type (prob, entropy, mlp_norm, rank). Same B=200.
3. **Ablations**: For each signal type, zero out all 32 features of that type; for each layer block, zero out that block's 32 features; first half (layers 0–15) vs last half (layers 16–31).
4. **Sequence test**: First-difference features (127 features: feature[layer+1] − feature[layer] for each of 4 signals × 32 layers) vs raw 128. Train both on nested-CV and compare AUROC.
5. Summarize in plain language which layers and signal types carry signal, and whether trajectory shape (first-difference) or raw per-layer values carry more predictive value.

**Runtime: ~30 min.** CPU.

---

### Step 7 — Report assembly (`run_final_report.py`)

**CPU.** Reads all JSON outputs. Emits `evaluation/results/final_protocol_report.md` including the summary table, per-source/per-tercile breakdowns, the "Claims we can and cannot support" section, and flags for any result that differs from old stratified or Prompt 2 numbers. **~5 min.**

---

## 3. Cheaper Variant (Recommended for runs ≤ 8 h)

| Change | Full | Reduced | Impact |
|--------|------|---------|--------|
| Grid size | 4×4×5 = 80 | **2×4×3 = 24** (width {16,64}, lr all 4, pos_weight {0.5,1,2}) | Downward bias of ≤ 0.003 AUROC expected, equal for all models |
| Seeds | 5 | **3** | Wider std estimate; mean unbiased |
| M11/M12 inner CV | Full grid | **Reuse best config from M1/M2** (no inner CV for combined models) | Mild advantage for combined models; conservative for RTA standalone |
| M15 (simplified probe) | Full run | **Defer to second run** | Missing one baseline in first report; add note |

**Revised training count per MLP model (M1, M2, M7; reduced):**
```
Inner CV: 5 outer × 3 inner × 24 grid = 360 runs per model
Final:    5 outer × 3 seeds           =  15 runs per model
Total:                                 = 375 runs per model
```

**Revised timing — reduced protocol:**

| Step | Subtotal |
|------|---------|
| Step 0: GPU hidden states | ~1.0 h |
| M1 rta_6feat (375 runs × 28 s) | ~2.9 h |
| M2 rta_128feat (375 runs × 21 s) | ~2.2 h |
| M7 final_layer_only (375 runs × 22 s) | ~2.3 h |
| M11/M12 (30 runs × 25 s) | ~0.2 h |
| All LogReg models | <0.1 h |
| Parts 3–6, report | ~1.3 h |
| **Reduced total (M15 deferred):** | **~10.0 h** |
| Minus M7 if deferred too: | ~7.7 h |

> To strictly fit 8 hours: defer M7 (final_layer_only) and M15 (simplified_probe) to a second run. First run includes M1, M2, all LogReg/LogReg-based models, all confound analyses, Parts 3–6. Second run adds M7 and M15.

**What changes scientifically:** None of the primary RTA vs confound comparisons change. M7 is a secondary baseline (final-layer supervised), and M15 is explicitly labeled not-the-original-SEP. Deferring them delays but does not compromise the primary claims.

---

## 4. Disk and VRAM Summary

| Resource | Estimate |
|----------|---------|
| `data/hidden_states/` (8 layers × 2 positions × 6,000 examples × 2,560 dim × fp16) | **0.49 GB** |
| `final_protocol_log.json` | ~5–15 MB |
| Temporary model checkpoints (5 folds × 3 seeds × MLP state dicts) | ~50 MB |
| Peak VRAM (Phi-2 4-bit + activation buffer) | **~2.0 GB** — under 3 GB limit |

---

## 5. Checkpointing Strategy

| Step | Checkpoint file | Resume logic |
|------|-----------------|-------------|
| Step 0 hidden states | `data/hidden_states/checkpoint.json` | Skip indices 0..last_completed_idx |
| Part 1 inner CV | `evaluation/results/final_protocol_log.json` | Skip (model_id, outer_fold, inner_fold, config_hash) tuples already logged |
| Part 1 final models | `evaluation/results/final_protocol_log.json` | Skip (model_id, outer_fold, seed) tuples already logged |
| Parts 3–6 | `evaluation/results/part{N}_checkpoint.json` | If output file exists and passes hash check, skip |

---

## 6. Reporting Integrity Rules (Carried Forward from Protocol)

1. **Held-out set accessed once, after all choices are frozen.** The `held_out_indices` from `splits.json` are only read inside the final evaluation block, which executes after all outer-fold CV completes.
2. **No p-values.** All uncertainty expressed as group-bootstrap CIs (B=2,000, resampling group IDs).
3. **If anything changes after seeing held-out results**, both versions are reported and labeled.
4. **Old numbers flagged.** Report will note deviations from stratified-CV numbers (0.7104/0.7920) and Prompt 2 grouped-CV numbers (0.7077/0.7879).
5. **Language constraints.** No "robust", "proves", or "genuine" in the report. Every claim names its comparison and CI.

---

## 7. Approval Checklist

Please confirm each item before proceeding:

- [ ] **Protocol variant:** `[A] Reduced (24-config grid, 3 seeds, M7+M15 deferred to run 2)` or `[B] Full (80 configs, 5 seeds, ~49 h)`
- [ ] **M7 deferral OK?** Final-layer-only supervised classifier deferred to second run?
- [ ] **M15 deferral OK?** Simplified single-layer probe deferred?
- [ ] **GPU model cache:** Phi-2 4-bit is at `.hf_cache/` from previous stages — confirm same checkpoint (`microsoft/phi-2`).
- [ ] **Truncation spot-check IDs:** Are specific example IDs for the 20-example truncation precision check available in your notes, or should we use the 20 `label_audit_sheet.csv` rows with `human_label` ≠ `""` and `lenient_match_flag == TRUE`?
- [ ] **Part 5 gate margin:** Accept recomputing from raw `per_example` data and reporting the exact number (even if it differs from "69 of 1,200 / +5.75 pp")?

**→ Reply with your choices to start the runs.**

