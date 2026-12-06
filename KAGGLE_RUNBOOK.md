# KAGGLE RUNBOOK — RTA Final Protocol Experiments

> **Protocol:** Nested grouped CV, group-bootstrap CIs (B=2000), no p-values.  
> Splits are fixed: `splits.json` SHA-256 `3302f2f5…` (full hash in the file).  
> Do not modify any existing project file; add outputs only.

---

## 0. One-time setup: upload the dataset

1. Unzip `kaggle_package.zip` locally.
2. Go to **Kaggle → Datasets → New Dataset**.
3. Upload the unzipped folder.
4. **Dataset slug (exact name):** `rta-final-data`  
   The notebooks reference `/kaggle/input/rta-final-data/` verbatim.
5. Visibility: **Private** (contains unpublished research data).

---

## 1. Notebook K1 — Hidden-State Extraction

| Setting | Value |
|---|---|
| **File** | `kaggle_notebooks/k1_hidden_states.ipynb` |
| **Accelerator** | **GPU T4** (required; model will OOM on CPU) |
| **Internet** | **ON** (required on first run to download Phi-2 ~5 GB) |
| **Session length** | 9 h (Kaggle max) |
| **Estimated runtime** | **~1 h** |
| **RAM needed** | ~6 GB system + ~2 GB VRAM |

### Datasets to attach
| Name | Mount point |
|---|---|
| `rta-final-data` | `/kaggle/input/rta-final-data` |

### What K1 does
One GPU forward pass over all 6,000 QA examples using 4-bit Phi-2.
Saves `hidden_layer_{L}_{pos}.npy` (fp16, shape 6000×2560) for 8 layers × 2 positions
= 16 files ≈ **0.49 GB** total, plus metadata and checkpoint files.

### Checkpointing
Saves progress every 100 examples. If the session restarts, **re-run Cell 4**
from scratch — the checkpoint file is detected automatically and extraction resumes.

### After K1 finishes
1. In the **Output** tab, download the `hidden_states/` directory.
2. Upload it as a new Kaggle dataset:
   - **Dataset slug:** `rta-hidden-states`
   - Visibility: Private
3. This dataset becomes an input for K3.

> [!IMPORTANT]
> K3 reads K1's output from `/kaggle/input/rta-hidden-states/` — **not** from
> `/kaggle/working/`. You must create the `rta-hidden-states` dataset before running K3.

---

## 2. Notebook K2a — Nested CV: Primary RTA Models (M1, M2)

| Setting | Value |
|---|---|
| **File** | `kaggle_notebooks/k2a_nested_cv.ipynb` |
| **Accelerator** | **None (CPU)** |
| **Internet** | **OFF** |
| **Session length** | 9 h |
| **Estimated runtime** | **~45–55 min** (4 workers; fine-grained fold × config parallelization) |
| **RAM needed** | ~6 GB peak (M2 with 4 workers) |

### Datasets to attach
| Name | Mount point |
|---|---|
| `rta-final-data` | `/kaggle/input/rta-final-data` |

### Models covered
- **M1 (rta_6feat)**: 6 trajectory shape descriptors (MLP grid: 24 configs, 3 seeds)
- **M2 (rta_128feat)**: 128 layer-wise features (prob, entropy, norm, rank × 32 layers)

### After K2a finishes
1. Download `evaluation/results/` from the Output tab.
2. Upload as a Kaggle dataset:
   - **Dataset slug:** `rta-k2a-results`
   - Visibility: Private
3. This dataset becomes an input for K2b (and can be attached directly to K3).

---

## 3. Notebook K2b — Nested CV: Confounds & Baselines (M7, M11, M12, M3–M6, M8–M10)

| Setting | Value |
|---|---|
| **File** | `kaggle_notebooks/k2b_nested_cv.ipynb` |
| **Accelerator** | **None (CPU)** |
| **Internet** | **OFF** |
| **Session length** | 9 h |
| **Estimated runtime** | **~70–80 min (~1.2–1.3 h)** (4 workers) |
| **RAM needed** | ~6 GB peak |

### Datasets to attach
| Name | Mount point | Source |
|---|---|---|
| `rta-final-data` | `/kaggle/input/rta-final-data` | Initial dataset upload |
| `rta-k2a-results` | `/kaggle/input/rta-k2a-results` | Output dataset from K2a |

### Models covered
- **M7 (final_layer_only)**: 4 final layer features (MLP grid: 24 configs, 3 seeds)
- **M11 (confounds_plus_rta6)**: 60 confounds + 6 RTA (MLP grid: 24 configs, 3 seeds)
- **M12 (confounds_plus_rta128)**: 60 confounds + 128 RTA (MLP grid: 24 configs, 3 seeds)
- **M3 (raw_max_prob)**: Final layer max prob (no training)
- **M4 (raw_entropy)**: Negative final layer entropy (no training)
- **M5 (raw_mean_logprob)**: Mean answer token logprob (no training)
- **M6 (logistic_raw3)**: Logistic regression on M3–M5
- **M8 (question_confounds)**: Question length, popularity, source, subject freq
- **M9 (answer_confounds)**: Answer length, token cap flag, question overlap, top-50 first tokens
- **M10 (all_confounds)**: Combined question & answer confounds (60 features)

### Checkpointing and resuming
- In K2b, Cell 3 automatically copies K2a results into `/kaggle/working/evaluation/results/`, ensuring M1 and M2 are seamlessly preserved.
- Every completed model-fold trial is logged to `final_protocol_log.json`.
- Completed models are automatically loaded via `load_log()`, so re-running K2b skips already finished models.

### After K2b finishes
1. Download `evaluation/results/` from the Output tab.
2. Upload as a Kaggle dataset:
   - **Dataset slug:** `rta-k2-results`
   - Visibility: Private
3. This dataset contains all dev/held-out results for M1–M12, ready for K3.

---

## 4. Notebook K3 — Probes, Selective Prediction & Final Report

| Setting | Value |
|---|---|
| **File** | `kaggle_notebooks/k3_analysis.ipynb` |
| **Accelerator** | **None (CPU)** |
| **Internet** | **OFF** |
| **Session length** | 9 h |
| **Estimated runtime** | **~1.2–1.5 h** |
| **RAM needed** | ~6 GB peak (M14 concat probe, 40960 features) |

### Datasets to attach
| Name | Mount point | Source |
|---|---|---|
| `rta-final-data` | `/kaggle/input/rta-final-data` | Initial dataset upload |
| `rta-hidden-states` | `/kaggle/input/rta-hidden-states` | K1 output dataset |
| `rta-k2-results` | `/kaggle/input/rta-k2-results` | K2b output dataset |

> [!NOTE]
> Attach **only `rta-k2-results`** to K3. Notebook K2b already integrates and validates all results from K2a into `rta-k2-results`.

### What K3 does

| Cell | Script | Est. time |
|---|---|---|
| 3 | M13, M14, M15 — hidden-state probes (nested CV, LogReg) | ~20 min |
| 4 | Part 3: Risk-coverage curves, AURC, selective prediction | ~25 min |
| 5 | Part 4: Answer-side / label sensitivity | ~8 min |
| 6 | Part 5: Knowledge vs. answer-correctness decomposition | ~12 min |
| 7 | Part 6: Importance analysis (128-feat model) | ~18 min |
| 8 | Report assembly → `final_protocol_report.md` | ~3 min |
| 9 | Final verification: list all outputs with sizes | <1 min |

### Notes on specific analyses

**M14 timing measurement:**
The script automatically times fold 0 for M14 (40960 features) and prints
an estimated total runtime.  If it exceeds the session budget, note the estimate
in the runbook and re-run with `--models M14` alone.

**Part 4, Step 5 (truncation spot-check) DEFERRED:**
Human labels from `label_audit_sheet.csv` are not yet finalized.
The output JSON records this deferral explicitly.  Run manually once labels exist.

**Gate margin (Part 5):**
The script recomputes the paired gate margin from raw `per_example` data in
`stage6_gated_correction.json`.  If the result differs from the stated +5.75 pp / 69
examples, both values are reported and the discrepancy is noted in the report.

**Bootstrap CIs:**
All CIs are group-bootstrap (resample `group_ids`), B=2000.
No p-values are reported anywhere.  The report contains only CIs and descriptive
statements.

### After K3 finishes
Download the full `evaluation/results/` directory.  The key deliverable is
`final_protocol_report.md`.

---

## 4b. Notebook K4 — M14 Probe Rerun (Full 40k & Fold-Strict PCA)

| Setting | Value |
|---|---|
| **File** | `kaggle_notebooks/k4_m14_rerun.ipynb` |
| **Accelerator** | **None (CPU)** |
| **Internet** | **OFF** |
| **Session length** | 9 h |
| **Estimated runtime** | **~45–50 min** |
| **RAM needed** | ~1 GB (full 40,960 matrix occupies 0.98 GB, well within 30 GB CPU RAM) |

### Datasets to attach
| Name | Mount point | Source |
|---|---|---|
| `rta-final-data` | `/kaggle/input/rta-final-data` | Initial dataset upload (or updated `rta-final-data-v2`) |
| `rta-hidden-states` | `/kaggle/input/rta-hidden-states` | K1 output dataset |
| `rta-k2-results` | `/kaggle/input/rta-k2-results` | K2b output dataset |
| `rta-k3-results` | `/kaggle/input/rta-k3-results` | K3 output dataset |

### What K4 does
1. **m14_full_40k:** Runs full 40,960-dimensional LogisticRegression with identical configuration and C grid as M13 under 5-fold outer, 3-fold inner StratifiedGroupKFold nested CV.
2. **m14_fold_strict_pca:** Runs PCA(256) fitted strictly inside each inner training fold and each outer training fold (zero outer-fold test data leakage).
3. **m14_k3_baseline:** Incorporates original K3 baseline with global PCA(256) for direct parity comparison.
4. Checkpoints after each outer fold to `/kaggle/working/m14_k4_checkpoint.json`.
5. Logs all solver `ConvergenceWarning` occurrences.

### After K4 finishes
Download the following files from `/kaggle/working/`:
- `nested_cv_results_m14_k4.json`
- `m14_k4_oof_predictions.json`
- `m14_k4_heldout_predictions.json`
- `m14_k4_checkpoint.json`

---

## 5. Download checklist

| After | Download | Purpose |
|---|---|---|
| K1 | `hidden_states/` directory | Upload as `rta-hidden-states` for K3 |
| K2a | `evaluation/results/` directory | Upload as `rta-k2a-results` for K2b |
| K2b | `evaluation/results/` directory | Upload as `rta-k2-results` for K3 |
| K3 | `evaluation/results/` directory | Final results and report (`final_protocol_report.md`) |

---

## 6. Dependency diagram

```
rta-final-data (upload once)
       │
       ├──→ K1 (GPU T4, Internet ON)
       │         └──→ rta-hidden-states (dataset) ───────────────┐
       │                                                         │
       ├──→ K2a (CPU, Internet OFF)                              │
       │         └──→ rta-k2a-results (dataset)                  │
       │                   │                                     │
       ├──→ K2b (CPU) ←────┘                                     │
       │         └──→ rta-k2-results (dataset) ────────────┐     │
       │                                                   │     │
       └──→ K3 (CPU, Internet OFF) ←───────────────────────┴─────┘
                    └──→ final_protocol_report.md
```

---

## 7. Protocol deviations from local plan

The following changes were made to fit the Kaggle environment.
All are explicitly noted in the output files.

| Change | Reason | Impact on protocol |
|---|---|---|
| Relative paths everywhere; `KAGGLE_MODE=1` env switch governs dataset path | Kaggle mounts at `/kaggle/input/`, not `E:\RTA_Project\` | None — same data |
| `src.utils.setup_environment` monkey-patched to no-op | Kaggle does not have RTX 2050; the call would fail | None — no GPU-specific setup needed for CPU models |
| `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)` per worker | Prevent CPU over-subscription with 4 joblib workers on 4-core Kaggle machine | None — same computation |
| M14 timing measured on fold 0 before full run | Unknown Kaggle CPU speed | Adds ~1 min overhead; reported explicitly |
| Part 4 Step 5 deferred | Human labels not yet available | Noted in output; run locally when labels exist |
| K1 Internet ON (first run only) | Phi-2 weights not pre-cached | Required to download ~5 GB; subsequent runs can use cache |

---

## 8. Troubleshooting

**K1 OOM:** Ensure GPU T4 is selected (not None). Peak VRAM is ~2.0 GB; T4 has 16 GB.

**K1 download fails:** Ensure Internet is ON. Phi-2 weights (~5 GB) download on first run.

**K2a/K2b interruption:** If a run is interrupted, re-running automatically resumes: completed models are detected by `load_log()` and skipped.

**K3 "rta-hidden-states not found":** Verify the dataset slug matches exactly and that K1 completed without errors.

**K3 "rta-k2-results not found":** Verify K2b completed and the dataset was uploaded with the exact slug `rta-k2-results`.

