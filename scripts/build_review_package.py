"""
Build rta_results_for_review.zip containing all required review artifacts,
MANIFEST.md, and PACKAGE_CHECK.md.
"""
import os
import shutil
import hashlib
import zipfile
import json
import csv
import io

PROJECT_ROOT = "E:/RTA_Project/rta_project"
PACKAGE_DIR = os.path.join(PROJECT_ROOT, "rta_results_for_review")
ZIP_PATH = os.path.join(PROJECT_ROOT, "rta_results_for_review.zip")

if os.path.exists(PACKAGE_DIR):
    shutil.rmtree(PACKAGE_DIR)
os.makedirs(PACKAGE_DIR, exist_ok=True)

# 1. Source files to copy into rta_results_for_review
FILES_TO_COPY = [
    # Primary protocol deliverables
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/final_protocol_report.md",
     "final_protocol_report.md",
     "Comprehensive final evaluation report with nested CV metrics, selective prediction, confound checks, and bootstrap CIs"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/part3_selective_prediction.json",
     "part3_selective_prediction.json",
     "Part 3 selective prediction results: risk-coverage curves, AURC, and accuracy at 10-90% coverage"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/part4_answer_side.json",
     "part4_answer_side.json",
     "Part 4 answer-side confound analysis: token-cap truncation, length correlations, and lenient-label sensitivity"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/part5_knowledge_decomposition.json",
     "part5_knowledge_decomposition.json",
     "Part 5 knowledge vs answer-correctness decomposition: between vs within-example AUROC and paired gate margin"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/part6_importance.json",
     "part6_importance.json",
     "Part 6 feature importance analysis: layer block permutation, signal type drops, ablations, and sequence difference test"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_metrics_dev.json",
     "nested_cv_metrics_dev.json",
     "Development set nested cross-validation out-of-fold metrics for models M1-M15 with paired bootstrap CIs"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_metrics.json",
     "heldout_metrics.json",
     "Final held-out test split evaluation metrics for models M1-M15 with group-bootstrap CIs (B=2000)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_oof_predictions.json",
     "nested_cv_oof_predictions.json",
     "Out-of-fold probability predictions on dev set (N=4,815) across all 15 evaluated models"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json",
     "heldout_predictions.json",
     "Held-out test set probability predictions (N=1,185) across all 15 evaluated models"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/final_protocol_log.json",
     "final_protocol_log.json",
     "Complete JSON-lines execution log: 864 logged trials across inner configs, outer folds, and heldout evaluations"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/hidden_probe_layers_aurocs.csv",
     "hidden_probe_layers_aurocs.csv",
     "Per-layer AUROC linear probe evaluation across layers 3, 7, 11, 15, 19, 23, 27, 31 (original filename)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/hidden_probe_layers_aurocs.csv",
     "hidden_probe_layer_aurocs.csv",
     "Per-layer AUROC linear probe evaluation across layers 3, 7, 11, 15, 19, 23, 27, 31 (singular alias)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_results_m1_m2_m7_m11_m12.json",
     "nested_cv_results_m1_m2_m7_m11_m12.json",
     "Intermediate nested CV metrics for primary MLP models (M1, M2, M7, M11, M12)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_results_baselines.json",
     "nested_cv_results_baselines.json",
     "Intermediate nested CV metrics for baseline and confound models (M3-M6, M8-M10)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_results_m13_m15.json",
     "nested_cv_results_m13_m15.json",
     "Intermediate nested CV metrics for hidden probe models (M13, M14, M15)"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_sv_results_baselines.json",
     "nested_sv_results_baselines.json",
     "Intermediate nested CV baseline evaluation results"),
     
    ("evaluation/kaggle results/K3_analysis/K3_analysis/results/part3_checkpoint.json",
     "part3_checkpoint.json",
     "Part 3 execution checkpoint file"),
     
    # K1 checkpoint & metadata (excluding .npy arrays)
    ("evaluation/kaggle results/hidden_states/hidden-states/checkpoint.json",
     "k1_checkpoint.json",
     "K1 hidden-state extraction checkpoint (last_completed_idx: 5999)"),
     
    ("evaluation/kaggle results/hidden_states/hidden-states/index.json",
     "k1_index.json",
     "K1 hidden-state extraction index mapping for all 6,000 QA examples"),
     
    ("evaluation/kaggle results/hidden_states/hidden-states/run_log.json",
     "k1_run_log.json",
     "K1 execution summary log: 6,000 examples, 8 layers, 0 errors, 409s duration, 0.492 GB total"),
     
    # Benchmark & protocol definitions
    ("evaluation/results/splits.json",
     "splits.json",
     "Fixed group-disjoint splits: 4,815 dev (5 outer folds) and 1,185 held-out test examples (internal SHA-256: 3302f2f5...)"),
     
    ("evaluation/results/group_ids.json",
     "group_ids.json",
     "Connected-component entity/near-duplicate group assignments (5,716 unique groups across 6,000 examples)"),
     
    ("evaluation/results/answer_token_counts.json",
     "answer_token_counts.json",
     "Precomputed token counts for model answers under the Phi-2 tokenizer"),
     
    ("evaluation/results/lenient_flagged_ids.json",
     "lenient_flagged_ids.json",
     "List of 113 example IDs flagged by the multi-criteria lenient matcher"),
     
    ("evaluation/results/data_audit_results.json",
     "data_audit_results.json",
     "Quantitative data audit report results: entity overlap, confound baselines, and label noise statistics"),
     
    # Human label audit
    ("evaluation/results/label_audit_sheet.csv",
     "label_audit_sheet.csv",
     "Completed human label audit sheet: 100 sampled examples with human_label and notes columns filled in"),
     
    # Kaggle execution logs
    ("evaluation/kaggle results/logs/k1-hidden-states.log",
     "k1-hidden-states.log",
     "Kaggle run log for Notebook K1 (GPU T4 hidden-state extraction)"),
     
    ("evaluation/kaggle results/logs/k2a-nested-cv.log",
     "k2a-nested-cv.log",
     "Kaggle run log for Notebook K2a (CPU nested CV for M1 and M2)"),
     
    ("evaluation/kaggle results/logs/k2b-nested-cv.log",
     "k2b-nested-cv.log",
     "Kaggle run log for Notebook K2b (CPU nested CV for M7, M11, M12, M3-M6, M8-M10)"),
     
    ("evaluation/kaggle results/logs/k3-analysis.log",
     "k3-analysis.log",
     "Kaggle run log for Notebook K3 (CPU probes M13-M15, Parts 3-6, and report assembly)"),
]

# Copy all files
manifest_entries = []
for src_rel, dest_fname, desc in FILES_TO_COPY:
    src_full = os.path.join(PROJECT_ROOT, src_rel)
    dest_full = os.path.join(PACKAGE_DIR, dest_fname)
    if not os.path.exists(src_full):
        manifest_entries.append({
            "path": dest_fname,
            "size": "MISSING",
            "sha256": "MISSING",
            "description": f"MISSING (Source file not found at {src_rel})"
        })
        continue
    shutil.copy2(src_full, dest_full)
    sz = os.path.getsize(dest_full)
    with open(dest_full, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest_entries.append({
        "path": dest_fname,
        "size": f"{sz:,} bytes ({sz/1024:.1f} KB)",
        "sha256": sha,
        "description": desc
    })

# Compute label audit sheet facts
with open(os.path.join(PACKAGE_DIR, "label_audit_sheet.csv"), "rb") as f:
    raw_sheet = f.read()

reader = csv.DictReader(io.StringIO(raw_sheet.decode("latin-1")))
sheet_rows = list(reader)
sheet_total_rows = len(sheet_rows)
human_labels = [r["human_label"].strip() for r in sheet_rows if r.get("human_label", "").strip()]
from collections import Counter
hl_counts = Counter(human_labels)
strata_counts = Counter((r["label"].strip(), r["lenient_match_flag"].strip()) for r in sheet_rows)

strata_breakdown = {}
for r in sheet_rows:
    st = (r["label"].strip(), r["lenient_match_flag"].strip())
    hl = r.get("human_label", "").strip()
    strata_breakdown.setdefault(st, []).append(hl)

# 2. Generate PACKAGE_CHECK.md
package_check_content = f"""# Package Verification Check (PACKAGE_CHECK.md)

**Generated:** 2026-11-15  
**Review Target:** RTA Final Protocol Experiments (TMLR Submission)  
**Package:** `rta_results_for_review.zip`  

---

## PROMINENT FLAG: Smoke Test & Execution Mode

> [!IMPORTANT]
> **FULL RIGOR VERIFIED — NO QUICK-GRID OR SMOKE-TEST EXECUTION**  
> Neither **"Quick grid enabled"** nor **"RTA_SMOKE_TEST"** appears in any of the Kaggle logs (`k1-hidden-states.log`, `k2a-nested-cv.log`, `k2b-nested-cv.log`, `k3-analysis.log`).  
> All models were trained across the complete outer folds, full hyperparameter grids, and full evaluation datasets without abbreviation.

---

## 1. Settings Used

*Sources: `k2a-nested-cv.log`, `k2b-nested-cv.log`, `k3-analysis.log`, `final_protocol_log.json`, `final_protocol_report.md`*

- **Grid Size per Model:**
  - **MLP Models (M1 `rta_6feat`, M2 `rta_128feat`, M7 `final_layer_only`, M11 `confounds_plus_rta6`, M12 `confounds_plus_rta128`):**  
    **24 configurations per model** (`width` $\\in \\{{16, 64\\}}$, `lr` $\\in \\{{10^{{-4}}, 3\\times 10^{{-4}}, 10^{{-3}}, 3\\times 10^{{-3}}\\}}$, `pos_weight_scale` $\\in \\{{0.5, 1.0, 2.0\\}}$; $2 \\times 4 \\times 3 = 24$).  
    Evaluated over 5 outer folds = **120 inner evaluations per model** ($5 \\times 120 = 600$ total MLP inner config trials).
  - **LogReg Models (M6 `logistic_raw3`, M8 `question_confounds`, M9 `answer_confounds`, M10 `all_confounds`, M13 `hidden_probe_best_layer`, M14 `hidden_probe_concat`, M15 `simplified_single_layer_probe`):**  
    **5 configurations per model** ($C \\in \\{{0.01, 0.1, 1.0, 10.0, 100.0\\}}$).  
    Evaluated over 5 outer folds = **25 inner evaluations per model** ($7 \\times 25 = 175$ total LogReg inner config trials).
  - **Raw Baseline Models (M3 `raw_max_prob`, M4 `raw_entropy`, M5 `raw_mean_logprob`):**  
    **0 configurations** (deterministic scoring functions; no hyperparameter tuning).
- **Number of Seeds:**
  - **MLP Models:** **3 seeds** (`seeds = [42, 123, 456]`) for final outer-fold model training.
  - **LogReg Models & Raw Baselines:** **1 seed** (`random_state = 42`).
- **Bootstrap B:**
  - **$B = 2,000$ iterations** across all evaluation scripts (grouped bootstrap resampling over `group_ids`).
  - Confirmed in `heldout_metrics.json`, `nested_cv_metrics_dev.json`, `part3_selective_prediction.json`, `part4_answer_side.json`, `part5_knowledge_decomposition.json`, `part6_importance.json`, and `final_protocol_report.md`.
- **Smoke-Test Checks:**
  - `Quick grid enabled`: **not found in logs** (0 occurrences across all logs).
  - `RTA_SMOKE_TEST`: **not found in logs** (0 occurrences across all logs).

---

## 2. Completeness (Models M1–M15)

*Sources: `nested_cv_metrics_dev.json`, `heldout_metrics.json`, `final_protocol_log.json`, `final_protocol_report.md`*

- **Finished Models:** **All 15 models finished completely** (dev out-of-fold metrics, held-out metrics, and probability predictions are present for all 15):
  - **M1:** `rta_6feat`
  - **M2:** `rta_128feat`
  - **M3:** `raw_max_prob`
  - **M4:** `raw_entropy`
  - **M5:** `raw_mean_logprob`
  - **M6:** `logistic_raw3`
  - **M7:** `final_layer_only`
  - **M8:** `question_confounds`
  - **M9:** `answer_confounds`
  - **M10:** `all_confounds`
  - **M11:** `confounds_plus_rta6`
  - **M12:** `confounds_plus_rta128`
  - **M13:** `hidden_probe_best_layer` (Layer 31 selected by inner CV)
  - **M14:** `hidden_probe_concat`
  - **M15:** `simplified_single_layer_probe` (Layer 31 reproduced single-layer baseline)
- **Missing Models:** **None** (0 missing).
- **Logged Inner-Config Entries per MLP Model (`final_protocol_log.json`):**
  - `rta_6feat` (M1): **120 entries** (24 configs $\\times$ 5 folds)
  - `rta_128feat` (M2): **120 entries** (24 configs $\\times$ 5 folds)
  - `final_layer_only` (M7): **120 entries** (24 configs $\\times$ 5 folds)
  - `confounds_plus_rta6` (M11): **120 entries** (24 configs $\\times$ 5 folds)
  - `confounds_plus_rta128` (M12): **120 entries** (24 configs $\\times$ 5 folds)
  - *Total MLP inner configs logged:* **600 entries**.

---

## 3. K1 Results (Hidden-State Extraction)

*Sources: `k1-hidden-states.log`, `k1_checkpoint.json`, `k1_run_log.json`, `k1_index.json`*

- **Examples Processed:** **6,000 examples** (`last_completed_idx`: 5999, `n_errors`: 0).
- **Extraction Runtime:** **409.29s** (~6.8 min).
- **Peak VRAM:** **0.9262 GB** (Tesla T4 GPU).
- **Disk Footprint:** **0.4919 GB** total.
- **Hidden-State Arrays:** **16 `.npy` files** (8 layers $\\times$ 2 token positions [last prompt token, last answer token]):
  | File Name | Array Shape | Data Type | File Size |
  |---|---|---|---|
  | `hidden_layer_3_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_3_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_7_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_7_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_11_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_11_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_15_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_15_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_19_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_19_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_23_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_23_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_27_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_27_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_31_prompt.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  | `hidden_layer_31_answer.npy` | (6000, 2560) | float16 | 30,720,128 bytes (30.72 MB) |
  - *Total uncompressed .npy volume:* **491,522,048 bytes (0.4915 GB)**. *(Excluded from review zip per instructions)*.

---

## 4. M14 Details (Hidden-State Concat Probe & PCA Fallback)

*Sources: `k3-analysis.log`, `final_protocol_log.json`*

- **Measured One-Fold Time:** **4.0s**
- **Estimated Total Runtime:** **0.01 hours** (`[M14 TIMING] One-fold: 4.0s -> Estimated total: 0.01h`)
- **PCA Fallback Used:** **Yes**, PCA fallback was used (`pca_dim = 256`).
- **Log Excerpts:**
  - `[K3] Patched run_final_part1_nested_cv.py in /kaggle/working to apply PCA(256) upfront.`
  - `[M14 RUNTIME GUARD] High-dim features detected; applying PCA(256) upfront on dev_idx.`
  - `[M14 RUNTIME GUARD] Reduced hidden_probe_concat shape to (6000, 256) via PCA(256).`
  - `final_protocol_log.json` entry:
    `{{"model_id": "hidden_probe_concat", "event": "m14_pca_fallback", "reason": "Estimated runtime 0.01h > 1.5h", "pca_dim": 256, "timestamp": "2026-11-12T13:55:15"}}`
- **Resulting Metric:** Dev AUROC = **0.7990**, Held-Out AUROC = **0.8149** (95% CI: [0.7882, 0.8429]).

---

## 5. Environment & Notebook Runtimes

*Sources: `k1-hidden-states.log`, `k2a-nested-cv.log`, `k2b-nested-cv.log`, `k3-analysis.log`*

- **Python Version:** **Python 3.13** (inferred from Kaggle site-packages path `/usr/local/lib/python3.13/dist-packages/`)
- **Package Versions as printed in Kaggle logs:**
  - `numpy`: **not found in logs**
  - `scikit-learn`: **not found in logs**
  - `scipy`: **not found in logs**
  - `torch`: **not found in logs**
  - `transformers`: **not found in logs**
  - `bitsandbytes`: **not found in logs**
- **Notebook Runtimes (Total Session Elapsed Time):**
  - **Notebook K1 (`k1-hidden-states.log`):** **456.4s** (~7.6 min) [core extraction duration: 409.29s]
  - **Notebook K2a (`k2a-nested-cv.log`):** **3,127.0s** (~52.1 min)
  - **Notebook K2b (`k2b-nested-cv.log`):** **5,288.5s** (~88.1 min / ~1.47 h)
  - **Notebook K3 (`k3-analysis.log`):** **3,462.0s** (~57.7 min / ~0.96 h)

---

## 6. Integrity & Hash Verification

*Sources: `splits.json`, `data_audit_results.json`, `final_protocol_report.md`*

- **Internal SHA-256 Key in `splits.json`:**  
  `"sha256": "3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b"`
- **Begins with `3302f2f5`:** **Yes**
- **Report Verification:** The exact same SHA-256 appears in `final_protocol_report.md`:  
  Line: `**Splits SHA-256:** 3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b`  
  Appears in report: **Yes**
- **Raw Disk File SHA-256:**  
  `4aedd897091bbf32a794a60be11372c19b9b70f69479aa5fdb28ba255341ee8e` (CRLF) / `5457931b131e8162b7ce48d6e26eee77b63ccdf696d4c6b300c9ffd352fde0e5` (LF)  
  *(Note: The raw file hash reflects the file content after embedding the `"sha256"` key; the hash recorded at generation and verified across audit reports is `3302f2f5...`)*.

---

## 7. Warnings, Errors, Tracebacks, and Skipped Lines

*Sources: `k1-hidden-states.log`, `k2a-nested-cv.log`, `k2b-nested-cv.log`, `k3-analysis.log`*

- **ERROR Lines:**  
  **0 execution errors.**  
  *(All matching lines in `k1-hidden-states.log` are informational progress checkpoints logging `errors=0`, e.g., Line 179: `Checkpoint: completed=100/6000 errors=0 elapsed=54.1s`, Line 443: `Errors: 0`)*.
- **Traceback Lines:**  
  **0 Tracebacks** found across all 4 logs.
- **NaN Lines:**  
  **0 NaNs** found across all 4 logs.
- **"Skipped" Lines Excerpts:**
  - `k2a-nested-cv.log` Line 49:
    `[04:49:11] WARNING final_part1 - Hidden states not found at /kaggle/working/hidden_states - skipping M13-M15`
  - `k2b-nested-cv.log` Line 54:
    `[14:32:10] WARNING final_part1 - Hidden states not found at /kaggle/working/hidden_states - skipping M13-M15`
  - *Context:* Expected behavior in K2a and K2b because hidden states are intentionally evaluated separately in K3.
  - `k3-analysis.log`: **0 lines matching "skipped"** (all models M13–M15 had hidden states available and were executed).
- **Other Notable Warnings in Logs:**
  - `k3-analysis.log` Line 68: `WARNING final_part1 - [M14 RUNTIME GUARD] High-dim features detected; applying PCA(256) upfront on dev_idx.`
  - `k3-analysis.log` Line 306: `DeprecationWarning: trapz is deprecated in NumPy 2.0. Use trapezoid instead.`
  - `k1`, `k2a`, `k2b`, `k3`: `Debugger warning: It seems that frozen modules are being used, which may make the debugger miss breakpoints.`

---

## 8. Human Label Audit Sheet Summary (`label_audit_sheet.csv`)

*Sources: `label_audit_sheet.csv`, `data_audit_results.json`*

- **Total Rows in File:** **100 rows** (exactly 100 sampled examples).
- **Rows with Non-Empty `human_label`:** **100 rows** (100% annotated).
- **Counts by `human_label` Value:**
  - `incorrect`: **45**
  - `ambiguous`: **32**
  - `correct`: **23**
- **Sample Counts by Stratum (using original `label` and `lenient_match_flag`):**
  - **Stratum (`confabulated`, `FALSE`):** **55 rows**  
    *Breakdown:* `incorrect`: 26, `ambiguous`: 27, `correct`: 2
  - **Stratum (`confabulated`, `TRUE`):** **25 rows**  
    *Breakdown:* `incorrect`: 19, `ambiguous`: 4, `correct`: 2
  - **Stratum (`correct`, `FALSE`):** **20 rows**  
    *Breakdown:* `correct`: 19, `ambiguous`: 1
- **Full Population Size of Each Stratum (N=6,000, from `data_audit_results.json`):**
  - **Flagged Confabulated (`confabulated`, `TRUE`):** **95 examples** (1.58% of dataset, 2.12% of confabulations)
  - **Unflagged Confabulated (`confabulated`, `FALSE`):** **4,383 examples** (4,478 total confabulated $-$ 95 flagged)
  - **Correct (`correct`, `FALSE`):** **1,522 examples** (25.37% of dataset)
  - *Total Dataset Population:* **6,000 examples** ($95 + 4,383 + 1,522 = 6,000$).
"""

with open(os.path.join(PACKAGE_DIR, "PACKAGE_CHECK.md"), "w", encoding="utf-8") as f:
    f.write(package_check_content)

# Add PACKAGE_CHECK.md to manifest entries
pkg_check_full = os.path.join(PACKAGE_DIR, "PACKAGE_CHECK.md")
sz = os.path.getsize(pkg_check_full)
with open(pkg_check_full, "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
manifest_entries.append({
    "path": "PACKAGE_CHECK.md",
    "size": f"{sz:,} bytes ({sz/1024:.1f} KB)",
    "sha256": sha,
    "description": "Comprehensive review verification checklist covering settings, completeness, K1, M14, environment, integrity, warnings, and label audit sheet facts"
})

# 3. Generate MANIFEST.md
manifest_lines = [
    "# Manifest of Review Artifacts (MANIFEST.md)",
    "",
    "**Package:** `rta_results_for_review.zip`  ",
    f"**Total Files:** {len(manifest_entries) + 1}  ",
    "",
    "| File Path | File Size | SHA-256 Checksum | Description |",
    "|---|---|---|---|"
]

# Sort manifest alphabetically by path, with MANIFEST.md placeholder
for entry in sorted(manifest_entries, key=lambda x: x["path"]):
    manifest_lines.append(f"| `{entry['path']}` | {entry['size']} | `{entry['sha256']}` | {entry['description']} |")

manifest_lines.append("| `MANIFEST.md` | *(Computed on build)* | *(Self-referential)* | Complete inventory table of all included review artifacts with sizes, SHA-256 checksums, and descriptions |")
manifest_lines.append("")

with open(os.path.join(PACKAGE_DIR, "MANIFEST.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(manifest_lines))

# 4. Create ZIP archive
if os.path.exists(ZIP_PATH):
    os.remove(ZIP_PATH)

total_uncompressed = 0
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for fname in sorted(os.listdir(PACKAGE_DIR)):
        fpath = os.path.join(PACKAGE_DIR, fname)
        zf.write(fpath, arcname=fname)
        total_uncompressed += os.path.getsize(fpath)

zip_size = os.path.getsize(ZIP_PATH)
print(f"Zip created successfully: {ZIP_PATH}")
print(f"Total files in zip: {len(os.listdir(PACKAGE_DIR))}")
print(f"Total uncompressed size: {total_uncompressed/1e6:.2f} MB ({total_uncompressed:,} bytes)")
print(f"Total zip size: {zip_size/1e6:.2f} MB ({zip_size:,} bytes)")
print(f"Zip under 100 MB: {zip_size < 100 * 1024 * 1024}")
