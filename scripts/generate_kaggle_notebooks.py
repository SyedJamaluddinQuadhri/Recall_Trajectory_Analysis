"""
generate_kaggle_notebooks.py — Generates K1, K2a, K2b, and K3 notebooks.
"""
import json
import os

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle_notebooks")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_notebook(cells, is_gpu=False):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            },
            "kaggle": {
                "accelerator": "gpu" if is_gpu else "none",
                "isInternetEnabled": is_gpu,
                "isGpuEnabled": is_gpu
            }
        },
        "cells": cells
    }


def md_cell(cid, source_text):
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": [s + "\n" for s in source_text.strip().split("\n")]
    }


def code_cell(cid, source_text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cid,
        "metadata": {},
        "outputs": [],
        "source": [s + "\n" for s in source_text.strip().split("\n")]
    }


# ==============================================================================
# K1: Hidden States (GPU T4)
# ==============================================================================
k1_cells = [
    md_cell("k1-title", """# K1: RTA Hidden-State Extraction (GPU T4, ~1 h)

**Purpose:** Run one GPU pass over all 6,000 QA examples with 4-bit Phi-2, saving hidden states at the last-prompt token and last-answer token for every 4th layer (layers 3, 7, 11, 15, 19, 23, 27, 31) in fp16.

**Settings:**
- Accelerator: **GPU T4**
- Internet: **ON** (first run only, to download Phi-2 weights ~5 GB)
- Dataset attached: `rta-final-data`

**Outputs:**
- `hidden_states/hidden_layer_{L}_{pos}.npy` (16 files ≈ 0.49 GB total)
- `hidden_states/index.json`, `checkpoint.json`, `run_log.json`"""),

    code_cell("k1-path-discovery", """# Cell 1: Path Discovery — Locate datasets dynamically
import os, sys

print("=== Scanning /kaggle/input ===")
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "run_final_hidden_states.py" in files:
        DATA_DIR = os.path.dirname(root) if os.path.basename(root) == "scripts" else root
        print(f"Found code root at: {DATA_DIR}")
        break

if DATA_DIR is None:
    DATA_DIR = "/kaggle/input/rta-final-data"
    print(f"Fallback DATA_DIR: {DATA_DIR}")

print(f"Selected DATA_DIR: {DATA_DIR}")"""),

    code_cell("k1-optional-install", """# Cell 2: (Optional) Install pinned requirements
# Default: False — Kaggle's preinstalled packages work out of the box.
INSTALL_PACKAGES = False

if INSTALL_PACKAGES:
    import subprocess, sys
    req_file = os.path.join(DATA_DIR, "requirements_kaggle.txt")
    if os.path.exists(req_file):
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "--extra-index-url", "https://download.pytorch.org/whl/cu121",
            "-r", req_file
        ])
        print("Installed requirements.")
else:
    print("Using Kaggle default preinstalled packages (recommended).")"""),

    code_cell("k1-env", """# Cell 3: Configure environment
import os, sys, torch

WORK_DIR = "/kaggle/working"
sys.path.insert(0, DATA_DIR)

os.environ["KAGGLE_MODE"] = "1"
os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = WORK_DIR

# HF Cache directed to /tmp/hf_cache to preserve /kaggle/working disk quota
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"

# Monkey-patch setup_environment
try:
    import src.utils as _utils_mod
    _utils_mod.setup_environment = lambda *a, **k: print("[K1] setup_environment: no-op (Kaggle)")
    print("[K1] src.utils.setup_environment patched OK")
except Exception as e:
    print(f"[K1] Patch skipped ({e})")

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")"""),

    code_cell("k1-run", """# Cell 4: Run hidden-state extraction
# Checkpoints every 100 examples to /kaggle/working/hidden_states/checkpoint.json
# Safe to restart and resume if interrupted.
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_hidden_states.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR, "HF_HOME": "/tmp/hf_cache"},
    capture_output=False,
)
print(f"\\nExtraction exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_hidden_states.py failed with exit code {result.returncode}")"""),

    code_cell("k1-verify", """# Cell 5: Verify outputs and report sizes
import os, json

HS_DIR = os.path.join(WORK_DIR, "hidden_states")
layers = [3, 7, 11, 15, 19, 23, 27, 31]
positions = ["prompt", "answer"]

total_bytes = 0
print("Hidden-state files:")
for L in layers:
    for pos in positions:
        fpath = os.path.join(HS_DIR, f"hidden_layer_{L}_{pos}.npy")
        if os.path.exists(fpath):
            sz = os.path.getsize(fpath)
            total_bytes += sz
            print(f"  ✓ hidden_layer_{L}_{pos}.npy ({sz/1e6:.1f} MB)")
        else:
            print(f"  ✗ hidden_layer_{L}_{pos}.npy MISSING")

meta_path = os.path.join(HS_DIR, "index.json")
if os.path.exists(meta_path):
    with open(meta_path) as f:
        print(f"Index: {len(json.load(f))} examples logged")

ckpt_path = os.path.join(HS_DIR, "checkpoint.json")
if os.path.exists(ckpt_path):
    with open(ckpt_path) as f:
        print(f"Checkpoint: {json.load(f)}")

print(f"\\nTotal hidden-state output: {total_bytes/1e9:.3f} GB")
print("Done! Download the hidden_states/ directory and create dataset 'rta-hidden-states' for K3.")""")
]


# ==============================================================================
# K2a: Nested CV (M1, M2) (CPU, 4 workers)
# ==============================================================================
k2a_cells = [
    md_cell("k2a-title", """# K2a: RTA Nested CV — M1 & M2 (CPU, 4 workers, ~45–55 min)

**Purpose:** Run nested grouped cross-validation for the two core RTA models:
- **M1 (rta_6feat)**: 6 trajectory shape descriptors
- **M2 (rta_128feat)**: 128 flat per-layer trajectory features

**Runtime Estimate (based on measured timing of ~15.1s for M1 and ~11.4s for M2 per 150 epochs on 2568 samples):**
- 5 outer folds × 24 configs = 120 inner tasks per model (fine-grained parallelization)
- 4 workers compute all 120 inner tasks + 5 outer folds in ~25 min (M1) and ~20 min (M2)
- **Total K2a Runtime: ~45–55 minutes**

**Settings:**
- Accelerator: **None (CPU)**
- Internet: **OFF**
- Dataset attached: `rta-final-data`"""),

    code_cell("k2a-path-discovery", """# Cell 1: Path Discovery — Locate datasets dynamically
import os, sys

print("=== Scanning /kaggle/input ===")
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "run_final_part1_nested_cv.py" in files:
        DATA_DIR = os.path.dirname(root) if os.path.basename(root) == "scripts" else root
        print(f"Found code root at: {DATA_DIR}")
        break

if DATA_DIR is None:
    DATA_DIR = "/kaggle/input/rta-final-data"
    print(f"Fallback DATA_DIR: {DATA_DIR}")

print(f"Selected DATA_DIR: {DATA_DIR}")"""),

    code_cell("k2a-env", """# Cell 2: Configure environment & Resume setting
import os, sys, multiprocessing, torch

WORK_DIR = "/kaggle/working"
sys.path.insert(0, DATA_DIR)

# SINGLE RESUME SETTING: Set to a path like '/kaggle/input/rta-k2a-checkpoint' if resuming.
# Otherwise leave as None for fresh run.
RESUME_FROM = None

os.environ["KAGGLE_MODE"] = "1"
os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = WORK_DIR

# 1 torch thread per worker so 4 joblib workers don't oversubscribe cores
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Monkey-patch setup_environment
try:
    import src.utils as _utils_mod
    _utils_mod.setup_environment = lambda *a, **k: print("[K2a] setup_environment: no-op (Kaggle)")
    print("[K2a] src.utils.setup_environment patched OK")
except Exception as e:
    print(f"[K2a] Patch skipped ({e})")

print(f"CPUs available: {multiprocessing.cpu_count()}")
print(f"Resume setting: {RESUME_FROM}")"""),

    code_cell("k2a-checkpoint", """# Cell 3: Copy previous checkpoint if RESUME_FROM is specified
import shutil, os

results_dir = os.path.join(WORK_DIR, "evaluation", "results")
os.makedirs(results_dir, exist_ok=True)

if RESUME_FROM and os.path.isdir(RESUME_FROM):
    print(f"Copying existing results from {RESUME_FROM}...")
    for root, dirs, files in os.walk(RESUME_FROM):
        for f in files:
            if f.endswith(".json") or f.endswith(".csv"):
                src_path = os.path.join(root, f)
                dst_path = os.path.join(results_dir, f)
                if not os.path.exists(dst_path):
                    shutil.copy2(src_path, dst_path)
                    print(f"  Copied checkpoint: {f}")
else:
    print("Starting fresh (no checkpoint copied).")"""),

    code_cell("k2a-run", """# Cell 4: Run nested CV for M1 and M2
# Fine-grained outer fold x config parallelization over 4 workers.
# Saves progress after each model finishes.
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part1_nested_cv.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
        "--models", "M1,M2",
        "--n-jobs", "4",
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    capture_output=False,
)
print(f"\\nK2a exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part1_nested_cv.py failed with exit code {result.returncode}")"""),

    code_cell("k2a-verify", """# Cell 5: Verify K2a outputs
import os, json

results_dir = os.path.join(WORK_DIR, "evaluation", "results")
expected = [
    "final_protocol_log.json",
    "nested_cv_oof_predictions.json",
    "nested_cv_metrics_dev.json",
    "heldout_predictions.json",
    "heldout_metrics.json",
    "nested_cv_results_m1_m2_m7_m11_m12.json"
]

print("K2a outputs:")
for fname in expected:
    p = os.path.join(results_dir, fname)
    if os.path.exists(p):
        print(f"  ✓ {fname} ({os.path.getsize(p)/1e3:.1f} KB)")
    else:
        print(f"  ✗ {fname} MISSING")

oof_p = os.path.join(results_dir, "nested_cv_oof_predictions.json")
if os.path.exists(oof_p):
    with open(oof_p) as f:
        oof = json.load(f)
    print(f"\\nCompleted models in OOF predictions: {list(oof.keys())}")

print("\\nDone! Download evaluation/results/ and upload as dataset 'rta-k2a-results'.")""")
]


# ==============================================================================
# K2b: Nested CV (M7, M11, M12, M3–M6, M8–M10) (CPU, 4 workers)
# ==============================================================================
k2b_cells = [
    md_cell("k2b-title", """# K2b: RTA Nested CV — M7, M11, M12, M3–M6, M8–M10 (CPU, 4 workers, ~1.2–1.3 h)

**Purpose:** Run nested grouped cross-validation for the remaining models without hidden states:
- **M7 (final_layer_only)**: 4 final layer features (~20 min)
- **M11 (confounds_plus_rta6)**: 58 confounds + 6 RTA (~25 min)
- **M12 (confounds_plus_rta128)**: 58 confounds + 128 RTA (~25 min)
- **M3–M6, M8–M10**: raw baselines & confound LogReg models (~2 min)

**Total K2b Runtime: ~70–80 minutes (~1.2 to 1.3 hours)**

**Settings:**
- Accelerator: **None (CPU)**
- Internet: **OFF**
- Datasets attached: `rta-final-data` AND `rta-k2a-results` (K2a outputs)"""),

    code_cell("k2b-path-discovery", """# Cell 1: Path Discovery — Locate datasets dynamically
import os, sys

print("=== Scanning /kaggle/input ===")
DATA_DIR = None
K2A_DIR = None

for root, dirs, files in os.walk("/kaggle/input"):
    if "run_final_part1_nested_cv.py" in files:
        DATA_DIR = os.path.dirname(root) if os.path.basename(root) == "scripts" else root
    if "nested_cv_oof_predictions.json" in files:
        K2A_DIR = root

if DATA_DIR is None:
    DATA_DIR = "/kaggle/input/rta-final-data"
if K2A_DIR is None:
    K2A_DIR = "/kaggle/input/rta-k2a-results"

print(f"Selected DATA_DIR: {DATA_DIR}")
print(f"Selected K2A_DIR:  {K2A_DIR}")"""),

    code_cell("k2b-env", """# Cell 2: Configure environment & Resume settings
import os, sys, multiprocessing, torch

WORK_DIR = "/kaggle/working"
sys.path.insert(0, DATA_DIR)

# SINGLE RESUME SETTING: Set if resuming a previous K2b run
RESUME_FROM = None

os.environ["KAGGLE_MODE"] = "1"
os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = WORK_DIR

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Monkey-patch setup_environment
try:
    import src.utils as _utils_mod
    _utils_mod.setup_environment = lambda *a, **k: print("[K2b] setup_environment: no-op (Kaggle)")
    print("[K2b] src.utils.setup_environment patched OK")
except Exception as e:
    print(f"[K2b] Patch skipped ({e})")

print(f"CPUs available: {multiprocessing.cpu_count()}")"""),

    code_cell("k2b-copy-k2a", """# Cell 3: Copy K2a results into working directory to preserve M1 & M2
import shutil, os

results_dir = os.path.join(WORK_DIR, "evaluation", "results")
os.makedirs(results_dir, exist_ok=True)

# Search recursively for K2a results across /kaggle/input
k2a_sources = [K2A_DIR, "/kaggle/input/rta-k2a-results", RESUME_FROM]
copied_any = False

for src in k2a_sources:
    if src and os.path.isdir(src):
        for root, dirs, files in os.walk(src):
            for f in files:
                if f.endswith(".json") or f.endswith(".csv"):
                    src_f = os.path.join(root, f)
                    dst_f = os.path.join(results_dir, f)
                    shutil.copy2(src_f, dst_f)
                    print(f"  Copied from {src}: {f}")
                    copied_any = True

if not copied_any:
    print("WARNING: No K2a files found in attached datasets. Ensure 'rta-k2a-results' is attached!")
else:
    print("K2a results successfully integrated.")"""),

    code_cell("k2b-run", """# Cell 4: Run nested CV for M7, M11, M12, M3-M6, M8-M10
# Seamlessly merges with M1 and M2 results already in /kaggle/working/
import subprocess, sys, os

models_to_run = ["M7", "M11", "M12", "M3", "M4", "M5", "M6", "M8", "M9", "M10"]

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part1_nested_cv.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
        "--models", ",".join(models_to_run),
        "--n-jobs", "4",
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    capture_output=False,
)
print(f"\\nK2b exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part1_nested_cv.py failed with exit code {result.returncode}")"""),

    code_cell("k2b-verify", """# Cell 5: Verify combined K2 results
import os, json

results_dir = os.path.join(WORK_DIR, "evaluation", "results")
oof_p = os.path.join(results_dir, "nested_cv_oof_predictions.json")

if os.path.exists(oof_p):
    with open(oof_p) as f:
        oof = json.load(f)
    print(f"All completed models in OOF predictions ({len(oof)} total):")
    for mid in sorted(oof.keys()):
        print(f"  ✓ {mid} ({len(oof[mid])} examples)")

print("\\nDone! Download evaluation/results/ and upload as dataset 'rta-k2-results' for K3.")""")
]


# ==============================================================================
# K3: Probes & Analysis (M13–M15, Parts 3–6, Report) (CPU)
# ==============================================================================
k3_cells = [
    md_cell("k3-title", """# K3: RTA Probes, Selective Prediction & Analysis (CPU, ~1.2–1.5 h)

**Purpose:** Complete the analysis pipeline:
1. M13–M15: Hidden-state linear probes (nested CV, LogReg, ~20 min)
2. Part 3: Selective prediction & risk-coverage curves (~15 min)
3. Part 4: Answer-side confound & label sensitivity analysis (~5 min)
4. Part 5: Knowledge vs answer-correctness decomposition (~5 min)
5. Part 6: 128-feature importance & sequence analysis (~20 min)
6. Final Report: Assemble `final_protocol_report.md` (~2 min)

**Settings:**
- Accelerator: **None (CPU)**
- Internet: **OFF**
- Datasets attached: `rta-final-data`, `rta-hidden-states` (from K1), `rta-k2-results` (from K2b)"""),

    code_cell("k3-path-discovery", """# Cell 1: Path Discovery & Recursive K2 Search
import os, sys, shutil

WORK_DIR = "/kaggle/working"
results_dir = os.path.join(WORK_DIR, "evaluation", "results")
os.makedirs(results_dir, exist_ok=True)

print("=== Scanning /kaggle/input ===")
DATA_DIR = None
HS_DIR = None

for root, dirs, files in os.walk("/kaggle/input"):
    if "run_final_report.py" in files:
        DATA_DIR = os.path.dirname(root) if os.path.basename(root) == "scripts" else root
    if any(f.startswith("hidden_layer_") and f.endswith(".npy") for f in files):
        HS_DIR = root

# Fallback defaults
if DATA_DIR is None: DATA_DIR = "/kaggle/input/rta-final-data"
if HS_DIR is None: HS_DIR = "/kaggle/input/rta-hidden-states"

print(f"Code root DATA_DIR:  {DATA_DIR}")
print(f"Hidden states HS_DIR: {HS_DIR}")

# Recursive search and copy of all K2 output files
k2_targets = ["nested_cv_oof_predictions.json", "final_protocol_log.json", "heldout_predictions.json", "nested_cv_metrics_dev.json", "heldout_metrics.json"]
found_dirs = set()
for root, dirs, files in os.walk("/kaggle/input"):
    for t in k2_targets:
        if t in files:
            found_dirs.add(root)

print(f"\\nFound K2 result directories: {found_dirs}")
copied = 0
for d in found_dirs:
    for f in os.listdir(d):
        if f.endswith(".json") or f.endswith(".csv"):
            dst_file = os.path.join(results_dir, f)
            if not os.path.exists(dst_file):
                shutil.copy2(os.path.join(d, f), dst_file)
                print(f"  Copied {f} from {d}")
                copied += 1

print(f"Total K2 files integrated into {results_dir}: {copied}")"""),

    code_cell("k3-env", """# Cell 2: Configure environment
import os, sys, multiprocessing, torch

sys.path.insert(0, DATA_DIR)

os.environ["KAGGLE_MODE"] = "1"
os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = WORK_DIR
os.environ["HS_DIR"] = HS_DIR

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Monkey-patch setup_environment
try:
    import src.utils as _utils_mod
    _utils_mod.setup_environment = lambda *a, **k: print("[K3] setup_environment: no-op (Kaggle)")
    print("[K3] src.utils.setup_environment patched OK")
except Exception as e:
    print(f"[K3] Patch skipped ({e})")"""),

    code_cell("k3-m13-m15", """# Cell 3: Run M13, M14, M15 (Hidden-state linear probes)
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part1_nested_cv.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
        "--hidden-states-dir", HS_DIR,
        "--models", "M13,M14,M15",
        "--n-jobs", "2",
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    capture_output=False,
)
print(f"\\nM13-M15 exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part1_nested_cv.py failed with exit code {result.returncode}")"""),

    code_cell("k3-part3", """# Cell 4: Part 3 — Selective Prediction
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part3_selective.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR},
    capture_output=False,
)
print(f"\\nPart 3 exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part3_selective.py failed with exit code {result.returncode}")"""),

    code_cell("k3-part4", """# Cell 5: Part 4 — Answer-side Confound & Label Sensitivity
# (Step 4 truncation spot-check deferred pending human labels)
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part4_answer_side.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR},
    capture_output=False,
)
print(f"\\nPart 4 exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part4_answer_side.py failed with exit code {result.returncode}")"""),

    code_cell("k3-part5", """# Cell 6: Part 5 — Knowledge vs Answer-Correctness Decomposition
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part5_knowledge.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR},
    capture_output=False,
)
print(f"\\nPart 5 exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part5_knowledge.py failed with exit code {result.returncode}")"""),

    code_cell("k3-part6", """# Cell 7: Part 6 — Feature Importance & Sequence Test
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_part6_importance.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR},
    capture_output=False,
)
print(f"\\nPart 6 exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_part6_importance.py failed with exit code {result.returncode}")"""),

    code_cell("k3-report", """# Cell 8: Report Assembly
import subprocess, sys, os

result = subprocess.run(
    [
        sys.executable,
        os.path.join(DATA_DIR, "scripts", "run_final_report.py"),
        "--data-dir", DATA_DIR,
        "--output-dir", WORK_DIR,
    ],
    env={**os.environ, "PYTHONPATH": DATA_DIR},
    capture_output=False,
)
print(f"\\nReport assembly exit code: {result.returncode}")
if result.returncode != 0:
    raise RuntimeError(f"run_final_report.py failed with exit code {result.returncode}")"""),

    code_cell("k3-verify", """# Cell 9: Final Output Verification & Summary
import os

WORK_DIR = "/kaggle/working"
expected_files = [
    "evaluation/results/nested_cv_results_m13_m15.json",
    "evaluation/results/part3_selective_prediction.json",
    "evaluation/results/part4_answer_side.json",
    "evaluation/results/part5_knowledge_decomposition.json",
    "evaluation/results/part6_importance.json",
    "evaluation/results/final_protocol_report.md",
]

print("=== Final Deliverables Status ===")
all_ok = True
for rf in expected_files:
    full_path = os.path.join(WORK_DIR, rf)
    if os.path.exists(full_path):
        print(f"  ✓ {rf} ({os.path.getsize(full_path)/1e3:.1f} KB)")
    else:
        print(f"  ✗ {rf} MISSING")
        all_ok = False

if all_ok:
    print("\\nSUCCESS! All analyses complete. Download evaluation/results/final_protocol_report.md.")
else:
    print("\\nWARNING: Some expected deliverables missing. Check step logs above.")""")
]


def main():
    notebooks = {
        "k1_hidden_states.ipynb": (k1_cells, True),
        "k2a_nested_cv.ipynb": (k2a_cells, False),
        "k2b_nested_cv.ipynb": (k2b_cells, False),
        "k3_analysis.ipynb": (k3_cells, False),
    }

    # Delete old k2_nested_cv.ipynb if exists
    old_k2 = os.path.join(OUTPUT_DIR, "k2_nested_cv.ipynb")
    if os.path.exists(old_k2):
        os.remove(old_k2)
        print(f"Removed legacy {old_k2}")

    for filename, (cells, is_gpu) in notebooks.items():
        nb_path = os.path.join(OUTPUT_DIR, filename)
        nb = make_notebook(cells, is_gpu=is_gpu)
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print(f"Generated {nb_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()

