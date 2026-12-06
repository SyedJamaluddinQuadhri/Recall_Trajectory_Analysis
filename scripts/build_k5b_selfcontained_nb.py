"""
build_k5b_selfcontained_nb.py
Builds kaggle_notebooks/k5b_full_40k_extended.ipynb.
"""

import json
from pathlib import Path

with open("scripts/run_final_part1_k5b.py", "r", encoding="utf-8") as f:
    script_source = f.read()

cell_0_md = [
    "# K5b: RTA Small-C Regularization Grid Rerun for Full-40k Probe\n",
    "\n",
    "**Purpose:** In K5, `m14_full_40k` selected `C = 1e-4` in 5 out of 5 outer folds (hitting the lower boundary of `{1e-4, ..., 100}`).\n",
    "This notebook extends the regularization grid into the strong-penalty regime:\n",
    "- **Extended C Grid:** `C in {1e-6, 1e-5, 1e-4, 1e-3}`\n",
    "- **Target Model:** `m14_full_40k` (Unreduced 40,960 concatenated hidden states across 8 layers: 3, 7, 11, 15, 19, 23, 27, 31)\n",
    "\n",
    "**Features:**\n",
    "- Cell 4 runs a **Smoke Test** (~15 seconds) to verify data paths and model shapes before launching.\n",
    "- Cell 5 runs the **Full Pipeline** (~20–25 min) with outer-fold checkpointing.\n",
    "- Self-contained: Writes runner script automatically to `/kaggle/working/`.\n",
    "\n",
    "**Hardware Requirements:**\n",
    "- **Accelerator:** None (CPU, 4 vCPUs, 30 GB RAM)\n",
    "- **Internet:** OFF\n",
    "- **Estimated Runtime:** ~20–25 minutes (or ~15 seconds for smoke test only)\n",
    "\n",
    "**Datasets to Attach:**\n",
    "- `rta-final-data`\n",
    "- `rta-hidden-states`\n"
]

cell_1_paths = [
    "# Cell 1: Dynamic Path Discovery across /kaggle/input\n",
    "import os, sys, glob\n",
    "\n",
    "WORK_DIR = \"/kaggle/working\"\n",
    "print(\"=== Scanning /kaggle/input ===\")\n",
    "for root, dirs, files in os.walk(\"/kaggle/input\"):\n",
    "    level = root.replace(\"/kaggle/input\", \"\").count(os.sep)\n",
    "    if level <= 2:\n",
    "        print(f\"  {root} ({len(files)} files)\")\n",
    "\n",
    "def find_path(pattern, default_dir):\n",
    "    matches = glob.glob(f\"/kaggle/input/**/{pattern}\", recursive=True)\n",
    "    if matches:\n",
    "        found = os.path.dirname(matches[0])\n",
    "        print(f\"Found {pattern} at: {found}\")\n",
    "        return found\n",
    "    print(f\"Warning: {pattern} not found, falling back to {default_dir}\")\n",
    "    return default_dir\n",
    "\n",
    "DATA_DIR = find_path(\"splits.json\", \"/kaggle/input/rta-final-data/evaluation/results\")\n",
    "HS_DIR = find_path(\"hidden_layer_31_prompt.npy\", \"/kaggle/input/rta-hidden-states/hidden-states\")\n",
    "\n",
    "print(\"\\nConfigured Paths:\")\n",
    "print(f\"  DATA_DIR: {DATA_DIR}\")\n",
    "print(f\"  HS_DIR:   {HS_DIR}\")\n",
    "print(f\"  WORK_DIR: {WORK_DIR}\")\n"
]

cell_2_env = [
    "# Cell 2: Environment Optimization & Verification\n",
    "import os, multiprocessing\n",
    "\n",
    "os.environ[\"OMP_NUM_THREADS\"] = \"1\"\n",
    "os.environ[\"MKL_NUM_THREADS\"] = \"1\"\n",
    "os.environ[\"OPENBLAS_NUM_THREADS\"] = \"1\"\n",
    "os.environ[\"VECLIB_MAXIMUM_THREADS\"] = \"1\"\n",
    "os.environ[\"NUMEXPR_NUM_THREADS\"] = \"1\"\n",
    "\n",
    "print(f\"CPU Count: {multiprocessing.cpu_count()}\")\n",
    "print(\"Environment configured: single-threaded BLAS to ensure stable CPU execution.\")\n"
]

cell_3_write_script = [
    "# Cell 3: Embed & Write run_final_part1_k5b.py to /kaggle/working/\n",
    "from pathlib import Path\n",
    "\n",
    f"SCRIPT_CODE = {json.dumps(script_source)}\n",
    "\n",
    "script_path = Path(\"/kaggle/working/run_final_part1_k5b.py\")\n",
    "with open(script_path, \"w\", encoding=\"utf-8\") as f:\n",
    "    f.write(SCRIPT_CODE)\n",
    "\n",
    "print(f\"Wrote {len(SCRIPT_CODE)} bytes to: {script_path}\")\n"
]

cell_4_smoke = [
    "# Cell 4: 15-Second Smoke Test Verification\n",
    "!python /kaggle/working/run_final_part1_k5b.py \\\n",
    "    --data-dir \"$DATA_DIR\" \\\n",
    "    --hidden-states-dir \"$HS_DIR\" \\\n",
    "    --output-dir \"$WORK_DIR\" \\\n",
    "    --smoke\n"
]

cell_5_full = [
    "# Cell 5: Full K5b Pipeline Execution (~20-25 min)\n",
    "!python /kaggle/working/run_final_part1_k5b.py \\\n",
    "    --data-dir \"$DATA_DIR\" \\\n",
    "    --hidden-states-dir \"$HS_DIR\" \\\n",
    "    --output-dir \"$WORK_DIR\"\n"
]

notebook = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": cell_0_md},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1_paths},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_2_env},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_3_write_script},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_4_smoke},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_5_full}
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_nb = Path("kaggle_notebooks/k5b_full_40k_extended.ipynb")
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully generated {out_nb} ({out_nb.stat().st_size:,} bytes)")
