import json
from pathlib import Path

with open("scripts/run_final_part1_k5.py", "r", encoding="utf-8") as f:
    script_source = f.read()

cell_0_md = [
    "# K5: RTA Extended C-Grid Rerun (M13, M14-Full, M14-Fold-PCA)\n",
    "\n",
    "**Purpose:** Repeat evaluation of linear probe models with extended regularization grid:\n",
    "- **Extended C Grid:** `C in {1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0}`\n",
    "- **Models evaluated:**\n",
    "  1. `m13_layer31` (Layer 31 prompt+answer: 5,120 features)\n",
    "  2. `m14_full_40k` (Full 40,960 features unreduced, LogisticRegression)\n",
    "  3. `m14_fold_strict_pca` (Full 40,960 features with PCA(256) inside inner folds)\n",
    "\n",
    "**Features:**\n",
    "- Cell 4 runs a **Smoke Test** (~30 seconds) to verify data paths and model shapes before launching.\n",
    "- Cell 5 runs the **Full Pipeline** (~50–60 min) with outer-fold checkpointing.\n",
    "- Self-contained: Writes runner script automatically to `/kaggle/working/`.\n",
    "\n",
    "**Hardware Requirements:**\n",
    "- **Accelerator:** None (CPU, 4 vCPUs, 30 GB RAM)\n",
    "- **Internet:** OFF\n",
    "- **Estimated Runtime:** ~50–60 minutes (or ~30 seconds for smoke test only)\n",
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
    "DATA_DIR = find_path(\"labeled_qa.json\", \"/kaggle/input/rta-final-data\")\n",
    "HS_DIR = find_path(\"hidden_layer_31_prompt.npy\", \"/kaggle/input/rta-hidden-states\")\n",
    "\n",
    "print(\"\\nConfigured Paths:\")\n",
    "print(f\"  DATA_DIR: {DATA_DIR}\")\n",
    "print(f\"  HS_DIR:   {HS_DIR}\")\n",
    "print(f\"  WORK_DIR: {WORK_DIR}\")\n"
]

cell_2_env = [
    "# Cell 2: Configure Environment\n",
    "import os, sys\n",
    "\n",
    "sys.path.insert(0, DATA_DIR)\n",
    "sys.path.insert(0, WORK_DIR)\n",
    "\n",
    "os.environ[\"OMP_NUM_THREADS\"] = \"1\"\n",
    "os.environ[\"MKL_NUM_THREADS\"] = \"1\"\n",
    "os.environ[\"PYTHONPATH\"] = f\"{WORK_DIR}:{DATA_DIR}\"\n",
    "print(\"Environment configured: single-threaded BLAS to ensure stable CPU execution.\")\n"
]

cell_3_ensure_script = [
    "# Cell 3: Ensure run_final_part1_k5.py exists in /kaggle/working/\n",
    "import os\n",
    "\n",
    "script_in_data = os.path.join(DATA_DIR, \"scripts\", \"run_final_part1_k5.py\")\n",
    "script_in_work = os.path.join(WORK_DIR, \"run_final_part1_k5.py\")\n",
    "\n",
    "if os.path.exists(script_in_data):\n",
    "    print(f\"Using script from dataset: {script_in_data}\")\n",
    "    script_to_run = script_in_data\n",
    "else:\n",
    "    print(\"Writing embedded run_final_part1_k5.py to /kaggle/working/...\")\n",
    f"    EMBEDDED_SCRIPT = {repr(script_source)}\n",
    "    with open(script_in_work, \"w\", encoding=\"utf-8\") as f:\n",
    "        f.write(EMBEDDED_SCRIPT)\n",
    "    print(f\"Wrote {len(EMBEDDED_SCRIPT)} bytes to: {script_in_work}\")\n",
    "    script_to_run = script_in_work\n",
    "\n",
    "print(f\"Verified executable script path: {script_to_run}\")\n"
]

cell_4_smoke = [
    "# Cell 4: Smoke Test Run (~30 seconds)\n",
    "# Run this cell first to verify data paths, model shapes, and folds!\n",
    "import subprocess, sys, os\n",
    "\n",
    "cmd_smoke = [\n",
    "    sys.executable,\n",
    "    script_to_run,\n",
    "    \"--data-dir\", DATA_DIR,\n",
    "    \"--hidden-states-dir\", HS_DIR,\n",
    "    \"--output-dir\", WORK_DIR,\n",
    "    \"--smoke\"\n",
    "]\n",
    "\n",
    "print(f\"Starting Smoke Test: {' '.join(cmd_smoke)}\")\n",
    "result_smoke = subprocess.run(cmd_smoke, env=os.environ, capture_output=False)\n",
    "print(f\"\\nSmoke test exit code: {result_smoke.returncode}\")\n",
    "if result_smoke.returncode != 0:\n",
    "    raise RuntimeError(\"Smoke test failed! Check logs above.\")\n",
    "else:\n",
    "    print(\"\\n>>> SMOKE TEST PASSED! You can now proceed to run Cell 5 (Full Run). <<<\")\n"
]

cell_5_full_run = [
    "# Cell 5: Full Extended C Grid Run (~50–60 minutes)\n",
    "import subprocess, sys, os\n",
    "\n",
    "cmd_full = [\n",
    "    sys.executable,\n",
    "    script_to_run,\n",
    "    \"--data-dir\", DATA_DIR,\n",
    "    \"--hidden-states-dir\", HS_DIR,\n",
    "    \"--output-dir\", WORK_DIR\n",
    "]\n",
    "\n",
    "print(f\"Starting Full K5 Nested CV Execution: {' '.join(cmd_full)}\")\n",
    "result_full = subprocess.run(cmd_full, env=os.environ, capture_output=False)\n",
    "print(f\"\\nFull run exit code: {result_full.returncode}\")\n",
    "if result_full.returncode != 0:\n",
    "    raise RuntimeError(f\"K5 full run failed with return code {result_full.returncode}\")\n"
]

cell_6_verify = [
    "# Cell 6: Output Verification & Summary Presentation\n",
    "import json, os\n",
    "\n",
    "results_file = os.path.join(WORK_DIR, \"nested_cv_results_k5.json\")\n",
    "if not os.path.exists(results_file):\n",
    "    raise FileNotFoundError(f\"Expected output {results_file} was not created!\")\n",
    "\n",
    "with open(results_file, \"r\", encoding=\"utf-8\") as f:\n",
    "    res = json.load(f)\n",
    "\n",
    "print(\"=\" * 80)\n",
    "print(\"K5 EXTENDED C RERUN COMPLETE — VERIFIED OUTPUTS\")\n",
    "print(\"=\" * 80)\n",
    "print(f\"Total Convergence Warnings: {res['metadata']['total_convergence_warnings']}\")\n",
    "print(\"-\" * 80)\n",
    "for model_id, mdata in res[\"models\"].items():\n",
    "    best_c = mdata.get(\"best_overall_config\", {}).get(\"C\", \"N/A\")\n",
    "    dev_auc = mdata.get(\"dev_metrics\", {}).get(\"auroc\", \"N/A\")\n",
    "    dev_lo = mdata.get(\"dev_metrics\", {}).get(\"auroc_ci_lo\", \"N/A\")\n",
    "    dev_hi = mdata.get(\"dev_metrics\", {}).get(\"auroc_ci_hi\", \"N/A\")\n",
    "    held_auc = mdata.get(\"heldout_metrics\", {}).get(\"auroc\", \"N/A\")\n",
    "    held_lo = mdata.get(\"heldout_metrics\", {}).get(\"auroc_ci_lo\", \"N/A\")\n",
    "    held_hi = mdata.get(\"heldout_metrics\", {}).get(\"auroc_ci_hi\", \"N/A\")\n",
    "    print(f\"[{model_id}] Best C={best_c}\")\n",
    "    print(f\"  Dev AUROC:      {dev_auc} [{dev_lo}, {dev_hi}]\")\n",
    "    print(f\"  Held-Out AUROC: {held_auc} [{held_lo}, {held_hi}]\")\n",
    "print(\"=\" * 80)\n",
    "\n",
    "expected_files = [\n",
    "    \"nested_cv_results_k5.json\",\n",
    "    \"k5_oof_predictions.json\",\n",
    "    \"k5_heldout_predictions.json\",\n",
    "    \"m14_k5_checkpoint.json\"\n",
    "]\n",
    "for ef in expected_files:\n",
    "    p = os.path.join(WORK_DIR, ef)\n",
    "    exists = os.path.exists(p)\n",
    "    sz = os.path.getsize(p) if exists else 0\n",
    "    print(f\"File: {ef:<32} Exists: {str(exists):<6} Size: {sz:,} bytes\")\n"
]

nb = {
    'cells': [
        {'cell_type': 'markdown', 'metadata': {}, 'source': cell_0_md},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_1_paths},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_2_env},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_3_ensure_script},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_4_smoke},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_5_full_run},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_6_verify}
    ],
    'metadata': {
        'language_info': {'name': 'python'},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    },
    'nbformat': 4,
    'nbformat_minor': 4
}

out_path = Path("kaggle_notebooks/k5_extended_c_rerun.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Successfully generated {out_path} ({out_path.stat().st_size:,} bytes)")
