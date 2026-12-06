"""
build_k6_union_notebooks.py
Generates two self-contained Kaggle notebooks for the MLP Union Grid Rerun:
1. kaggle_notebooks/k6a_mlp_union_part1.ipynb (M1, M2, M7)
2. kaggle_notebooks/k6b_mlp_union_part2.ipynb (M11, M12)
"""

import json
from pathlib import Path

def build_notebook(script_path: str, nb_path: str, title: str, subtitle: str, models_str: str, est_time: str):
    with open(script_path, "r", encoding="utf-8") as f:
        script_source = f.read()

    script_name = Path(script_path).name

    cell_0_md = [
        f"# {title}\n",
        f"**{subtitle}**\n\n",
        "**Purpose:** Evaluate MLP models under the 112-configuration Union Grid:\n",
        "- **Widths:** `[8, 16, 32, 64]`\n",
        "- **Learning Rates:** `[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]`\n",
        "- **Positive Weight Scales:** `[0.5, 1.0, 2.0, 3.0]`\n",
        f"- **Models Evaluated:** {models_str}\n\n",
        "**Protocol Specifications:**\n",
        "- Both original 24-config and new 112-config union grid will be reported side-by-side; union grid is headline.\n",
        "- Held-out evaluations are explicitly designated and reported as `second_use_heldout`.\n",
        "- Checkpointing per outer fold to JSON ensures seamless resumption.\n",
        "- Cell 4 runs a ~30-second Smoke Test to verify shapes and imports before full execution.\n\n",
        "**Hardware Requirements:**\n",
        "- **Accelerator:** None (CPU, 4 vCPUs, 30 GB RAM)\n",
        "- **Internet:** OFF\n",
        f"- **Estimated Runtime:** {est_time}\n\n",
        "**Datasets to Attach on Kaggle:**\n",
        "- `rta-final-data` (contains `data/trajectories/all_trajectories.pkl`, `data/processed/labeled_qa.json`, `evaluation/results/splits.json`)\n"
    ]

    cell_1_paths = [
        "# Cell 1: Dynamic Path Discovery across /kaggle/input\n",
        "import os, sys, glob\n\n",
        "WORK_DIR = \"/kaggle/working\"\n",
        "print(\"=== Scanning /kaggle/input ===\")\n",
        "for root, dirs, files in os.walk(\"/kaggle/input\"):\n",
        "    level = root.replace(\"/kaggle/input\", \"\").count(os.sep)\n",
        "    if level <= 2:\n",
        "        print(f\"  {root} ({len(files)} files)\")\n\n",
        "def find_path(pattern, default_dir):\n",
        "    matches = glob.glob(f\"/kaggle/input/**/{pattern}\", recursive=True)\n",
        "    if matches:\n",
        "        found = os.path.dirname(matches[0])\n",
        "        print(f\"Found {pattern} at: {found}\")\n",
        "        return found\n",
        "    print(f\"Warning: {pattern} not found, falling back to {default_dir}\")\n",
        "    return default_dir\n\n",
        "DATA_DIR = find_path(\"labeled_qa.json\", \"/kaggle/input/rta-final-data\")\n\n",
        "print(\"\\nConfigured Paths:\")\n",
        "print(f\"  DATA_DIR: {DATA_DIR}\")\n",
        "print(f\"  WORK_DIR: {WORK_DIR}\")\n"
    ]

    cell_2_env = [
        "# Cell 2: Configure Environment\n",
        "import os, sys\n\n",
        "sys.path.insert(0, DATA_DIR)\n",
        "sys.path.insert(0, WORK_DIR)\n\n",
        "os.environ[\"OMP_NUM_THREADS\"] = \"1\"\n",
        "os.environ[\"MKL_NUM_THREADS\"] = \"1\"\n",
        "os.environ[\"PYTHONPATH\"] = f\"{WORK_DIR}:{DATA_DIR}\"\n",
        "print(\"Environment configured: single-threaded BLAS to ensure stable CPU execution.\")\n"
    ]

    cell_3_ensure_script = [
        f"# Cell 3: Ensure {script_name} exists in /kaggle/working/\n",
        "import os\n\n",
        f"script_in_work = os.path.join(WORK_DIR, \"{script_name}\")\n\n",
        f"print(\"Writing embedded {script_name} to /kaggle/working/...\")\n",
        f"EMBEDDED_SCRIPT = {repr(script_source)}\n",
        "with open(script_in_work, \"w\", encoding=\"utf-8\") as f:\n",
        "    f.write(EMBEDDED_SCRIPT)\n",
        "print(f\"Wrote {len(EMBEDDED_SCRIPT)} bytes to: {script_in_work}\")\n",
        "script_to_run = script_in_work\n\n",
        "print(f\"Verified executable script path: {script_to_run}\")\n"
    ]

    cell_4_smoke = [
        "# Cell 4: Smoke Test Run (~30 seconds)\n",
        "# Run this cell first to verify data paths, feature extraction, and shapes!\n",
        "import subprocess, sys, os\n\n",
        "cmd_smoke = [\n",
        "    sys.executable,\n",
        "    script_to_run,\n",
        "    \"--data-dir\", DATA_DIR,\n",
        "    \"--output-dir\", WORK_DIR,\n",
        "    \"--smoke\"\n",
        "]\n\n",
        "print(f\"Starting Smoke Test: {' '.join(cmd_smoke)}\")\n",
        "result_smoke = subprocess.run(cmd_smoke, env=os.environ, capture_output=False)\n",
        "print(f\"\\nSmoke test exit code: {result_smoke.returncode}\")\n",
        "if result_smoke.returncode != 0:\n",
        "    raise RuntimeError(\"Smoke test failed! Check logs above.\")\n",
        "else:\n",
        "    print(\"\\n>>> SMOKE TEST PASSED! You can now proceed to run Cell 5 (Full Run). <<<\")\n"
    ]

    cell_5_full_run = [
        "# Cell 5: Full Union Grid Run\n",
        "import subprocess, sys, os\n\n",
        "cmd_full = [\n",
        "    sys.executable,\n",
        "    script_to_run,\n",
        "    \"--data-dir\", DATA_DIR,\n",
        "    \"--output-dir\", WORK_DIR,\n",
        "    \"--n-jobs\", \"4\"\n",
        "]\n\n",
        f"print(f\"Starting Full Nested CV Execution on 112-Config Grid: {{' '.join(cmd_full)}}\")\n",
        "result_full = subprocess.run(cmd_full, env=os.environ, capture_output=False)\n",
        "print(f\"\\nFull run exit code: {result_full.returncode}\")\n",
        "if result_full.returncode != 0:\n",
        "    raise RuntimeError(f\"Full run failed with return code {result_full.returncode}\")\n"
    ]

    cell_6_verify = [
        "# Cell 6: Output Verification & Summary Presentation\n",
        "import json, os, glob\n\n",
        "results_files = glob.glob(f\"{WORK_DIR}/*results*.json\")\n",
        "print(\"=== Generated Results Files ===\")\n",
        "for rf in results_files:\n",
        "    size = os.path.getsize(rf)\n",
        "    print(f\"  {rf} ({size:,} bytes)\")\n\n",
        "for rf in results_files:\n",
        "    if \"checkpoint\" in rf:\n",
        "        continue\n",
        "    try:\n",
        "        with open(rf, \"r\", encoding=\"utf-8\") as f:\n",
        "            res = json.load(f)\n",
        "        print(f\"\\nResults from {os.path.basename(rf)}:\")\n",
        "        for m_id, m_data in res.items():\n",
        "            dev_auc = m_data.get('dev_auroc', float('nan'))\n",
        "            dev_ci = m_data.get('dev_ci_95', [float('nan'), float('nan')])\n",
        "            held_auc = m_data.get('heldout_auroc_second_use', float('nan'))\n",
        "            held_ci = m_data.get('heldout_ci_95', [float('nan'), float('nan')])\n",
        "            print(f\"  {m_id:<25} | Dev AUROC: {dev_auc:.4f} [{dev_ci[0]:.4f}, {dev_ci[1]:.4f}] | Held-Out (Reuse): {held_auc:.4f} [{held_ci[0]:.4f}, {held_ci[1]:.4f}]\")\n",
        "    except Exception as e:\n",
        "        print(f\"Could not parse {rf}: {e}\")\n"
    ]

    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": cell_0_md},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1_paths},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_2_env},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_3_ensure_script},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_4_smoke},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_5_full_run},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_6_verify},
    ]

    nb_data = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    Path(nb_path).parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=2)

    print(f"Successfully generated {nb_path} ({len(json.dumps(nb_data)):,} bytes)")

if __name__ == "__main__":
    build_notebook(
        "scripts/run_final_part1_mlp_union_part1.py",
        "kaggle_notebooks/k6a_mlp_union_part1.ipynb",
        "K6a: RTA MLP Union Grid Rerun — Part 1 (M1, M2, M7)",
        "Pre-Specified 112-Configuration Union Grid Nested CV",
        "`rta_6feat` (M1), `rta_128feat` (M2), `final_layer_only` (M7)",
        "~5.5–6.0 hours on 4 CPUs (or ~30s for smoke test)"
    )
    build_notebook(
        "scripts/run_final_part1_mlp_union_part2.py",
        "kaggle_notebooks/k6b_mlp_union_part2.ipynb",
        "K6b: RTA MLP Union Grid Rerun — Part 2 (M11, M12)",
        "Pre-Specified 112-Configuration Union Grid Nested CV",
        "`confounds_plus_rta6` (M11), `confounds_plus_rta128` (M12)",
        "~4.0–4.5 hours on 4 CPUs (or ~30s for smoke test)"
    )
