"""
build_k8_notebooks.py — Generates a single, unified Kaggle notebook for K8.

Output:
  - kaggle_notebooks/k8_confounds_extended_c.ipynb
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "kaggle_notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

with open(PROJECT_ROOT / "scripts" / "run_final_part1_k8_extended_c.py", "r", encoding="utf-8") as f:
    runner_script_content = f.read()


def build_unified_k8_notebook():
    title = "K8: RTA Surface Confound Baselines (M6, M8, M9, M10) Extended C-Grid Rerun"
    desc = (
        "Re-evaluates surface confound baseline models under the extended regularization grid:\n"
        "- M6: logistic_raw3 (3 raw signals, d=3)\n"
        "- M8: question_confounds (5 features, d=5)\n"
        "- M9: answer_confounds (55 features, d=55)\n"
        "- M10: all_confounds (60 features, d=60)\n"
        "\n"
        "Grid: C in {1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0} (7 values)\n"
        "Protocol: 5 outer folds (StratifiedGroupKFold), 3 inner folds, group-bootstrap 95% CI (B=2000)."
    )

    cells = [
        # Cell 0: Markdown
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {title}\n",
                "\n",
                f"**Purpose:**\n",
                f"{desc}\n",
                "\n",
                "**Hardware Requirements:**\n",
                "- **Accelerator:** CPU (4 vCPUs, ~5–10 minutes total for all 4 models)\n",
                "- **Internet:** OFF\n",
                "\n",
                "**Workflow:**\n",
                "1. Cell 1: Dynamic Path Discovery across `/kaggle/input`\n",
                "2. Cell 2: Configure Environment\n",
                "3. Cell 3: Embed & Write `run_final_part1_k8_extended_c.py` to `/kaggle/working/`\n",
                "4. Cell 4: Smoke Test Run (~15 seconds) to verify data paths and model shapes\n",
                "5. Cell 5: Full Run across M6, M8, M9, M10\n",
                "6. Cell 6: Output Verification & Summary Presentation\n",
            ],
        },
        # Cell 1: Dynamic Path Discovery
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 1: Dynamic Path Discovery across /kaggle/input\n",
                "import os, sys, glob\n",
                "from pathlib import Path\n",
                "\n",
                "WORK_DIR = \"/kaggle/working\"\n",
                "print(\"=== Scanning /kaggle/input ===\")\n",
                "for root, dirs, files in os.walk(\"/kaggle/input\"):\n",
                "    level = root.replace(\"/kaggle/input\", \"\").count(os.sep)\n",
                "    if level <= 2:\n",
                "        print(f\"  {root} ({len(files)} files)\")\n",
                "\n",
                "def find_root(file_pattern):\n",
                "    matches = glob.glob(f\"/kaggle/input/**/{file_pattern}\", recursive=True)\n",
                "    if matches:\n",
                "        p = Path(matches[0])\n",
                "        for parent in [p.parent, p.parent.parent, p.parent.parent.parent]:\n",
                "            if (parent / 'data').exists() or (parent / 'splits.json').exists():\n",
                "                return str(parent)\n",
                "        return str(p.parent)\n",
                "    return None\n",
                "\n",
                "DATA_DIR = find_root('splits.json') or find_root('labeled_qa.json') or '/kaggle/input/rta-final-data'\n",
                "print(f\"\\nResolved DATA_DIR: {DATA_DIR}\")\n",
                "print(f\"WORK_DIR:          {WORK_DIR}\")\n",
            ],
        },
        # Cell 2: Configure Environment
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 2: Configure Environment\n",
                "import os, sys\n",
                "\n",
                "sys.path.insert(0, DATA_DIR)\n",
                "sys.path.insert(0, WORK_DIR)\n",
                "\n",
                "os.environ[\"OMP_NUM_THREADS\"] = \"1\"\n",
                "os.environ[\"MKL_NUM_THREADS\"] = \"1\"\n",
                "print(\"Environment configured for single-threaded BLAS workers.\")\n",
            ],
        },
        # Cell 3: Embed Script
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 3: Embed & Write run_final_part1_k8_extended_c.py\n",
                "from pathlib import Path\n",
                "\n",
                "SCRIPT_CODE = " + json.dumps(runner_script_content) + "\n",
                "\n",
                "runner_path = Path(WORK_DIR) / \"run_final_part1_k8_extended_c.py\"\n",
                "runner_path.write_text(SCRIPT_CODE, encoding=\"utf-8\")\n",
                "print(f\"Runner written to {runner_path} ({len(SCRIPT_CODE)} chars)\")\n",
            ],
        },
        # Cell 4: Smoke Test
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 4: Smoke Test Run (~15 seconds)\n",
                "import subprocess, sys\n",
                "\n",
                "cmd_smoke = [\n",
                "    sys.executable,\n",
                "    f\"{WORK_DIR}/run_final_part1_k8_extended_c.py\",\n",
                "    \"--data-dir\", DATA_DIR,\n",
                "    \"--output-dir\", WORK_DIR,\n",
                "    \"--model\", \"all\",\n",
                "    \"--smoke\",\n",
                "]\n",
                "print(\"Running smoke test:\", \" \".join(cmd_smoke))\n",
                "res = subprocess.run(cmd_smoke, capture_output=False)\n",
                "if res.returncode != 0:\n",
                "    raise RuntimeError(f\"Smoke test failed with return code {res.returncode}\")\n",
                "print(\"\\nSmoke test passed successfully.\")\n",
            ],
        },
        # Cell 5: Full Run
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5: Full Extended C Grid Run across M6, M8, M9, M10 (~5–10 minutes total on CPU)\n",
                "import subprocess, sys\n",
                "\n",
                "cmd_full = [\n",
                "    sys.executable,\n",
                "    f\"{WORK_DIR}/run_final_part1_k8_extended_c.py\",\n",
                "    \"--data-dir\", DATA_DIR,\n",
                "    \"--output-dir\", WORK_DIR,\n",
                "    \"--model\", \"all\",\n",
                "]\n",
                "print(\"Starting full run across all 4 models:\", \" \".join(cmd_full))\n",
                "res = subprocess.run(cmd_full, capture_output=False)\n",
                "if res.returncode != 0:\n",
                "    raise RuntimeError(f\"Full run failed with return code {res.returncode}\")\n",
                "print(\"\\nFull run completed successfully.\")\n",
            ],
        },
        # Cell 6: Summary Presentation
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6: Output Verification & Summary Presentation\n",
                "import json, os\n",
                "\n",
                "res_file = f\"{WORK_DIR}/nested_cv_results_k8.json\"\n",
                "if not os.path.exists(res_file):\n",
                "    print(f\"Warning: {res_file} not found.\")\n",
                "else:\n",
                "    data = json.load(open(res_file))\n",
                "    print(\"=\" * 80)\n",
                "    print(\"K8 EXTENDED C-GRID NESTED CV SUMMARY (M6, M8, M9, M10)\")\n",
                "    print(\"=\" * 80)\n",
                "    models = data.get(\"models\", {})\n",
                "    for m_name, m_res in models.items():\n",
                "        dev = m_res.get(\"dev_metrics\", {})\n",
                "        held = m_res.get(\"heldout_metrics\", {})\n",
                "        edge = m_res.get(\"edge_check\", {})\n",
                "        print(f\"\\nModel: {m_name}\")\n",
                "        print(f\"  Overall Best C:    {m_res.get('best_overall_config', {}).get('C')}\")\n",
                "        print(f\"  Selected C/fold:   {m_res.get('selected_c_per_fold')}\")\n",
                "        print(f\"  Hits lower edge:   {edge.get('hits_lower_edge')} (min C: {edge.get('min_c_selected')})\")\n",
                "        print(f\"  Hits upper edge:   {edge.get('hits_upper_edge')} (max C: {edge.get('max_c_selected')})\")\n",
                "        print(f\"  Dev OOF AUROC:     {dev.get('auroc', 0.0):.4f} [{dev.get('auroc_ci_lo', 0.0):.4f}, {dev.get('auroc_ci_hi', 0.0):.4f}]\")\n",
                "        print(f\"  Held-out AUROC:    {held.get('auroc', 0.0):.4f} [{held.get('auroc_ci_lo', 0.0):.4f}, {held.get('auroc_ci_hi', 0.0):.4f}]\")\n",
                "        print(f\"  Conv Warnings:     {m_res.get('total_convergence_warnings', 0)}\")\n",
                "        subgroups = held.get(\"subgroups\", [])\n",
                "        for sg in subgroups:\n",
                "            print(f\"    Subgroup {sg.get('subgroup'):10s}: n={sg.get('n'):4d}, AUROC={sg.get('auroc', 0.0):.4f}\")\n",
            ],
        },
    ]

    nb_data = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "kaggle": {
                "accelerator": "none",
                "dataSources": [{"sourceType": "datasetVersion", "sourceId": "jamaluddin7/rta-final-data"}],
                "isInternetEnabled": False,
                "language": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = NOTEBOOKS_DIR / "k8_confounds_extended_c.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=1)
    print(f"Generated unified K8 notebook: {out_path}")


def main():
    build_unified_k8_notebook()


if __name__ == "__main__":
    main()
