import json
from pathlib import Path

nb = {
    'cells': [
        {
            'cell_type': 'markdown',
            'metadata': {},
            'source': [
                '# K4: RTA M14 Probe Rerun — Full 40k & Fold-Strict PCA (CPU, ~45–50 min)\n',
                '\n',
                '**Purpose:** Standalone CPU notebook to rerun M14 (Concatenated Hidden Probe) under nested cross-validation:\n',
                '1. **m14_full_40k:** Full 40,960-dim representation trained with LogisticRegression (identical hyperparameters and C grid as M13) under nested CV without PCA.\n',
                '2. **m14_fold_strict_pca:** PCA(256) fitted strictly inside each inner training fold and each outer training fold (zero outer-fold leakage).\n',
                '3. **m14_k3_baseline:** Incorporates original K3 baseline with global PCA(256) for direct parity comparison.\n',
                '\n',
                '**Hardware Requirements:**\n',
                '- **Accelerator:** None (CPU, 4 vCPUs, 30 GB RAM)\n',
                '- **Internet:** OFF\n',
                '- **Estimated Runtime:** ~45–50 minutes\n',
                '\n',
                '**Datasets to Attach:**\n',
                '- `rta-final-data` (or user dataset `jamaluddin7/rta-final-data`)\n',
                '- `rta-hidden-states` (or user dataset `jamaluddin7/rta-hidden-states`)\n',
                '- `rta-k2-results` (or user dataset `jamaluddin7/rta-k2-results`)\n',
                '- `rta-k3-results` (or user dataset `jamaluddin7/rta-k3-results`)\n'
            ]
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': [
                '# Cell 1: Dynamic Path Discovery across /kaggle/input\n',
                'import os, sys, glob\n',
                '\n',
                'WORK_DIR = "/kaggle/working"\n',
                'print("=== Scanning /kaggle/input ===")\n',
                'for root, dirs, files in os.walk("/kaggle/input"):\n',
                '    level = root.replace("/kaggle/input", "").count(os.sep)\n',
                '    if level <= 2:\n',
                '        print(f"  {root} ({len(files)} files)")\n',
                '\n',
                'def find_path(pattern, default_dir):\n',
                '    matches = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)\n',
                '    if matches:\n',
                '        found = os.path.dirname(matches[0])\n',
                '        print(f"Found {pattern} at: {found}")\n',
                '        return found\n',
                '    print(f"Warning: {pattern} not found, falling back to {default_dir}")\n',
                '    return default_dir\n',
                '\n',
                'DATA_DIR = find_path("splits.json", "/kaggle/input/rta-final-data")\n',
                'HS_DIR = find_path("hidden_layer_31_prompt.npy", "/kaggle/input/rta-hidden-states")\n',
                'K3_DIR = find_path("nested_cv_results_m13_m15.json", "/kaggle/input/rta-k3-results")\n',
                '\n',
                'print("\\nConfigured Paths:")\n',
                'print(f"  DATA_DIR: {DATA_DIR}")\n',
                'print(f"  HS_DIR:   {HS_DIR}")\n',
                'print(f"  K3_DIR:   {K3_DIR}")\n',
                'print(f"  WORK_DIR: {WORK_DIR}")\n'
            ]
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': [
                '# Cell 2: Configure Environment\n',
                'import os, sys\n',
                '\n',
                'sys.path.insert(0, DATA_DIR)\n',
                'sys.path.insert(0, WORK_DIR)\n',
                '\n',
                'os.environ["OMP_NUM_THREADS"] = "1"\n',
                'os.environ["MKL_NUM_THREADS"] = "1"\n',
                'os.environ["PYTHONPATH"] = f"{WORK_DIR}:{DATA_DIR}"\n',
                'print("Environment configured: single-threaded BLAS to ensure stable CPU execution.")\n'
            ]
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': [
                '# Cell 3: Execute M14 Rerun Script\n',
                'import subprocess, sys, os\n',
                '\n',
                'script_path = os.path.join(DATA_DIR, "scripts", "run_final_part1_m14_k4.py")\n',
                'if not os.path.exists(script_path):\n',
                '    alt_path = os.path.join(WORK_DIR, "run_final_part1_m14_k4.py")\n',
                '    if os.path.exists(alt_path):\n',
                '        script_path = alt_path\n',
                '    else:\n',
                '        raise FileNotFoundError(f"Cannot find run_final_part1_m14_k4.py at {script_path} or {alt_path}")\n',
                '\n',
                'print(f"Executing: {script_path}")\n',
                'cmd = [\n',
                '    sys.executable,\n',
                '    script_path,\n',
                '    "--data-dir", DATA_DIR,\n',
                '    "--hidden-states-dir", HS_DIR,\n',
                '    "--k3-results-dir", K3_DIR,\n',
                '    "--output-dir", WORK_DIR\n',
                ']\n',
                '\n',
                'result = subprocess.run(cmd, env=os.environ, capture_output=False)\n',
                'print(f"\\nProcess exit code: {result.returncode}")\n',
                'if result.returncode != 0:\n',
                '    raise RuntimeError(f"run_final_part1_m14_k4.py failed with return code {result.returncode}")\n'
            ]
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': [
                '# Cell 4: Output Verification & Summary Presentation\n',
                'import json, os\n',
                '\n',
                'results_file = os.path.join(WORK_DIR, "nested_cv_results_m14_k4.json")\n',
                'if not os.path.exists(results_file):\n',
                '    raise FileNotFoundError(f"Expected output {results_file} was not created!")\n',
                '\n',
                'with open(results_file, "r", encoding="utf-8") as f:\n',
                '    res = json.load(f)\n',
                '\n',
                'print("=" * 80)\n',
                'print("K4 M14 RERUN COMPLETE — VERIFIED OUTPUTS")\n',
                'print("=" * 80)\n',
                'print(f"Total Convergence Warnings: {res[\'metadata\'][\'total_convergence_warnings\']}")\n',
                'print("-" * 80)\n',
                'for model_id, mdata in res["models"].items():\n',
                '    dev_auc = mdata.get("dev_metrics", {}).get("auroc", "N/A")\n',
                '    dev_lo = mdata.get("dev_metrics", {}).get("auroc_ci_lo", "N/A")\n',
                '    dev_hi = mdata.get("dev_metrics", {}).get("auroc_ci_hi", "N/A")\n',
                '    held_auc = mdata.get("heldout_metrics", {}).get("auroc", "N/A")\n',
                '    held_lo = mdata.get("heldout_metrics", {}).get("auroc_ci_lo", "N/A")\n',
                '    held_hi = mdata.get("heldout_metrics", {}).get("auroc_ci_hi", "N/A")\n',
                '    print(f"[{model_id}]")\n',
                '    print(f"  Dev AUROC:      {dev_auc} [{dev_lo}, {dev_hi}]")\n',
                '    print(f"  Held-Out AUROC: {held_auc} [{held_lo}, {held_hi}]")\n',
                'print("=" * 80)\n',
                '\n',
                'expected_files = [\n',
                '    "nested_cv_results_m14_k4.json",\n',
                '    "m14_k4_oof_predictions.json",\n',
                '    "m14_k4_heldout_predictions.json",\n',
                '    "m14_k4_checkpoint.json"\n',
                ']\n',
                'for ef in expected_files:\n',
                '    p = os.path.join(WORK_DIR, ef)\n',
                '    exists = os.path.exists(p)\n',
                '    sz = os.path.getsize(p) if exists else 0\n',
                '    print(f"File: {ef:<32} Exists: {str(exists):<6} Size: {sz:,} bytes")\n'
            ]
        }
    ],
    'metadata': {
        'language_info': {'name': 'python'},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    },
    'nbformat': 4,
    'nbformat_minor': 4
}

out_path = Path('kaggle_notebooks/k4_m14_rerun.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f'Successfully created {out_path}')
