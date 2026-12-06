import json

cell_source_code = """# Cell 3: Run M13, M14, M15 (Hidden-state linear probes) with PCA(256) fix
import subprocess, sys, os, glob, shutil

# 1. Clean leftover joblib temp files to free disk space
for p in glob.glob('/tmp/joblib*') + glob.glob('/dev/shm/joblib*') + glob.glob('/tmp/*tmp*'):
    try:
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    except Exception:
        pass

src_script = os.path.join(DATA_DIR, 'scripts', 'run_final_part1_nested_cv.py')
dst_script = '/kaggle/working/run_final_part1_nested_cv.py'

# Check if upfront PCA(256) is in the script; if not, patch a working copy to avoid 9-min unreduced timing
with open(src_script, 'r', encoding='utf-8') as f:
    code = f.read()

timing_target = '    if has_hidden and hs_arrays and needs_hs:\\n        log.info("Running per-layer hidden probe analysis (M14 timing measurement)...")'
upfront_pca = '''    if has_hidden and hs_arrays and needs_hs:
        if os.environ.get("FORCE_M14_PCA") == "1" or features["hidden_probe_concat"].shape[1] > 2048:
            log.warning("[M14 RUNTIME GUARD] High-dim features detected; applying PCA(256) upfront on dev_idx.")
            from sklearn.decomposition import PCA
            pca_dim = min(256, features["hidden_probe_concat"].shape[1])
            pca = PCA(n_components=pca_dim, random_state=42)
            pca.fit(features["hidden_probe_concat"][dev_idx])
            features["hidden_probe_concat"] = pca.transform(features["hidden_probe_concat"]).astype(np.float32)
            log.info(f"[M14 RUNTIME GUARD] Reduced hidden_probe_concat shape to {features['hidden_probe_concat'].shape} via PCA(256).")'''

if timing_target in code:
    code = code.replace(timing_target, upfront_pca)
    with open(dst_script, 'w', encoding='utf-8') as f:
        f.write(code)
    script_to_run = dst_script
    print('[K3] Patched run_final_part1_nested_cv.py in /kaggle/working to apply PCA(256) upfront.')
else:
    script_to_run = src_script
    print('[K3] Using existing script with FORCE_M14_PCA=1.')

env = {
    **os.environ,
    'PYTHONPATH': f'/kaggle/working:{DATA_DIR}',
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'FORCE_M14_PCA': '1',
}

result = subprocess.run(
    [
        sys.executable,
        script_to_run,
        '--data-dir', DATA_DIR,
        '--output-dir', WORK_DIR,
        '--hidden-states-dir', HS_DIR,
        '--models', 'M13,M14,M15',
        '--n-jobs', '2',
    ],
    env=env,
    capture_output=False,
)
print(f'\\nM13-M15 exit code: {result.returncode}')
if result.returncode != 0:
    raise RuntimeError(f'run_final_part1_nested_cv.py failed with exit code {result.returncode}')
"""

# Format into list of lines with trailing newlines as expected by ipynb
source_lines = [line + "\n" for line in cell_source_code.split("\n")]
# Remove the extra newline on the very last line if empty
if source_lines and source_lines[-1] == "\n":
    source_lines.pop()

for nb_path in ['kaggle_notebooks/k3_analysis.ipynb', 'kaggle_package/kaggle_notebooks/k3_analysis.ipynb']:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb['cells']:
        if cell.get('id') == 'k3-m13-m15':
            cell['source'] = source_lines
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f'Successfully updated {nb_path}')
