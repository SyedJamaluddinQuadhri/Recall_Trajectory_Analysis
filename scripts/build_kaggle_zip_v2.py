"""
Build kaggle_package_v2.zip for RTA Final Protocol V2 (including K4 standalone notebook and runner).
Run from project root: python scripts/build_kaggle_zip_v2.py
"""
import zipfile
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ZIP   = os.path.join(PROJECT_ROOT, "kaggle_package_v2.zip")

INCLUDE_DIRS = [
    "src",
    "scripts",
    "configs",
    "kaggle_notebooks",
]

INCLUDE_FILES = [
    "data/processed/labeled_qa.json",
    "data/trajectories/all_trajectories.pkl",
    "data/trajectories/baseline_norms.json",
    "evaluation/results/splits.json",
    "evaluation/results/group_ids.json",
    "evaluation/results/stage6_gated_correction.json",
    "evaluation/results/data_audit_results.json",
    "data/processed/answer_token_counts.json",
    "data/processed/lenient_flagged_ids.json",
    "evaluation/results/answer_token_counts.json",
    "evaluation/results/lenient_flagged_ids.json",
    "evaluation/results/label_audit_sheet_reviewed.csv",
    "evaluation/results/label_audit_sheet_1.csv",
    "evaluation/results/part4_audit_v2.json",
    "evaluation/results/part4_label_noise_bounds_v2.json",
    "evaluation/results/final_addendum_plan.md",
    "requirements_kaggle.txt",
    "KAGGLE_RUNBOOK.md",
]

EXCLUDE_DIR_NAMES = {
    "venv", ".venv", "__pycache__", ".hf_cache", "hf_cache",
    ".git", ".mypy_cache", ".pytest_cache", "offload",
    "models", "data/raw", "node_modules", "evaluation/kaggle results",
    "rta_results_for_review",
}

EXCLUDE_SUFFIXES = {
    ".pyc", ".pyo", ".pt", ".bin", ".env", ".ckpt", ".safetensors",
}

EXCLUDE_FILENAMES = {
    ".env", ".env.local", ".DS_Store", "Thumbs.db",
    "smoke_test_k2_k3.py", "generate_kaggle_notebooks.py",
}

def should_exclude(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    for part in parts[:-1]:
        if part in EXCLUDE_DIR_NAMES:
            return True
    fname = parts[-1]
    _, ext = os.path.splitext(fname)
    if ext.lower() in EXCLUDE_SUFFIXES:
        return True
    if fname in EXCLUDE_FILENAMES:
        return True
    return False

def walk_dir(dir_path, base_name):
    for root, dirs, files in os.walk(dir_path):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIR_NAMES]
        for fname in files:
            disk_path = os.path.join(root, fname)
            rel_to_project = os.path.relpath(disk_path, PROJECT_ROOT)
            if not should_exclude(rel_to_project):
                arcname = rel_to_project.replace("\\", "/")
                yield disk_path, arcname

def main():
    if os.path.exists(OUTPUT_ZIP):
        os.remove(OUTPUT_ZIP)
        print(f"Removed existing {OUTPUT_ZIP}")

    total_files = 0
    total_bytes = 0

    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dir_name in INCLUDE_DIRS:
            dir_path = os.path.join(PROJECT_ROOT, dir_name)
            if not os.path.isdir(dir_path):
                print(f"  WARNING: dir not found, skipping: {dir_name}")
                continue
            for disk_path, arcname in walk_dir(dir_path, dir_name):
                zf.write(disk_path, arcname)
                sz = os.path.getsize(disk_path)
                total_bytes += sz
                total_files += 1

        for rel_path in INCLUDE_FILES:
            disk_path = os.path.join(PROJECT_ROOT, rel_path)
            if not os.path.isfile(disk_path):
                print(f"  WARNING: file not found, skipping: {rel_path}")
                continue
            arcname = rel_path.replace("\\", "/")
            zf.write(disk_path, arcname)
            sz = os.path.getsize(disk_path)
            total_bytes += sz
            total_files += 1

    zip_size = os.path.getsize(OUTPUT_ZIP)
    print("=" * 60)
    print(f"Created: {OUTPUT_ZIP}")
    print(f"Files included:     {total_files}")
    print(f"Uncompressed total: {total_bytes/1e6:.2f} MB")
    print(f"Zip size:           {zip_size/1e6:.2f} MB")
    print("=" * 60)

if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    main()
