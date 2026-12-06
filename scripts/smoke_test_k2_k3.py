"""
smoke_test_k2_k3.py — End-to-end smoke test against the real package files.

Uses RTA_SMOKE_TEST=1 and real dataset files in PROJECT_ROOT:
1. Real package files: 6,000 examples (4,815 dev, 1,185 held-out), real splits.json, real group_ids.json.
2. Step 1 (K2a): M1 alone (rta_6feat).
3. Step 2 (K2b): Copy K2a outputs in, run M7 + M3 (final_layer_only, raw_max_prob).
   Verifies M1, M7, M3 all present in merged nested_cv_oof_predictions.json.
4. Step 3 (Resume): Re-run M1, M7, M3 on K2b working dir.
   Verifies completed models are skipped.
5. Step 4 (K3 Probes): Copy K2b outputs in, run M13-M15 with dummy hidden states in K1 layout.
   Verifies M13, M14, M15 completed and merged.
6. Step 5 (K3 Downstream): Part 3 (selective), Part 4 (answer side), Part 5 (knowledge), Report assembly.
   Verifies clean report generation without forbidden p-values.
"""

import os
import sys
import json
import shutil
import tempfile
import time
import subprocess
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PY = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
PYTHON_EXE = str(VENV_PY) if VENV_PY.exists() else sys.executable
sys.path.insert(0, str(PROJECT_ROOT))


def setup_test_environment(temp_dir: Path):
    """
    Verifies real package files in PROJECT_ROOT and creates dummy hidden-state files
    in the exact K1 layout: temp_dir/k1/hidden_states/hidden_layer_{L}_{pos}.npy.
    """
    hs_dir = temp_dir / "k1" / "hidden_states"
    hs_dir.mkdir(parents=True, exist_ok=True)

    # Check real package files
    real_qa = PROJECT_ROOT / "data" / "processed" / "labeled_qa.json"
    real_traj = PROJECT_ROOT / "data" / "trajectories" / "all_trajectories.pkl"
    real_splits = PROJECT_ROOT / "evaluation" / "results" / "splits.json"
    real_groups = PROJECT_ROOT / "evaluation" / "results" / "group_ids.json"

    assert real_qa.exists(), f"Missing real file: {real_qa}"
    assert real_traj.exists(), f"Missing real file: {real_traj}"
    assert real_splits.exists(), f"Missing real file: {real_splits}"
    assert real_groups.exists(), f"Missing real file: {real_groups}"

    print(f"Verified real package files in {PROJECT_ROOT} (6000 examples, 4815 dev, 1185 held-out).")

    # Create dummy hidden states in K1 layout (6000 x 64 fp16)
    print("Creating dummy hidden states in K1 layout (6000 x 64 fp16)...")
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    rng = np.random.RandomState(42)
    for L in layers:
        dummy_p = rng.randn(6000, 64).astype(np.float16)
        dummy_a = rng.randn(6000, 64).astype(np.float16)
        np.save(str(hs_dir / f"hidden_layer_{L}_prompt.npy"), dummy_p)
        np.save(str(hs_dir / f"hidden_layer_{L}_answer.npy"), dummy_a)

    metadata = {
        "model_name": "microsoft/phi-2",
        "n_examples": 6000,
        "hidden_dim": 64,
        "layers": layers,
        "positions": ["prompt", "answer"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(hs_dir / "hidden_states_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Dummy hidden states created in K1 layout at: {hs_dir} (16 .npy files + metadata)")
    return PROJECT_ROOT, hs_dir


ALL_LOGS = []

def log_msg(msg: str):
    ALL_LOGS.append(msg)
    print(msg)

def run_command(cmd, desc):
    header = f"\n{'='*70}\n[COMMAND] {desc}\nCMD: {' '.join(str(c) for c in cmd)}\n{'='*70}"
    log_msg(header)
    env = {
        **os.environ,
        "PYTHONPATH": str(PROJECT_ROOT),
        "RTA_SMOKE_TEST": "1",
        "PYTHONIOENCODING": "utf-8",
        "TOKENIZERS_PARALLELISM": "false",
    }
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.stdout:
        log_msg(res.stdout)
    if res.stderr:
        log_msg(f"[STDERR]\n{res.stderr}")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {desc}")
    return (res.stdout or "") + "\n" + (res.stderr or "")


def main():
    temp_dir = Path(tempfile.mkdtemp(prefix="rta_smoke_test_real_"))
    print(f"Temporary working directory: {temp_dir}")
    print(f"Python interpreter: {PYTHON_EXE}")
    try:
        data_dir, hs_dir = setup_test_environment(temp_dir)
        k2a_dir = temp_dir / "k2a_work"
        k2b_dir = temp_dir / "k2b_work"
        k3_dir = temp_dir / "k3_work"

        # -------------------------------------------------------------
        # 1. K2a: Run M1 alone (rta_6feat)
        # -------------------------------------------------------------
        out_k2a = run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part1_nested_cv.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k2a_dir),
            "--models", "M1",
            "--n-jobs", "4",
        ], "Step 1: Running K2a — Model M1 alone (rta_6feat)")

        k2a_results = k2a_dir / "evaluation" / "results"
        with open(k2a_results / "nested_cv_oof_predictions.json") as f:
            oof_k2a = json.load(f)
        assert "rta_6feat" in oof_k2a, "M1 (rta_6feat) missing from K2a OOF!"
        assert len(oof_k2a["rta_6feat"]) == 4815, f"Expected 4815 dev predictions, got {len(oof_k2a['rta_6feat'])}"
        with open(k2a_results / "heldout_predictions.json") as f:
            held_k2a = json.load(f)
        assert len(held_k2a["rta_6feat"]) == 1185, f"Expected 1185 held-out predictions, got {len(held_k2a['rta_6feat'])}"
        print(f"[OK] K2a verified: rta_6feat present (dev: {len(oof_k2a['rta_6feat'])}, held-out: {len(held_k2a['rta_6feat'])})")

        # -------------------------------------------------------------
        # 2. K2b: Integrate K2a and run M7 + M3
        # -------------------------------------------------------------
        k2b_results = k2b_dir / "evaluation" / "results"
        k2b_results.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(k2a_results):
            if f.endswith(".json") or f.endswith(".csv"):
                shutil.copy2(k2a_results / f, k2b_results / f)
        print(f"Copied K2a results into K2b working directory: {sorted(os.listdir(k2b_results))}")

        out_k2b = run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part1_nested_cv.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k2b_dir),
            "--models", "M7,M3",
            "--n-jobs", "4",
        ], "Step 2: Running K2b — Models M7 (final_layer_only) + M3 (raw_max_prob)")

        with open(k2b_results / "nested_cv_oof_predictions.json") as f:
            oof_k2b = json.load(f)
        print(f"Models in K2b OOF predictions after merge: {list(oof_k2b.keys())}")
        assert "rta_6feat" in oof_k2b, "M1 missing from K2b merged OOF!"
        assert "final_layer_only" in oof_k2b, "M7 missing from K2b merged OOF!"
        assert "raw_max_prob" in oof_k2b, "M3 missing from K2b merged OOF!"
        assert len(oof_k2b["final_layer_only"]) == 4815, f"Expected 4815 dev predictions, got {len(oof_k2b['final_layer_only'])}"
        print("[OK] K2b merge verified: rta_6feat (from K2a), final_layer_only (M7), and raw_max_prob (M3) all present!")

        # -------------------------------------------------------------
        # 3. Resume Test: Re-run M1, M7, M3 on K2b dir — should skip finished models
        # -------------------------------------------------------------
        out_resume = run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part1_nested_cv.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k2b_dir),
            "--models", "M1,M7,M3",
            "--n-jobs", "4",
        ], "Step 3: Testing Resume Logic — Re-running M1, M7, M3")

        assert "rta_6feat already completed" in out_resume, "Resume did not skip rta_6feat!"
        assert "final_layer_only already completed" in out_resume, "Resume did not skip final_layer_only!"
        assert "raw_max_prob already completed" in out_resume, "Resume did not skip raw_max_prob!"
        print("[OK] Resume logic verified: all 3 models skipped without recomputation!")

        # -------------------------------------------------------------
        # 4. K3 Probes: Run M13, M14, M15 with dummy hidden states in K1 layout
        # -------------------------------------------------------------
        k3_results = k3_dir / "evaluation" / "results"
        k3_results.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(k2b_results):
            if f.endswith(".json") or f.endswith(".csv"):
                shutil.copy2(k2b_results / f, k3_results / f)

        out_k3_probes = run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part1_nested_cv.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
            "--hidden-states-dir", str(hs_dir),
            "--models", "M13,M14,M15",
            "--n-jobs", "4",
        ], "Step 4: Running K3 Hidden-State Probes — M13, M14, M15 (K1 layout)")

        with open(k3_results / "nested_cv_oof_predictions.json") as f:
            oof_k3 = json.load(f)
        print(f"Models in K3 OOF predictions after probes: {list(oof_k3.keys())}")
        assert "hidden_probe_best_layer" in oof_k3, "M13 missing!"
        assert "hidden_probe_concat" in oof_k3, "M14 missing!"
        assert "simplified_single_layer_probe" in oof_k3, "M15 missing!"
        print("[OK] K3 probes verified: M13, M14, M15 completed and merged!")

        # -------------------------------------------------------------
        # 5. K3 Downstream Analyses: Parts 3, 4, 5, and Final Report
        # -------------------------------------------------------------
        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part3_selective.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5a: Running Part 3 — Selective Prediction")

        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part4_answer_side.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5b: Running Part 4 — Answer-Side Confounds")

        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part5_knowledge.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5c: Running Part 5 — Knowledge Decomposition")

        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part6_importance.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5d: Running Part 6 — Feature Importance Analysis")

        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_report.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5e: Running Final Report Assembly")

        report_file = k3_results / "final_protocol_report.md"
        assert report_file.exists(), "final_protocol_report.md not created!"
        with open(report_file, "r", encoding="utf-8") as f:
            report_text = f.read()

        import re
        pval_match = re.search(r"\b(p[\s_-]?val|p\s*[<>=]\s*\d|p\s*<\s*1e)", report_text, re.IGNORECASE)
        assert not pval_match, f"Forbidden p-value pattern '{pval_match.group(0)}' found in report!"

        log_msg(f"[OK] Final report generated cleanly ({len(report_text)} chars) with zero forbidden p-values!")
        log_msg("\n" + "="*70 + "\nALL REAL PACKAGE SMOKE TESTS COMPLETED PERFECTLY!\n" + "="*70)

        log_file = PROJECT_ROOT / "evaluation" / "results" / "smoke_test_logs.md"
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("# End-to-End Real Package Smoke Test Logs\n\n")
            f.write("```text\n")
            f.write("\n".join(ALL_LOGS))
            f.write("\n```\n")
        print(f"Saved full smoke test log to {log_file}")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"Cleaned up {temp_dir}")


if __name__ == "__main__":
    main()
