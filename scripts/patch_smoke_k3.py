with open("scripts/smoke_test_k2_k3.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_part5_knowledge.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5c: Running Part 5 — Knowledge Decomposition")

        run_command([
            PYTHON_EXE, str(PROJECT_ROOT / "scripts" / "run_final_report.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(k3_dir),
        ], "Step 5d: Running Final Report Assembly")"""

replacement = """        run_command([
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
        ], "Step 5e: Running Final Report Assembly")"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
replacement_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement_norm)
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/smoke_test_k2_k3.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Patched smoke_test_k2_k3.py successfully.")
else:
    print("Target not found in smoke_test_k2_k3.py")

