with open("scripts/smoke_test_k2_k3.py", "r", encoding="utf-8") as f:
    content = f.read()

# Replace run_command and print calls
target_run_cmd = """def run_command(cmd, desc):
    print(f"\\n{'='*70}\\n[COMMAND] {desc}\\nCMD: {' '.join(str(c) for c in cmd)}\\n{'='*70}")
    env = {
        **os.environ,
        "PYTHONPATH": str(PROJECT_ROOT),
        "RTA_SMOKE_TEST": "1",
        "PYTHONIOENCODING": "utf-8",
        "TOKENIZERS_PARALLELISM": "false",
    }
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(res.stdout)
    if res.stderr:
        print("[STDERR]", res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {desc}")
    return (res.stdout or "") + "\\n" + (res.stderr or "")"""

repl_run_cmd = """ALL_LOGS = []

def log_msg(msg: str):
    ALL_LOGS.append(msg)
    print(msg)

def run_command(cmd, desc):
    header = f"\\n{'='*70}\\n[COMMAND] {desc}\\nCMD: {' '.join(str(c) for c in cmd)}\\n{'='*70}"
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
        log_msg(f"[STDERR]\\n{res.stderr}")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {desc}")
    return (res.stdout or "") + "\\n" + (res.stderr or "")"""

target_end = """        print(f"[OK] Final report generated cleanly ({len(report_text)} chars) with zero forbidden p-values!")
        print("\\n" + "="*70 + "\\nALL REAL PACKAGE SMOKE TESTS COMPLETED PERFECTLY!\\n" + "="*70)"""

repl_end = """        log_msg(f"[OK] Final report generated cleanly ({len(report_text)} chars) with zero forbidden p-values!")
        log_msg("\\n" + "="*70 + "\\nALL REAL PACKAGE SMOKE TESTS COMPLETED PERFECTLY!\\n" + "="*70)

        log_file = PROJECT_ROOT / "evaluation" / "results" / "smoke_test_logs.md"
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("# End-to-End Real Package Smoke Test Logs\\n\\n")
            f.write("```text\\n")
            f.write("\\n".join(ALL_LOGS))
            f.write("\\n```\\n")
        print(f"Saved full smoke test log to {log_file}")"""

content_norm = content.replace("\r\n", "\n")
target_run_cmd_norm = target_run_cmd.replace("\r\n", "\n")
repl_run_cmd_norm = repl_run_cmd.replace("\r\n", "\n")
target_end_norm = target_end.replace("\r\n", "\n")
repl_end_norm = repl_end.replace("\r\n", "\n")

if target_run_cmd_norm in content_norm:
    content_norm = content_norm.replace(target_run_cmd_norm, repl_run_cmd_norm)
    print("Replaced run_command")
else:
    print("Failed to find run_command")

if target_end_norm in content_norm:
    content_norm = content_norm.replace(target_end_norm, repl_end_norm)
    print("Replaced end")
else:
    print("Failed to find end")

if "\r\n" in content:
    content_norm = content_norm.replace("\n", "\r\n")

with open("scripts/smoke_test_k2_k3.py", "w", encoding="utf-8") as f:
    f.write(content_norm)
print("Updated smoke_test_k2_k3.py")

