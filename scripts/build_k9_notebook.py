"""Generate scripts/run_final_part1_k9_extended_c.py and kaggle_notebooks/k9_allconfounds_extended_c.ipynb."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
k8_src = (ROOT / "scripts" / "run_final_part1_k8_extended_c.py").read_text(encoding="utf-8")

k9_src = (
    k8_src.replace(
        "EXTENDED_C_GRID = [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0]",
        "EXTENDED_C_GRID = [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]",
    )
    .replace(
        "K8: Extended C-Grid Rerun for M6, M8, M9, M10.",
        "K9: Extended C-Grid (up to 1e4) for M10 (all_confounds) / M6, M8, M9.",
    )
    .replace(
        "C in {1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0}",
        "C in {1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4}",
    )
    .replace(
        "K8: Extended C-Grid Nested CV (M6, M8, M9, M10)",
        "K9: Extended C-Grid Nested CV (C up to 1e4)",
    )
    .replace(
        "K8 CPU rerun with extended small-C grid",
        "K9 CPU rerun with extended C-grid up to 1e4",
    )
    .replace("nested_cv_results_k8", "nested_cv_results_k9")
    .replace("k8_{m}_oof_predictions.json", "k9_{m}_oof_predictions.json")
    .replace("k8_{m}_heldout_predictions.json", "k9_{m}_heldout_predictions.json")
    .replace("k8{suffix}_oof_predictions.json", "k9{suffix}_oof_predictions.json")
    .replace("k8{suffix}_heldout_predictions.json", "k9{suffix}_heldout_predictions.json")
    .replace("K8 execution finished successfully.", "K9 execution finished successfully.")
)

(ROOT / "scripts" / "run_final_part1_k9_extended_c.py").write_text(k9_src, encoding="utf-8")
k9_dir = ROOT / "evaluation" / "results" / "K9"
k9_dir.mkdir(parents=True, exist_ok=True)
(k9_dir / "run_final_part1_k9_extended_c.py").write_text(k9_src, encoding="utf-8")

nb = json.loads((ROOT / "kaggle_notebooks" / "k8_confounds_extended_c.ipynb").read_text(encoding="utf-8"))
for cell in nb["cells"]:
    src = "".join(cell["source"])
    if "SCRIPT_CODE =" in src:
        cell["source"] = [
            "# Cell 3: Embed & Write run_final_part1_k9_extended_c.py\n",
            "from pathlib import Path\n\n",
            "SCRIPT_CODE = " + json.dumps(k9_src) + "\n\n",
            'runner_path = Path(WORK_DIR) / "run_final_part1_k9_extended_c.py"\n',
            'runner_path.write_text(SCRIPT_CODE, encoding="utf-8")\n',
            'print(f"Runner written to {runner_path} ({len(SCRIPT_CODE)} chars)")\n',
        ]
    else:
        src = (
            src.replace(
                "K8: RTA Surface Confound Baselines (M6, M8, M9, M10) Extended C-Grid Rerun",
                "K9: RTA all_confounds (M10) Extended C-Grid (up to 1e4)",
            )
            .replace("100.0} (7 values)", "100.0, 1e3, 1e4} (9 values)")
            .replace("run_final_part1_k8_extended_c.py", "run_final_part1_k9_extended_c.py")
            .replace('"--model", "all"', '"--model", "all_confounds"')
            .replace("nested_cv_results_k8.json", "nested_cv_results_k9_all_confounds.json")
            .replace("K8 EXTENDED C-GRID", "K9 EXTENDED C-GRID (UP TO 1e4)")
        )
        cell["source"] = [line + "\n" for line in src.splitlines()]

(ROOT / "kaggle_notebooks" / "k9_allconfounds_extended_c.ipynb").write_text(
    json.dumps(nb, indent=1), encoding="utf-8"
)
print("Built K9 script and notebook.")
