"""Assemble updated rta_deployment_package/, MANIFEST.md, PACKAGE_CHECK.md, and rta_deployment_results_for_review.zip (12-tok cap=8 primary + uncapped & 8-tok appendices)."""
import hashlib
import shutil
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "rta_deployment_package"
ZIP_PATH = ROOT / "rta_deployment_results_for_review.zip"
TASK_LOGS_DIR = Path(
    r"C:\Users\syedj\.gemini\antigravity\brain\a4d1b70c-fb5c-4c7b-b323-7d1cba4c3776\.system_generated\tasks"
)

COPIES = [
    # 1_correctness (K1-pos-fixed 12-tok cap=8 primary + all prior appendices preserved)
    (ROOT / "evaluation/results/position_offset_diagnostic.json", PKG / "1_correctness/position_offset_diagnostic.json"),
    (ROOT / "evaluation/results/reproduce_auroc_v2.json", PKG / "1_correctness/reproduce_auroc_v2.json"),
    (ROOT / "evaluation/results/reproduce_auroc_v3.json", PKG / "1_correctness/reproduce_auroc_v3.json"),
    (ROOT / "evaluation/results/reproduce_auroc_12tok_checkpoint.json", PKG / "1_correctness/reproduce_auroc_12tok_checkpoint.json"),
    (ROOT / "evaluation/results/reproduce_auroc_v4_12tok_cap8.json", PKG / "1_correctness/reproduce_auroc_v4_12tok_cap8.json"),
    (ROOT / "evaluation/results/reproduce_auroc_12tok_cap8_checkpoint.json", PKG / "1_correctness/reproduce_auroc_12tok_cap8_checkpoint.json"),
    (ROOT / "evaluation/results/reproduce_auroc_12tok_cap8_posfixed.json", PKG / "1_correctness/reproduce_auroc_12tok_cap8_posfixed.json"),
    (ROOT / "evaluation/results/reproduce_auroc_12tok_cap8_posfixed_checkpoint.json", PKG / "1_correctness/reproduce_auroc_12tok_cap8_posfixed_checkpoint.json"),
    (ROOT / "evaluation/results/paired_auroc_diffs.json", PKG / "1_correctness/paired_auroc_diffs.json"),
    (ROOT / "evaluation/results/generation_settings_diff.json", PKG / "1_correctness/generation_settings_diff.json"),
    (ROOT / "evaluation/results/extended_alignment_check.json", PKG / "1_correctness/extended_alignment_check.json"),
    (ROOT / "evaluation/results/splits_hash_documentation.json", PKG / "1_correctness/splits_hash_documentation.json"),
    # 2_latency (controlled interleaved v4 primary + prior appendices preserved)
    (ROOT / "evaluation/results/latency_v2_12tok.csv", PKG / "2_latency/latency_v2_12tok.csv"),
    (ROOT / "evaluation/results/latency_summary_v2_12tok.json", PKG / "2_latency/latency_summary_v2_12tok.json"),
    (ROOT / "evaluation/results/latency_v3_12tok_cap8.csv", PKG / "2_latency/latency_v3_12tok_cap8.csv"),
    (ROOT / "evaluation/results/latency_summary_v3_12tok_cap8.json", PKG / "2_latency/latency_summary_v3_12tok_cap8.json"),
    (ROOT / "evaluation/results/latency_controlled_v4.csv", PKG / "2_latency/latency_controlled_v4.csv"),
    (ROOT / "evaluation/results/latency_summary_controlled_v4.json", PKG / "2_latency/latency_summary_controlled_v4.json"),
    # 3_kaggle/K7_sampling & K9
    (ROOT / "evaluation/results/k7_sensitivity.json", PKG / "3_kaggle/K7_sampling/k7_sensitivity.json"),
    (ROOT / "evaluation/results/K9/nested_cv_results_k9_all_confounds.json", PKG / "3_kaggle/K9_extended_c/nested_cv_results_k9_all_confounds.json"),
    (ROOT / "evaluation/results/K9/k9_all_confounds_heldout_predictions.json", PKG / "3_kaggle/K9_extended_c/k9_all_confounds_heldout_predictions.json"),
    (ROOT / "evaluation/results/K9/k9_all_confounds_oof_predictions.json", PKG / "3_kaggle/K9_extended_c/k9_all_confounds_oof_predictions.json"),
    (ROOT / "evaluation/results/K9/run_final_part1_k9_extended_c.py", PKG / "3_kaggle/K9_extended_c/run_final_part1_k9_extended_c.py"),
    (ROOT / "kaggle_notebooks/k9_allconfounds_extended_c.ipynb", PKG / "3_kaggle/K9_extended_c/k9_allconfounds_extended_c.ipynb"),
    (ROOT / "evaluation/results/K9/k9_all_confounds.log", PKG / "3_kaggle/K9_extended_c/k9_all_confounds.log"),
    # 4_ood_and_figure (controlled + K1-pos-fixed v5 primary & RTX appendix + prior v2..v4 appendices preserved)
    (ROOT / "evaluation/figures/cost_vs_auroc_v2.png", PKG / "4_ood_and_figure/cost_vs_auroc_v2.png"),
    (ROOT / "evaluation/results/cost_vs_auroc_data_v2.json", PKG / "4_ood_and_figure/cost_vs_auroc_data_v2.json"),
    (ROOT / "evaluation/figures/cost_vs_auroc_v3.png", PKG / "4_ood_and_figure/cost_vs_auroc_v3.png"),
    (ROOT / "evaluation/results/cost_vs_auroc_data_v3.json", PKG / "4_ood_and_figure/cost_vs_auroc_data_v3.json"),
    (ROOT / "evaluation/figures/cost_vs_auroc_v4.png", PKG / "4_ood_and_figure/cost_vs_auroc_v4.png"),
    (ROOT / "evaluation/results/cost_vs_auroc_data_v4.json", PKG / "4_ood_and_figure/cost_vs_auroc_data_v4.json"),
    (ROOT / "evaluation/figures/cost_vs_auroc_v5.png", PKG / "4_ood_and_figure/cost_vs_auroc_v5.png"),
    (ROOT / "evaluation/figures/cost_vs_auroc_v5_appendix_with_rtx_sampling.png", PKG / "4_ood_and_figure/cost_vs_auroc_v5_appendix_with_rtx_sampling.png"),
    (ROOT / "evaluation/results/cost_vs_auroc_data_v5.json", PKG / "4_ood_and_figure/cost_vs_auroc_data_v5.json"),
    (ROOT / "evaluation/results/k7_sensitivity.json", PKG / "4_ood_and_figure/k7_sensitivity.json"),
    (ROOT / "evaluation/results/ood_sciq_v2.json", PKG / "4_ood_and_figure/ood_sciq_v2.json"),
    (ROOT / "evaluation/results/ood_sciq_v3_12tok_cap8.json", PKG / "4_ood_and_figure/ood_sciq_v3_12tok_cap8.json"),
    (ROOT / "evaluation/results/ood_sciq_12tok_cap8_posfixed.json", PKG / "4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json"),
    (ROOT / "evaluation/results/ood_sciq_baselines.json", PKG / "4_ood_and_figure/ood_sciq_baselines.json"),
    (ROOT / "evaluation/results/ood_sciq_baselines_12tok.json", PKG / "4_ood_and_figure/ood_sciq_baselines_12tok.json"),
    (ROOT / "evaluation/results/sciq_length_and_nll_8tok.json", PKG / "4_ood_and_figure/sciq_length_and_nll_8tok.json"),
    (ROOT / "evaluation/results/sciq_length_and_nll_12tok.json", PKG / "4_ood_and_figure/sciq_length_and_nll_12tok.json"),
    # 5_scripts_and_env
    (ROOT / "scripts/deployment/deploy_phi2_detector.py", PKG / "5_scripts_and_env/deploy_phi2_detector.py"),
    (ROOT / "scripts/deployment/position_offset_diagnostic.py", PKG / "5_scripts_and_env/position_offset_diagnostic.py"),
    (ROOT / "scripts/deployment/measure_latency.py", PKG / "5_scripts_and_env/measure_latency.py"),
    (ROOT / "scripts/deployment/measure_latency_controlled.py", PKG / "5_scripts_and_env/measure_latency_controlled.py"),
    (ROOT / "scripts/deployment/reproduce_auroc.py", PKG / "5_scripts_and_env/reproduce_auroc.py"),
    (ROOT / "scripts/deployment/ood_eval.py", PKG / "5_scripts_and_env/ood_eval.py"),
    (ROOT / "scripts/deployment/paired_auroc_diffs.py", PKG / "5_scripts_and_env/paired_auroc_diffs.py"),
    (ROOT / "scripts/deployment/recompute_variantb.py", PKG / "5_scripts_and_env/recompute_variantb.py"),
    (ROOT / "scripts/deployment/diff_generation_settings.py", PKG / "5_scripts_and_env/diff_generation_settings.py"),
    (ROOT / "scripts/deployment/plot_cost_vs_auroc_v2.py", PKG / "5_scripts_and_env/plot_cost_vs_auroc_v2.py"),
    (ROOT / "scripts/deployment/plot_cost_vs_auroc_v3.py", PKG / "5_scripts_and_env/plot_cost_vs_auroc_v3.py"),
    (ROOT / "scripts/deployment/plot_cost_vs_auroc_v4.py", PKG / "5_scripts_and_env/plot_cost_vs_auroc_v4.py"),
    (ROOT / "scripts/deployment/plot_cost_vs_auroc_v5.py", PKG / "5_scripts_and_env/plot_cost_vs_auroc_v5.py"),
    (ROOT / "scripts/deployment/k7_sensitivity.py", PKG / "5_scripts_and_env/k7_sensitivity.py"),
    (ROOT / "scripts/deployment/extended_alignment_check.py", PKG / "5_scripts_and_env/extended_alignment_check.py"),
    (ROOT / "scripts/deployment/document_splits_hash.py", PKG / "5_scripts_and_env/document_splits_hash.py"),
    (ROOT / "scripts/deployment/ood_sciq_baselines.py", PKG / "5_scripts_and_env/ood_sciq_baselines.py"),
    (ROOT / "scripts/deployment/analyze_sciq_length_and_nll.py", PKG / "5_scripts_and_env/analyze_sciq_length_and_nll.py"),
    (ROOT / "scripts/run_final_part1_k9_extended_c.py", PKG / "5_scripts_and_env/run_final_part1_k9_extended_c.py"),
    (ROOT / "evaluation/results/system_environment_v2.json", PKG / "5_scripts_and_env/system_environment_v2.json"),
    # 8_logs (all persisted evaluation/logs)
    (ROOT / "evaluation/logs/k7_sensitivity_containment.log", PKG / "8_logs/k7_sensitivity_containment.log"),
    (ROOT / "evaluation/logs/sciq_length_and_nll_8tok.log", PKG / "8_logs/sciq_length_and_nll_8tok.log"),
    (ROOT / "evaluation/logs/sciq_length_and_nll_12tok.log", PKG / "8_logs/sciq_length_and_nll_12tok.log"),
    (ROOT / "evaluation/logs/extended_alignment_stored_ids.log", PKG / "8_logs/extended_alignment_stored_ids.log"),
    (ROOT / "evaluation/logs/extended_alignment_12tok_tau.log", PKG / "8_logs/extended_alignment_12tok_tau.log"),
    (ROOT / "evaluation/logs/extended_alignment_12tok_cap8.log", PKG / "8_logs/extended_alignment_12tok_cap8.log"),
    (ROOT / "evaluation/logs/extended_alignment_12tok_cap8_posfixed.log", PKG / "8_logs/extended_alignment_12tok_cap8_posfixed.log"),
    (ROOT / "evaluation/logs/position_offset_diagnostic.log", PKG / "8_logs/position_offset_diagnostic.log"),
    (ROOT / "evaluation/logs/measure_latency_12tok.log", PKG / "8_logs/measure_latency_12tok.log"),
    (ROOT / "evaluation/logs/measure_latency_12tok_cap8.log", PKG / "8_logs/measure_latency_12tok_cap8.log"),
    (ROOT / "evaluation/logs/measure_latency_controlled_v4.log", PKG / "8_logs/measure_latency_controlled_v4.log"),
    (ROOT / "evaluation/logs/reproduce_auroc_variantb_12tok.log", PKG / "8_logs/reproduce_auroc_variantb_12tok.log"),
    (ROOT / "evaluation/logs/reproduce_auroc_variantb_12tok_cap8.log", PKG / "8_logs/reproduce_auroc_variantb_12tok_cap8.log"),
    (ROOT / "evaluation/logs/reproduce_auroc_variantb_12tok_cap8_posfixed.log", PKG / "8_logs/reproduce_auroc_variantb_12tok_cap8_posfixed.log"),
    (ROOT / "evaluation/logs/ood_eval_12tok.log", PKG / "8_logs/ood_eval_12tok.log"),
    (ROOT / "evaluation/logs/ood_eval_12tok_cap8.log", PKG / "8_logs/ood_eval_12tok_cap8.log"),
    (ROOT / "evaluation/logs/ood_eval_12tok_cap8_posfixed.log", PKG / "8_logs/ood_eval_12tok_cap8_posfixed.log"),
    (ROOT / "evaluation/logs/ood_sciq_baselines_12tok.log", PKG / "8_logs/ood_sciq_baselines_12tok.log"),
    (ROOT / "evaluation/logs/paired_auroc_diffs.log", PKG / "8_logs/paired_auroc_diffs.log"),
    (ROOT / "evaluation/logs/plot_cost_vs_auroc_v3.log", PKG / "8_logs/plot_cost_vs_auroc_v3.log"),
    (ROOT / "evaluation/logs/plot_cost_vs_auroc_v4.log", PKG / "8_logs/plot_cost_vs_auroc_v4.log"),
    (ROOT / "evaluation/logs/plot_cost_vs_auroc_v5.log", PKG / "8_logs/plot_cost_vs_auroc_v5.log"),
]

DESCRIPTIONS = {
    "1_correctness/deployment_config.json": "Deployment probe config: abstention rule, tau_primary=0.5, tau_80pct=0.9",
    "1_correctness/extended_alignment_check.json": "Extended alignment & tau sweep: 12-tok cap=8 K1-pos PRIMARY + pos+1, uncapped & 8-tok appendices",
    "1_correctness/feature_alignment_check.json": "Original 20-example L2 distance check (appendix)",
    "1_correctness/generation_settings_diff.json": "Diff of Stage 2 (12-tok) vs initial deployment (8-tok) settings",
    "1_correctness/paired_auroc_diffs.json": "Paired bootstrap (B=5000, n=1185) AUROC diffs with 95% CIs (no p-values)",
    "1_correctness/position_offset_diagnostic.json": "Diagnostic on 20 aligned examples at position offsets -1, 0 (K1 rule -> cos=0.999978), +1",
    "1_correctness/reproduce_auroc_12tok_cap8_posfixed.json": "PRIMARY 12-tok cap=8 K1-pos Variant B: AUROC=0.8233 [0.7960,0.8483], r=0.999987 vs K5b",
    "1_correctness/reproduce_auroc_12tok_cap8_posfixed_checkpoint.json": "Per-example predictions from PRIMARY 12-tok cap=8 K1-pos Variant B rerun (1185 examples)",
    "1_correctness/reproduce_auroc_12tok_cap8_checkpoint.json": "12-tok cap=8 pos+1 appendix: per-example predictions (1185 examples)",
    "1_correctness/reproduce_auroc_12tok_checkpoint.json": "12-tok uncapped pos+1 appendix: per-example predictions (1185 examples)",
    "1_correctness/reproduce_auroc_checkpoint.json": "8-token appendix: per-example predictions from Variant A & Variant B (1185 examples)",
    "1_correctness/reproduce_auroc_v1.json": "8-token appendix: original v1 reproduction check",
    "1_correctness/reproduce_auroc_v2.json": "8-token appendix: recomputed Variant B Stage-2 labels AUROC=0.7503",
    "1_correctness/reproduce_auroc_v3.json": "12-tok uncapped pos+1 appendix: Variant B AUROC=0.7976 [0.7665,0.8259]",
    "1_correctness/reproduce_auroc_v4_12tok_cap8.json": "12-tok cap=8 pos+1 appendix: Variant B AUROC=0.8024 [0.7716,0.8300]",
    "1_correctness/splits_hash_documentation.json": "Documentation of splits.json internal sha256 field (3302f2f5...) vs file bytes sha256 (4aedd897...)",
    "2_latency/latency_controlled_v4.csv": "PRIMARY controlled interleaved latency CSV (150 queries x 3 modes, 10 warmup, plugged in)",
    "2_latency/latency_summary_controlled_v4.json": "PRIMARY controlled latency summary (median, IQR, mean+/-SD) + paired bootstrap CIs",
    "2_latency/latency_summary_v1.json": "8-token appendix: latency summary RTX 2050 (n=100)",
    "2_latency/latency_summary_v2_12tok.json": "12-tok uncapped appendix: latency summary RTX 2050 (n=100)",
    "2_latency/latency_summary_v3_12tok_cap8.json": "12-tok cap=8 appendix (sequential, experienced tail throttling): latency summary RTX 2050",
    "2_latency/latency_v1.csv": "8-token appendix: raw latency CSV (100 queries x 3 modes)",
    "2_latency/latency_v2_12tok.csv": "12-tok uncapped appendix: raw latency CSV (100 queries x 3 modes)",
    "2_latency/latency_v3_12tok_cap8.csv": "12-tok cap=8 appendix: raw latency CSV (100 queries x 3 modes)",
    "3_kaggle/K7_sampling/k7_sensitivity.json": "K7 sensitivity (raw 0.6619, 3w-prefix 0.5915, containment 0.7175), 100q RTX latency",
    "4_ood_and_figure/cost_vs_auroc_data_v1.json": "Appendix: v1 cost data table",
    "4_ood_and_figure/cost_vs_auroc_data_v2.json": "Appendix: v2 cost data table",
    "4_ood_and_figure/cost_vs_auroc_data_v3.json": "Appendix: v3 cost data table",
    "4_ood_and_figure/cost_vs_auroc_data_v4.json": "Appendix: v4 cost data table",
    "4_ood_and_figure/cost_vs_auroc_data_v5.json": "PRIMARY controlled cost vs AUROC v5 data table + RTX sampling appendix point",
    "4_ood_and_figure/cost_vs_auroc_v1.png": "Appendix: v1 cost figure",
    "4_ood_and_figure/cost_vs_auroc_v2.png": "Appendix: v2 cost figure",
    "4_ood_and_figure/cost_vs_auroc_v3.png": "Appendix: v3 cost figure",
    "4_ood_and_figure/cost_vs_auroc_v4.png": "Appendix: v4 cost figure",
    "4_ood_and_figure/cost_vs_auroc_v5.png": "PRIMARY controlled cost vs AUROC figure (median latency with IQR, K1-pos probe)",
    "4_ood_and_figure/cost_vs_auroc_v5_appendix_with_rtx_sampling.png": "Appendix cost figure including RTX 2050 8-tok sampling point labeled by hardware",
    "4_ood_and_figure/ood_sciq_v1.json": "8-token appendix: RTX 2050 SciQ OOD eval (AUROC=0.6013)",
    "4_ood_and_figure/ood_sciq_v2.json": "12-tok uncapped pos+1 appendix: RTX 2050 SciQ OOD eval (AUROC=0.6845)",
    "4_ood_and_figure/ood_sciq_v3_12tok_cap8.json": "12-tok cap=8 pos+1 appendix: RTX 2050 SciQ OOD eval (AUROC=0.6926)",
    "4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json": "PRIMARY 12-tok cap=8 K1-pos RTX 2050 SciQ OOD eval (AUROC=0.7191 [0.6876,0.7492], AURC=0.3849)",
    "4_ood_and_figure/ood_sciq_baselines.json": "8-token appendix: SciQ baselines",
    "4_ood_and_figure/ood_sciq_baselines_12tok.json": "12-tok SciQ baselines (Mean/Max/First/Sum NLL, RTA 6-feat, Random)",
    "4_ood_and_figure/sciq_length_and_nll_8tok.json": "8-token appendix: SciQ answer-length AUROC & Mean-NLL breakdown",
    "4_ood_and_figure/sciq_length_and_nll_12tok.json": "12-tok SciQ answer-length AUROC & Mean-NLL breakdown",
    "5_scripts_and_env/system_environment_v2.json": "Recorded system CPU model name (AMD Ryzen 7 5800HS) and Windows power plan",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for src, dst in COPIES:
        if not src.exists():
            raise FileNotFoundError(f"Missing source file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied -> {dst.relative_to(PKG)}")

    pkg_check = """# PACKAGE_CHECK.md

Updated: 2026-11-29T15:45 IST (K1-Position-Matched Probe + Controlled Interleaved Latency Primary; All Prior Outputs Kept as Appendices)

---

## !! SMOKE-RUN FLAGS & APPENDIX NOTE !!

> - **PRIMARY DEPLOYMENT SETTING**: `MAX_NEW_TOKENS = 12` (matches Stage 2 `src/dataset/build_factual_qa.py`), `feature_cap = 8` (`--feature-cap 8`, matching `all_trajectories.pkl`), and K1-exact token positions via `build_teacher_forced_input()` (`predict_positions[0]-1`, `predict_positions[-1]`).
> - **APPENDICES PRESERVED**: Prior `+1`-offset `cap=8` (`reproduce_auroc_v4_12tok_cap8.json`, `ood_sciq_v3_12tok_cap8.json`, `latency_summary_v3_12tok_cap8.json`, `cost_vs_auroc_v4.png`), 12-token uncapped (`reproduce_auroc_v3.json`, `latency_summary_v2_12tok.json`, `ood_sciq_v2.json`, `cost_vs_auroc_v3.png`), 8-token (`reproduce_auroc_v1.json`, `reproduce_auroc_v2.json`, `latency_summary_v1.json`, `ood_sciq_v1.json`, `cost_vs_auroc_v2.png`), and the RTX-sampling cost appendix (`cost_vs_auroc_v5_appendix_with_rtx_sampling.png`) are preserved intact.
> - **K7 SAMPLING**: `k7_runner.py` (line 29) used `max_new_tokens = 8` (`k7_smoke_results.json` n=10 then `k7_results.json` n=1185); `k7_sensitivity.py` 100q local latency also used `MAX_TOKENS = 8`. K7 has not been rerun on Kaggle at 12 tokens.
> - **K7b / K8 / K9**: K7b smoke then full (n=1000, Kaggle CPU); K8 smoke then full (C up to 100); K9 full CPU rerun (C up to 1e4).

---

## 1. SETTINGS & COUNTS (Primary Controlled + Prior Appendices)

| Item | Script/Notebook | Setting | n | Source |
|------|----------------|---------|---|--------|
| Position Offset Diagnostic | `position_offset_diagnostic.py` | Offsets `-1, 0, +1` around K1 rule | 20 aligned | `1_correctness/position_offset_diagnostic.json`, `8_logs/position_offset_diagnostic.log` |
| Variant B (PRIMARY 12-tok `cap=8` K1-pos) | `reproduce_auroc.py --variant b --feature-cap 8 --tag 12tok_cap8_posfixed` | K1-exact positions + `MAX_NEW_TOKENS=12` | 1185 | `1_correctness/reproduce_auroc_12tok_cap8_posfixed.json`, `8_logs/reproduce_auroc_variantb_12tok_cap8_posfixed.log` |
| SciQ OOD (PRIMARY 12-tok `cap=8` K1-pos) | `ood_eval.py --feature-cap 8 --tag 12tok_cap8_posfixed` | K1-exact positions + `MAX_NEW_TOKENS=12`, RTX 2050 | 1000 | `4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json`, `8_logs/ood_eval_12tok_cap8_posfixed.log` |
| Latency (PRIMARY Controlled Interleaved) | `measure_latency_controlled.py` | Plugged in, cool start (41°C), 10 warm-up, cyclic interleaved | 150 queries × 3 | `2_latency/latency_summary_controlled_v4.json`, `8_logs/measure_latency_controlled_v4.log` |
| Paired AUROC Diffs (no p-values) | `paired_auroc_diffs.py` | `B=5000` paired bootstrap 95% CIs | 1185 | `1_correctness/paired_auroc_diffs.json`, `8_logs/paired_auroc_diffs.log` |
| Cost Figure v5 + RTX Appendix | `plot_cost_vs_auroc_v5.py` | Controlled median + IQR (same-pipeline primary + RTX appendix) | 3 pts / 4 pts | `4_ood_and_figure/cost_vs_auroc_v5.png`, `cost_vs_auroc_v5_appendix_with_rtx_sampling.png`, `cost_vs_auroc_data_v5.json` |
| Alignment & Tau Sweep | `extended_alignment_check.py --no-gpu` | Stored IDs + Variant B `12tok_cap8_posfixed` | 20 + 1185 | `1_correctness/extended_alignment_check.json`, `8_logs/extended_alignment_12tok_cap8_posfixed.log` |

---

## 2. CONTROLLED INTERLEAVED LATENCY BENCHMARK (`latency_summary_controlled_v4.json`)

- **Conditions Verified**:
  - **AC Power**: Plugged in (`ac_line_status = 1`, battery `99%` -> `100%`).
  - **Thermal**: Cool start (`gpu_temp_c = 41°C` before -> `64°C` after).
  - **Windows Power Plan**: `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)` (Modern Standby laptop; no separate legacy `High performance` scheme present in `powercfg /list`).
  - **Protocol**: `10` warm-up queries (all 3 modes run and discarded) + `150` stratified held-out queries (`75` TriviaQA + `75` PopQA), interleaved in cyclic Latin-square order per query (`baseline>detector>rta`, `detector>rta>baseline`, `rta>baseline>detector`) with explicit CUDA synchronization.

| Mode | Median [IQR] (Q25, Q75) | Mean ± SD | Peak VRAM Mean | Source |
|------|-------------------------|-----------|----------------|--------|
| `baseline` (`12-tok`) | **0.9143 s** [IQR `0.0399 s`] (`0.8979, 0.9378`) | `0.9036 ± 0.1156 s` | `2070.3 MB` | `2_latency/latency_summary_controlled_v4.json` |
| `detector` (`12-tok cap=8 K1-pos`) | **1.0549 s** [IQR `0.0418 s`] (`1.0346, 1.0764`) | `1.0433 ± 0.1157 s` | `2076.6 MB` | `2_latency/latency_summary_controlled_v4.json` |
| `rta` (`12-tok`) | **1.3076 s** [IQR `0.0671 s`] (`1.2726, 1.3397`) | `1.2903 ± 0.1478 s` | `2077.6 MB` | `2_latency/latency_summary_controlled_v4.json` |

- **Paired Per-Query Latency Differences (`n = 150`, `B = 5,000` bootstrap 95% CIs)**:
  - **`detector − baseline`**: median diff **`+0.1376 s`** (`95% CI [+0.1327, +0.1430]`, diff IQR `0.0499 s`); mean diff **`+0.1397 s`** (`[+0.1322, +0.1473]`)
  - **`rta − baseline`**: median diff **`+0.3886 s`** (`95% CI [+0.3748, +0.4016]`, diff IQR `0.0824 s`); mean diff **`+0.3867 s`** (`[+0.3738, +0.4008]`)
  - **`rta − detector`**: median diff **`+0.2508 s`** (`95% CI [+0.2351, +0.2595]`, diff IQR `0.0829 s`); mean diff **`+0.2470 s`** (`[+0.2339, +0.2608]`)

---

## 3. POSITION-OFFSET DIAGNOSTIC, EXACT K1 POSITIONS, VARIANT B & PAIRED DIFFS

### 3a. Exact K1 Token Positions (For Methods Section)
From `scripts/run_final_hidden_states.py` (lines 301–316) and `src/instrumentation/trajectory_extractor.py` (`build_teacher_forced_input`, lines 131–139):
Given a formatted prompt `"Q: {question}\\nA:"` of `P` tokens (`0 .. P-1`, ending with `"A"` at `P-2` and `":"` at `P-1`) concatenated with `M <= 8` answer tokens `answer_token_ids[0 .. M-1]` (`total length P + M`), `build_teacher_forced_input()` defines `predict_positions = [P-1, P, ..., P+M-2]` (the sequence positions whose next-token logits predict each captured answer token). K1 extracted two positions per layer across 8 layers (`[3, 7, 11, 15, 19, 23, 27, 31]`):
1. **Prompt representation (`last_prompt_pos = predict_positions[0] - 1 = P - 2`)**: the **penultimate prompt token** (the token immediately preceding `predict_positions[0]`, specifically `"A"` in `"Q: ...\\nA:"`).
2. **Answer representation (`last_answer_pos = predict_positions[-1] = P + M - 2`)**: the **second-to-last token of the concatenated `(prompt + answer[:8])` sequence** — i.e., the context position whose hidden state predicts the final captured answer token (the penultimate answer token when `M >= 2`, or the final prompt token `":"` when `M = 1`).

### 3b. Position-Offset Diagnostic (`position_offset_diagnostic.json`, 20 Aligned Dev Examples)
- Across the 20 aligned examples, `20 / 20` fresh 12-token `feature_cap=8` answers produced **identical** token IDs to K1's stored `answer_token_ids`.
- Cosine similarity & relative L2 vs. K1 stored features at offsets `-1, 0, +1`:
  - **`offset = -1` vs. K1** (`-2` vs. legacy gen code): `cos_full = 0.072923` (`min = 0.062236`), `cos_prompt = 0.066512`, `cos_answer = 0.605932`, `rel_L2 = 11.6085`
  - **`offset = 0` vs. K1** (`-1` vs. legacy gen code, **K1 exact rule**): **`cos_full = 0.999978`** (`min = 0.999911`), `cos_prompt = 0.999972`, `cos_answer = 0.999983`, `rel_L2 = 0.005953` — **restores ~1.0** (`wrapper L2 diff = 0.0`)
  - **`offset = +1` vs. K1** (`0` legacy gen code): `cos_full = 0.478223` (`min = 0.375630`), `cos_prompt = 0.433030`, `cos_answer = 0.519138`, `rel_L2 = 1.023341`

### 3c. Variant B & SciQ OOD at 12 Tokens, `feature_cap=8`, K1-Matched Positions (With Prior Appendices)
- **Variant B** (`1_correctness/reproduce_auroc_12tok_cap8_posfixed.json`, `n = 1,185`):
  - **Primary (K1-pos, 12-tok `cap=8`)**: **AUROC = `0.823336`** (`95% CI [0.7960, 0.8483]`, `Δ` vs. K5b = `1.11e-16`), `mean_shift = -0.000057`, `MAE = 0.000909`, `RMSE = 0.001347`, `Pearson r = 0.999987`; `322/1,185` (`27.17%`) fresh `exact_match`, `1,185/1,185` (`100%`) strict/normalized answer match.
  - Appendices (`n=1,185`): `+1`-offset `cap=8` = `0.8024` `[0.7716, 0.8300]`; uncapped `12-tok` = `0.7976` `[0.7665, 0.8259]`; `8-tok` = `0.7503` `[0.7164, 0.7841]` (`0.7703` on stored K5b labels).
- **Coverage & Accuracy by `τ`** (`n = 1,185`, `extended_alignment_check.json`; answer if `risk_score < tau`):
  - `τ=0.3`: cov `0.1603` (`190`), acc `0.7316` | `τ=0.4`: cov `0.2354` (`279`), acc `0.6595` | `τ=0.5`: cov `0.3198` (`379`), acc `0.5884` | `τ=0.6`: cov `0.4152` (`492`), acc `0.4959` | `τ=0.7`: cov `0.5257` (`623`), acc `0.4430` | `τ=0.8`: cov `0.6608` (`783`), acc `0.3755` | `τ=0.9`: cov `0.8928` (`1058`), acc `0.3025`.
- **SciQ OOD** (`4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json`, `n = 1,000`, RTX 2050):
  - **Primary (K1-pos, 12-tok `cap=8`)**: **AUROC = `0.7191`** (`95% CI [0.6876, 0.7492]`, width `0.0616`), **AURC = `0.3849`**, `446` correct / `554` confab, `1.1818 ± 0.1492 s/ex`.
  - Appendices: `+1`-offset `cap=8` = `0.6926` (`AURC=0.4035`); uncapped `12-tok` = `0.6845` (`AURC=0.4072`); `8-tok` = `0.6013` (`AURC=0.5771`).

### 3d. Paired Bootstrap AUROC Differences (`paired_auroc_diffs.json`, `B = 5,000`, `n = 1,185`, no p-values)
| Deployed Probe Setting | vs. K7 Strict (`0.6619`) Δ [95% CI] | vs. K7 Containment (`0.7175`) Δ [95% CI] | vs. RTA-128 (`0.7952`) Δ [95% CI] |
|---|---|---|---|
| **12-tok `cap=8` K1-pos (Primary `0.8233`)** | **`+0.1614`** `[+0.1240, +0.1991]` | **`+0.1059`** `[+0.0713, +0.1426]` | **`+0.0281`** `[+0.0024, +0.0544]` |
| 12-tok `cap=8` pos+1 (Appendix `0.8024`) | `+0.1405` `[+0.1015, +0.1796]` | `+0.0849` `[+0.0490, +0.1216]` | `+0.0072` `[-0.0199, +0.0338]` |
| 12-tok uncapped pos+1 (Appendix `0.7976`) | `+0.1357` `[+0.0975, +0.1742]` | `+0.0801` `[+0.0439, +0.1157]` | `+0.0024` `[-0.0242, +0.0277]` |
| 8-tok (Appendix `0.7703` stored labels) | `+0.1084` `[+0.0684, +0.1485]` | `+0.0528` `[+0.0147, +0.0915]` | `-0.0249` `[-0.0549, +0.0043]` |

---

## 4. COST FIGURE V5 (`cost_vs_auroc_v5.png` & APPENDIX WITH RTX SAMPLING)

- **Primary Figure (`4_ood_and_figure/cost_vs_auroc_v5.png`, `cost_vs_auroc_data_v5.json`)**:
  - Reference line: Controlled 12-token Baseline Gen `[RTX 2050]`, median `0.9143 s` (IQR `0.0399 s`).
  - `probe_12tok_cap8_posfixed_RTX`: AUROC `0.8233` `[0.7960, 0.8483]`, median `1.0549 s` (IQR `0.0418 s`), `[RTX 2050, Controlled]`.
  - `sciq_ood_12tok_cap8_posfixed_RTX`: AUROC `0.7191` `[0.6876, 0.7492]`, median `1.1505 s` (IQR `0.0695 s`), `[RTX 2050]`.
  - `sampling_T4_8tok`: AUROC `0.6619` `[0.6278, 0.6956]`, median `2.9948 s` (IQR `0.1348 s`), `[Kaggle T4]`.
- **Appendix Version (`4_ood_and_figure/cost_vs_auroc_v5_appendix_with_rtx_sampling.png`)**:
  - Same primary points plus `sampling_RTX_8tok_appendix` (`median 3.8980 s`, IQR `0.2274 s` on `RTX 2050` paired with `0.6619` Kaggle T4 8-tok AUROC), explicitly labeled `[RTX 2050 lat (n=100); Kaggle T4 AUROC]`.

---

## 5. INTEGRITY, LOGS (`8_logs/`) & SYSTEM ENVIRONMENT

- Persisted logs in `8_logs/`: zero `ERROR`, `Traceback`, `NaN`, or `OOM`; only HF `FutureWarning` and PyTorch flash-attention `UserWarning`.
- `splits.json` hash: internal `sha256` field = `3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b` (`3302f2f5` prefix); file bytes SHA-256 = `4aedd897091bbf32a794a60be11372c19b9b70f69479aa5fdb28ba255341ee8e`.
- CPU: `AMD Ryzen 7 5800HS with Radeon Graphics` (`15.4 GB` RAM); GPU: `NVIDIA GeForce RTX 2050` (Driver `566.07`, CUDA `12.7`).
"""
    (PKG / "PACKAGE_CHECK.md").write_text(pkg_check, encoding="utf-8")
    print("Wrote PACKAGE_CHECK.md")

    files = sorted(
        [p for p in PKG.rglob("*") if p.is_file() and p.name != "MANIFEST.md"],
        key=lambda p: str(p.relative_to(PKG)).replace("\\", "/"),
    )
    lines = [
        "# MANIFEST",
        "",
        f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S')}",
        "",
        "| File | Size (bytes) | SHA-256 | Description |",
        "|------|-------------|---------|-------------|",
    ]
    total_bytes = 0
    for f in files:
        rel = str(f.relative_to(PKG)).replace("\\", "/")
        sz = f.stat().st_size
        total_bytes += sz
        digest = sha256_file(f)
        desc = DESCRIPTIONS.get(rel, "Deployment review artifact")
        lines.append(f"| {rel} | {sz:,} | `{digest}` | {desc} |")
    lines.append("")
    lines.append(f"Total files (excluding MANIFEST.md): {len(files)} ({total_bytes / (1024*1024):.2f} MB uncompressed)")
    (PKG / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote MANIFEST.md ({len(files)} files, {total_bytes / (1024*1024):.2f} MB uncompressed)")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(PKG.rglob("*")):
            if f.is_file():
                arcname = f"rta_deployment_package/{str(f.relative_to(PKG)).replace(chr(92), '/')}"
                zf.write(f, arcname)
    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created zip: {ZIP_PATH} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
