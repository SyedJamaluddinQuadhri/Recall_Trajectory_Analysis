"""
run_final_part4_answer_side.py — Answer-side confound analysis and label
sensitivity (Part 4 of the final RTA protocol).

Uses M1 (rta_6feat) nested-CV out-of-fold predictions. No retraining.
Part 4, Step 4 (truncation proxy spot-check) is DEFERRED pending human labels.
"""

import os, sys, json, time, logging
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_IS_KAGGLE = os.environ.get("KAGGLE_MODE", "0") == "1" or os.path.exists("/kaggle")
if _IS_KAGGLE:
    _DATASET_DIR = os.environ.get("DATASET_DIR", "/kaggle/input/rta-final-data")
    _OUTPUT_DIR = "/kaggle/working"
    sys.path.insert(0, "/kaggle/working")
    sys.path.insert(0, _DATASET_DIR)
else:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
    sys.path.insert(0, _PROJECT_ROOT)
    _DATASET_DIR = _PROJECT_ROOT
    _OUTPUT_DIR = _PROJECT_ROOT

logging.basicConfig(format="[%(asctime)s] %(levelname)s — %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("part4_answer_side")

import pickle
import numpy as np
from sklearn.metrics import roc_auc_score

RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
DATA_DIR = Path(_DATASET_DIR)
TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
AUDIT_JSON = DATA_DIR / "evaluation" / "results" / "data_audit_results.json"
OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
OUT_FILE = RESULTS_DIR / "part4_answer_side.json"

B = 100 if os.environ.get("RTA_SMOKE_TEST") == "1" else 2000
TOKEN_CAP = 12


def _build_group_map(groups: np.ndarray):
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_g = len(unique_groups)
    g2idx = [[] for _ in range(n_g)]
    for i, gi in enumerate(inv):
        g2idx[gi].append(i)
    g2idx = [np.array(idx, dtype=np.int64) for idx in g2idx]
    return np.arange(n_g), g2idx


def group_bootstrap_auroc_ci(y_true, scores, groups, B=2000, seed=42):
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    u_idx, g2idx = _build_group_map(groups)
    n_u = len(u_idx)
    boot = []
    for _ in range(B):
        sg = rng.choice(u_idx, n_u, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        yt, ys = y_true[idx], scores[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(roc_auc_score(yt, ys))
    if not boot:
        return float("nan"), float("nan"), float("nan")
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return float(roc_auc_score(y_true, scores)), lo, hi


def main():
    t0 = time.time()
    import argparse
    parser = argparse.ArgumentParser(description="Part 4: Answer-side conformed analysis")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args, _ = parser.parse_known_args()

    global _DATASET_DIR, _OUTPUT_DIR, DATA_DIR, RESULTS_DIR
    global TRAJ_PKL, QA_JSON, SPLITS_JSON, GROUP_IDS_JSON, AUDIT_JSON, OOF_PREDS_FILE, OUT_FILE

    if args.data_dir:
        _DATASET_DIR = args.data_dir
    if args.output_dir:
        _OUTPUT_DIR = args.output_dir

    DATA_DIR = Path(_DATASET_DIR)
    RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    TRAJ_PKL = DATA_DIR / "data" / "trajectories" / "all_trajectories.pkl"
    QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
    SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
    GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
    AUDIT_JSON = DATA_DIR / "evaluation" / "results" / "data_audit_results.json"
    OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
    OUT_FILE = RESULTS_DIR / "part4_answer_side.json"

    log.info("=== run_final_part4_answer_side.py ===")
    log.info(f"DATA_DIR={DATA_DIR}, OUTPUT_DIR={_OUTPUT_DIR}")

    # Load data
    with open(QA_JSON, encoding="utf-8") as f:
        qa = json.load(f)
    with open(SPLITS_JSON, encoding="utf-8") as f:
        splits = json.load(f)
    with open(GROUP_IDS_JSON, encoding="utf-8") as f:
        _g = json.load(f)
    group_ids = _g["group_ids"] if isinstance(_g, dict) else _g
    with open(OOF_PREDS_FILE, encoding="utf-8") as f:
        oof_preds = json.load(f)
    with open(AUDIT_JSON, encoding="utf-8") as f:
        audit = json.load(f)
    with open(TRAJ_PKL, "rb") as f:
        traj_data = pickle.load(f)
    trajectories = traj_data["trajectories"]

    groups_all = np.array(group_ids)
    n_total = len(trajectories)

    # ── Truncation flags ─────────────────────────────────────────────────────
    tc_file_1 = DATA_DIR / "data" / "processed" / "answer_token_counts.json"
    tc_file_2 = DATA_DIR / "evaluation" / "results" / "answer_token_counts.json"
    tc_file_3 = RESULTS_DIR / "answer_token_counts.json"
    tc_file = tc_file_1 if tc_file_1.exists() else (tc_file_2 if tc_file_2.exists() else (tc_file_3 if tc_file_3.exists() else None))

    proxy_flags = []
    if tc_file:
        try:
            with open(tc_file, "r", encoding="utf-8") as _f:
                _tc_data = json.load(_f)
            exact_flags = _tc_data.get("hit_token_cap", _tc_data.get("hit_cap_exact", [t.n_answer_tokens >= TOKEN_CAP for t in trajectories]))
            proxy_flags = _tc_data.get("hit_token_cap_proxy", _tc_data.get("hit_cap_proxy", []))
            truncated = np.array([int(x) for x in exact_flags])
            proxy_truncated = np.array([int(x) for x in proxy_flags]) if proxy_flags else np.zeros(n_total, dtype=int)
        except Exception as _e:
            log.warning(f"Failed loading answer_token_counts.json ({_e}), falling back to n_answer_tokens")
            truncated = np.array([int(t.n_answer_tokens >= TOKEN_CAP) for t in trajectories])
            proxy_truncated = np.zeros(n_total, dtype=int)
    else:
        truncated = np.array([int(t.n_answer_tokens >= TOKEN_CAP) for t in trajectories])
        proxy_truncated = np.zeros(n_total, dtype=int)

    n_truncated_all = int(truncated.sum())
    n_proxy_all = int(proxy_truncated.sum())
    log.info(f"Exact hit_token_cap (>= {TOKEN_CAP} tokens): {n_truncated_all}/{n_total} examples ({100*n_truncated_all/n_total:.2f}%)")
    if len(proxy_flags) > 0:
        log.info(f"Proxy 2 hit_token_cap (no terminal punct and >= 8 words): {n_proxy_all}/{n_total} examples ({100*n_proxy_all/n_total:.2f}%)")

    # ── M1 OOF predictions (dev only) ────────────────────────────────────────
    if "rta_6feat" not in oof_preds:
        log.error("rta_6feat OOF predictions not found. Run part1 first.")
        return

    preds_list = sorted(oof_preds["rta_6feat"], key=lambda x: x["example_idx"])
    ex_idx = np.array([p["example_idx"] for p in preds_list])
    y_oof = np.array([p["y_true"] for p in preds_list])
    scores_oof = np.array([p["score"] for p in preds_list])
    groups_oof = groups_all[ex_idx]

    # Also get dev truncation flags
    trunc_oof = truncated[ex_idx]
    n_dev = len(ex_idx)

    # ── Baseline AUROC (all dev examples) ────────────────────────────────────
    auroc_base, ci_lo_base, ci_hi_base = group_bootstrap_auroc_ci(y_oof, scores_oof, groups_oof, B)
    n_confab_base = int(y_oof.sum())
    n_correct_base = n_dev - n_confab_base
    confab_rate_base = float(n_confab_base / n_dev)
    balance_base = f"{n_correct_base}:{n_confab_base} (1:{n_confab_base/max(1, n_correct_base):.2f})"

    log.info(f"Baseline (all dev): AUROC={auroc_base:.4f} [{ci_lo_base:.4f},{ci_hi_base:.4f}] | "
             f"N={n_dev} | correct={n_correct_base} ({100*n_correct_base/n_dev:.1f}%), "
             f"confab={n_confab_base} ({100*confab_rate_base:.1f}%) | "
             f"Class balance={balance_base}")

    results = {
        "baseline": {
            "n": n_dev,
            "n_correct": n_correct_base,
            "n_confabulated": n_confab_base,
            "confabulation_rate": confab_rate_base,
            "class_balance": balance_base,
            "auroc": auroc_base, "auroc_ci_lo": ci_lo_base, "auroc_ci_hi": ci_hi_base,
        }
    }

    # ── Step 2: Remove truncated examples ────────────────────────────────────
    keep_mask = trunc_oof == 0
    n_removed = int((~keep_mask).sum())
    y_ntrunc = y_oof[keep_mask]
    s_ntrunc = scores_oof[keep_mask]
    g_ntrunc = groups_oof[keep_mask]
    n_confab_ntrunc = int(y_ntrunc.sum())
    n_correct_ntrunc = len(y_ntrunc) - n_confab_ntrunc
    confab_rate_ntrunc = float(n_confab_ntrunc / max(1, len(y_ntrunc)))
    balance_ntrunc = f"{n_correct_ntrunc}:{n_confab_ntrunc} (1:{n_confab_ntrunc/max(1, n_correct_ntrunc):.2f})"

    n_trunc_confab = int(y_oof[~keep_mask].sum())
    n_trunc_correct = n_removed - n_trunc_confab
    trunc_confab_rate = float(n_trunc_confab / max(1, n_removed))

    if len(np.unique(y_ntrunc)) >= 2:
        auroc_ntrunc, ci_lo_ntrunc, ci_hi_ntrunc = group_bootstrap_auroc_ci(
            y_ntrunc, s_ntrunc, g_ntrunc, B)
    else:
        auroc_ntrunc = ci_lo_ntrunc = ci_hi_ntrunc = float("nan")

    log.info(f"Non-truncated only (truncated removed): N={len(y_ntrunc)} removed={n_removed} | "
             f"correct={n_correct_ntrunc} ({100*n_correct_ntrunc/len(y_ntrunc):.1f}%), "
             f"confab={n_confab_ntrunc} ({100*confab_rate_ntrunc:.1f}%) | "
             f"Class balance={balance_ntrunc} | "
             f"AUROC={auroc_ntrunc:.4f} [{ci_lo_ntrunc:.4f},{ci_hi_ntrunc:.4f}]")
    log.info(f"Truncated subset alone: N={n_removed} | correct={n_trunc_correct} ({100*n_trunc_correct/max(1,n_removed):.1f}%), "
             f"confab={n_trunc_confab} ({100*trunc_confab_rate:.1f}%)")

    results["step2_remove_truncated"] = {
        "n_removed": n_removed,
        "n_remaining": len(y_ntrunc),
        "n_correct": n_correct_ntrunc,
        "n_confabulated": n_confab_ntrunc,
        "confabulation_rate": confab_rate_ntrunc,
        "class_balance": balance_ntrunc,
        "truncated_subset": {
            "n": n_removed,
            "n_correct": n_trunc_correct,
            "n_confabulated": n_trunc_confab,
            "confabulation_rate": trunc_confab_rate,
        },
        "auroc": auroc_ntrunc, "auroc_ci_lo": ci_lo_ntrunc, "auroc_ci_hi": ci_hi_ntrunc,
        "note": f"Removed {n_removed} examples where n_answer_tokens >= {TOKEN_CAP}",
    }

    # ── Step 3: Non-truncated subset only (same as step 2, reported separately) ──
    # Already computed above, just re-label
    results["step3_non_truncated_subset"] = {
        "n_in_subset": len(y_ntrunc), "n_truncated_excluded": n_removed,
        "n_correct": n_correct_ntrunc, "n_confabulated": n_confab_ntrunc,
        "confabulation_rate": confab_rate_ntrunc,
        "class_balance": balance_ntrunc,
        "auroc": auroc_ntrunc, "auroc_ci_lo": ci_lo_ntrunc, "auroc_ci_hi": ci_hi_ntrunc,
    }

    # ── Step 4: Drop lenient-flagged examples ───────────────────────────────
    lf_file_1 = DATA_DIR / "data" / "processed" / "lenient_flagged_ids.json"
    lf_file_2 = DATA_DIR / "evaluation" / "results" / "lenient_flagged_ids.json"
    lf_file_3 = RESULTS_DIR / "lenient_flagged_ids.json"
    lf_file = lf_file_1 if lf_file_1.exists() else (lf_file_2 if lf_file_2.exists() else (lf_file_3 if lf_file_3.exists() else None))

    if lf_file:
        with open(lf_file, "r", encoding="utf-8") as f:
            lf_data = json.load(f)
        flagged_indices = lf_data.get("flagged_indices", [])
        log.info(f"Loaded {len(flagged_indices)} lenient-flagged IDs from {lf_file.name}")
    else:
        log.warning("lenient_flagged_ids.json not found! Falling back to empty list.")
        flagged_indices = []

    n_flagged = len(flagged_indices)
    flagged_set = set(flagged_indices)
    keep_mask_lenient = np.array([i not in flagged_set for i in ex_idx])
    y_drop = y_oof[keep_mask_lenient]
    s_drop = scores_oof[keep_mask_lenient]
    g_drop = groups_oof[keep_mask_lenient]
    n_dropped = int((~keep_mask_lenient).sum())

    if len(np.unique(y_drop)) >= 2:
        auroc_drop, ci_lo_drop, ci_hi_drop = group_bootstrap_auroc_ci(
            y_drop, s_drop, g_drop, B)
    else:
        auroc_drop = ci_lo_drop = ci_hi_drop = float("nan")

    log.info(f"{n_dropped} lenient-flagged dropped: N remaining={len(y_drop)} | "
             f"AUROC={auroc_drop:.4f} [{ci_lo_drop:.4f},{ci_hi_drop:.4f}]")
    res_drop = {
        "n_flagged_in_full_dataset": n_flagged,
        "n_flagged_in_dev_oof": n_dropped,
        "n_remaining": len(y_drop),
        "auroc": auroc_drop, "auroc_ci_lo": ci_lo_drop, "auroc_ci_hi": ci_hi_drop,
        "note": (
            "These flags are noisy, so this is an upper bound on the effect of that noise, "
            "not a corrected-label scenario."
        ),
    }
    results["step4_drop_lenient_flagged"] = res_drop
    results["step4_drop_95_lenient_flagged"] = res_drop  # backwards compatibility

    # ── Step 5 (DEFERRED) ─────────────────────────────────────────────────────
    results["step5_truncation_spot_check"] = {
        "status": "deferred",
        "reason": (
            "Human labels for truncation check not yet available. "
            "Spot-check will be added when label_audit_sheet.csv is fully human-labeled. "
            "The 20 examples for spot-check should be selected from label_audit_sheet.csv rows "
            "where lenient_match_flag==TRUE and human_label is non-empty."
        ),
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved to {OUT_FILE}")

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("Part 4: Answer-Side Confound Analysis")
    print("="*70)
    for key, r in results.items():
        if isinstance(r, dict) and "auroc" in r:
            print(f"  {key:<40}: AUROC={r['auroc']:.4f} [{r.get('auroc_ci_lo',float('nan')):.4f},"
                  f"{r.get('auroc_ci_hi',float('nan')):.4f}]  N={r.get('n', r.get('n_remaining', '?'))}")
    print(f"\n  Step 5 (truncation spot-check): {results['step5_truncation_spot_check']['status']}")
    print("="*70)
    log.info(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

