"""
run_final_part3_selective.py — Selective prediction analysis (Part 3).

Uses nested-CV out-of-fold and held-out predictions from Part 1.
No retraining. Computes risk-coverage curves, AURC, accuracy at fixed
coverage levels, with group-bootstrap CIs. Breakdowns by source and
PopQA popularity tercile.
"""

import os, sys, json, time, logging
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_IS_KAGGLE = os.environ.get("KAGGLE_MODE", "0") == "1" or os.path.exists("/kaggle")
if _IS_KAGGLE:
    _DATASET_DIR = os.environ.get("DATASET_DIR", "/kaggle/input/rta-final-data")
    _OUTPUT_DIR = "/kaggle/working"
else:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
    sys.path.insert(0, _PROJECT_ROOT)
    _DATASET_DIR = _PROJECT_ROOT
    _OUTPUT_DIR = _PROJECT_ROOT

logging.basicConfig(format="[%(asctime)s] %(levelname)s — %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("part3_selective")

import numpy as np
from sklearn.metrics import roc_auc_score

RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
DATA_DIR = Path(_DATASET_DIR)
QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
HELDOUT_PREDS_FILE = RESULTS_DIR / "heldout_predictions.json"
OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
OUT_FILE = RESULTS_DIR / "part3_selective_prediction.json"
CHECKPOINT_FILE = RESULTS_DIR / "part3_checkpoint.json"

B = 100 if os.environ.get("RTA_SMOKE_TEST") == "1" else 2000


def _build_group_map(groups: np.ndarray):
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_g = len(unique_groups)
    g2idx = [[] for _ in range(n_g)]
    for i, gi in enumerate(inv):
        g2idx[gi].append(i)
    g2idx = [np.array(idx, dtype=np.int64) for idx in g2idx]
    return np.arange(n_g), g2idx


def group_bootstrap_ci(metric_fn, y_true, scores, groups, B=2000, seed=42):
    rng = np.random.RandomState(seed)
    u_idx, g2idx = _build_group_map(groups)
    n_u = len(u_idx)
    boot = []
    for _ in range(B):
        sg = rng.choice(u_idx, n_u, replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        try:
            v = metric_fn(y_true[idx], scores[idx])
            boot.append(v)
        except Exception:
            pass
    if not boot:
        return float("nan"), float("nan"), float("nan")
    return float(np.percentile(boot, 50)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def risk_coverage_curve(y_true, scores, n_steps=100):
    """Compute risk-coverage curve. Higher score = more confabulated = less confident."""
    n = len(y_true)
    confidence = -scores  # negate so higher = more confident
    order = np.argsort(-confidence)  # most confident first
    y_sorted = y_true[order]

    coverages, risks, accuracies = [], [], []
    for k in range(1, n + 1, max(1, n // n_steps)):
        subset = y_sorted[:k]
        acc = float((subset == 0).mean())  # correct = label 0
        risk = 1.0 - acc
        coverages.append(float(k) / n)
        risks.append(risk)
        accuracies.append(acc)

    # Always include 100% coverage
    if coverages[-1] < 1.0:
        subset = y_sorted
        coverages.append(1.0)
        risks.append(float(1.0 - (subset == 0).mean()))
        accuracies.append(float((subset == 0).mean()))

    return coverages, risks, accuracies


def compute_aurc(coverages, risks):
    """Trapezoidal AURC."""
    return float(np.trapz(risks, coverages))


def accuracy_at_coverage(y_true, scores, target_coverage):
    n = len(y_true)
    k = max(1, int(np.ceil(target_coverage * n)))
    confidence = -scores
    order = np.argsort(-confidence)
    subset = y_true[order[:k]]
    return float((subset == 0).mean())


def main():
    t0 = time.time()
    import argparse
    parser = argparse.ArgumentParser(description="Part 3: Selective prediction")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args, _ = parser.parse_known_args()

    global _DATASET_DIR, _OUTPUT_DIR, DATA_DIR, RESULTS_DIR
    global QA_JSON, SPLITS_JSON, GROUP_IDS_JSON, HELDOUT_PREDS_FILE, OOF_PREDS_FILE, OUT_FILE, CHECKPOINT_FILE

    if args.data_dir:
        _DATASET_DIR = args.data_dir
    if args.output_dir:
        _OUTPUT_DIR = args.output_dir

    DATA_DIR = Path(_DATASET_DIR)
    RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
    SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
    GROUP_IDS_JSON = DATA_DIR / "evaluation" / "results" / "group_ids.json"
    HELDOUT_PREDS_FILE = RESULTS_DIR / "heldout_predictions.json"
    OOF_PREDS_FILE = RESULTS_DIR / "nested_cv_oof_predictions.json"
    OUT_FILE = RESULTS_DIR / "part3_selective_prediction.json"
    CHECKPOINT_FILE = RESULTS_DIR / "part3_checkpoint.json"

    log.info("=== run_final_part3_selective.py ===")
    log.info(f"DATA_DIR={DATA_DIR}, OUTPUT_DIR={_OUTPUT_DIR}")

    # Load data
    with open(QA_JSON, encoding="utf-8") as f:
        qa = json.load(f)
    with open(SPLITS_JSON, encoding="utf-8") as f:
        splits = json.load(f)
    with open(GROUP_IDS_JSON, encoding="utf-8") as f:
        _g = json.load(f)
    group_ids = _g["group_ids"] if isinstance(_g, dict) else _g
    with open(HELDOUT_PREDS_FILE, encoding="utf-8") as f:
        heldout_preds = json.load(f)

    held_out_idx = np.array(splits["held_out_indices"])
    groups_all = np.array(group_ids)
    sources_all = np.array([qa[i]["source"] for i in range(len(qa))])
    popularities_all = np.array([float(qa[i].get("popularity") or 0) for i in range(len(qa))])

    # Build dev mask for popularity tercile boundaries
    dev_idx_set = set()
    for fold in splits["dev_folds"]:
        dev_idx_set.update(fold["train_indices"])
        dev_idx_set.update(fold["test_indices"])
    dev_idx = np.array(sorted(dev_idx_set))

    dev_popqa_mask = sources_all[dev_idx] == "popqa"
    dev_popqa_pops = popularities_all[dev_idx][dev_popqa_mask]
    tercile_bounds = np.percentile(dev_popqa_pops, [33.3, 66.7]) if len(dev_popqa_pops) > 0 else [0, 0]
    log.info(f"PopQA tercile bounds (dev): {tercile_bounds}")

    # Align held-out arrays
    labels_held = np.array([qa[i]["label"] for i in held_out_idx])
    y_held = np.array([1 if lbl == "confabulated" else 0 for lbl in labels_held])
    groups_held = groups_all[held_out_idx]
    sources_held = sources_all[held_out_idx]
    pops_held = popularities_all[held_out_idx]

    # Model list (prefer rta_128feat, fallback rta_6feat)
    model_order = [
        "rta_128feat", "rta_6feat", "raw_max_prob", "raw_entropy", "raw_mean_logprob",
        "logistic_raw3", "final_layer_only", "hidden_probe_best_layer",
        "all_confounds",
    ]

    # Build score arrays
    model_scores: dict = {}
    for mid in model_order:
        if mid not in heldout_preds:
            continue
        preds = sorted(heldout_preds[mid], key=lambda x: x["example_idx"])
        if len(preds) != len(held_out_idx):
            log.warning(f"{mid}: expected {len(held_out_idx)} held-out preds, got {len(preds)}")
            continue
        y_check = np.array([p["y_true"] for p in preds])
        if not np.array_equal(y_check, y_held):
            log.warning(f"{mid}: y_true mismatch with held-out labels")
        model_scores[mid] = np.array([p["score"] for p in preds])

    # Add random baseline
    rng = np.random.RandomState(42)
    rand_scores = model_scores.get("rta_6feat", np.zeros(len(y_held))).copy()
    rng.shuffle(rand_scores)
    model_scores["random_baseline"] = rand_scores

    coverage_targets = [1.0, 0.80, 0.60, 0.40, 0.20]

    results = {"coverage_targets": coverage_targets, "tercile_bounds": tercile_bounds.tolist(),
               "n_held_out": int(len(y_held)), "pooled": {}, "by_source": {}, "by_tercile": {}}

    # ── POOLED ────────────────────────────────────────────────────────────────
    log.info("Computing pooled selective prediction metrics...")
    for mid, scores in model_scores.items():
        covs, risks, accs = risk_coverage_curve(y_held, scores)
        aurc = compute_aurc(covs, risks)

        def _aurc_fn(yt, ys):
            c, r, _ = risk_coverage_curve(yt, ys)
            return compute_aurc(c, r)

        aurc_med, aurc_lo, aurc_hi = group_bootstrap_ci(_aurc_fn, y_held, scores, groups_held, B=B)
        acc_at_cov = {}
        for ct in coverage_targets:
            acc = accuracy_at_coverage(y_held, scores, ct)
            def _acc_fn(yt, ys, _ct=ct): return accuracy_at_coverage(yt, ys, _ct)
            acc_med, acc_lo, acc_hi = group_bootstrap_ci(_acc_fn, y_held, scores, groups_held, B=B)
            acc_at_cov[str(ct)] = {"accuracy": acc, "ci_lo": acc_lo, "ci_hi": acc_hi}

        results["pooled"][mid] = {
            "aurc": aurc, "aurc_ci_lo": aurc_lo, "aurc_ci_hi": aurc_hi,
            "accuracy_at_coverage": acc_at_cov,
            "risk_coverage_curve": {"coverages": covs, "risks": risks, "accuracies": accs},
        }
        log.info(f"  {mid:<35}: AURC={aurc:.5f} [{aurc_lo:.5f},{aurc_hi:.5f}] | acc@20%={acc_at_cov['0.2']['accuracy']:.4f}")

    # ── PAIRED COMPARISONS ────────────────────────────────────────────────────
    log.info("Computing paired comparisons (rta_128feat vs each baseline)...")
    paired = {}
    ref_id = "rta_128feat" if "rta_128feat" in model_scores else "rta_6feat"
    for bid in model_scores:
        if bid == ref_id:
            continue
        def _delta_aurc_fn(yt, ys_ref=None, ys_base=None):
            c1, r1, _ = risk_coverage_curve(yt, ys_ref)
            c2, r2, _ = risk_coverage_curve(yt, ys_base)
            return compute_aurc(c2, r2) - compute_aurc(c1, r1)  # positive = ref better

        rng2 = np.random.RandomState(42)
        u_idx, g2idx = _build_group_map(groups_held)
        n_u = len(u_idx)
        boot_deltas = []
        for _ in range(B):
            sg = rng2.choice(u_idx, n_u, replace=True)
            idx = np.concatenate([g2idx[g] for g in sg])
            c1, r1, _ = risk_coverage_curve(y_held[idx], model_scores[ref_id][idx])
            c2, r2, _ = risk_coverage_curve(y_held[idx], model_scores[bid][idx])
            boot_deltas.append(compute_aurc(c2, r2) - compute_aurc(c1, r1))

        delta_med = float(np.percentile(boot_deltas, 50))
        delta_lo = float(np.percentile(boot_deltas, 2.5))
        delta_hi = float(np.percentile(boot_deltas, 97.5))
        survives = delta_lo > 0  # CI entirely positive = RTA has lower AURC (better)
        paired[f"{ref_id}_vs_{bid}"] = {
            "delta_aurc_ref_minus_baseline": delta_med, "ci_lo": delta_lo, "ci_hi": delta_hi,
            "ci_excludes_zero": survives,
        }
        log.info(f"  {ref_id} vs {bid}: delta={delta_med:.5f} [{delta_lo:.5f},{delta_hi:.5f}] survives={survives}")
    results["paired_comparisons"] = paired

    # ── CONCLUSIONS ───────────────────────────────────────────────────────────
    conclusions = {}
    for bid in ["all_confounds", "hidden_probe_best_layer"]:
        key = f"{ref_id}_vs_{bid}"
        if key in paired:
            conclusions[f"rta_advantage_vs_{bid}"] = paired[key]["ci_excludes_zero"]
    conclusions["ref_model"] = ref_id
    results["conclusions"] = conclusions

    # ── BY SOURCE ─────────────────────────────────────────────────────────────
    log.info("Computing by-source breakdowns...")
    for src_label in ["triviaqa", "popqa"]:
        mask = sources_held == src_label
        if mask.sum() < 20:
            continue
        src_results = {}
        for mid, scores in model_scores.items():
            covs, risks, accs = risk_coverage_curve(y_held[mask], scores[mask])
            aurc = compute_aurc(covs, risks)
            acc_at_cov = {str(ct): {"accuracy": accuracy_at_coverage(y_held[mask], scores[mask], ct)}
                          for ct in coverage_targets}
            src_results[mid] = {"aurc": aurc, "accuracy_at_coverage": acc_at_cov}
        results["by_source"][src_label] = {"n": int(mask.sum()), "models": src_results}

    # ── BY POPULARITY TERCILE ─────────────────────────────────────────────────
    log.info("Computing by-popularity-tercile breakdowns (PopQA only)...")
    popqa_mask = sources_held == "popqa"
    tercile_labels = [
        ("low",  pops_held < tercile_bounds[0]),
        ("mid",  (pops_held >= tercile_bounds[0]) & (pops_held < tercile_bounds[1])),
        ("high", pops_held >= tercile_bounds[1]),
    ]
    for t_label, t_mask_arr in tercile_labels:
        mask = popqa_mask & t_mask_arr
        if mask.sum() < 10:
            continue
        t_results = {}
        for mid, scores in model_scores.items():
            covs, risks, accs = risk_coverage_curve(y_held[mask], scores[mask])
            aurc = compute_aurc(covs, risks)
            t_results[mid] = {"aurc": aurc, "n": int(mask.sum())}
        results["by_tercile"][f"popqa_{t_label}"] = t_results

    # ── SAVE ──────────────────────────────────────────────────────────────────
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved to {OUT_FILE}")
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump({"status": "done"}, f)

    # ── PRINT SUMMARY TABLE ───────────────────────────────────────────────────
    print("\n" + "="*75)
    print(f"{'Model':<35} {'AURC':>8} {'Acc@100%':>10} {'Acc@60%':>10} {'Acc@20%':>10}")
    print("-"*75)
    for mid in list(model_scores.keys()):
        if mid not in results["pooled"]:
            continue
        r = results["pooled"][mid]
        aurc = r["aurc"]
        a100 = r["accuracy_at_coverage"]["1.0"]["accuracy"]
        a60 = r["accuracy_at_coverage"]["0.6"]["accuracy"]
        a20 = r["accuracy_at_coverage"]["0.2"]["accuracy"]
        print(f"  {mid:<33} {aurc:>8.5f} {a100:>10.4f} {a60:>10.4f} {a20:>10.4f}")
    print("="*75)

    if ref_id in results["pooled"]:
        print(f"\nConclusions (advantage of {ref_id} vs combined confound/probe baselines):")
        for k, v in conclusions.items():
            print(f"  {k}: {v}")

    log.info(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

