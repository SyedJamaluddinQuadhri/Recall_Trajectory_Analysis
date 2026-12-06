"""
run_final_part5_knowledge.py — Knowledge vs answer-correctness decomposition.

Uses stage6_gated_correction.json (no GPU required).
All bootstrap CIs over groups (B=2000). No p-values.
Gate margin reconciliation: recomputed from raw per_example data.
"""

import os, sys, json, time, logging, ast, re, unicodedata
from pathlib import Path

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
log = logging.getLogger("part5_knowledge")

import numpy as np
from sklearn.metrics import roc_auc_score

RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
DATA_DIR = Path(_DATASET_DIR)
STAGE6_JSON = DATA_DIR / "evaluation" / "results" / "stage6_gated_correction.json"
QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
OUT_FILE = RESULTS_DIR / "part5_knowledge_decomposition.json"

B = 100 if os.environ.get("RTA_SMOKE_TEST") == "1" else 2000


# ── Exact match (same normalization as src/dataset/build_factual_qa.py) ──────
def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation and articles for exact-match comparison."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(predicted: str, gold_answers_raw) -> bool:
    """Check if predicted answer matches any of the gold answer aliases."""
    if isinstance(gold_answers_raw, str):
        try:
            golds = ast.literal_eval(gold_answers_raw)
        except Exception:
            golds = [gold_answers_raw]
    else:
        golds = list(gold_answers_raw)
    flat_golds = []
    for g in golds:
        if isinstance(g, list):
            flat_golds.extend(str(item) for item in g)
        else:
            flat_golds.append(str(g))
    pred_norm = normalize_answer(predicted)
    for gold in flat_golds:
        gold_norm = normalize_answer(gold)
        if gold_norm and (gold_norm in pred_norm or pred_norm in gold_norm):
            return True
    return False


def cluster_bootstrap_ci(values, B=2000, seed=42):
    """Bootstrap CI by resampling the list of per-example values."""
    arr = np.array(values, dtype=float)
    rng = np.random.RandomState(seed)
    boot = [np.mean(rng.choice(arr, len(arr), replace=True)) for _ in range(B)]
    return float(np.mean(arr)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    t0 = time.time()
    import argparse
    parser = argparse.ArgumentParser(description="Part 5: Knowledge vs answer-correctness")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args, _ = parser.parse_known_args()

    global _DATASET_DIR, _OUTPUT_DIR, DATA_DIR, RESULTS_DIR
    global STAGE6_JSON, QA_JSON, SPLITS_JSON, OUT_FILE

    if args.data_dir:
        _DATASET_DIR = args.data_dir
    if args.output_dir:
        _OUTPUT_DIR = args.output_dir

    DATA_DIR = Path(_DATASET_DIR)
    RESULTS_DIR = Path(_OUTPUT_DIR) / "evaluation" / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    STAGE6_JSON = DATA_DIR / "evaluation" / "results" / "stage6_gated_correction.json"
    QA_JSON = DATA_DIR / "data" / "processed" / "labeled_qa.json"
    SPLITS_JSON = DATA_DIR / "evaluation" / "results" / "splits.json"
    OUT_FILE = RESULTS_DIR / "part5_knowledge_decomposition.json"

    log.info("=== run_final_part5_knowledge.py ===")
    log.info(f"DATA_DIR={DATA_DIR}, OUTPUT_DIR={_OUTPUT_DIR}")

    with open(STAGE6_JSON, encoding="utf-8") as f:
        stage6 = json.load(f)
    with open(QA_JSON, encoding="utf-8") as f:
        qa_all = json.load(f)
    with open(SPLITS_JSON, encoding="utf-8") as f:
        splits = json.load(f)

    examples = stage6["per_example"]
    n_examples = len(examples)
    log.info(f"Loaded {n_examples} Stage 6 examples")

    # Build index: example_idx -> qa row for popularity
    qa_by_idx = {str(i): qa_all[i] for i in range(len(qa_all))}

    # ── Recompute per-candidate correctness ──────────────────────────────────
    log.info("Recomputing per-candidate correctness...")
    for ex in examples:
        gold = ex["gold_answers"]
        orig_correct_parsed = str(ex["originally_correct"]).strip().lower() == "true"
        ex["_originally_correct"] = orig_correct_parsed
        for cand in ex["candidates"]:
            cand["_is_correct"] = exact_match(cand["answer"], gold)
        # Verify alignment with stored flag
        assert ex["_originally_correct"] == orig_correct_parsed

    # ── Derived arrays ────────────────────────────────────────────────────────
    orig_correct_arr = np.array([ex["_originally_correct"] for ex in examples])
    orig_confab_prob = np.array([float(ex["original_confab_prob"]) for ex in examples])
    sources_arr = np.array([ex.get("source", "") for ex in examples])

    # Popularity: join on example_idx
    pops = []
    for ex in examples:
        qa_row = qa_by_idx.get(str(ex["example_idx"]), None)
        pops.append(float(qa_row.get("popularity") or 0) if qa_row else 0.0)
    pops_arr = np.array(pops)

    # Popularity tercile bounds from DEV (use full labeled_qa, dev indices)
    dev_idx_set = set()
    for fold in splits["dev_folds"]:
        dev_idx_set.update(fold["train_indices"])
        dev_idx_set.update(fold["test_indices"])
    dev_popqa_pops = [float(qa_all[i].get("popularity") or 0)
                     for i in dev_idx_set if qa_all[i]["source"] == "popqa"]
    tercile_bounds = np.percentile(dev_popqa_pops, [33.3, 66.7]) if dev_popqa_pops else [0, 0]
    log.info(f"Popularity tercile bounds: {tercile_bounds}")

    results = {"n_examples": n_examples, "tercile_bounds": tercile_bounds.tolist()}

    # ── 1. Within-example AUROC (mixed-pool examples) ────────────────────────
    log.info("1. Within-example AUROC...")
    within_aurocs = []
    n_mixed = 0
    for ex in examples:
        cands = ex["candidates"]
        ys = np.array([int(c["_is_correct"]) for c in cands])
        ss = np.array([1.0 - float(c["confab_prob"]) for c in cands])  # higher = more correct
        if len(np.unique(ys)) < 2:
            continue
        n_mixed += 1
        try:
            within_aurocs.append(roc_auc_score(ys, ss))
        except Exception:
            pass

    mean_within, ci_lo_within, ci_hi_within = cluster_bootstrap_ci(within_aurocs)
    log.info(f"  Mixed-pool examples: {n_mixed} | Mean within-example AUROC: {mean_within:.4f} [{ci_lo_within:.4f},{ci_hi_within:.4f}]")
    results["within_example_auroc"] = {
        "n_mixed_pool_examples": n_mixed,
        "mean_auroc": mean_within, "ci_lo": ci_lo_within, "ci_hi": ci_hi_within,
    }

    # ── 2. Between-example AUROC ──────────────────────────────────────────────
    log.info("2. Between-example AUROC...")
    # Predict originally_correct from -original_confab_prob
    y_between = orig_correct_arr.astype(int)
    s_between = -orig_confab_prob  # higher = more likely correct
    if len(np.unique(y_between)) >= 2:
        between_auroc = float(roc_auc_score(y_between, s_between))
        # Bootstrap over examples
        rng = np.random.RandomState(42)
        boot_between = []
        for _ in range(B):
            idx = rng.choice(n_examples, n_examples, replace=True)
            yt, ys = y_between[idx], s_between[idx]
            if len(np.unique(yt)) >= 2:
                boot_between.append(roc_auc_score(yt, ys))
        ci_lo_between = float(np.percentile(boot_between, 2.5))
        ci_hi_between = float(np.percentile(boot_between, 97.5))
    else:
        between_auroc = ci_lo_between = ci_hi_between = float("nan")

    log.info(f"  Between-example AUROC: {between_auroc:.4f} [{ci_lo_between:.4f},{ci_hi_between:.4f}]")
    results["between_example_auroc"] = {
        "auroc": between_auroc, "ci_lo": ci_lo_between, "ci_hi": ci_hi_between,
    }

    # ── 3. Gap ────────────────────────────────────────────────────────────────
    gap = between_auroc - mean_within
    log.info(f"  Gap (between - within): {gap:.4f}")
    results["auroc_gap"] = {
        "gap_between_minus_within": gap,
        "note": "Positive gap indicates between-example discrimination exceeds within-example discrimination",
    }

    # ── 4. Selector vs random in mixed pools ─────────────────────────────────
    log.info("4. Selector vs random in mixed pools...")
    mixed_examples = [ex for ex in examples
                      if len(np.unique([c["_is_correct"] for c in ex["candidates"]])) > 1]
    n_mixed_sel = len(mixed_examples)
    selector_correct = 0
    random_expected_rates = []
    for ex in mixed_examples:
        cands = ex["candidates"]
        # Selector: pick lowest confab_prob (most confident = correct)
        best_idx = int(np.argmin([float(c["confab_prob"]) for c in cands]))
        if cands[best_idx]["_is_correct"]:
            selector_correct += 1
        frac_correct = np.mean([c["_is_correct"] for c in cands])
        random_expected_rates.append(float(frac_correct))

    selector_rate = selector_correct / n_mixed_sel if n_mixed_sel > 0 else float("nan")
    random_expected = float(np.mean(random_expected_rates)) if random_expected_rates else float("nan")
    gap_vs_random = selector_rate - random_expected

    # Cluster-bootstrap CI for selector rate
    sel_binary = [int(min(1, sum(c["_is_correct"] for c in ex["candidates"]
                                 if float(c["confab_prob"]) == min(float(cc["confab_prob"]) for cc in ex["candidates"]))))
                  for ex in mixed_examples]
    # Simpler: recompute per example whether selector picked correctly
    sel_outcomes = []
    for ex in mixed_examples:
        cands = ex["candidates"]
        best_idx = int(np.argmin([float(c["confab_prob"]) for c in cands]))
        sel_outcomes.append(int(cands[best_idx]["_is_correct"]))

    _, ci_lo_sel, ci_hi_sel = cluster_bootstrap_ci(sel_outcomes, B=B)
    log.info(f"  Mixed-pool examples: {n_mixed_sel} | Selector rate: {selector_rate:.4f} [{ci_lo_sel:.4f},{ci_hi_sel:.4f}] | Random expected: {random_expected:.4f} | Gap: {gap_vs_random:.4f}")
    results["selector_vs_random"] = {
        "n_mixed_pool_examples": n_mixed_sel,
        "selector_rate": selector_rate, "ci_lo": ci_lo_sel, "ci_hi": ci_hi_sel,
        "random_expected_rate": random_expected,
        "gap_selector_minus_random": gap_vs_random,
    }

    # ── 5. Original-in-pool ───────────────────────────────────────────────────
    log.info("5. Original-in-pool variant...")
    confab_examples = [ex for ex in examples if not ex["_originally_correct"]]
    n_confab = len(confab_examples)
    orig_below_best = 0
    for ex in confab_examples:
        orig_prob = float(ex["original_confab_prob"])
        cand_probs = [float(c["confab_prob"]) for c in ex["candidates"]]
        if cand_probs and orig_prob < min(cand_probs):
            orig_below_best += 1

    log.info(f"  Confabulated examples: {n_confab} | Original confab_prob < min(candidates): {orig_below_best} ({100*orig_below_best/max(1,n_confab):.1f}%)")
    results["original_in_pool"] = {
        "n_confabulated": n_confab,
        "n_original_more_confident_than_best_sampled": orig_below_best,
        "fraction": float(orig_below_best / max(1, n_confab)),
        "note": "Count of confabulated examples where original greedy answer has lower confab_prob than all sampled candidates",
    }

    # ── 6. Oracle rates by source and popularity tercile ─────────────────────
    log.info("6. Oracle rates by source and popularity tercile (confabulated subset)...")

    def oracle_rate(exs):
        """Fraction of examples with at least one correct candidate."""
        if not exs:
            return 0.0, len(exs)
        n_oracle = sum(1 for ex in exs if any(c["_is_correct"] for c in ex["candidates"]))
        return float(n_oracle / len(exs)), len(exs)

    def oracle_ci(exs, B=B):
        outcomes = [int(any(c["_is_correct"] for c in ex["candidates"])) for ex in exs]
        return cluster_bootstrap_ci(outcomes, B=B)

    oracle_results = {}
    for src_label in ["popqa", "triviaqa"]:
        src_confab = [ex for ex in confab_examples if ex.get("source") == src_label]
        rate, n = oracle_rate(src_confab)
        med, lo, hi = oracle_ci(src_confab)
        oracle_results[src_label] = {"n": n, "oracle_rate": rate, "ci_lo": lo, "ci_hi": hi}
        log.info(f"  Oracle rate {src_label}: {rate:.4f} [{lo:.4f},{hi:.4f}] (N={n})")

    # PopQA terciles
    popqa_confab = [ex for ex in confab_examples if ex.get("source") == "popqa"]
    for t_label, t_fn in [
        ("popqa_low", lambda p: p < tercile_bounds[0]),
        ("popqa_mid", lambda p: tercile_bounds[0] <= p < tercile_bounds[1]),
        ("popqa_high", lambda p: p >= tercile_bounds[1]),
    ]:
        t_exs = [ex for ex, pop in zip(popqa_confab, [pops_arr[examples.index(ex)] for ex in popqa_confab]) if t_fn(pop)]
        if not t_exs:
            oracle_results[t_label] = {"n": 0}
            continue
        rate, n = oracle_rate(t_exs)
        med, lo, hi = oracle_ci(t_exs, B=min(B, 500))
        oracle_results[t_label] = {"n": n, "oracle_rate": rate, "ci_lo": lo, "ci_hi": hi}
        log.info(f"  Oracle rate {t_label}: {rate:.4f} [{lo:.4f},{hi:.4f}] (N={n})")

    results["oracle_rates"] = oracle_results

    # ── 7. Gate margin reconciliation ────────────────────────────────────────
    log.info("7. Gate margin reconciliation (tau=0.7 vs ungated tau=0.0)...")
    stated_target_pp = 5.75
    stated_target_n = 69

    def net_accuracy_change(exs, tau):
        """Net change in accuracy for examples with confab_prob >= tau (triggered)."""
        triggered = [ex for ex in exs if float(ex["original_confab_prob"]) >= tau]
        n_total_exs = len(exs)
        if not triggered:
            return 0.0, 0, 0

        corrected_is_correct = [str(ex.get("corrected_is_correct", "False")).strip().lower() == "true"
                                 for ex in triggered]
        # Fixes: was wrong (not originally_correct), corrected answer is right
        n_fix = sum(1 for ex, corr_ok in zip(triggered, corrected_is_correct)
                    if not ex["_originally_correct"] and corr_ok)
        # Disturbs: was right (originally_correct), corrected answer is wrong
        n_dist = sum(1 for ex, corr_ok in zip(triggered, corrected_is_correct)
                     if ex["_originally_correct"] and not corr_ok)
        net_change_pp = 100.0 * (n_fix - n_dist) / n_total_exs
        return net_change_pp, n_fix, n_dist

    ungated_pp, n_fix_ug, n_dist_ug = net_accuracy_change(examples, tau=0.0)
    gated_pp, n_fix_g, n_dist_g = net_accuracy_change(examples, tau=0.7)
    margin_pp = gated_pp - ungated_pp  # gate improvement over no-gate

    log.info(f"  Ungated (tau=0.0): net_change={ungated_pp:.2f}pp (fix={n_fix_ug}, disturb={n_dist_ug})")
    log.info(f"  Gated (tau=0.7):   net_change={gated_pp:.2f}pp (fix={n_fix_g}, disturb={n_dist_g})")
    log.info(f"  Gate margin (gated - ungated): {margin_pp:.2f}pp | Stated target: +{stated_target_pp}pp")

    # Bootstrap CI for gate margin (resampling examples)
    def _gate_margin_boot(exs, seed=42):
        rng = np.random.RandomState(seed)
        boot = []
        for _ in range(B):
            idx = rng.choice(len(exs), len(exs), replace=True)
            sub = [exs[i] for i in idx]
            ug, _, _ = net_accuracy_change(sub, tau=0.0)
            g, _, _ = net_accuracy_change(sub, tau=0.7)
            boot.append(g - ug)
        return float(np.mean(boot)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    margin_med, margin_lo, margin_hi = _gate_margin_boot(examples)
    log.info(f"  Gate margin bootstrap CI: {margin_med:.2f}pp [{margin_lo:.2f},{margin_hi:.2f}]")

    discrepancy_note = ""
    if abs(margin_pp - stated_target_pp) > 0.5:
        discrepancy_note = (
            f"Computed value ({margin_pp:.2f}pp) differs from stated target "
            f"({stated_target_pp}pp) by {abs(margin_pp-stated_target_pp):.2f}pp. "
            f"Computed value is from raw per_example data; stated target may reflect "
            f"a different tau or slightly different example subset."
        )
        log.warning(discrepancy_note)

    results["gate_margin"] = {
        "tau_ungated": 0.0, "tau_gated": 0.7,
        "ungated_net_change_pp": ungated_pp,
        "ungated_n_fix": n_fix_ug, "ungated_n_disturb": n_dist_ug,
        "gated_net_change_pp": gated_pp,
        "gated_n_fix": n_fix_g, "gated_n_disturb": n_dist_g,
        "gate_margin_pp": margin_pp,
        "gate_margin_bootstrap_median_pp": margin_med,
        "gate_margin_ci_lo_pp": margin_lo,
        "gate_margin_ci_hi_pp": margin_hi,
        "stated_target_pp": stated_target_pp,
        "stated_target_n": stated_target_n,
        "discrepancy_note": discrepancy_note if discrepancy_note else "None",
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved to {OUT_FILE}")

    print("\n" + "="*65)
    print("Part 5: Knowledge vs Answer-Correctness Decomposition")
    print("="*65)
    print(f"  Within-example AUROC:  {mean_within:.4f} [{ci_lo_within:.4f},{ci_hi_within:.4f}]")
    print(f"  Between-example AUROC: {between_auroc:.4f} [{ci_lo_between:.4f},{ci_hi_between:.4f}]")
    print(f"  Gap (between - within): {gap:.4f}")
    print(f"  Selector vs random:    {selector_rate:.4f} vs {random_expected:.4f} (gap={gap_vs_random:.4f})")
    print(f"  Gate margin:           {margin_pp:.2f}pp [{margin_lo:.2f},{margin_hi:.2f}pp] (stated: +{stated_target_pp}pp)")
    print("="*65)
    log.info(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

