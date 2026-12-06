import re

with open("scripts/run_final_part4_answer_side.py", "r", encoding="utf-8") as f:
    content = f.read()

# Replace lines 128-132:
old_trunc = """    # ── Truncation flags (from stored n_answer_tokens) ────────────────────────
    truncated = np.array([int(t.n_answer_tokens >= TOKEN_CAP) for t in trajectories])
    n_truncated_all = int(truncated.sum())
    log.info(f"Truncation flag (n_answer_tokens >= {TOKEN_CAP}): {n_truncated_all}/{n_total} examples ({100*n_truncated_all/n_total:.1f}%)")"""

new_trunc = """    # ── Truncation flags ─────────────────────────────────────────────────────
    tc_file_1 = DATA_DIR / "data" / "processed" / "answer_token_counts.json"
    tc_file_2 = DATA_DIR / "evaluation" / "results" / "answer_token_counts.json"
    tc_file_3 = RESULTS_DIR / "answer_token_counts.json"
    tc_file = tc_file_1 if tc_file_1.exists() else (tc_file_2 if tc_file_2.exists() else (tc_file_3 if tc_file_3.exists() else None))

    proxy_flags = []
    if tc_file:
        try:
            with open(tc_file, "r", encoding="utf-8") as _f:
                _tc_data = json.load(_f)
            exact_flags = _tc_data.get("hit_cap_exact", [t.n_answer_tokens >= TOKEN_CAP for t in trajectories])
            proxy_flags = _tc_data.get("hit_cap_proxy", [])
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
        log.info(f"Proxy 2 hit_token_cap (no terminal punct and >= 8 words): {n_proxy_all}/{n_total} examples ({100*n_proxy_all/n_total:.2f}%)")"""

# Replace step 4:
old_step4 = """    # ── Step 4: Drop 95 lenient-flagged examples ──────────────────────────────
    # The flagged indices are not stored in data_audit_results.json as a list —
    # we must recompute them from labeled_qa.json using the same lenient matching
    # logic as the audit script.
    log.info("Identifying lenient-flagged examples (recomputing from labeled_qa.json)...")

    import unicodedata, re, ast

    def _normalize(text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = text.lower()
        for prefix in ["the ", "a ", "an "]:
            if text.startswith(prefix):
                text = text[len(prefix):]
        text = re.sub(r"[^\\w\\s]", "", text)
        return text.strip()

    def _token_f1(pred: str, gold: str) -> float:
        pred_toks = set(_normalize(pred).split())
        gold_toks = set(_normalize(gold).split())
        if not pred_toks or not gold_toks:
            return 0.0
        tp = len(pred_toks & gold_toks)
        prec = tp / len(pred_toks)
        rec = tp / len(gold_toks)
        if prec + rec == 0:
            return 0.0
        return 2 * prec * rec / (prec + rec)

    def _lenient_match(model_answer: str, gold_answers_raw) -> bool:
        if isinstance(gold_answers_raw, list):
            golds = gold_answers_raw
        elif isinstance(gold_answers_raw, str):
            try:
                parsed = ast.literal_eval(gold_answers_raw)
                if isinstance(parsed, list):
                    golds = parsed
                else:
                    golds = [str(parsed)]
            except Exception:
                golds = [gold_answers_raw]
        else:
            golds = [str(gold_answers_raw)]

        flat_golds = []
        for g in golds:
            if isinstance(g, list):
                flat_golds.extend(str(item) for item in g)
            else:
                flat_golds.append(str(g))

        pred_norm = _normalize(model_answer)
        for gold in flat_golds:
            gold_norm = _normalize(gold)
            if pred_norm in gold_norm or gold_norm in pred_norm:
                return True
            if _token_f1(pred_norm, gold_norm) >= 0.5:
                return True
        return False

    lenient_flagged_indices = []
    for i, ex in enumerate(qa):
        if ex["label"] == "confabulated":
            if _lenient_match(ex["model_answer"], ex["gold_answers"]):
                lenient_flagged_indices.append(i)

    n_flagged = len(lenient_flagged_indices)
    log.info(f"Recomputed lenient-flagged indices: {n_flagged} (expected ~95)")

    # Verify against audit
    expected = audit.get("part_c", {}).get("lenient_flip_count_total", 95)
    if abs(n_flagged - expected) > 5:
        log.warning(f"Recomputed count {n_flagged} differs from audit {expected} by > 5")

    flagged_set = set(lenient_flagged_indices)
    keep_mask_lenient = np.array([i not in flagged_set for i in ex_idx])
    y_drop95 = y_oof[keep_mask_lenient]
    s_drop95 = scores_oof[keep_mask_lenient]
    g_drop95 = groups_oof[keep_mask_lenient]
    n_dropped = int((~keep_mask_lenient).sum())

    if len(np.unique(y_drop95)) >= 2:
        auroc_drop95, ci_lo_drop95, ci_hi_drop95 = group_bootstrap_auroc_ci(
            y_drop95, s_drop95, g_drop95, B)
    else:
        auroc_drop95 = ci_lo_drop95 = ci_hi_drop95 = float("nan")

    log.info(f"95 lenient-flagged dropped: N remaining={len(y_drop95)} | "
             f"AUROC={auroc_drop95:.4f} [{ci_lo_drop95:.4f},{ci_hi_drop95:.4f}]")
    results["step4_drop_95_lenient_flagged"] = {
        "n_flagged_in_full_dataset": n_flagged,
        "n_flagged_in_dev_oof": n_dropped,
        "n_remaining": len(y_drop95),
        "auroc": auroc_drop95, "auroc_ci_lo": ci_lo_drop95, "auroc_ci_hi": ci_hi_drop95,
        "note": (
            "These flags are noisy, so this is an upper bound on the effect of that noise, "
            "not a corrected-label scenario."
        ),
    }"""

new_step4 = """    # ── Step 4: Drop lenient-flagged examples ───────────────────────────────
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
    results["step4_drop_95_lenient_flagged"] = res_drop  # backwards compatibility"""

content_norm = content.replace("\r\n", "\n")
old_trunc_norm = old_trunc.replace("\r\n", "\n")
new_trunc_norm = new_trunc.replace("\r\n", "\n")
old_step4_norm = old_step4.replace("\r\n", "\n")
new_step4_norm = new_step4.replace("\r\n", "\n")

if old_trunc_norm in content_norm:
    content_norm = content_norm.replace(old_trunc_norm, new_trunc_norm)
    print("Replaced truncation block")
else:
    print("Truncation block not found")

if old_step4_norm in content_norm:
    content_norm = content_norm.replace(old_step4_norm, new_step4_norm)
    print("Replaced step 4 block")
else:
    print("Step 4 block not found")

if "\r\n" in content:
    content_norm = content_norm.replace("\n", "\r\n")

with open("scripts/run_final_part4_answer_side.py", "w", encoding="utf-8") as f:
    f.write(content_norm)
print("Updated run_final_part4_answer_side.py")

