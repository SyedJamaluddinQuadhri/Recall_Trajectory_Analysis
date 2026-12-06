with open("scripts/run_final_part4_answer_side.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """    # ── Baseline AUROC (all dev examples) ────────────────────────────────────
    auroc_base, ci_lo_base, ci_hi_base = group_bootstrap_auroc_ci(y_oof, scores_oof, groups_oof, B)
    n_confab_base = int(y_oof.sum())
    log.info(f"Baseline (all dev): AUROC={auroc_base:.4f} [{ci_lo_base:.4f},{ci_hi_base:.4f}] | "
             f"N={n_dev} | confab={n_confab_base} ({100*n_confab_base/n_dev:.1f}%)")

    results = {
        "baseline": {
            "n": n_dev, "n_confabulated": n_confab_base,
            "confabulation_rate": float(n_confab_base / n_dev),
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

    if len(np.unique(y_ntrunc)) >= 2:
        auroc_ntrunc, ci_lo_ntrunc, ci_hi_ntrunc = group_bootstrap_auroc_ci(
            y_ntrunc, s_ntrunc, g_ntrunc, B)
    else:
        auroc_ntrunc = ci_lo_ntrunc = ci_hi_ntrunc = float("nan")

    log.info(f"Non-truncated only (truncated removed): N={len(y_ntrunc)} removed={n_removed} | "
             f"AUROC={auroc_ntrunc:.4f} [{ci_lo_ntrunc:.4f},{ci_hi_ntrunc:.4f}]")
    results["step2_remove_truncated"] = {
        "n_removed": n_removed, "n_remaining": len(y_ntrunc),
        "n_confabulated": n_confab_ntrunc,
        "confabulation_rate": float(n_confab_ntrunc / max(1, len(y_ntrunc))),
        "auroc": auroc_ntrunc, "auroc_ci_lo": ci_lo_ntrunc, "auroc_ci_hi": ci_hi_ntrunc,
        "note": f"Removed {n_removed} examples where n_answer_tokens >= {TOKEN_CAP}",
    }

    # ── Step 3: Non-truncated subset only (same as step 2, reported separately) ──
    # Already computed above, just re-label
    results["step3_non_truncated_subset"] = {
        "n_in_subset": len(y_ntrunc), "n_truncated_excluded": n_removed,
        "n_confabulated": n_confab_ntrunc,
        "auroc": auroc_ntrunc, "auroc_ci_lo": ci_lo_ntrunc, "auroc_ci_hi": ci_hi_ntrunc,
    }"""

replacement = """    # ── Baseline AUROC (all dev examples) ────────────────────────────────────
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
    }"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
replacement_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement_norm)
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/run_final_part4_answer_side.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Patched run_final_part4_answer_side.py successfully.")
else:
    print("Target not found in run_final_part4_answer_side.py")

