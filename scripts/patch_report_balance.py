with open("scripts/run_final_report.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """        base = p4.get("baseline", {})
        L(f"**Baseline (all dev, M1 rta_6feat OOF):** AUROC = {fmt_auroc(base)} "
          f"| N={base.get('n','?')} | confabulation rate = {base.get('confabulation_rate', float('nan')):.1%}")
        L()
        L(fmt_table_row(["Analysis", "N", "N confab", "AUROC (95% CI)", "Note"]))
        L(fmt_table_row(["---"] * 5))
        steps_to_show = [
            ("step2_remove_truncated", "Truncated removed"),
            ("step3_non_truncated_subset", "Non-truncated only"),
            ("step4_drop_lenient_flagged", "Lenient-flagged dropped"),
        ]
        for step_key, default_label in steps_to_show:
            s = p4.get(step_key, {})
            if not s and step_key == "step4_drop_lenient_flagged":
                s = p4.get("step4_drop_95_lenient_flagged", {})
            if not s:
                L(fmt_table_row([default_label, "—", "—", "[PENDING]", "—"]))
                continue
            step_label = default_label
            if "lenient" in step_key.lower():
                n_drop = s.get("n_flagged_in_dev_oof", s.get("n_flagged_in_full_dataset", None))
                if n_drop is not None:
                    step_label = f"{n_drop} lenient-flagged dropped"
            n = s.get("n_remaining", s.get("n_in_subset", "?"))
            nc = s.get("n_confabulated", "?")
            auroc = fmt_auroc(s)
            note = s.get("note", "")[:60]
            L(fmt_table_row([step_label, str(n), str(nc), auroc, note]))"""

replacement = """        base = p4.get("baseline", {})
        confab_rate_pct = f"{base.get('confabulation_rate', float('nan')):.1%}"
        balance_str = base.get('class_balance', '')
        L(f"**Baseline (all dev, M1 rta_6feat OOF):** AUROC = {fmt_auroc(base)} "
          f"| N={base.get('n','?')} | confabulation rate = {confab_rate_pct}" +
          (f" | class balance = {balance_str}" if balance_str else ""))
        L()
        L(fmt_table_row(["Analysis", "N", "N confab", "Confab Rate", "Class Balance", "AUROC (95% CI)", "Note"]))
        L(fmt_table_row(["---"] * 7))
        steps_to_show = [
            ("step2_remove_truncated", "Truncated removed"),
            ("step3_non_truncated_subset", "Non-truncated only"),
            ("step4_drop_lenient_flagged", "Lenient-flagged dropped"),
        ]
        for step_key, default_label in steps_to_show:
            s = p4.get(step_key, {})
            if not s and step_key == "step4_drop_lenient_flagged":
                s = p4.get("step4_drop_95_lenient_flagged", {})
            if not s:
                L(fmt_table_row([default_label, "—", "—", "—", "—", "[PENDING]", "—"]))
                continue
            step_label = default_label
            if "lenient" in step_key.lower():
                n_drop = s.get("n_flagged_in_dev_oof", s.get("n_flagged_in_full_dataset", None))
                if n_drop is not None:
                    step_label = f"{n_drop} lenient-flagged dropped"
            n = s.get("n_remaining", s.get("n_in_subset", "?"))
            nc = s.get("n_confabulated", "?")
            rate = f"{s.get('confabulation_rate', float('nan')):.1%}" if "confabulation_rate" in s else "—"
            bal = s.get("class_balance", "—")
            auroc = fmt_auroc(s)
            note = s.get("note", "")[:50]
            L(fmt_table_row([step_label, str(n), str(nc), rate, bal, auroc, note]))"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
replacement_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement_norm)
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/run_final_report.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Patched run_final_report.py successfully.")
else:
    print("Target not found in run_final_report.py")

