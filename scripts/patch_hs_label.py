with open("scripts/run_final_hidden_states.py", "r", encoding="utf-8") as f:
    content = f.read()

target = '"label": int(row.get("label", -1)),'
replacement = '"label": int(labels[i]) if i < len(labels) else (1 if str(row.get("label", "")).strip().lower() == "confabulated" else 0),'

content = content.replace(target, replacement)

with open("scripts/run_final_hidden_states.py", "w", encoding="utf-8") as f:
    f.write(content)

print("Patched run_final_hidden_states.py successfully.")

