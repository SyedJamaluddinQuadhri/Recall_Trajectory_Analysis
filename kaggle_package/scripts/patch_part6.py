with open("scripts/run_final_part6_importance.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """SEEDS = [0, 1, 2]
N_PERM = 200   # permutation resamples"""

replacement = """_IS_SMOKE = os.environ.get("RTA_SMOKE_TEST") == "1"
SEEDS = [0] if _IS_SMOKE else [0, 1, 2]
N_PERM = 5 if _IS_SMOKE else 200   # permutation resamples
DEFAULT_EPOCHS = 10 if _IS_SMOKE else 150"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
replacement_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement_norm)
    # Also update train_mlp definition
    content_norm = content_norm.replace("def train_mlp(X_train, y_train, width, lr, pw_scale, n_epochs=150, seed=0):",
                                        "def train_mlp(X_train, y_train, width, lr, pw_scale, n_epochs=DEFAULT_EPOCHS, seed=0):")
    # And mean_preds_multi_seed
    content_norm = content_norm.replace("train_mlp(X_tr, y_tr, width, lr, pw_scale, seed=s)",
                                        "train_mlp(X_tr, y_tr, width, lr, pw_scale, n_epochs=DEFAULT_EPOCHS, seed=s)")
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/run_final_part6_importance.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Patched run_final_part6_importance.py successfully.")
else:
    print("Target not found in run_final_part6_importance.py")

