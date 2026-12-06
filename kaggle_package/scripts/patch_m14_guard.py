with open("scripts/run_final_part1_nested_cv.py", "r", encoding="utf-8") as f:
    content = f.read()

target = """        t_m14_one_fold = time.time() - t_m14_start
        t_m14_estimated = t_m14_one_fold * len(dev_folds)
        log.info(f"M14 one-fold time: {t_m14_one_fold:.1f}s | estimated total: {t_m14_estimated/3600:.2f} hours")
        print(f"\\n[M14 TIMING] One-fold: {t_m14_one_fold:.1f}s -> Estimated total: {t_m14_estimated/3600:.2f}h\\n")"""

replacement = """        t_m14_one_fold = time.time() - t_m14_start
        t_m14_estimated = t_m14_one_fold * len(dev_folds)
        log.info(f"M14 one-fold time: {t_m14_one_fold:.1f}s | estimated total: {t_m14_estimated/3600:.2f} hours")
        print(f"\\n[M14 TIMING] One-fold: {t_m14_one_fold:.1f}s -> Estimated total: {t_m14_estimated/3600:.2f}h\\n")

        # Runtime guard for M14: if estimated total time > 1.5 hours, fallback to PCA(256)
        m14_time_limit_sec = 1.5 * 3600
        if t_m14_estimated > m14_time_limit_sec or os.environ.get("FORCE_M14_PCA") == "1":
            log.warning(
                f"[M14 RUNTIME GUARD] Estimated total time {t_m14_estimated/3600:.2f}h exceeds 1.5 hours! "
                f"Falling back to PCA(256) dimensionality reduction for hidden_probe_concat."
            )
            from sklearn.decomposition import PCA
            pca_dim = min(256, features["hidden_probe_concat"].shape[1])
            pca = PCA(n_components=pca_dim, random_state=42)
            # Fit PCA strictly on dev_idx to prevent data leakage from held-out set
            pca.fit(features["hidden_probe_concat"][dev_idx])
            features["hidden_probe_concat"] = pca.transform(features["hidden_probe_concat"]).astype(np.float32)
            log.info(f"[M14 RUNTIME GUARD] Reduced hidden_probe_concat shape to {features['hidden_probe_concat'].shape} via PCA(256).")
            append_log({
                "model_id": "hidden_probe_concat",
                "event": "m14_pca_fallback",
                "reason": f"Estimated runtime {t_m14_estimated/3600:.2f}h > 1.5h",
                "pca_dim": pca_dim,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
replacement_norm = replacement.replace("\r\n", "\n")

if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement_norm)
    if "\r\n" in content:
        content_norm = content_norm.replace("\n", "\r\n")
    with open("scripts/run_final_part1_nested_cv.py", "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Patched M14 runtime guard successfully.")
else:
    print("Target not found in run_final_part1_nested_cv.py")

