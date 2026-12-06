# INVENTORY.md

Generated: 2026-12-03 14:43:24
Included files: 182 (17.88 MB uncompressed across folders)

---

## 1. Newest `final_protocol_report_*.md` and Table-to-JSON Lineage

All `final_protocol_report*.md` files found in `evaluation/`:

| File | Modified Timestamp | Size (bytes) | SHA-256 | Status |
|------|--------------------|--------------|---------|--------|
| `evaluation/kaggle results/K3_analysis/K3_analysis/results/final_protocol_report.md` | 2026-11-13 10:40:10 | 18,749 | `23e2d0785e06a14b3fc3a83fab9123bcf4c2d249e14df097cccf39ba32a6c035` | Earlier version |
| `evaluation/results/final_protocol_report_v2.md` | 2026-11-18 16:27:33 | 45,084 | `3b801c5691ff7dac5f4c23b64183ad08e57351d2266646b0e5c410df06b65175` | Earlier version |
| `evaluation/results/final_protocol_report_v3.md` | 2026-11-21 17:10:08 | 63,389 | `ce6b25497b191be263747615b695e9b3f44be8d88cdb73fdf9ff53872cc6fe93` | **NEWEST (included in `s5_results/`)** |

### Source JSON for Every Table in `evaluation/results/final_protocol_report_v3.md`

Verified directly from `scripts/generate_final_protocol_report_v3.py` (copied into `s5_results/`):

| Report Section / Table | Exact Source JSON(s) | Notes |
|---|---|---|
| Section 0 (Executive Summary & Context) | `all_models_fold_and_rank_norm_metrics_v3.json`, `part1_paired_comparisons_v3.json` | Assembled programmatically from headline metric keys and pooled/subgroup paired CIs |
| Section 1 / Table 1 (Headline Results — All Primary Models & Baselines) | `evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json` | Reads `models` dictionary |
| Section 1.5 / Table 1.5 (Sensitivity Table — Previous Protocol Iterations K2, K3, K4) | `evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json` | Reads `models` dictionary for `*_K3*`, `*_K4*`, `*_K5` keys |
| Section 2 / Table 2 (Paired Hypothesis Tests & Confidence Intervals) | `evaluation/results/part1_paired_comparisons_v3.json` | Iterates all pairwise keys including `first_difference__vs__raw` |
| Section 3 / Table 3.1 (MLP Models K6 Union-Grid Selection & Edge Status) | `evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json` | Reads `edge_checks` dictionary |
| Section 3 / Table 3.2 (Linear Probes Regularization Tuning K5 & K5b) | Hardcoded summary strings in `generate_final_protocol_report_v3.py` (lines 304–312) | Summarizes `K5/nested_cv_results_k5.json`, `K5b/nested_cv_results_k5b.json`, `K8/nested_cv_results_k8*.json` (and K9 extends M6/M8/M9/M10 C-grid to `1e4` in `K9/nested_cv_results_k9_all_confounds.json`) |
| Section 4 (Part 3: Selective Prediction AURC & Coverage Table + Paired ΔAURC Table) | `evaluation/results/part3_selective_prediction_v3.json` | Reads `models` and `comparisons` dictionaries |
| Section 4.5 (Popularity Tercile Breakdown — PopQA Dev OOF) | `evaluation/results/pop_terciles_rank_norm_v3.json` | Reads tercile dictionaries (`low`, `mid`, `high`) |
| Section 5 (Part 4: Answer-Side Confounds & Truncation Table) | `evaluation/results/part4_answer_side_v3.json` | Reads `metadata.truncation_summary` and `models` |
| Section 6 (Label Audit Rates & Population Proportions) | `evaluation/results/part4_audit_v3.json` | Reads `metadata`, `class_level_rates`, `whole_dataset_population_shares` |
| Section 6 (Random-Relabel Sensitivity Bounds Table) | `evaluation/results/part4_label_noise_bounds_v3.json` | Reads `models` (`strict_bound`, `conservative_bound`, `drop_ambiguous_bound`) |
| Section 7 (Part 5: Knowledge vs Answer-Correctness Decomposition) | `evaluation/kaggle results/K3_analysis/K3_analysis/results/part5_knowledge_decomposition.json` | Reads within/between AUROCs and selector vs random |
| Section 8 (Part 6: Feature Ablations, Layer Block & Signal Type Permutation Importance Tables) | `evaluation/kaggle results/K3_analysis/K3_analysis/results/part6_importance.json` | Reads `ablations`, `layer_block_permutation_importance`, `signal_type_permutation_importance` |
| Section 8 (Sequence Test: First-Differences vs Raw) | `evaluation/results/diff_vs_raw_paired.json` (+ values in `generate_final_protocol_report_v3.py` lines 519–521) | Reads `paired_diff` |
| Section 9 / Table 9.1 (Platform Execution Times & Environment) | Hardcoded log summary strings in `generate_final_protocol_report_v3.py` (lines 531–550) | Derived from Kaggle notebook logs `k1`..`k6` |

---

## 2. `MISSING` Items

| Target Folder | Requested Item | Status | Notes |
|---|---|---|---|
| `s3_protocol` | `Prompt 2 standalone data audit script` | **MISSING** | Standalone `.py` script that originally generated `data_audit_report.md` and `data_audit_results.json` (2026-10-28) was not found in `scripts/`, `src/`, `rta_project_code/`, or `scratch/`. Downstream scripts (`prepare_audit_artifacts.py`, `run_final_part4_audit_v2.py`, `run_final_part4_v3.py`, `run_stage2_build_dataset.py`) are included. |
| `s3_protocol` | `Second-annotator audit CSV sheet` | **MISSING** | Only `label_audit_sheet_reviewed.csv` exists (`37,950` bytes, SHA-256 `ace3dc5b...`). `evaluation/results/label_audit_sheet.csv` and `label_audit_sheet_1.csv` have identical SHA-256 `ace3dc5b...` (byte-for-byte duplicates). |
| `s4_detectors` | `Stage 1 / Stage 1b Tuned-Lens raw stdout `.log` files` | **MISSING** | `logs/` contains only `.gitkeep` and `evaluation/logs/` contains only deployment logs. Training/validation code (`run_stage1_train_lens.py`, `run_stage1b_validate_lens.py`, `lens_validation.py`) and structured validation output (`lens_validation.json`) are included. |

---

## 3. Exclusions & Deduplication Notes

- **Excluded**: all hidden-state `.npy` files, model weights (`.pkl`, `.pt`, `.pth`, `.safetensors`, `.bin`), `.hf_cache`, `venv`, and secrets/tokens/passwords (regex scan across all included files returned 0 matches).
- **Deduplicated copies inside `s4_detectors/` / `s5_results/` / `s6_causal/`**:
  - `evaluation/kaggle results/K8/run_final_part1_k8_extended_c.py` is included in `s4_detectors/` (differs slightly from `scripts/run_final_part1_k8_extended_c.py`; archived from the Kaggle K8 execution).
  - `evaluation/results/causal_patching_results.json` has identical SHA-256 (`f865e7c3ad9de90b...`) to `causal_patching_FINAL_n400_single_layer.json` and `causal_patching_results_n400_s7.json`.
  - `evaluation/results/label_audit_sheet.csv` and `label_audit_sheet_1.csv` have identical SHA-256 (`ace3dc5b2dcb433c...`) to `label_audit_sheet_reviewed.csv`.

---

## 4. Complete File Inventory (with SHA-256)

| Folder | Filename | Original Source Path | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| `figures` | `cost_vs_auroc_v1.png` | `evaluation/figures/cost_vs_auroc_v1.png` | 523,818 | `cc85bdc2a13565eb0d2d13d7beb5b724a6e470015d0aba6e5049f4aa6bfb088c` |
| `figures` | `cost_vs_auroc_v2.png` | `evaluation/figures/cost_vs_auroc_v2.png` | 406,852 | `94754749ac21a1050d55bc1788ae51cb70e02e4cca9d5dbe924a6ee5f0cbe99c` |
| `figures` | `cost_vs_auroc_v3.png` | `evaluation/figures/cost_vs_auroc_v3.png` | 402,943 | `17a139868bdb04d60048c49218c321b67449285fc4096d65780a38b24098602f` |
| `figures` | `cost_vs_auroc_v4.png` | `evaluation/figures/cost_vs_auroc_v4.png` | 409,542 | `81f7958311794dfb87323a53753d80b946104dd2363582ab09fab9b46308fcc0` |
| `figures` | `cost_vs_auroc_v5.png` | `evaluation/figures/cost_vs_auroc_v5.png` | 367,674 | `5b944bcf9404735c09f05df82033c8c03653c58aed5ba9bc79694c6862403d4f` |
| `figures` | `cost_vs_auroc_v5_appendix_with_rtx_sampling.png` | `evaluation/figures/cost_vs_auroc_v5_appendix_with_rtx_sampling.png` | 411,644 | `af22d6db6319715ba83c92da4eeafeef10922aea12798d7514e08ab891140860` |
| `s3_protocol` | `answer_token_counts.json` | `evaluation/results/answer_token_counts.json` | 191,781 | `20d7eb051227acfd296c70b89a4f47976929386c4ea31ccf644665f964cd2b6b` |
| `s3_protocol` | `build_factual_qa.py` | `src/dataset/build_factual_qa.py` | 5,960 | `913ee0c1d3cefb2c8f5f996d0dbb42b9b1dfa7f4793add098b66d5e689bbe024` |
| `s3_protocol` | `config.yaml` | `configs/config.yaml` | 784 | `f2cd8086bebf233d4cf176fdc85daa3b3f790c122d62eb13121a8ba03d5220d3` |
| `s3_protocol` | `data_audit_report.md` | `evaluation/results/data_audit_report.md` | 11,515 | `9c5c2a1ce27e6e51bb8912402e7b5289ebec5bc7d3477c8fd9172de3b86e3d4c` |
| `s3_protocol` | `data_audit_results.json` | `evaluation/results/data_audit_results.json` | 6,343 | `e471eb667440f042fbe937f375a70ebea4efa85e61e84f205824af258a2743ba` |
| `s3_protocol` | `group_ids.json` | `evaluation/results/group_ids.json` | 65,062 | `302de16812394e11e51ec5ca7647179209fa1696a40c03f228287fd1b725f608` |
| `s3_protocol` | `inspect_splits.py` | `scripts/inspect_splits.py` | 667 | `3460bd3494b0350ed56b0977b24cae774f2f8f2225900ba972e564afb748d53b` |
| `s3_protocol` | `label_audit_sheet_reviewed.csv` | `evaluation/results/label_audit_sheet_reviewed.csv` | 37,950 | `ace3dc5b2dcb433cd7101920ee0d129e8cea4da0d369957c1fe3d44dee9883fb` |
| `s3_protocol` | `lenient_flagged_ids.json` | `evaluation/results/lenient_flagged_ids.json` | 1,346 | `b84ed226e5359eb21f331747a6f19e12b9b96a2f8bae5966d38b410f92b8779e` |
| `s3_protocol` | `model_loader.py` | `src/instrumentation/model_loader.py` | 3,833 | `72ae6e746ba4ef0c3b5bcd466f195ece9806e6a5e038ca29a5e5b74e02ed841e` |
| `s3_protocol` | `prepare_audit_artifacts.py` | `scripts/prepare_audit_artifacts.py` | 5,369 | `89b5e88440c1c9b0186f94406fcee29f2e1c1914b54dc1c74fd8d08ad36999fb` |
| `s3_protocol` | `run_final_part4_audit_v2.py` | `scripts/run_final_part4_audit_v2.py` | 17,799 | `c70850530f227fe47f1665209fe3d872901a42ec983ae5f36b20a7e842d9d344` |
| `s3_protocol` | `run_stage2_build_dataset.py` | `scripts/run_stage2_build_dataset.py` | 4,178 | `164d83ed3f7609a745281fe69d4b9ed067c3fc495b34f010d0017295a932de1e` |
| `s3_protocol` | `splits.json` | `evaluation/results/splits.json` | 435,097 | `4aedd897091bbf32a794a60be11372c19b9b70f69479aa5fdb28ba255341ee8e` |
| `s3_protocol` | `utils.py` | `src/utils.py` | 1,945 | `6a28675f3d44bb7544d2c0e9799901317221bb29677eca170f55ebe0672e53c7` |
| `s4_detectors` | `k1-hidden-states.log` | `evaluation/kaggle results/logs/k1-hidden-states.log` | 43,102 | `0e7b434ea69452c120253453d8a41120fa0809ff8803b1547f2ba687dc5de637` |
| `s4_detectors` | `k1_hidden_states.ipynb` | `kaggle_notebooks/k1_hidden_states.ipynb` | 6,365 | `98a2a129365d1889667102b8673cfc98a667159916840c556c59f8d200269eee` |
| `s4_detectors` | `k4-m14-rerun.log` | `evaluation/kaggle results/logs/k4-m14-rerun.log` | 25,892 | `bad95cbb108ab0ad40fc4cad759791d3ee5d5f1915d1119f13d72d97a0b6d847` |
| `s4_detectors` | `k4_m14_rerun.ipynb` | `kaggle_notebooks/k4_m14_rerun.ipynb` | 39,178 | `3884e57c1a7e5f291f7964dfd0c317ae2ca62f2a46827805e4839f5179941178` |
| `s4_detectors` | `k5-extended-c-rerun.log` | `evaluation/kaggle results/logs/k5-extended-c-rerun.log` | 41,227 | `8d845bd54501d4e4ce549e2eb92e9ad86951c0fb8f9a090f148f1fdd658352bc` |
| `s4_detectors` | `k5_extended_c_rerun.ipynb` | `kaggle_notebooks/k5_extended_c_rerun.ipynb` | 38,246 | `3da9fc5e1cfc03903521d6719e58715b86fafd1503ae84730c19d2405bbd971b` |
| `s4_detectors` | `k5b-rta.log` | `evaluation/kaggle results/logs/k5b-rta.log` | 8,341 | `1500121c869f7c5d4e63665e47752c5f569166919ec0e67fa7e422f7ef23ccd5` |
| `s4_detectors` | `k5b_full_40k_extended.ipynb` | `kaggle_notebooks/k5b_full_40k_extended.ipynb` | 23,479 | `7769a054b0eab1218a214eeb41c120b3eb8737d0ae120440e1403e1a06047160` |
| `s4_detectors` | `k6-mlp-part1.log` | `evaluation/kaggle results/logs/k6-mlp-part1.log` | 16,745 | `91f2d852e035990063549ba58cad2e3bf22ded6bfc7a50d566960eb52fc25b72` |
| `s4_detectors` | `k6-part2.log` | `evaluation/kaggle results/logs/k6-part2.log` | 12,928 | `0b11e8d8a2690d980ac0f9a62a3ca5db2604ad9cac28d17747f6c9835c6d7272` |
| `s4_detectors` | `k6a_mlp_union_part1.ipynb` | `kaggle_notebooks/k6a_mlp_union_part1.ipynb` | 36,956 | `eecf4b2da49ee97e6463ba795978fc70c22775c594990b8a128dae24ba96bd26` |
| `s4_detectors` | `k6b_mlp_union_part2.ipynb` | `kaggle_notebooks/k6b_mlp_union_part2.ipynb` | 35,024 | `79c391a8521d09a98c55c81b2fd541a7f909c32c9d51feafc1b7e8810f73a9c2` |
| `s4_detectors` | `k8-confounded-extented-c.log` | `evaluation/kaggle results/logs/k8-confounded-extented-c.log` | 24,224 | `4fb5bef790434af2e361445b87200e49529f982447c66312cb173a0410ea51d4` |
| `s4_detectors` | `k8_confounds_extended_c.ipynb` | `kaggle_notebooks/k8_confounds_extended_c.ipynb` | 34,811 | `636638afc6407310e4ca77ede9ed7b9f6c3a876be229a554b20558c8052e7ec3` |
| `s4_detectors` | `k9_all_confounds.log` | `evaluation/results/K9/k9_all_confounds.log` | 1,810 | `7e336817c9d77bf2e8b0604cccc43d241418bf7eb476f923212215bee645f213` |
| `s4_detectors` | `k9_allconfounds_extended_c.ipynb` | `kaggle_notebooks/k9_allconfounds_extended_c.ipynb` | 33,389 | `d69fe39338379a28dd6aa7aebd7cf5d54e1f20c300f6c871c337cb2aba6ac525` |
| `s4_detectors` | `lens_validation.json` | `evaluation/results/lens_validation.json` | 1,034 | `dffa6fa4ddcd02ab53c6530a5847b0667d349a2a74176281e65c00f85fcf2ea5` |
| `s4_detectors` | `lens_validation.py` | `src/instrumentation/lens_validation.py` | 6,437 | `d75ec3f0ffac91e1ca989665d8032f535a5621dd196e4f2eedec9dffe4e822b6` |
| `s4_detectors` | `run_final_hidden_states.py` | `scripts/run_final_hidden_states.py` | 24,056 | `c082b6a531215603d3f1b230ff637ff402627edfe7efcee4deb05492a0f0ae81` |
| `s4_detectors` | `run_final_part1_k5.py` | `scripts/run_final_part1_k5.py` | 27,062 | `49955a861f73c4f3eb531d0a5a491ce1a3c9d3cd631810b4b1ec69a10da5bedf` |
| `s4_detectors` | `run_final_part1_k5b.py` | `scripts/run_final_part1_k5b.py` | 15,983 | `35692e6b2bb188a55c646f48d87047fda22586ad6de1799867502d67f61142d3` |
| `s4_detectors` | `run_final_part1_k8_extended_c.py` | `evaluation/kaggle results/K8/run_final_part1_k8_extended_c.py` | 21,560 | `cebd60d19b81a379f6d0a0657a84578ae553d7bc32adac3c644316b71a32d4a0` |
| `s4_detectors` | `run_final_part1_k9_extended_c.py` | `scripts/run_final_part1_k9_extended_c.py` | 22,131 | `024098b651496918a3bd5b52af5abe07e31664c0353cd4fc1cc0693811d72bdf` |
| `s4_detectors` | `run_final_part1_m14_k4.py` | `scripts/run_final_part1_m14_k4.py` | 28,878 | `4146e04fc66d77b4ef615d3ef1a77986b020d35042c51c16cd6e9494f3fe59c8` |
| `s4_detectors` | `run_final_part1_mlp_union_part1.py` | `scripts/run_final_part1_mlp_union_part1.py` | 25,994 | `2d113b361f0019cef176e3d952078bbf7470852a970d0fad9d9af6a016171605` |
| `s4_detectors` | `run_final_part1_mlp_union_part2.py` | `scripts/run_final_part1_mlp_union_part2.py` | 25,483 | `0e3b7f48b56f4e9528b2e0dd14854980c54c10537b613ab9909a7574018bc70b` |
| `s4_detectors` | `run_final_part1_nested_cv.py` | `scripts/run_final_part1_nested_cv.py` | 70,862 | `ac5b57a941e00f4f2f9c5c969c350439430f888f0b82ec4b58863f63f293b102` |
| `s4_detectors` | `run_stage1_train_lens.py` | `scripts/run_stage1_train_lens.py` | 2,212 | `3c79b0e65db2fe6593d66c982a20c4b38d501b2add1ea4a77f7d615776d8ec0d` |
| `s4_detectors` | `run_stage1b_validate_lens.py` | `scripts/run_stage1b_validate_lens.py` | 2,449 | `bb9f5eeb5150190c9189418bb5b38351095d7c4f081c9193981dac27e47eff70` |
| `s4_detectors` | `run_stage3_train_classifier.py` | `scripts/run_stage3_train_classifier.py` | 3,572 | `31fb1364c75a2870f115579b28a800d0e9331a29cda812de9e6ad11945fbe6ae` |
| `s4_detectors` | `sequential_classifiers.py` | `src/classifier/sequential_classifiers.py` | 4,961 | `92334d24c9fc13d3d7062a05289a83a47ddcdde6b54dfdb0f4d43bb6997f6dd1` |
| `s4_detectors` | `shape_descriptors.py` | `src/features/shape_descriptors.py` | 10,509 | `87b7b8a36f715b4e58715a0a8b3fd79c94b328f5ce1d5051ab4125fba66bbf7c` |
| `s4_detectors` | `trajectory_classifier.py` | `src/classifier/trajectory_classifier.py` | 13,499 | `e2795e596ac67b9a9d39b7b166b8b7d29ee1df2eee8daba7dabd7c346bfcb1db` |
| `s4_detectors` | `trajectory_extractor.py` | `src/instrumentation/trajectory_extractor.py` | 13,198 | `dda193917bc1b60f744dbc0edf45371edf12f6c758cdbb15a56d1112c70c5fcc` |
| `s4_detectors` | `tuned_lens.py` | `src/instrumentation/tuned_lens.py` | 13,866 | `e9b8eb46170c19cdb7eff8073a8be0f3a3bb10541d855fb9875369d1fc78ef5b` |
| `s5_results` | `ablation_corrected.json` | `evaluation/results/ablation_corrected.json` | 1,294 | `78f57938b1ad6a4cea08993ba39f1882db51171006e2f9cd6bd3eac4974f40fd` |
| `s5_results` | `all_models_fold_and_rank_norm_metrics_v3.json` | `evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json` | 42,074 | `3dbb11937b5f3c0d4d57b75f55d27387f17e92c969e6ba078dd2ab0da9679468` |
| `s5_results` | `compute_all_models_fold_and_rank_norm_metrics_v3.py` | `scripts/compute_all_models_fold_and_rank_norm_metrics_v3.py` | 20,253 | `456ff000b70910ec5c66992f28e5dd1ff5fa7e4d7b7fada27a26b69fa0b4ad2e` |
| `s5_results` | `compute_diff_paired_ci.py` | `scripts/compute_diff_paired_ci.py` | 5,528 | `165f7e5e85e458f6f0afc7b648f96a5d670669b0627721637dc29564850d4374` |
| `s5_results` | `compute_pop_terciles_rank_norm_v3.py` | `scripts/compute_pop_terciles_rank_norm_v3.py` | 7,563 | `c851c754be8fb8692e5ba3a1e480d61431b3d2e220d8db92bddbad3c4883c94c` |
| `s5_results` | `diff_vs_raw_paired.json` | `evaluation/results/diff_vs_raw_paired.json` | 506 | `3d09b69e4ae862616fcbe3cac4f488aea9e5f0fc9a0f3d29b63046158e2b58a0` |
| `s5_results` | `final_protocol_report_v3.md` | `evaluation/results/final_protocol_report_v3.md` | 63,389 | `ce6b25497b191be263747615b695e9b3f44be8d88cdb73fdf9ff53872cc6fe93` |
| `s5_results` | `generate_final_protocol_report_v3.py` | `scripts/generate_final_protocol_report_v3.py` | 69,358 | `4ec0f69186a283341350f85a0140ba6a6956c3dc3ace3cc5661d44197ab94b26` |
| `s5_results` | `nested_cv_results_k5.json` | `evaluation/kaggle results/K5/nested_cv_results_k5.json` | 7,521 | `04395ec98ff832063346c50335960a96af5fb1dc1ba7ecd9546e6772a558b4b4` |
| `s5_results` | `nested_cv_results_k5b.json` | `evaluation/kaggle results/K5b/nested_cv_results_k5b.json` | 1,179 | `7ac7aa2217985bf5990d804f287d837d721518dc9d99fe8d21a0217e74207496` |
| `s5_results` | `nested_cv_results_k8.json` | `evaluation/results/nested_cv_results_k8.json` | 14,761 | `ee399b88ba2d14ddcd7ce446f0783523125ad4bb4055b628872ea59eb0e555b2` |
| `s5_results` | `nested_cv_results_k8_all_confounds.json` | `evaluation/kaggle results/K8/nested_cv_results_k8_all_confounds.json` | 3,125 | `12d21ff319a79581450f48aee438b05959369039709da420bc39e0c4c3061345` |
| `s5_results` | `nested_cv_results_k8_answer_confounds.json` | `evaluation/kaggle results/K8/nested_cv_results_k8_answer_confounds.json` | 3,114 | `ae7026e494f55735a150419bf7b3ef78262c73555048ad54116ad177aa4099c2` |
| `s5_results` | `nested_cv_results_k8_logistic_raw3.json` | `evaluation/kaggle results/K8/nested_cv_results_k8_logistic_raw3.json` | 3,115 | `196c94936cd0fd045314c6f2ef6fa8eadc326d5598c658f9d5ecad5545a63a50` |
| `s5_results` | `nested_cv_results_k8_question_confounds.json` | `evaluation/kaggle results/K8/nested_cv_results_k8_question_confounds.json` | 3,110 | `cd1d75642acdc74b5a546e3b1a15a6d5d7474088a2cebb5393534e57c3916cc0` |
| `s5_results` | `nested_cv_results_k9_all_confounds.json` | `evaluation/results/K9/nested_cv_results_k9_all_confounds.json` | 4,525 | `446710285ebd8f471905a79d77ca28e5e48ee7ae2c280c647a44457c1eba66a3` |
| `s5_results` | `part1_paired_comparisons_v3.json` | `evaluation/results/part1_paired_comparisons_v3.json` | 54,542 | `e51635b9f8031212daadabbc938e0f91b894121fc3307a35e3af870f73d1243b` |
| `s5_results` | `part3_selective_prediction_v3.json` | `evaluation/results/part3_selective_prediction_v3.json` | 35,019 | `b26b684b463f0682f105b76266c39292ded064add984655877458e75ab4ff468` |
| `s5_results` | `part4_answer_side_v3.json` | `evaluation/results/part4_answer_side_v3.json` | 16,860 | `7d99e5da53b799a4cc38a82e8126d92c8e6247795be928a0a0440315d009a616` |
| `s5_results` | `part4_audit_v3.json` | `evaluation/results/part4_audit_v3.json` | 2,910 | `664a3c3b660ab6becc25512f9b8826a43a3f5bb3089a4f6d4d8bd6b1b3550b97` |
| `s5_results` | `part4_label_noise_bounds_v3.json` | `evaluation/results/part4_label_noise_bounds_v3.json` | 10,632 | `e74c9c89a54d4c77c3d7e79f8b35250ae1999e4920d4e21d4209030ec0c37aae` |
| `s5_results` | `part5_knowledge_decomposition.json` | `evaluation/kaggle results/K3_analysis/K3_analysis/results/part5_knowledge_decomposition.json` | 2,416 | `ce99ddec36414c2510c9d9523c650d71dc9d468118dba2b25682e8a681492b43` |
| `s5_results` | `part6_importance.json` | `evaluation/kaggle results/K3_analysis/K3_analysis/results/part6_importance.json` | 5,125 | `a76c73128a9faeb26eb11d53554d433acbbba07edd31baf1bddbee7b2373a902` |
| `s5_results` | `pop_terciles_rank_norm_v3.json` | `evaluation/results/pop_terciles_rank_norm_v3.json` | 5,787 | `37400a6673dfe090b16aedd439160a309363c983794b633e62e39bf9ce12b171` |
| `s5_results` | `run_final_part1_paired_v3.py` | `scripts/run_final_part1_paired_v3.py` | 14,735 | `ec781b377e9f71c4c5e20aabf3323e26c1ee17c90bd0f84dfc3c348309c34880` |
| `s5_results` | `run_final_part3_selective_v3.py` | `scripts/run_final_part3_selective_v3.py` | 9,724 | `ff5bf82592cfe8475c1c7cea33e465ca9a111c939a5a01b322483c930ecd320d` |
| `s5_results` | `run_final_part4_v3.py` | `scripts/run_final_part4_v3.py` | 23,274 | `4e716901ec014adcc91b90af492083680e1c2a7ffd0c9864ba80042f9545b438` |
| `s5_results` | `run_final_part5_knowledge.py` | `scripts/run_final_part5_knowledge.py` | 19,717 | `7f4b033c597a14ce1495d325eb074ad2f0965f192c896d895d4d839f6ccbfc2c` |
| `s5_results` | `run_final_part6_importance.py` | `scripts/run_final_part6_importance.py` | 18,781 | `e0dfb13b3a051b4b36948daedd62d3b6e38fe7ac1e1a3f13cf29a4a477b873af` |
| `s6_causal` | `activation_patching.py` | `src/causal/activation_patching.py` | 67,965 | `a9654ad0309638f4b0086f957b567629d709b6e5730719ea1f6860bd32081270` |
| `s6_causal` | `analyse_attention_results.py` | `scripts/analyse_attention_results.py` | 6,663 | `2d8d196ef57c1eb1ad620c5ce1d364ea4aadcca6cf99bf1a08992e83c335f612` |
| `s6_causal` | `build_matched_pairs.py` | `src/dataset/build_matched_pairs.py` | 16,250 | `77dc558c7e0422eb6442fa56e053c70d941ab002e23d6e92ad438665d82a9385` |
| `s6_causal` | `causal_patching_FINAL_n400_single_layer.json` | `evaluation/results/causal_patching_FINAL_n400_single_layer.json` | 2,585,409 | `f865e7c3ad9de90b3116a0251e362ff34fd98a500cf9281b454f886a43e6be89` |
| `s6_causal` | `causal_patching_results_n120_s42_residual_stream.json` | `evaluation/results/causal_patching_results_n120_s42_residual_stream.json` | 789,545 | `59b2618815090e2b0c9f87316a35ec5d252d51d1c7551407dea1f4c6e2aaf066` |
| `s6_causal` | `causal_patching_results_n120_s42_window.json` | `evaluation/results/causal_patching_results_n120_s42_window.json` | 821,338 | `13bc9cf1f9efe81e98aeec02afedfdbeb7167249b0d1351fb9811c12d65088f3` |
| `s6_causal` | `causal_patching_results_n400_s7.json` | `evaluation/results/causal_patching_results_n400_s7.json` | 2,585,409 | `f865e7c3ad9de90b3116a0251e362ff34fd98a500cf9281b454f886a43e6be89` |
| `s6_causal` | `causal_patching_results_n400_s7_attention.json` | `evaluation/results/causal_patching_results_n400_s7_attention.json` | 2,638,072 | `bddf8cca8e8f2999a401109b8a882161cd09e0f6ba92413d86e1626aa304a577` |
| `s6_causal` | `run_stage4_causal_patching.py` | `scripts/run_stage4_causal_patching.py` | 16,984 | `5cdc62b5111585cf2f99cfc5653cea40ae557b3e9d7bc518f99d1daf912c06a4` |
| `s6_causal` | `stage4_causal_summary.md` | `evaluation/results/stage4_causal_summary.md` | 9,123 | `d50413d293d6d0aafccebae67582d2997f155cc6b514fdefbf6e7f4d16302984` |
| `s7_correction` | `run_stage6_gated_correction.py` | `scripts/run_stage6_gated_correction.py` | 35,586 | `1c77809fc884b80ee16cb821d8f42a98e87d656d9f25a3ec1f3247415ad30a47` |
| `s7_correction` | `stage6_followup_analysis.json` | `evaluation/results/stage6_followup_analysis.json` | 9,092 | `07772a8331b2a21d47d92903bded697234e3bef4c5f7967d460a9d19a172dd24` |
| `s7_correction` | `stage6_followup_analysis.md` | `evaluation/results/stage6_followup_analysis.md` | 12,666 | `82bf39dc73bff94b38fdc02dec5edc24002bc49c1186b0ac035f0f5173b1a47c` |
| `s7_correction` | `stage6_gated_correction.json` | `evaluation/results/stage6_gated_correction.json` | 1,812,809 | `ed361e45651d95ac9a63a791abf64624f119f85f9dd7d6dfe0bb4d03264ca3bb` |
| `s7_correction` | `stage6_gated_correction_report.md` | `evaluation/results/stage6_gated_correction_report.md` | 7,916 | `82aea3233eee941fa7746ebc9dfee9c728e8c4783c383cf448b4055ad3a390bf` |
| `s7_correction` | `stage6_gated_correction_summary.json` | `evaluation/results/stage6_gated_correction_summary.json` | 5,028 | `56834adfc24bac3b528abd75168462c1d381644c5e850c3505cbc47ab9e77554` |
| `s8_deployment` | `analyze_sciq_length_and_nll.py` | `rta_deployment_package/5_scripts_and_env/analyze_sciq_length_and_nll.py` | 8,547 | `c653ed20f56c7d4358c4a6e4c3469c7a32d715ac5441c4d8e1278052126032c2` |
| `s8_deployment` | `cost_vs_auroc_data_v1.json` | `rta_deployment_package/4_ood_and_figure/cost_vs_auroc_data_v1.json` | 3,800 | `159bdf5297fce3abbdbb6bcb663052d47acfd91f2ed6e33a22d6008a43596629` |
| `s8_deployment` | `cost_vs_auroc_data_v2.json` | `rta_deployment_package/4_ood_and_figure/cost_vs_auroc_data_v2.json` | 2,318 | `59e8affe38fdb035760bafd5318f95705ebea34e2fbcb413f6dded34e058a748` |
| `s8_deployment` | `cost_vs_auroc_data_v3.json` | `rta_deployment_package/4_ood_and_figure/cost_vs_auroc_data_v3.json` | 2,816 | `1cc168725159de2713ff43ae521fb21fd176687d36c9788a77fb45945106b24f` |
| `s8_deployment` | `cost_vs_auroc_data_v4.json` | `rta_deployment_package/4_ood_and_figure/cost_vs_auroc_data_v4.json` | 3,408 | `dc20f5240e2e54497280066e8c7cf8b763100669a73427251dbc2ce93de50970` |
| `s8_deployment` | `cost_vs_auroc_data_v5.json` | `rta_deployment_package/4_ood_and_figure/cost_vs_auroc_data_v5.json` | 3,822 | `be2a3e33677195c9f7a0ba879b5f9f62ddda85b230a1fa2c50460c79c68c7f90` |
| `s8_deployment` | `deploy_phi2_detector.py` | `rta_deployment_package/5_scripts_and_env/deploy_phi2_detector.py` | 15,502 | `93112347e4dc9d05c1dda3c691fdb02bb9700c295a69b0d56e28bfb847364dc2` |
| `s8_deployment` | `deployment_config.json` | `rta_deployment_package/1_correctness/deployment_config.json` | 844 | `72b0699dceecdaee2b2d4ffccba8ed7c799416847e3cea0dfa712d250b7d0387` |
| `s8_deployment` | `diff_generation_settings.py` | `rta_deployment_package/5_scripts_and_env/diff_generation_settings.py` | 8,891 | `2aba78043ddde6b967a3cc50b74fb0c6d99fdb911d74ee484d7cbcb5f002a3dd` |
| `s8_deployment` | `document_splits_hash.py` | `rta_deployment_package/5_scripts_and_env/document_splits_hash.py` | 5,217 | `d265b02179fd7c5b826419af6c8ef9b5cff390ff0509dcb069ab2cc76d8df7c0` |
| `s8_deployment` | `extended_alignment_check.json` | `rta_deployment_package/1_correctness/extended_alignment_check.json` | 44,278 | `91a97c7c9541bf500ef7a7083cba0fad64899784a60809c012d08e31d38585f7` |
| `s8_deployment` | `extended_alignment_check.py` | `rta_deployment_package/5_scripts_and_env/extended_alignment_check.py` | 28,444 | `0d3b68836509f49c3c841d9fa9cdfcd60df239b19f3fd5301c8640f81ecdac46` |
| `s8_deployment` | `feature_alignment_check.json` | `rta_deployment_package/1_correctness/feature_alignment_check.json` | 4,390 | `ae0ca14a26136455503049ce6a44ab32953eab39e6114131bb72ce1a1a7c0aa7` |
| `s8_deployment` | `fit_deployment_probe.py` | `rta_deployment_package/5_scripts_and_env/fit_deployment_probe.py` | 8,942 | `d9805053d566aa227e231615b055e065b34ff53a26a907b645dee4fccb8e7d9c` |
| `s8_deployment` | `generation_settings_diff.json` | `rta_deployment_package/1_correctness/generation_settings_diff.json` | 5,962 | `687184396ea996b223750c9258d70a2676080a4697cca10d9dc155e4c7922f08` |
| `s8_deployment` | `k7-sampling-baseline.log` | `rta_deployment_package/3_kaggle/K7_sampling/k7-sampling-baseline.log` | 22,936 | `7fd4850506536d3c7ee37b030cc705117ed8b52de3674a87df86a25246a6dbc5` |
| `s8_deployment` | `k7_checkpoint.json` | `rta_deployment_package/3_kaggle/K7_sampling/k7_checkpoint.json` | 499,947 | `872da892b3cd43b42f6e0dc0b66016882f9a8556fb897b7b289339875bd53e4b` |
| `s8_deployment` | `k7_local_measure.py` | `rta_deployment_package/5_scripts_and_env/k7_local_measure.py` | 5,370 | `37072577f71d7747cddd320e96fd33506602f9922e4cc63b2ca49a66d7a66137` |
| `s8_deployment` | `k7_results.json` | `rta_deployment_package/3_kaggle/K7_sampling/k7_results.json` | 510 | `0adba0da1d70c51c1ad14f4616576f3a29774b29fb6901d81031561511861402` |
| `s8_deployment` | `k7_rtx2050_latency.json` | `rta_deployment_package/4_ood_and_figure/k7_rtx2050_latency.json` | 1,941 | `3dfd64557d794d33c36db209372fd6b36b82d5e41514c8b91f5e53c4399f963a` |
| `s8_deployment` | `k7_runner.py` | `rta_deployment_package/3_kaggle/K7_sampling/k7_runner.py` | 8,439 | `ab3063d7d2673095143a1bf2fef804b0f8caa52e6599d2979084579d3b722621` |
| `s8_deployment` | `K7_sampling_baseline.ipynb` | `rta_deployment_package/3_kaggle/K7_sampling/K7_sampling_baseline.ipynb` | 17,691 | `816b72647e59ac12d46fd2688dd1f97a5a2068b0cfb00e720f2404e8b716fc43` |
| `s8_deployment` | `k7_sampling_baseline_results.json` | `rta_deployment_package/4_ood_and_figure/k7_sampling_baseline_results.json` | 650 | `a008fea2e7e3c42b4c5206e0d132ed68b2bff21884ecff88e7af6b9fdcc6ab1e` |
| `s8_deployment` | `k7_sensitivity.json` | `rta_deployment_package/3_kaggle/K7_sampling/k7_sensitivity.json` | 25,877 | `f6d60dec343251f4617f1e393b9b2e15826e43351f14d6419869d90388f6c56d` |
| `s8_deployment` | `k7_sensitivity.py` | `rta_deployment_package/5_scripts_and_env/k7_sensitivity.py` | 14,187 | `5519594371dafb8c2ce6f4d0bbb2668579e10372ebddea48b27d099a4b2c2487` |
| `s8_deployment` | `k7_smoke_results.json` | `rta_deployment_package/3_kaggle/K7_sampling/k7_smoke_results.json` | 492 | `3e595fd1f4cb47ab83efd1dbb30cdf05cab35ad96ce5339c710c71f816d7ac2f` |
| `s8_deployment` | `k7b-ood.log` | `rta_deployment_package/3_kaggle/K7b_ood/k7b-ood.log` | 22,270 | `85df01b8c611cc9a7e1a281f419467330cbbbf2e6763a493fc44dee18f013956` |
| `s8_deployment` | `k7b_ood_runner.py` | `rta_deployment_package/3_kaggle/K7b_ood/k7b_ood_runner.py` | 9,599 | `678bc1cca082dc9a30ee6bb6206a980b0e84363febcc8ff76bcc1789b2047115` |
| `s8_deployment` | `K7b_ood_sciq.ipynb` | `rta_deployment_package/3_kaggle/K7b_ood/K7b_ood_sciq.ipynb` | 19,171 | `5bf901c341b0a431e5bfc58ff617e43f095caa7e9ae2521b57af75917bf29907` |
| `s8_deployment` | `latency_controlled_v4.csv` | `rta_deployment_package/2_latency/latency_controlled_v4.csv` | 45,237 | `47e80ad18b91033686ad549b6775fac6a9257c9167c553d0218592c8fd30e6ca` |
| `s8_deployment` | `latency_summary_controlled_v4.json` | `rta_deployment_package/2_latency/latency_summary_controlled_v4.json` | 4,763 | `bad57193b872b5051ffa00de26e2b6b4a327791bc667a9e5ad9c725ca844cd63` |
| `s8_deployment` | `latency_summary_v1.json` | `rta_deployment_package/2_latency/latency_summary_v1.json` | 1,348 | `1a4d44114702ddf803afcacd18c3fd6db17d7f61e64a6d7dbe5aca93bbd2ad19` |
| `s8_deployment` | `latency_summary_v2_12tok.json` | `rta_deployment_package/2_latency/latency_summary_v2_12tok.json` | 1,368 | `9b80ad26e88d68196173b7104d05c137bc8e2bb57ac5c8279c9ef4c20389aed6` |
| `s8_deployment` | `latency_summary_v3_12tok_cap8.json` | `rta_deployment_package/2_latency/latency_summary_v3_12tok_cap8.json` | 1,387 | `be53bc1e057d1b62694a64840571828ef41e9b13d6b75568289210f74869eb65` |
| `s8_deployment` | `latency_v1.csv` | `rta_deployment_package/2_latency/latency_v1.csv` | 23,857 | `465e01e88b957654db4981750ff2d953a43a5238eaab32ad3f526111ea513298` |
| `s8_deployment` | `latency_v2_12tok.csv` | `rta_deployment_package/2_latency/latency_v2_12tok.csv` | 23,881 | `bbffcb64080bfbde5540033df7ab9c67df82c89a1874806ca2f36013f3d97930` |
| `s8_deployment` | `latency_v3_12tok_cap8.csv` | `rta_deployment_package/2_latency/latency_v3_12tok_cap8.csv` | 23,570 | `90abc27040fbe7cc0e2a8a3b6e2097caf6f05df1b893dd3a1fc0a67e443a3ea7` |
| `s8_deployment` | `MANIFEST.md` | `rta_deployment_package/MANIFEST.md` | 23,525 | `63bf69892544dc2186456311e49b4bbf22f6e612ff1013ee5e7dd6f3971d3405` |
| `s8_deployment` | `measure_latency.py` | `rta_deployment_package/5_scripts_and_env/measure_latency.py` | 11,182 | `05c167bc44ac498c9960011489aae9a887c3e7894d302cc63d9ced6e3f2479c3` |
| `s8_deployment` | `measure_latency_controlled.py` | `rta_deployment_package/5_scripts_and_env/measure_latency_controlled.py` | 16,328 | `3cff2429320d9e2e8512683263d9b8d1c7cb0109d80e84e4001ffcd3c811532f` |
| `s8_deployment` | `ood_eval.py` | `rta_deployment_package/5_scripts_and_env/ood_eval.py` | 10,188 | `cd342c2e6b469d5ffad38675a515555d32544d0540ad4126e676c786b5aa7ed5` |
| `s8_deployment` | `ood_sciq_12tok_cap8_posfixed.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json` | 1,122 | `04aca06cf72f504e4fadada91e15bc14e739ced4c9d914ff96fbb2dedf425347` |
| `s8_deployment` | `ood_sciq_baselines.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_baselines.json` | 3,077 | `456daf7e4b4fda92e4417e0db65944ef8800330719441925fb5bdafa75ad0376` |
| `s8_deployment` | `ood_sciq_baselines.py` | `rta_deployment_package/5_scripts_and_env/ood_sciq_baselines.py` | 17,387 | `5d829137621389e8ce118f791caf69760a6324f7eff1562e9025b4053d8ca2a4` |
| `s8_deployment` | `ood_sciq_baselines_12tok.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_baselines_12tok.json` | 3,100 | `8f3eab25db854f8a53665d6b70928c252847b5d4366ebd2bb03da02521714fe7` |
| `s8_deployment` | `ood_sciq_baselines_smoke.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_baselines_smoke.json` | 3,039 | `5df6d95d0f3eb01ec75963b5e0085e39b646f93b825d3ed76cd1eef5993159f9` |
| `s8_deployment` | `ood_sciq_smoke.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_smoke.json` | 1,002 | `aa4fb040dfdb64d1d3972e6d4200647c15b30a481d4097b85545a1b5798e6e11` |
| `s8_deployment` | `ood_sciq_v1.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_v1.json` | 1,076 | `055431e0adf67fc0bfdd5cc3f2f49a26d1bae3687b96f1ef40bc1cab5f9e6e4f` |
| `s8_deployment` | `ood_sciq_v2.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_v2.json` | 1,102 | `b3ed2fb80c3c374a1932edaf7f919342237c30b988c82654fb62a652021b7b80` |
| `s8_deployment` | `ood_sciq_v3_12tok_cap8.json` | `rta_deployment_package/4_ood_and_figure/ood_sciq_v3_12tok_cap8.json` | 1,120 | `9e9209add78c019a0bd6330b5b2eab0ffc5b02e2784a81dbb53926ff72e999ff` |
| `s8_deployment` | `PACKAGE_CHECK.md` | `rta_deployment_package/PACKAGE_CHECK.md` | 11,569 | `225997bddadeaa3207f9bfc3f7ed6472e1a2236e189028c0a03bb10fdd1886d7` |
| `s8_deployment` | `paired_auroc_diffs.json` | `rta_deployment_package/1_correctness/paired_auroc_diffs.json` | 5,934 | `a2705ec2d425db8a5ebf2e7c02e0759c92a2849caf3d74e94addc682f908e28b` |
| `s8_deployment` | `paired_auroc_diffs.py` | `rta_deployment_package/5_scripts_and_env/paired_auroc_diffs.py` | 7,562 | `c6bc87fff3ab752a1e19f61e616b96d8204017ec11a1d094dbe6a7401a6eaee6` |
| `s8_deployment` | `pip_freeze_filtered.txt` | `rta_deployment_package/5_scripts_and_env/pip_freeze_filtered.txt` | 169 | `c679e9a4dfcd92f508d9f24153c7a57f78330fda00d1e8c96ba4859d4674a587` |
| `s8_deployment` | `pip_freeze_full.txt` | `rta_deployment_package/5_scripts_and_env/pip_freeze_full.txt` | 3,457 | `2eaddb24fa5f9f3617b5524d99c7e179bffd52938b0c58dd35882223f7ad42c8` |
| `s8_deployment` | `plot_cost_vs_auroc.py` | `rta_deployment_package/5_scripts_and_env/plot_cost_vs_auroc.py` | 17,939 | `b9f3ca80e0b3511f106188f89a129034c290ebdef7399dd87cf6970212e5ac3a` |
| `s8_deployment` | `plot_cost_vs_auroc_v2.py` | `rta_deployment_package/5_scripts_and_env/plot_cost_vs_auroc_v2.py` | 14,075 | `e9bbe42d95acbe5c830b670afd325334d3c59767764adf4b523df260f765f4f9` |
| `s8_deployment` | `plot_cost_vs_auroc_v3.py` | `rta_deployment_package/5_scripts_and_env/plot_cost_vs_auroc_v3.py` | 11,634 | `04fc7bed0b6f92718e6242032ba5fece0315fbf09e2dfb0a106e83e3b6f4ce9e` |
| `s8_deployment` | `plot_cost_vs_auroc_v4.py` | `rta_deployment_package/5_scripts_and_env/plot_cost_vs_auroc_v4.py` | 13,312 | `1d8ea6c29a6e7939f97d54aa9607a17872e8c8e9a78efe623b1965e5745e5d91` |
| `s8_deployment` | `plot_cost_vs_auroc_v5.py` | `rta_deployment_package/5_scripts_and_env/plot_cost_vs_auroc_v5.py` | 11,874 | `93045f5198f77f5190c623fe7ad4d7f2206bcf128424d329a95c909e7ca4e582` |
| `s8_deployment` | `position_offset_diagnostic.json` | `rta_deployment_package/1_correctness/position_offset_diagnostic.json` | 35,243 | `65dfd00b476516e9ce51b613d4f9ee8838faddd224435bfde91baeff6efa7b91` |
| `s8_deployment` | `position_offset_diagnostic.py` | `rta_deployment_package/5_scripts_and_env/position_offset_diagnostic.py` | 12,006 | `fce637313881391061b15351eb2523e1007dbe06328dc38543abbd256d116ec1` |
| `s8_deployment` | `recompute_variantb.py` | `rta_deployment_package/5_scripts_and_env/recompute_variantb.py` | 9,208 | `3fef2ca5405dd76a65c21e43d088afe995aef8bd4762b76159a8c7e64d9dbae4` |
| `s8_deployment` | `reproduce_auroc.py` | `rta_deployment_package/5_scripts_and_env/reproduce_auroc.py` | 16,007 | `1c14cacf5d69359ea5faafd998192a542cfd975aebeb1cab0547d9cce4787415` |
| `s8_deployment` | `reproduce_auroc_12tok_cap8_checkpoint.json` | `rta_deployment_package/1_correctness/reproduce_auroc_12tok_cap8_checkpoint.json` | 320,271 | `24ac4d94fab7b8f75f6a0725127ac5fd57e1c497ba1d7ede513d9fd7ddca1b83` |
| `s8_deployment` | `reproduce_auroc_12tok_cap8_posfixed.json` | `rta_deployment_package/1_correctness/reproduce_auroc_12tok_cap8_posfixed.json` | 2,071 | `71f48b864788b2fdf760968390132413d68d46597dad9e080a2c4099af812958` |
| `s8_deployment` | `reproduce_auroc_12tok_cap8_posfixed_checkpoint.json` | `rta_deployment_package/1_correctness/reproduce_auroc_12tok_cap8_posfixed_checkpoint.json` | 320,417 | `93baeb258dffd1e36eccfb47d431548ebeeec86219d1e432ab28cb56f918ac00` |
| `s8_deployment` | `reproduce_auroc_12tok_checkpoint.json` | `rta_deployment_package/1_correctness/reproduce_auroc_12tok_checkpoint.json` | 319,656 | `dd2823abd60a491453aee9d03fa85b4460ace14f88b70615b925daf6b023bb74` |
| `s8_deployment` | `reproduce_auroc_checkpoint.json` | `rta_deployment_package/1_correctness/reproduce_auroc_checkpoint.json` | 372,244 | `4409151aca97858d075fb2c466bf5f0e6a59faa5706a152f8fefcc2a69def639` |
| `s8_deployment` | `reproduce_auroc_v1.json` | `rta_deployment_package/1_correctness/reproduce_auroc_v1.json` | 804 | `c883a0b3c6c7cdec3064fe579026a71eddb26b7d8a4019123eb156f039745782` |
| `s8_deployment` | `reproduce_auroc_v2.json` | `rta_deployment_package/1_correctness/reproduce_auroc_v2.json` | 2,608 | `5430011d57e2427014aea46a3cb9d7b992f9f12c1fcfe99b0e13c120a5dd51a9` |
| `s8_deployment` | `reproduce_auroc_v3.json` | `rta_deployment_package/1_correctness/reproduce_auroc_v3.json` | 1,064 | `b634c6c4a33c2ef17c452ecd480413ca034e726b61e462e2419973cda6b1b087` |
| `s8_deployment` | `reproduce_auroc_v4_12tok_cap8.json` | `rta_deployment_package/1_correctness/reproduce_auroc_v4_12tok_cap8.json` | 2,064 | `1ed2dac08809d97c2497e5e87a7711628e8e54fecaf53c548ac6904260f3301e` |
| `s8_deployment` | `sciq_length_and_nll_12tok.json` | `rta_deployment_package/4_ood_and_figure/sciq_length_and_nll_12tok.json` | 3,045 | `878c1e54d011471ab5f3324ec44f631508ac6220778031749fcfc08862532479` |
| `s8_deployment` | `sciq_length_and_nll_8tok.json` | `rta_deployment_package/4_ood_and_figure/sciq_length_and_nll_8tok.json` | 3,045 | `b6ef959aea4583200fd13386441dc5f265a7cbd95d563b426963d71199073a17` |
| `s8_deployment` | `sciq_ood_checkpoint.json` | `evaluation/kaggle results/K7b_ood/sciq_ood_checkpoint.json` | 252,061 | `bba1a0014b30cc8e973a8ce71f745668497c2da5c2128f77669f3298d4481652` |
| `s8_deployment` | `sciq_ood_kaggle.json` | `rta_deployment_package/4_ood_and_figure/sciq_ood_kaggle.json` | 905 | `2bd97a2391c75e6932eb4520c4125d8a11cc434eb4e520c6485f5cfa50ff924f` |
| `s8_deployment` | `sciq_ood_results.json` | `rta_deployment_package/3_kaggle/K7b_ood/sciq_ood_results.json` | 905 | `2bd97a2391c75e6932eb4520c4125d8a11cc434eb4e520c6485f5cfa50ff924f` |
| `s8_deployment` | `sciq_ood_smoke_results.json` | `rta_deployment_package/3_kaggle/K7b_ood/sciq_ood_smoke_results.json` | 879 | `00c0f36429e695d9509857f87b17426fa15ea04a5d9cf70cfbecce0b7ac8aeb8` |
| `s8_deployment` | `splits_hash_documentation.json` | `rta_deployment_package/1_correctness/splits_hash_documentation.json` | 1,410 | `52805c55c2329844c0a0fd1cd31a0834bbe84790b4a2c569d1f1a1edaf1e5805` |
| `s8_deployment` | `system_environment_v2.json` | `rta_deployment_package/5_scripts_and_env/system_environment_v2.json` | 342 | `332da8bbdefb5013ab552657bf630b655774bbb5dce54c7a745ce4b4f1d21d2b` |
