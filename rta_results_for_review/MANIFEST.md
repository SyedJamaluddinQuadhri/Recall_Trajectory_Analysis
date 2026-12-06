# Manifest of Review Artifacts (MANIFEST.md)

**Package:** `rta_results_for_review.zip`  
**Total Files:** 32  

| File Path | File Size | SHA-256 Checksum | Description |
|---|---|---|---|
| `PACKAGE_CHECK.md` | 11,939 bytes (11.7 KB) | `a2561607e07ed80c1b43b9e2d7b271842e4f6090ca722aeb068e6a27d21aba78` | Comprehensive review verification checklist covering settings, completeness, K1, M14, environment, integrity, warnings, and label audit sheet facts |
| `answer_token_counts.json` | 191,781 bytes (187.3 KB) | `20d7eb051227acfd296c70b89a4f47976929386c4ea31ccf644665f964cd2b6b` | Precomputed token counts for model answers under the Phi-2 tokenizer |
| `data_audit_results.json` | 6,343 bytes (6.2 KB) | `e471eb667440f042fbe937f375a70ebea4efa85e61e84f205824af258a2743ba` | Quantitative data audit report results: entity overlap, confound baselines, and label noise statistics |
| `final_protocol_log.json` | 196,670 bytes (192.1 KB) | `19a9d76ea913972b512867722b03665ace71aa87cd43d602ec1b7f937c9134c5` | Complete JSON-lines execution log: 864 logged trials across inner configs, outer folds, and heldout evaluations |
| `final_protocol_report.md` | 18,749 bytes (18.3 KB) | `23e2d0785e06a14b3fc3a83fab9123bcf4c2d249e14df097cccf39ba32a6c035` | Comprehensive final evaluation report with nested CV metrics, selective prediction, confound checks, and bootstrap CIs |
| `group_ids.json` | 65,062 bytes (63.5 KB) | `302de16812394e11e51ec5ca7647179209fa1696a40c03f228287fd1b725f608` | Connected-component entity/near-duplicate group assignments (5,716 unique groups across 6,000 examples) |
| `heldout_metrics.json` | 24,036 bytes (23.5 KB) | `36d3224e5d965ebd7a9e163d98b8b8c343b80ce21a59b3051be89a51f52abbd0` | Final held-out test split evaluation metrics for models M1-M15 with group-bootstrap CIs (B=2000) |
| `heldout_predictions.json` | 1,154,669 bytes (1127.6 KB) | `cf2f76d90e909e2fd9f9976861609a2270b89b7ca9dab5049767ce0f0776ab1b` | Held-out test set probability predictions (N=1,185) across all 15 evaluated models |
| `hidden_probe_layer_aurocs.csv` | 112 bytes (0.1 KB) | `e4c373f3c94d841f9317816a5c7644e1baa385e0a96beaac0c5f5ad02a2ddf8b` | Per-layer AUROC linear probe evaluation across layers 3, 7, 11, 15, 19, 23, 27, 31 (singular alias) |
| `hidden_probe_layers_aurocs.csv` | 112 bytes (0.1 KB) | `e4c373f3c94d841f9317816a5c7644e1baa385e0a96beaac0c5f5ad02a2ddf8b` | Per-layer AUROC linear probe evaluation across layers 3, 7, 11, 15, 19, 23, 27, 31 (original filename) |
| `k1-hidden-states.log` | 43,102 bytes (42.1 KB) | `0e7b434ea69452c120253453d8a41120fa0809ff8803b1547f2ba687dc5de637` | Kaggle run log for Notebook K1 (GPU T4 hidden-state extraction) |
| `k1_checkpoint.json` | 28 bytes (0.0 KB) | `b45658715a87cc385dc51381ca1bc096ec2900784aefdf4c56376afe9fb643c7` | K1 hidden-state extraction checkpoint (last_completed_idx: 5999) |
| `k1_index.json` | 408,780 bytes (399.2 KB) | `d3ac2216b09f7d6a9da1b21c515c8994b416fbbcd8de2ccc741a6eaa0b489408` | K1 hidden-state extraction index mapping for all 6,000 QA examples |
| `k1_run_log.json` | 221 bytes (0.2 KB) | `eb00a2e179c103dbd0483b4157c2605e2203f0517e07cb5101d16df29eb48fc1` | K1 execution summary log: 6,000 examples, 8 layers, 0 errors, 409s duration, 0.492 GB total |
| `k2a-nested-cv.log` | 18,565 bytes (18.1 KB) | `30a706fd35b8ecedeae2850b8a811f9481400249b88883df3f24d11b5df3b2d2` | Kaggle run log for Notebook K2a (CPU nested CV for M1 and M2) |
| `k2b-nested-cv.log` | 47,156 bytes (46.1 KB) | `9eb5626436587238f4cba56ef0e81eec5c67e24a69dba69a56ca2dcfa4b96971` | Kaggle run log for Notebook K2b (CPU nested CV for M7, M11, M12, M3-M6, M8-M10) |
| `k3-analysis.log` | 67,601 bytes (66.0 KB) | `b7ae68b1d771b68c1334513dbb169c56649602cee18a1bafbdac2f502e410c86` | Kaggle run log for Notebook K3 (CPU probes M13-M15, Parts 3-6, and report assembly) |
| `label_audit_sheet.csv` | 32,265 bytes (31.5 KB) | `0fa3d90b3fb2824d09fc446ef208c940dbe4a969efac6a10ee46079b602f73f8` | Completed human label audit sheet: 100 sampled examples with human_label and notes columns filled in |
| `lenient_flagged_ids.json` | 1,346 bytes (1.3 KB) | `b84ed226e5359eb21f331747a6f19e12b9b96a2f8bae5966d38b410f92b8779e` | List of 113 example IDs flagged by the multi-criteria lenient matcher |
| `nested_cv_metrics_dev.json` | 24,911 bytes (24.3 KB) | `f121663b55bba21bb71c850c6842fdd99aa1d7c677a77175d94faab52d29f5a0` | Development set nested cross-validation out-of-fold metrics for models M1-M15 with paired bootstrap CIs |
| `nested_cv_oof_predictions.json` | 5,978,401 bytes (5838.3 KB) | `82348335aa6fde17913bedc76f0f076d7eb6abb2e76e32255d1e8ee8f3fff9b7` | Out-of-fold probability predictions on dev set (N=4,815) across all 15 evaluated models |
| `nested_cv_results_baselines.json` | 11,206 bytes (10.9 KB) | `c0194be10b4fc4fabd97399ba0ed9274c37d093abe4892d142f25ab569c1f325` | Intermediate nested CV metrics for baseline and confound models (M3-M6, M8-M10) |
| `nested_cv_results_m13_m15.json` | 4,859 bytes (4.7 KB) | `645cb2f2a670f3ea4fa2ed0d0f29e711625c206aaf7a931df3fc1488d8eeac33` | Intermediate nested CV metrics for hidden probe models (M13, M14, M15) |
| `nested_cv_results_m1_m2_m7_m11_m12.json` | 8,032 bytes (7.8 KB) | `31468594f4ca5676eef22c9489701be0b3f56c29ecf5fe45bd03b0704eb9cc59` | Intermediate nested CV metrics for primary MLP models (M1, M2, M7, M11, M12) |
| `nested_sv_results_baselines.json` | 11,606 bytes (11.3 KB) | `3b960be12c08206975a9e019541f37124d93cd47568ec6bca586d3b76da0140e` | Intermediate nested CV baseline evaluation results |
| `part3_checkpoint.json` | 18 bytes (0.0 KB) | `79177645c99c48c3852c42c6319bb522a84c2733a3a8ab173288a0f64ae145ec` | Part 3 execution checkpoint file |
| `part3_selective_prediction.json` | 123,385 bytes (120.5 KB) | `e6ed98f1a3bed0006af89a6d0cef08f0a87e7ceb8be5ec0703afd69f2b8a50e5` | Part 3 selective prediction results: risk-coverage curves, AURC, and accuracy at 10-90% coverage |
| `part4_answer_side.json` | 2,273 bytes (2.2 KB) | `d8c65d6de2c4d265fd69579fdbc4cc8d3a11f3b4c2744b100cf56f7813609ed7` | Part 4 answer-side confound analysis: token-cap truncation, length correlations, and lenient-label sensitivity |
| `part5_knowledge_decomposition.json` | 2,416 bytes (2.4 KB) | `ce99ddec36414c2510c9d9523c650d71dc9d468118dba2b25682e8a681492b43` | Part 5 knowledge vs answer-correctness decomposition: between vs within-example AUROC and paired gate margin |
| `part6_importance.json` | 5,125 bytes (5.0 KB) | `a76c73128a9faeb26eb11d53554d433acbbba07edd31baf1bddbee7b2373a902` | Part 6 feature importance analysis: layer block permutation, signal type drops, ablations, and sequence difference test |
| `splits.json` | 435,097 bytes (424.9 KB) | `4aedd897091bbf32a794a60be11372c19b9b70f69479aa5fdb28ba255341ee8e` | Fixed group-disjoint splits: 4,815 dev (5 outer folds) and 1,185 held-out test examples (internal SHA-256: 3302f2f5...) |
| `MANIFEST.md` | *(Computed on build)* | *(Self-referential)* | Complete inventory table of all included review artifacts with sizes, SHA-256 checksums, and descriptions |
