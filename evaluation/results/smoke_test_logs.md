# End-to-End Real Package Smoke Test Logs

```text

======================================================================
[COMMAND] Step 1: Running K2a — Model M1 alone (rta_6feat)
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part1_nested_cv.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2a_work --models M1 --n-jobs 4
======================================================================
[STDERR]
[18:17:43] INFO rta.utils — Environment configured for RTX 2050
[18:17:44] INFO final_part1 - Quick grid enabled: 2 configs, 1 seed, B=100
[18:17:44] INFO final_part1 - === run_final_part1_nested_cv.py ===
[18:17:44] INFO final_part1 - KAGGLE_MODE=False, DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2a_work, HS_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2a_work\hidden_states, N_JOBS=4
[18:17:44] INFO final_part1 - Loading data...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:17:46] INFO final_part1 - Loaded 6000 trajectories, 6000 QA examples
[18:17:46] INFO final_part1 - Extracting RTA 6-feature descriptors...
[18:17:47] INFO final_part1 - Building 128-feature matrix...
[18:17:47] INFO final_part1 - Building raw confabulation score baselines (-max_prob, +mean_entropy, -mean_logprob)...
[18:17:47] INFO final_part1 - Building question-confound features...
[18:17:47] INFO final_part1 - Building answer-confound features...
[18:17:47] WARNING final_part1 - Hidden states not found at C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2a_work\hidden_states - skipping M13-M15
[18:17:47] INFO final_part1 - PopQA popularity tercile bounds (dev): [ 230.868 1377.244]
[18:17:47] INFO final_part1 - Filtered models to run: ['rta_6feat']
[18:17:47] INFO final_part1 - 
============================================================
[18:17:47] INFO final_part1 - Training MLP model: rta_6feat (features: (6000, 6))
[18:17:51] INFO final_part1 -   [rta_6feat] Dispatching 10 inner config tasks across 4 workers...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:20:10] INFO final_part1 -   [rta_6feat] fold 0: best config {'width': 16, 'lr': 0.001, 'pos_weight_scale': 1.0, 'config_hash': '64879c0d'} (inner AUROC=0.6926)
[18:20:10] INFO final_part1 -   [rta_6feat] fold 1: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.7103)
[18:20:10] INFO final_part1 -   [rta_6feat] fold 2: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.7111)
[18:20:10] INFO final_part1 -   [rta_6feat] fold 3: best config {'width': 16, 'lr': 0.001, 'pos_weight_scale': 1.0, 'config_hash': '64879c0d'} (inner AUROC=0.6995)
[18:20:10] INFO final_part1 -   [rta_6feat] fold 4: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.7175)
[18:20:10] INFO final_part1 -   [rta_6feat] Training final outer folds across 1 seeds...
[18:21:08] INFO final_part1 -   [rta_6feat] Held-out config selected (highest mean inner AUROC=0.7055 across 5 outer folds): {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0}
[18:21:36] INFO final_part1 -   rta_6feat done in 229s - Dev AUROC=0.7059, Held-Out AUROC=0.6934
[18:21:36] INFO final_part1 - 
======================================================================
[18:21:36] INFO final_part1 - Model                             Dev AUROC   Held-Out AUROC               Dev CI
[18:21:36] INFO final_part1 - ----------------------------------------------------------------------
[18:21:36] INFO final_part1 -   rta_6feat                          0.7059           0.6934      [0.6880,0.7231]
[18:21:36] INFO final_part1 - ======================================================================
[18:21:36] INFO final_part1 - 
Total runtime: 0.06 hours


======================================================================
[COMMAND] Step 2: Running K2b — Models M7 (final_layer_only) + M3 (raw_max_prob)
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part1_nested_cv.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work --models M7,M3 --n-jobs 4
======================================================================
[STDERR]
[18:21:41] INFO rta.utils — Environment configured for RTX 2050
[18:21:43] INFO final_part1 - Quick grid enabled: 2 configs, 1 seed, B=100
[18:21:43] INFO final_part1 - === run_final_part1_nested_cv.py ===
[18:21:43] INFO final_part1 - KAGGLE_MODE=False, DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work, HS_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work\hidden_states, N_JOBS=4
[18:21:43] INFO final_part1 - Loading data...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:21:45] INFO final_part1 - Loaded 6000 trajectories, 6000 QA examples
[18:21:45] INFO final_part1 - Extracting RTA 6-feature descriptors...
[18:21:45] INFO final_part1 - Building 128-feature matrix...
[18:21:45] INFO final_part1 - Building raw confabulation score baselines (-max_prob, +mean_entropy, -mean_logprob)...
[18:21:45] INFO final_part1 - Building question-confound features...
[18:21:45] INFO final_part1 - Building answer-confound features...
[18:21:45] WARNING final_part1 - Hidden states not found at C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work\hidden_states - skipping M13-M15
[18:21:45] INFO final_part1 - PopQA popularity tercile bounds (dev): [ 230.868 1377.244]
[18:21:45] INFO final_part1 - Filtered models to run: ['final_layer_only', 'raw_max_prob']
[18:21:45] INFO final_part1 - Loaded existing OOF predictions for: ['rta_6feat']
[18:21:45] INFO final_part1 - Loaded existing dev metrics for: ['rta_6feat']
[18:21:45] INFO final_part1 - Loaded existing heldout predictions for: ['rta_6feat']
[18:21:45] INFO final_part1 - Loaded existing heldout metrics for: ['rta_6feat']
[18:21:45] INFO final_part1 - 
============================================================
[18:21:45] INFO final_part1 - Processing Raw Score baseline: raw_max_prob
[18:22:18] INFO final_part1 -   raw_max_prob done - Dev AUROC=0.6112, Held-Out AUROC=0.6250
[18:22:18] INFO final_part1 - 
============================================================
[18:22:18] INFO final_part1 - Training MLP model: final_layer_only (features: (6000, 4))
[18:22:25] INFO final_part1 -   [final_layer_only] Dispatching 10 inner config tasks across 4 workers...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:28:03] INFO final_part1 -   [final_layer_only] fold 0: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.6595)
[18:28:03] INFO final_part1 -   [final_layer_only] fold 1: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.6671)
[18:28:03] INFO final_part1 -   [final_layer_only] fold 2: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.6559)
[18:28:03] INFO final_part1 -   [final_layer_only] fold 3: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.6631)
[18:28:03] INFO final_part1 -   [final_layer_only] fold 4: best config {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0, 'config_hash': '349e39d7'} (inner AUROC=0.6754)
[18:28:03] INFO final_part1 -   [final_layer_only] Training final outer folds across 1 seeds...
[18:28:51] INFO final_part1 -   [final_layer_only] Held-out config selected (highest mean inner AUROC=0.6642 across 5 outer folds): {'width': 16, 'lr': 0.003, 'pos_weight_scale': 1.0}
[18:29:18] INFO final_part1 -   final_layer_only done in 421s - Dev AUROC=0.6711, Held-Out AUROC=0.6731
[18:29:19] INFO final_part1 - 
======================================================================
[18:29:19] INFO final_part1 - Model                             Dev AUROC   Held-Out AUROC               Dev CI
[18:29:19] INFO final_part1 - ----------------------------------------------------------------------
[18:29:19] INFO final_part1 -   final_layer_only                   0.6711           0.6731      [0.6517,0.6895]
[18:29:19] INFO final_part1 -   raw_max_prob                       0.6112           0.6250      [0.5925,0.6303]
[18:29:19] INFO final_part1 -   rta_6feat                          0.7059           0.6934      [0.6880,0.7231]
[18:29:19] INFO final_part1 - ======================================================================
[18:29:19] INFO final_part1 - 
Total runtime: 0.13 hours


======================================================================
[COMMAND] Step 3: Testing Resume Logic — Re-running M1, M7, M3
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part1_nested_cv.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work --models M1,M7,M3 --n-jobs 4
======================================================================
[STDERR]
[18:29:25] INFO rta.utils — Environment configured for RTX 2050
[18:29:26] INFO final_part1 - Quick grid enabled: 2 configs, 1 seed, B=100
[18:29:26] INFO final_part1 - === run_final_part1_nested_cv.py ===
[18:29:26] INFO final_part1 - KAGGLE_MODE=False, DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work, HS_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work\hidden_states, N_JOBS=4
[18:29:26] INFO final_part1 - Loading data...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:29:28] INFO final_part1 - Loaded 6000 trajectories, 6000 QA examples
[18:29:28] INFO final_part1 - Extracting RTA 6-feature descriptors...
[18:29:29] INFO final_part1 - Building 128-feature matrix...
[18:29:29] INFO final_part1 - Building raw confabulation score baselines (-max_prob, +mean_entropy, -mean_logprob)...
[18:29:29] INFO final_part1 - Building question-confound features...
[18:29:29] INFO final_part1 - Building answer-confound features...
[18:29:29] WARNING final_part1 - Hidden states not found at C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k2b_work\hidden_states - skipping M13-M15
[18:29:29] INFO final_part1 - PopQA popularity tercile bounds (dev): [ 230.868 1377.244]
[18:29:29] INFO final_part1 - Filtered models to run: ['final_layer_only', 'raw_max_prob', 'rta_6feat']
[18:29:29] INFO final_part1 - Loaded existing OOF predictions for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:29:29] INFO final_part1 - Loaded existing dev metrics for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:29:29] INFO final_part1 - Loaded existing heldout predictions for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:29:29] INFO final_part1 - Loaded existing heldout metrics for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:29:29] INFO final_part1 - Model raw_max_prob already completed - skipping.
[18:29:29] INFO final_part1 - Model rta_6feat already completed - skipping.
[18:29:29] INFO final_part1 - Model final_layer_only already completed - skipping.
[18:29:29] INFO final_part1 - 
======================================================================
[18:29:29] INFO final_part1 - Model                             Dev AUROC   Held-Out AUROC               Dev CI
[18:29:29] INFO final_part1 - ----------------------------------------------------------------------
[18:29:29] INFO final_part1 -   final_layer_only                   0.6711           0.6731      [0.6517,0.6895]
[18:29:29] INFO final_part1 -   raw_max_prob                       0.6112           0.6250      [0.5925,0.6303]
[18:29:29] INFO final_part1 -   rta_6feat                          0.7059           0.6934      [0.6880,0.7231]
[18:29:29] INFO final_part1 - ======================================================================
[18:29:29] INFO final_part1 - 
Total runtime: 0.00 hours


======================================================================
[COMMAND] Step 4: Running K3 Hidden-State Probes — M13, M14, M15 (K1 layout)
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part1_nested_cv.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work --hidden-states-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k1\hidden_states --models M13,M14,M15 --n-jobs 4
======================================================================

[M14 TIMING] One-fold: 2.5s -> Estimated total: 0.00h


[STDERR]
[18:29:33] INFO rta.utils — Environment configured for RTX 2050
[18:29:34] INFO final_part1 - Quick grid enabled: 2 configs, 1 seed, B=100
[18:29:34] INFO final_part1 - === run_final_part1_nested_cv.py ===
[18:29:34] INFO final_part1 - KAGGLE_MODE=False, DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work, HS_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k1\hidden_states, N_JOBS=4
[18:29:34] INFO final_part1 - Loading data...
E:\RTA_Project\rta_project\venv\Lib\site-packages\transformers\utils\hub.py:124: FutureWarning: Using `TRANSFORMERS_CACHE` is deprecated and will be removed in v5 of Transformers. Use `HF_HOME` instead.
  warnings.warn(
[18:29:36] INFO final_part1 - Loaded 6000 trajectories, 6000 QA examples
[18:29:36] INFO final_part1 - Extracting RTA 6-feature descriptors...
[18:29:37] INFO final_part1 - Building 128-feature matrix...
[18:29:37] INFO final_part1 - Building raw confabulation score baselines (-max_prob, +mean_entropy, -mean_logprob)...
[18:29:37] INFO final_part1 - Building question-confound features...
[18:29:37] INFO final_part1 - Building answer-confound features...
[18:29:37] INFO final_part1 - Loading hidden-state features...
[18:29:37] INFO final_part1 - PopQA popularity tercile bounds (dev): [ 230.868 1377.244]
[18:29:37] INFO final_part1 - Filtered models to run: ['hidden_probe_best_layer', 'hidden_probe_concat', 'simplified_single_layer_probe']
[18:29:37] INFO final_part1 - Running per-layer hidden probe analysis (M14 timing measurement)...
[18:29:40] INFO final_part1 - M14 one-fold time: 2.5s | estimated total: 0.00 hours
[18:35:46] INFO final_part1 - Best hidden state layer: 7 (AUROC=0.5166)
[18:35:46] INFO final_part1 - Written C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\hidden_probe_layer_aurocs.csv
[18:35:46] INFO final_part1 - Loaded existing OOF predictions for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:35:46] INFO final_part1 - Loaded existing dev metrics for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:35:46] INFO final_part1 - Loaded existing heldout predictions for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:35:46] INFO final_part1 - Loaded existing heldout metrics for: ['rta_6feat', 'raw_max_prob', 'final_layer_only']
[18:35:46] INFO final_part1 - 
============================================================
[18:35:46] INFO final_part1 - Training LogReg model: hidden_probe_best_layer (features: (6000, 128))
[18:35:49] INFO final_part1 -   [hidden_probe_best_layer] Dispatching 10 inner config tasks across 4 workers...
[18:35:55] INFO final_part1 -   [hidden_probe_best_layer] fold 0: best C=1.0 (inner AUROC=0.4887)
[18:35:55] INFO final_part1 -   [hidden_probe_best_layer] fold 1: best C=0.1 (inner AUROC=0.5015)
[18:35:55] INFO final_part1 -   [hidden_probe_best_layer] fold 2: best C=1.0 (inner AUROC=0.5093)
[18:35:55] INFO final_part1 -   [hidden_probe_best_layer] fold 3: best C=0.1 (inner AUROC=0.4938)
[18:35:55] INFO final_part1 -   [hidden_probe_best_layer] fold 4: best C=1.0 (inner AUROC=0.5255)
[18:36:13] INFO final_part1 -   [hidden_probe_best_layer] Held-out config selected (highest mean inner AUROC=0.5038 across 5 outer folds): C=1.0
[18:36:21] INFO final_part1 -   hidden_probe_best_layer done in 35s - Dev AUROC=0.5046, Held-Out AUROC=0.5142
[18:36:21] INFO final_part1 - 
============================================================
[18:36:21] INFO final_part1 - Training LogReg model: hidden_probe_concat (features: (6000, 1024))
[18:36:24] INFO final_part1 -   [hidden_probe_concat] Dispatching 10 inner config tasks across 4 workers...
[18:36:27] INFO final_part1 -   [hidden_probe_concat] fold 0: best C=1.0 (inner AUROC=0.4943)
[18:36:27] INFO final_part1 -   [hidden_probe_concat] fold 1: best C=1.0 (inner AUROC=0.5119)
[18:36:27] INFO final_part1 -   [hidden_probe_concat] fold 2: best C=1.0 (inner AUROC=0.4854)
[18:36:27] INFO final_part1 -   [hidden_probe_concat] fold 3: best C=1.0 (inner AUROC=0.4907)
[18:36:27] INFO final_part1 -   [hidden_probe_concat] fold 4: best C=1.0 (inner AUROC=0.4839)
[18:36:46] INFO final_part1 -   [hidden_probe_concat] Held-out config selected (highest mean inner AUROC=0.4933 across 5 outer folds): C=1.0
[18:36:55] INFO final_part1 -   hidden_probe_concat done in 33s - Dev AUROC=0.5050, Held-Out AUROC=0.4974
[18:36:55] INFO final_part1 - 
============================================================
[18:36:55] INFO final_part1 - Training LogReg model: simplified_single_layer_probe (not the original SEP method) (features: (6000, 128))
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] Dispatching 10 inner config tasks across 4 workers...
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] fold 0: best C=1.0 (inner AUROC=0.4887)
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] fold 1: best C=0.1 (inner AUROC=0.5015)
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] fold 2: best C=1.0 (inner AUROC=0.5093)
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] fold 3: best C=0.1 (inner AUROC=0.4938)
[18:36:59] INFO final_part1 -   [simplified_single_layer_probe] fold 4: best C=1.0 (inner AUROC=0.5255)
[18:37:20] INFO final_part1 -   [simplified_single_layer_probe] Held-out config selected (highest mean inner AUROC=0.5038 across 5 outer folds): C=1.0
[18:37:30] INFO final_part1 -   simplified_single_layer_probe done in 35s - Dev AUROC=0.5046, Held-Out AUROC=0.5142
[18:37:30] INFO final_part1 - 
======================================================================
[18:37:30] INFO final_part1 - Model                             Dev AUROC   Held-Out AUROC               Dev CI
[18:37:30] INFO final_part1 - ----------------------------------------------------------------------
[18:37:30] INFO final_part1 -   final_layer_only                   0.6711           0.6731      [0.6517,0.6895]
[18:37:30] INFO final_part1 -   hidden_probe_best_layer            0.5046           0.5142      [0.4857,0.5241]
[18:37:30] INFO final_part1 -   hidden_probe_concat                0.5050           0.4974      [0.4864,0.5236]
[18:37:30] INFO final_part1 -   raw_max_prob                       0.6112           0.6250      [0.5925,0.6303]
[18:37:30] INFO final_part1 -   rta_6feat                          0.7059           0.6934      [0.6880,0.7231]
[18:37:30] INFO final_part1 -   simplified_single_layer_probe       0.5046           0.5142      [0.4857,0.5241]
[18:37:30] INFO final_part1 - ======================================================================
[18:37:30] INFO final_part1 - 
Total runtime: 0.13 hours


======================================================================
[COMMAND] Step 5a: Running Part 3 — Selective Prediction
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part3_selective.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
======================================================================

===========================================================================
Model                                   AURC   Acc@100%    Acc@60%    Acc@20%
---------------------------------------------------------------------------
  rta_6feat                          0.58409     0.2717     0.3446     0.5316
  raw_max_prob                       0.65912     0.2717     0.3319     0.3671
  final_layer_only                   0.58534     0.2717     0.3376     0.5148
  hidden_probe_best_layer            0.71746     0.2717     0.2686     0.3122
  random_baseline                    0.73259     0.2717     0.2714     0.2785
===========================================================================

Conclusions (advantage of rta_6feat vs combined confound/probe baselines):
  rta_advantage_vs_hidden_probe_best_layer: True
  ref_model: rta_6feat

[STDERR]
[18:37:34] INFO — === run_final_part3_selective.py ===
[18:37:34] INFO — DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
[18:37:34] INFO — PopQA tercile bounds (dev): [ 230.868 1377.244]
[18:37:34] INFO — Computing pooled selective prediction metrics...
[18:37:34] INFO —   rta_6feat                          : AURC=0.58409 [0.54459,0.62163] | acc@20%=0.5316
[18:37:34] INFO —   raw_max_prob                       : AURC=0.65912 [0.62261,0.69608] | acc@20%=0.3671
[18:37:35] INFO —   final_layer_only                   : AURC=0.58534 [0.55507,0.61836] | acc@20%=0.5148
[18:37:35] INFO —   hidden_probe_best_layer            : AURC=0.71746 [0.68392,0.74851] | acc@20%=0.3122
[18:37:36] INFO —   random_baseline                    : AURC=0.73259 [0.69555,0.76033] | acc@20%=0.2785
[18:37:36] INFO — Computing paired comparisons (rta_128feat vs each baseline)...
[18:37:36] INFO —   rta_6feat vs raw_max_prob: delta=0.07764 [0.05008,0.10329] survives=True
[18:37:36] INFO —   rta_6feat vs final_layer_only: delta=-0.00054 [-0.02163,0.02507] survives=False
[18:37:36] INFO —   rta_6feat vs hidden_probe_best_layer: delta=0.13229 [0.09617,0.16500] survives=True
[18:37:36] INFO —   rta_6feat vs random_baseline: delta=0.14825 [0.11633,0.17939] survives=True
[18:37:36] INFO — Computing by-source breakdowns...
[18:37:36] INFO — Computing by-popularity-tercile breakdowns (PopQA only)...
[18:37:36] INFO — Saved to C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\part3_selective_prediction.json
[18:37:36] INFO — Done in 2.6s


======================================================================
[COMMAND] Step 5b: Running Part 4 — Answer-Side Confounds
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part4_answer_side.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
======================================================================

======================================================================
Part 4: Answer-Side Confound Analysis
======================================================================
  baseline                                : AUROC=0.7059 [0.6877,0.7219]  N=4815
  step2_remove_truncated                  : AUROC=0.7275 [0.7056,0.7429]  N=3087
  step3_non_truncated_subset              : AUROC=0.7275 [0.7056,0.7429]  N=?
  step4_drop_lenient_flagged              : AUROC=0.7077 [0.6884,0.7268]  N=4722
  step4_drop_95_lenient_flagged           : AUROC=0.7077 [0.6884,0.7268]  N=4722

  Step 5 (truncation spot-check): deferred
======================================================================

[STDERR]
[18:37:38] INFO — === run_final_part4_answer_side.py ===
[18:37:38] INFO — DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
[18:37:43] INFO rta.utils — Environment configured for RTX 2050
[18:37:43] INFO — Environment configured for RTX 2050
[18:37:44] INFO — Exact hit_token_cap (>= 12 tokens): 2151/6000 examples (35.85%)
[18:37:44] INFO — Proxy 2 hit_token_cap (no terminal punct and >= 8 words): 1385/6000 examples (23.08%)
[18:37:44] INFO — Baseline (all dev): AUROC=0.7059 [0.6877,0.7219] | N=4815 | correct=1200 (24.9%), confab=3615 (75.1%) | Class balance=1200:3615 (1:3.01)
[18:37:44] INFO — Non-truncated only (truncated removed): N=3087 removed=1728 | correct=900 (29.2%), confab=2187 (70.8%) | Class balance=900:2187 (1:2.43) | AUROC=0.7275 [0.7056,0.7429]
[18:37:44] INFO — Truncated subset alone: N=1728 | correct=300 (17.4%), confab=1428 (82.6%)
[18:37:44] INFO — Loaded 113 lenient-flagged IDs from lenient_flagged_ids.json
[18:37:44] INFO — 93 lenient-flagged dropped: N remaining=4722 | AUROC=0.7077 [0.6884,0.7268]
[18:37:44] INFO — Saved to C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\part4_answer_side.json
[18:37:44] INFO — Done in 6.4s


======================================================================
[COMMAND] Step 5c: Running Part 5 — Knowledge Decomposition
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part5_knowledge.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
======================================================================

=================================================================
Part 5: Knowledge vs Answer-Correctness Decomposition
=================================================================
  Within-example AUROC:  0.4891 [0.4499,0.5271]
  Between-example AUROC: 0.7254 [0.6950,0.7540]
  Gap (between - within): 0.2364
  Selector vs random:    0.3761 vs 0.4286 (gap=-0.0526)
  Gate margin:           5.75pp [3.62,7.58pp] (stated: +5.75pp)
=================================================================

[STDERR]
[18:37:47] INFO — === run_final_part5_knowledge.py ===
[18:37:47] INFO — DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
[18:37:47] INFO — Loaded 1200 Stage 6 examples
[18:37:47] INFO — Recomputing per-candidate correctness...
[18:37:47] INFO — Popularity tercile bounds: [ 230.868 1377.244]
[18:37:47] INFO — 1. Within-example AUROC...
[18:37:47] INFO —   Mixed-pool examples: 351 | Mean within-example AUROC: 0.4891 [0.4499,0.5271]
[18:37:47] INFO — 2. Between-example AUROC...
[18:37:47] INFO —   Between-example AUROC: 0.7254 [0.6950,0.7540]
[18:37:47] INFO —   Gap (between - within): 0.2364
[18:37:47] INFO — 4. Selector vs random in mixed pools...
[18:37:48] INFO —   Mixed-pool examples: 351 | Selector rate: 0.3761 [0.3290,0.4345] | Random expected: 0.4286 | Gap: -0.0526
[18:37:48] INFO — 5. Original-in-pool variant...
[18:37:48] INFO —   Confabulated examples: 896 | Original confab_prob < min(candidates): 30 (3.3%)
[18:37:48] INFO — 6. Oracle rates by source and popularity tercile (confabulated subset)...
[18:37:48] INFO —   Oracle rate popqa: 0.1578 [0.1228,0.1927] (N=488)
[18:37:48] INFO —   Oracle rate triviaqa: 0.2255 [0.1874,0.2574] (N=408)
[18:37:48] INFO —   Oracle rate popqa_low: 0.1341 [0.0838,0.1732] (N=179)
[18:37:48] INFO —   Oracle rate popqa_mid: 0.1166 [0.0704,0.1656] (N=163)
[18:37:48] INFO —   Oracle rate popqa_high: 0.2329 [0.1813,0.3118] (N=146)
[18:37:48] INFO — 7. Gate margin reconciliation (tau=0.7 vs ungated tau=0.0)...
[18:37:48] INFO —   Ungated (tau=0.0): net_change=-6.25pp (fix=53, disturb=128)
[18:37:48] INFO —   Gated (tau=0.7):   net_change=-0.50pp (fix=8, disturb=14)
[18:37:48] INFO —   Gate margin (gated - ungated): 5.75pp | Stated target: +5.75pp
[18:37:48] INFO —   Gate margin bootstrap CI: 5.71pp [3.62,7.58]
[18:37:48] INFO — Saved to C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\part5_knowledge_decomposition.json
[18:37:48] INFO — Done in 0.9s


======================================================================
[COMMAND] Step 5d: Running Part 6 — Feature Importance Analysis
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_part6_importance.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
======================================================================

============================================================
Layer Block Permutation Importance
============================================================
  layers_24_31        : drop=0.1368 ± 0.0104
  layers_16_23        : drop=0.0598 ± 0.0115
  layers_8_15         : drop=0.0455 ± 0.0046
  layers_0_7          : drop=0.0413 ± 0.0089

Signal Type Permutation Importance
============================================================
  mlp_norm       : drop=0.1078 ± 0.0163
  entropy        : drop=0.0740 ± 0.0138
  prob           : drop=0.0546 ± 0.0101
  rank           : drop=0.0079 ± 0.0063

Ablation Results
============================================================
  drop_rank           : AUROC=0.7895 (Δ=+0.0043)
  drop_prob           : AUROC=0.7789 (Δ=-0.0063)
  drop_entropy        : AUROC=0.7742 (Δ=-0.0110)
  last_half           : AUROC=0.7733 (Δ=-0.0120)
  drop_mlp_norm       : AUROC=0.7596 (Δ=-0.0256)
  only_entropy        : AUROC=0.7459 (Δ=-0.0394)
  only_prob           : AUROC=0.7426 (Δ=-0.0426)
  only_mlp_norm       : AUROC=0.7424 (Δ=-0.0428)
  first_half          : AUROC=0.7240 (Δ=-0.0612)
  only_rank           : AUROC=0.6390 (Δ=-0.1463)

First-difference features (trajectory shape) underperform raw per-layer values by 0.0126 AUROC. This is consistent with the claim that per-layer values already capture the main signal.

[STDERR]
[18:37:52] INFO — === run_final_part6_importance.py ===
[18:37:52] INFO — DATA_DIR=E:\RTA_Project\rta_project, OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
[18:37:54] INFO rta.utils — Environment configured for RTX 2050
[18:37:54] INFO — Environment configured for RTX 2050
[18:37:54] WARNING — No logged configs for rta_128feat found. Using defaults (width=64, lr=1e-3, pw=1.0)
[18:37:54] INFO — Computing per-fold permutation importance...
[18:37:54] INFO —   Fold 0: training M2 (width=64, lr=0.001, pw=1.0)...
[18:38:06] INFO —   Fold 1: training M2 (width=64, lr=0.001, pw=1.0)...
[18:38:16] INFO —   Fold 2: training M2 (width=64, lr=0.001, pw=1.0)...
[18:38:27] INFO —   Fold 3: training M2 (width=64, lr=0.001, pw=1.0)...
[18:38:38] INFO —   Fold 4: training M2 (width=64, lr=0.001, pw=1.0)...
[18:38:47] INFO — Sequence test: first-difference features...
[18:38:51] INFO —   Raw 128-feat AUROC: 0.7852
[18:38:51] INFO —   Diff 124-feat AUROC: 0.7726
[18:38:51] INFO —   Delta (diff - raw): -0.0126
[18:38:51] INFO — Saved to C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\part6_importance.json
[18:38:51] INFO — Done in 58.7s


======================================================================
[COMMAND] Step 5e: Running Final Report Assembly
CMD: E:\RTA_Project\rta_project\venv\Scripts\python.exe E:\RTA_Project\rta_project\scripts\run_final_report.py --data-dir E:\RTA_Project\rta_project --output-dir C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
======================================================================

Report: C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\final_protocol_report.md

[STDERR]
[18:38:52] INFO — === run_final_report.py ===
[18:38:52] INFO — OUTPUT_DIR=C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work
[18:38:52] INFO — Report written to C:\Users\syedj\AppData\Local\Temp\rta_smoke_test_real_eifk_xn4\k3_work\evaluation\results\final_protocol_report.md (12536 chars)

[OK] Final report generated cleanly (12536 chars) with zero forbidden p-values!

======================================================================
ALL REAL PACKAGE SMOKE TESTS COMPLETED PERFECTLY!
======================================================================
```
