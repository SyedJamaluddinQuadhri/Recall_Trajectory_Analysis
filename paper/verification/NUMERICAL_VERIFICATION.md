# Numerical verification of the historical Phi-2 analyses

Independent score joins on original integer example indices. All five point statistics per model agree with stored V3 results to the tolerances below. SD uses one degree of freedom. Intervals are transcribed from recorded bootstrap outputs unless otherwise indicated. No classifier was refitted.

| Model | Held-out prediction file | Recomputed AUROC | Largest absolute discrepancy over five statistics |
|---|---|---:|---:|
| Peak probability | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.624981107 | 1.1e-16 |
| Mean entropy | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.527631835 | 1.1e-16 |
| Final token NLL | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.623430112 | 1.1e-16 |
| Three scores | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.630274645 | 1.1e-16 |
| Question | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.671172711 | 1.1e-16 |
| Answer | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.637979243 | 2.1e-17 |
| All surface | evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_predictions.json | 0.698631813 | 1.1e-16 |
| Last layer | evaluation/kaggle results/K6_part1/k6a_mlp_part1_results.json | 0.673803286 | 4.5e-17 |
| RTA-6 | evaluation/kaggle results/K6_part1/k6a_mlp_part1_results.json | 0.707000353 | 1.1e-16 |
| Surface + RTA-6 | evaluation/kaggle results/K6_part2/k6b_mlp_part2_results.json | 0.792907883 | 1.1e-16 |
| RTA-128 | evaluation/kaggle results/K6_part1/k6a_mlp_part1_results.json | 0.795198391 | 1.1e-16 |
| Surface + RTA-128 | evaluation/kaggle results/K6_part2/k6b_mlp_part2_results.json | 0.790086582 | 1.1e-16 |
| Layer 31 probe | evaluation/kaggle results/K5/k5_heldout_predictions.json | 0.801154070 | 1.1e-16 |
| PCA probe | evaluation/kaggle results/K5/k5_heldout_predictions.json | 0.816464306 | 1.1e-16 |
| Full probe | evaluation/kaggle results/K5b/k5b_heldout_predictions.json | 0.823335828 | 1.7e-17 |

Verified disjoint groups across held-out and all five outer folds. Within-question AUROC 0.489078822 from 351 mixed pools. Patching percentages checked from individual outcomes. Latency medians checked against controlled CSV. See build_evidence.py for assertions and calibration formulas.

## Independent cross-checks

Independent weighted Mann–Whitney implementation reproduced all 15 marginal held-out AUROC intervals and all 12 pooled paired held-out intervals with 2,000 component resamples (seed 42).

rta_results_for_review/label_audit_sheet.csv compared by ID to reviewed sheet: 100/100 same labels, kappa 1.0000.

paper_drafting_inputs/s3_protocol/label_audit_sheet_reviewed.csv compared by ID to reviewed sheet: 100/100 same labels, kappa 1.0000.

evaluation/results/label_audit_sheet.csv compared by ID to reviewed sheet: 100/100 same labels, kappa 1.0000.

evaluation/results/label_audit_sheet_1.csv compared by ID to reviewed sheet: 100/100 same labels, kappa 1.0000.

evaluation/results/label_audit_sheet_reviewed.csv compared by ID to reviewed sheet: 100/100 same labels, kappa 1.0000.

All three weighted rates in the unmatched stratum agree with the reviewed CSV.

Bidirectional normalization and alias containment differ from 0 of the 6,000 recorded labels.

Actual packaged split file SHA-256 5457931b131e8162b7ce48d6e26eee77b63ccdf696d4c6b300c9ffd352fde0e5; stored split identifier 3302f2f528b4ee2af77de4e64d25bd58c4fbe0ec4604fcb8059405907fca3d1b. Reviewed audit bytes 2a1817de6ec6cc417e343a737a5559cd4b2119ff8c8ed7305cc328462149dc97.

All six gate rows reproduce directly from per-example original and corrected flags.

Seed-7 sampling from 455 cached pairs reconstructs 400/400 archived prompt pairs in order.

The three-model checks are in CROSS_MODEL_AUDIT.md and cross_model_metrics.csv. They replay seven K10 and eighteen K13 model score columns, 125 within-fold AUROCs, 125 recorded C selections and all nine paired intervals.
