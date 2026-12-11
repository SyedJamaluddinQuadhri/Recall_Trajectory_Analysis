# Reproducing the revised paper

## Rebuild and verification order

Use the commands in `paper/README.md`. The private review package preserves relative paths so it can be extracted into an empty directory. The first three scripts read original saved results. The fourth builds the claim map and historical ledger. The anonymous source compiles using its pre-generated displays.

1. `verify_details.py` imports `build_evidence.py`. They join historical scores by original index, compute development and historical holdout metrics, generate tables and figures, and check 15 marginal AUROC intervals, 12 paired intervals, calibration, patch outcomes and all six gate policies. V3 uses a distinct rank transform and a RandomState(42) group bootstrap.
2. `sciq_pair.py` matches 1,000 frozen SciQ generations and replays the exploratory paired length comparison with 5,000 paired question resamples.
3. `cross_model.py` invokes the original read-only K10 verifier and the paper's K13 verifier. It reconstructs population membership, raw pooled and rank-pooled AUROC, fold mean and sample SD, all model-specific paired gains and their 2,000-draw intervals. It generates all three-model tables and the two new vector figures. No records are passed to training code.
4. `claim_map.py` associates exact manuscript paragraphs and table contents with experimental locators. `cross_model_metrics.csv` records all 25 reader/model combinations and their five fold AUROCs. `CROSS_MODEL_AUDIT.md` identifies all nine contrasts, source columns and summary keys. The full K13 environment, worker and archive hashes are in `cross_model_provenance.json`.

## Frozen inputs

The Phi-2 run is `evaluation/results/K10/20261206T145045Z/`. Its OOF group IDs are numeric. The K13 runs are `evaluation/results/K13/qwen/k13_qwen_results.zip` and `evaluation/results/K13/mistral/k13_mistral_results.zip`. Their bootstrap implementation enumerates unique string group IDs. In both cases the paired bootstrap uses identical group multiplicities for both scores and retains ties in AUROC. Identical grouping with a different order can give slightly different finite-sample percentile endpoints with the same random seed.

Original Qwen and Mistral recovery-safe v2 notebooks and execution logs sit beside their exports. The common runner is in `evaluation/results/K13/K13_Replication_Bundle.zip!k13.py`. The CPU workers in the exports implement the solver actually used. The exports contain protocol, manifest, corpus and fit locks, per-fold predictions, inner validation scores, and lens validation records. Recovering full feature extraction records requires the original extraction backups.

The original Phi-2 trajectory archive, hidden arrays and Stage 6 records remain in the full research repository. The private figure-reproduction package uses the predictions and report inputs required for the paper. Human review and dataset/model redistribution decisions remain with the authors.

