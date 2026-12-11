# Source-to-claim audit for the paired development experiment

Section 5 and the abstract report the full-hidden contrast as primary. Each interval below was independently replayed from indexed OOF decision scores using 2,000 paired group draws. The PCA and single-layer rows are supporting contrasts. The intervals are conditional and marginal.

## Phi-2

Exact source: `evaluation/results/K10/20261206T145045Z`. Read `oof.csv` and `summary.json` in this run directory or archive. Scored 4,815 original development indices across 4,572 groups. Every row below uses this same population.

| Control | Hidden AUROC | Combined AUROC | Difference | Paired 95% interval | Exact summary keys |
|---|---:|---:|---:|---|---|
| full | 0.81027732 | 0.82133864 | +0.01106132 | [0.00442239, 0.01728374] | `metrics.full.raw`, `metrics.full_rta.raw`, `paired.full.delta`, `paired.full.ci95` |
| pca | 0.80686100 | 0.81836399 | +0.01150300 | [0.00516026, 0.01745865] | `metrics.pca.raw`, `metrics.pca_rta.raw`, `paired.pca.delta`, `paired.pca.ci95` |
| single | 0.79777201 | 0.81703919 | +0.01926717 | [0.01114397, 0.02653143] | `metrics.single.raw`, `metrics.single_rta.raw`, `paired.single.delta`, `paired.single.ci95` |

For the nine- or seven-reader table, `summary.json:metrics.<reader>.raw` maps directly to the similarly named decision-score column, including `rta` for the standalone full trajectory. Per-fold and rank checks use `metrics.<reader>.folds` and `.rank_normalized`. The full-precision values and fold means/SDs are in `cross_model_metrics.csv`.

## Qwen2.5-3B

Exact source: `evaluation/results/K13/qwen/k13_qwen_results.zip`. Read `oof.csv` and `summary.json` in this run directory or archive. Scored 4,813 original development indices across 4,570 groups. Every row below uses this same population.

| Control | Hidden AUROC | Combined AUROC | Difference | Paired 95% interval | Exact summary keys |
|---|---:|---:|---:|---|---|
| full | 0.82191864 | 0.85551973 | +0.03360109 | [0.02543631, 0.04184108] | `metrics.full.raw`, `metrics.full_rta.raw`, `paired.full.delta`, `paired.full.ci95` |
| pca | 0.81194787 | 0.85258478 | +0.04063692 | [0.03331807, 0.04831117] | `metrics.pca.raw`, `metrics.pca_rta.raw`, `paired.pca.delta`, `paired.pca.ci95` |
| single | 0.79716800 | 0.84796957 | +0.05080156 | [0.04281179, 0.05900470] | `metrics.single.raw`, `metrics.single_rta.raw`, `paired.single.delta`, `paired.single.ci95` |

For the nine- or seven-reader table, `summary.json:metrics.<reader>.raw` maps directly to the similarly named decision-score column, including `rta` for the standalone full trajectory. Per-fold and rank checks use `metrics.<reader>.folds` and `.rank_normalized`. The full-precision values and fold means/SDs are in `cross_model_metrics.csv`.

## Mistral-7B-v0.3

Exact source: `evaluation/results/K13/mistral/k13_mistral_results.zip`. Read `oof.csv` and `summary.json` in this run directory or archive. Scored 4,811 original development indices across 4,568 groups. Every row below uses this same population.

| Control | Hidden AUROC | Combined AUROC | Difference | Paired 95% interval | Exact summary keys |
|---|---:|---:|---:|---|---|
| full | 0.86529191 | 0.90138383 | +0.03609192 | [0.02955765, 0.04230755] | `metrics.full.raw`, `metrics.full_rta.raw`, `paired.full.delta`, `paired.full.ci95` |
| pca | 0.86364131 | 0.89953866 | +0.03589736 | [0.02971453, 0.04205199] | `metrics.pca.raw`, `metrics.pca_rta.raw`, `paired.pca.delta`, `paired.pca.ci95` |
| single | 0.86499728 | 0.90130792 | +0.03631064 | [0.02974809, 0.04257396] | `metrics.single.raw`, `metrics.single_rta.raw`, `paired.single.delta`, `paired.single.ci95` |

For the nine- or seven-reader table, `summary.json:metrics.<reader>.raw` maps directly to the similarly named decision-score column, including `rta` for the standalone full trajectory. Per-fold and rank checks use `metrics.<reader>.folds` and `.rank_normalized`. The full-precision values and fold means/SDs are in `cross_model_metrics.csv`.

## Supporting displays

- Forest plot and supporting interval table use the nine verified paired rows above. No model-family pooled effect is estimated.
- Source table joins `example_idx` to `data/processed/labeled_qa.json:source` for Phi-2 and checks the archived source column against this dataset for both replications. Columns are computed on the restricted score vectors; no source-specific CI or interaction was estimated.
- Fold differences subtract within-fold AUROCs. Each per-fold file contains inner-validation IDs and every C grid. The shared split source is `evaluation/results/splits.json:dev_folds[*].test_indices,group_ids`.
- The lens figure reads `lens_validation.json:layer_accuracy` in each K13 ZIP. The separate final-layer agreement statistic reads `agreement`. Training and validation sizes refer to fragments in `corpus.json`.
- Automatic labels, exclusions and group counts derive from `oof.csv:label,group,example_idx`, `exclusions.json` and `manifest.json`. Extraction hashes identify omitted records; they cannot substitute for reading those records.
- The verifier checks archived inner splits and selected C values on each fold. CPU fitting and model revision details are in `cpu_fit_provenance.json`, `cpu_worker.py`, `protocol.json` and `software.json`. The preserved notebooks have matching worker source. See `cross_model_provenance.json` for original file hashes.
- For the historical Phi-2 diagnostics, see the paragraph-by-paragraph `CLAIM_EVIDENCE_MAP.md` and `numerical_ledger.csv`.
