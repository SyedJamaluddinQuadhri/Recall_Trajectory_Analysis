# K10 incremental value on the development partition

All seven fits used the same 4,815 development examples and five archived outer folds. Scores increase with predicted factual error. Each paired difference subtracts the corresponding hidden-only control.

| Model | Pooled AUROC | Rank pooled | Fold mean | Fold SD | Selected C by outer fold |
|---|---:|---:|---:|---:|---|
| rta | 0.77978 | 0.78023 | 0.78023 | 0.01474 | 1, 1, 1, 1, 1 |
| full | 0.81028 | 0.81084 | 0.81084 | 0.01794 | 1, 1, 1, 1, 1 |
| pca | 0.80686 | 0.80745 | 0.80745 | 0.01653 | 1, 1, 1, 1, 1 |
| single | 0.79777 | 0.79855 | 0.79855 | 0.01711 | 1, 1, 1, 1, 1 |
| full_rta | 0.82134 | 0.82196 | 0.82196 | 0.01675 | 1, 1, 1, 1, 1 |
| pca_rta | 0.81836 | 0.81897 | 0.81897 | 0.01494 | 1, 1, 1, 1, 1 |
| single_rta | 0.81704 | 0.81730 | 0.81730 | 0.01348 | 1, 1, 1, 1, 1 |

An asterisk marks a grid endpoint. The fixed search covered C from 0.01 to 100 in decade steps. Endpoint selections leave open whether a wider grid would change the comparison.

| RTA addition | Paired pooled AUROC difference | Marginal 95% group-bootstrap interval |
|---|---:|---:|
| full | +0.01106 | [+0.00442, +0.01728] |
| pca | +0.01150 | [+0.00516, +0.01746] |
| single | +0.01927 | [+0.01114, +0.02653] |

The primary comparison uses the full hidden-state block. PCA and single-layer comparisons are secondary. The intervals resample groups conditional on these fitted OOF predictions and omit refitting uncertainty. An interval containing zero permits gains and losses. The analysis measures incremental ranking performance under the frozen block scaling and regularization grid. It does not identify a mechanism or establish equivalence.

Verification independently reconstructed fold membership, pooled and fold metrics, and all bootstrap endpoints from oof.csv. Per-fold JSON files preserve inner validation indices and scores for every candidate C.
