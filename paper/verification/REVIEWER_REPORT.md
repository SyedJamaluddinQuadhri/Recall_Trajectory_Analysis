# Internal methodological review of the final revision

These are simulated review perspectives. None constitutes external peer review.

## Statistical methodology

The older standalone comparison did not identify incremental predictive value. The revised primary analysis compares full hidden with the same block plus trajectories on matched OOF rows, with comparable regularization searches. The direction survives alternative pooling and is positive in every outer fold for each model. The three generators share questions and the folds share training examples. The paper consequently avoids counting folds as independent replications, combining intervals across models or describing the repeated historical holdout as independent confirmation. The group bootstrap conditions on fitted OOF scores. Supporting intervals have no multiplicity adjustment.

## Mechanistic interpretation and factuality

RTA changes token coverage, depth coverage, vocabulary projection and aggregation relative to the hidden probe. The gain could arise from any combination. Even perfect arithmetic on the saved scores cannot isolate a recall mechanism. The paper defines the target as normalized reference mismatch, reports the 100-case audit's dependence on LLM drafts, and retains the noise controls and near-chance candidate discrimination. The true source of the larger TriviaQA gain is unresolved. The subgroup table supplies measured point differences without an interaction claim.

## Reproducibility and deployment

All three-model point estimates and paired intervals can be checked without GPUs. Archived row indices, folds and score vectors support a stronger verification than a comparison of rounded summaries. The frozen protocols specify the model widths, lens ranks and revisions. The final CPU workers document the numerical solver change. The paper distinguishes training-fold transformations from historical shared statistics, and separates next-token accuracy from final-layer agreement. The K13 results-only ZIPs lack the full extraction backups and lens weights. Laptop timings concern a different Phi-2 implementation, with no matched combined-reader timing across the three models.

The remaining submission decision is the authors' assessment of this evidence and its stated limits.

