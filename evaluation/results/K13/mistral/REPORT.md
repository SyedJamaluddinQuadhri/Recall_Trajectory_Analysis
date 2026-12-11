# K13-B Mistral-7B-v0.3 replication

The supplied results archive was checked directly. From 4,815 archived development questions, Mistral produced 4,811 scored answers across 4,568 groups. Two refusals and two empty normalized answers were excluded. All four exclusions were from TriviaQA. The reference matcher labeled 2,896 scored answers unmatched and 1,915 matched.

| Comparison | Hidden-only pooled AUROC | With RTA-128 | Paired gain | Marginal 95% group-bootstrap interval |
|---|---:|---:|---:|---:|
| Full probe, primary | 0.86529 | 0.90138 | +0.03609 | [+0.02956, +0.04231] |
| PCA-256 | 0.86364 | 0.89954 | +0.03590 | [+0.02971, +0.04205] |
| Layer 31 | 0.86500 | 0.90131 | +0.03631 | [+0.02975, +0.04257] |

Standalone RTA-128 scored 0.88468. The full-probe gain was +0.00412 on PopQA and +0.10543 on TriviaQA. These source-specific point estimates are descriptive and have no accompanying intervals in the supplied export. AUROCs on two models' own outputs use different reference-match labels, so their numerical differences are not a controlled comparison of detector quality. K13 reuses the same question pool.

The original Qwen arm remains pending in the available artifacts. The Mistral recovery fit used Newton-CG with the same balanced L2 logistic objective after a solver crash. The archive contains the worker, fitting provenance, fold outputs, and saved scores. Independent verification reproduced nine metric sets and three bootstrap intervals, and checked fold membership, group separation, matching original question IDs, and all 45 inner-C selections. The check did not rerun generation, lens training or extraction. Complete generation records and lens weights are absent from this results-only export.

Run python evaluation/results/K13/mistral/verify_export.py from the repository to recheck it. Results ZIP SHA-256 is ffa3c891403e7990b800ef831506844284d7527d2983b55082e0c8a6e0358d48.
