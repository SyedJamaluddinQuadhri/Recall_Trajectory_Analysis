# Final TMLR manuscript revision

**Technical assessment.** The anonymous manuscript and appendices compile. All three primary effect estimates and all six supporting estimates reproduce from indexed out-of-fold predictions, including the endpoints of their marginal 95% paired group-bootstrap intervals. The 11 pages through the conclusion are followed by references and supplementary material in the same 20-page PDF. Human author approval and the journal's submission declarations remain outstanding.

## Results integrated

| Generator | Answers / groups | Full hidden | Full hidden + RTA | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|---|
| Phi-2 | 4,815 / 4,572 | 0.81028 | 0.82134 | +0.01106 | [0.00442, 0.01728] |
| Qwen2.5-3B | 4,813 / 4,570 | 0.82192 | 0.85552 | +0.03360 | [0.02544, 0.04184] |
| Mistral-7B-v0.3 | 4,811 / 4,568 | 0.86529 | 0.90138 | +0.03609 | [0.02956, 0.04231] |

All 21 entries in the supplied seven-reader table match the archives at five decimals. The revised table also includes both K13 last-layer and compact controls. No corresponding Phi-2 K10 rows exist for these two controls. Supporting PCA-256 and single-layer CIs are in the appendix and in [the paired claim audit](CROSS_MODEL_AUDIT.md). The primary gain was positive within every outer fold for each generator. The Qwen and Mistral gain was numerically larger within TriviaQA. These are descriptive source comparisons on different model-generated answers.

## Manuscript changes

| Files under `paper/` | Changes |
|---|---|
| `main.tex`, `sections/01_introduction.tex` | New title, abstract, motivation and primary question. The first-page AI-use disclosure remains in anonymous review mode. |
| `sections/02_related_work.tex`, `references.bib` | Positioned the additive test against hidden probes and other layerwise readouts. Verified the WikiText source, identified the semantic entropy probes workshop version, and used archival proceedings links for two ICLR papers. |
| `sections/03_problem_and_protocol.tex`, `04_methodology.tex` | Distinguished shared question groups from model-specific outcomes. Documented two rank conventions, lens and probe state conventions, feature dimension, block scaling, training-fold Gram/PCA construction, inner selection and numerical solvers. |
| `sections/05_results.tex` | Replaced the standalone-reader headline with the paired three-family comparison, all secondary representations, source breakdown and descriptive fold consistency. Retained a concise historical Phi-2 ablation analysis. |
| `sections/06_causal_analysis.tex`, `07_gated_correction.tex`, `08_deployment.tex` | Assigned experiments explicitly to their Phi-2 protocols. Preserved the noise controls, failed gate, laptop timing and length-sensitive SciQ comparison. Removed the unqualified “best-performing detector” description from deployment. |
| `sections/09_discussion.tex`, `10_limitations.tex`, `11_conclusion.tex` | Rewrote interpretation, constraints, reproducibility and conclusion. Removed the obsolete proposal to fit a joint reader or add a second model. |
| `appendices/replication.tex`, `historical_results.tex`, `details.tex` | Added model revisions, dimensions, lens diagnostics, software, fold diagnostics, comparator settings, and extraction gaps. Relocated detailed historical reader, calibration, robustness and confound analyses. |
| `tables/{cross_auc,primary,supporting,cross_source,cross_folds,cross_pooling}.tex`, `tables/composition.tex` | Six new programmatically generated tables. The original composition table now explicitly identifies Phi-2. |
| `figures/paired_trajectories.pdf`, `figures/lens_replication.pdf` | Two new vector figures for paired increments and observed next-token validation accuracy. The six earlier figure assets were regenerated from the historical records. |
| `scripts/{cross_model,verify_replications,audit_submission}.py` | Added independent score/interval replay, exhibit generation, provenance checks and final source/PDF checks. |
| `scripts/{build_evidence,verify_details,claim_map}.py`, `README.md`, `verification/`, `output/` | Updated historical table/report identification, expanded the claim map to the final text and tables, and delivered the compiled PDF, build diagnostics, full-precision ledgers, author checklist and reproducibility instructions. |

## Original artifacts and verification

The two recovery-safe v2 notebooks, their execution logs and results ZIPs are preserved byte-for-byte in the respective `evaluation/results/K13/{qwen,mistral}/` directories. The common replication bundle is one level above. Original K1–K10 inputs and all existing predictions and protocols were preserved. The historical presentation and earlier release packages were left intact. No model inference, training, new data collection or annotation occurred.

- Checked the 20 recorded K10 input digests and all three archived protocol-file digests. Replayed seven K10 and eighteen K13 reader score columns, 125 within-fold AUROCs, all 125 recorded selections of C, and nine paired group-bootstrap intervals. Verified row indices, group-disjoint inner/outer memberships, model-specific exclusions and class counts. The two recovered CPU worker sources match the supplied notebook code. K13 runtime logs confirm the evaluable counts and Newton-CG fitting.
- Historical checks replayed 15 sets of pooled, rank-pooled, fold and held-out summaries, 15 marginal held-out AUROC intervals and 12 pooled paired held-out intervals. The earlier candidate score recovered 0.489079 on 351 mixed questions. The gate outcomes and 400 matched intervention pairs reproduced. The exploratory paired SciQ gain over answer length was −0.0094 [−0.0392, 0.0196].
- The main, supporting and descriptive claims have explicit populations and evidence locators in [the complete crosswalk](CLAIM_EVIDENCE_MAP.md). Full-precision fold statistics are in [the metrics ledger](cross_model_metrics.csv). Archive and software fingerprints are in [the provenance record](cross_model_provenance.json).
- Tectonic compiled the unmodified TMLR style with BibTeX. All 15 citations and cross-references resolve. All 20 pages were rendered and inspected. The build and layout checks are recorded in [the build report](BUILD_CHECK.md).

## Corrections and remaining limitations

Qwen produces 144 full-trajectory features and uses block 35 for its single-layer reader. The replications use Newton-CG while Phi-2 K10 used L-BFGS. The three-model table uses the original 4,815-row K10 population; each K13 export also includes an auxiliary Phi-2 check on its smaller matched subset. These supplementary values have a different denominator. There was no unresolved numerical disagreement with the user's consolidated estimates.

The central result is a within-generator paired development comparison. K11 independent testing and K12 blinded annotation were not conducted. Automatic reference labels can be wrong. All three families reuse the development benchmarks. The historical held-out partition saw repeated use. Between-source differences have no interaction test, and bootstrap intervals omit retraining uncertainty. Model-specific extraction backups and the original Phi-2 lens provenance limit exact end-to-end reconstruction. Neither a causal fact-recall mechanism nor improved answer correction follows from the paired gains.

The remaining release decisions concern author approval, authorship and disclosure accuracy, licensing of any supplement to be shared, and OpenReview declarations. No further experimental phase is a prerequisite for the bounded claims in this revision.

