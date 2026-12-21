# Claim–evidence map

The exact manuscript text is grouped by paragraph; each paragraph is followed by its source locators, sample and verification limits. Display-specific numerical claims are listed below and in numerical_ledger.csv at recorded precision. An interpretation marked as a hypothesis requires author judgment even when its motivating observation is verified.

## Evidence locators

### qa
- **Source and field:** data/processed/labeled_qa.json (source, label, question, subject, model_answer, gold_answers); s3_protocol/build_factual_qa.py: build_labeled_dataset, exact_match, normalize_answer, load_popqa, load_triviaqa_closed_book; model_loader.py: load_phi2; configs/config.yaml
- **Population:** 6,000 greedy answers; 3,000/source
- **Status and limits:** Verified labels and source counts. Exact model/dataset revisions and acquisition cache history require author confirmation.

### groups
- **Source and field:** s3_protocol/group_ids.json: group_ids; splits.json: held_out_indices, dev_folds[*].train_indices/test_indices; data_audit_results.json: part_a; data_audit_report.md: Part A
- **Population:** 4,815 development / 1,185 held-out; 5,716 components
- **Status and limits:** Verified outer partitions and component disjointness. Lexical grouping cannot guarantee semantic disjointness.

### audit
- **Source and field:** s3_protocol/label_audit_sheet_reviewed.csv: id, label, human_label, lenient_match_flag; s5_results/part4_audit_v3.json: stratum_sizes, class_level_rates; run_final_part4_v3.py: audit integration
- **Population:** 25 flagged unmatched, 55 other unmatched, 20 matched
- **Status and limits:** Verified reviewed rates. Independent annotations unavailable; 84% and kappa are not reproducible from supplied versions.

### lens
- **Source and field:** s4_detectors/tuned_lens.py: LowRankTranslator, TunedLens.project, train_tuned_lens, build_training_corpus; run_stage1_train_lens.py: main; run_stage1b_validate_lens.py: main; lens_validation.json: final_layer_agreement_rate, first_third_avg_accuracy, last_third_avg_accuracy; historical PDF pp. 6–7
- **Population:** 32 blocks; validation constructor requests 300 fragments
- **Status and limits:** Verified implementation and recorded agreement. Historical command partially supported; missing checkpoint prevents linking the passing run to all feature rows.

### trajectory
- **Source and field:** s4_detectors/trajectory_extractor.py: tokenize_answer, build_teacher_forced_input, project_trajectory_from_hidden_states, MLPNormCapture, extract_trajectory; run_final_part1_mlp_union_part1.py: X_128, X_final_only
- **Population:** 32 × 4 aggregated signals per answer, up to eight feature tokens
- **Status and limits:** Verified from source. Scoring sees the answer prefix; model errors use the whole first decoded line.

### compact
- **Source and field:** s4_detectors/shape_descriptors.py: crystallization_layer, trajectory_smoothness, find_peak_confidence_layer, mlp_spike_alignment, early_topk_presence; run_final_part1_mlp_union_part1.py: extract_all_descriptors, FEAT_ORDER; s3_protocol/run_stage2_build_dataset.py: compute_baseline_norms call
- **Population:** 6 descriptors per archived answer
- **Status and limits:** Verified definitions. Full-corpus unlabeled norm moments preclude complete fold-locality.

### hidden
- **Source and field:** s4_detectors/run_final_hidden_states.py: LAYERS_TO_SAVE, extract_hidden_states_for_example; run_final_part1_k5.py: pca_inner.fit_transform, fit_eval_logreg; run_final_part1_k5b.py: EXTENDED_C_GRID; s8_deployment/deployment_config.json: feature_order
- **Population:** 5,120 / 40,960 / 256 coordinates; same V3 split
- **Status and limits:** Verified pipeline. Represents two token positions, eight sampled blocks in the full model.

### train
- **Source and field:** s4_detectors/run_final_part1_mlp_union_part1.py and part2.py: UNION_GRID, NestedMLP, train_mlp, inner_splits, best_heldout_cfg; K6_part1/k6a_mlp_part1_results.json: best_outer_configs, selected_heldout_config; K5 and K5b: outer_folds
- **Population:** 5 outer, 3 inner group folds; primary holdout 1,185
- **Status and limits:** Verified code and outputs. Some RTA-6 winners reused from a previous execution. Holdout repeatedly evaluated.

### surface
- **Source and field:** s4_detectors/run_final_part1_nested_cv.py: raw_max_prob, raw_entropy, raw_mean_logprob, X_q, X_a, subj_freq_map, dev_first_tokens; s4_detectors/run_final_part1_k9_extended_c.py: X_q and X_a
- **Population:** 3 single scores; 5 question / 55 answer / 60 combined features
- **Status and limits:** Verified implementation. Counts/dictionary can use unlabeled evaluation distribution.

### metrics
- **Source and field:** s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[model_key].{mean_fold_auroc,std_fold_auroc,raw_pooled_auroc,rank_norm_pooled_auroc,heldout_auroc,heldout_ci_95}; original scores under evaluation/kaggle results/K3_analysis, K5, K5b, K6_part1, K6_part2. See NUMERICAL_VERIFICATION.md and numerical_ledger.csv for each model and CI.
- **Population:** 4,815 OOF / 1,185 held-out
- **Status and limits:** Verified from original score vectors. Held-out component intervals independently reproduced. No training rerun.

### pairs
- **Source and field:** s5_results/part1_paired_comparisons_v3.json: [A__vs__B].dev[subset].rank_norm_pooled_delta/rank_norm_pooled_95_ci and held_out[subset].delta/ci_95; run_final_part1_paired_v3.py: bootstrap_paired_diff
- **Population:** Pooled 4,815 / 1,185; held-out PopQA 603, TriviaQA 582
- **Status and limits:** Verified original paired point estimates and all pooled held-out intervals. Marginal, unadjusted group bootstrap.

### dataset
- **Source and field:** s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[*].{dev,heldout}_{popqa,triviaqa}_auroc; pop_terciles_rank_norm_v3.json: [model][low/mid/high].auroc/ci_95; compute_pop_terciles_rank_norm_v3.py: bounds, terciles
- **Population:** 2,397/2,418 PopQA/TriviaQA development, 603/582 held-out
- **Status and limits:** Verified result keys. No formal dataset-interaction test. Popularity is observational.

### grid
- **Source and field:** s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[m14_full_40k__K4, m14_full_40k__K5, m14_full_40k__K5b]; nested_cv_results_k8.json: models[*].heldout_metrics; nested_cv_results_k9_all_confounds.json: models.all_confounds.best_overall_config, heldout_metrics
- **Population:** Same grouped split, different regularization runs
- **Status and limits:** Verified records. Repeated use limits independence. K9 is not a member of the V3 paired matrix.

### importance
- **Source and field:** s5_results/part6_importance.json: mean_baseline_auroc, ablations, layer_block_permutation_importance, signal_type_permutation_importance; run_final_part6_importance.py: perm_importance, mean_preds_multi_seed; diff_vs_raw_paired.json: auc_raw, auc_diff, paired_diff; compute_diff_paired_ci.py: raw_preds, diff_preds
- **Population:** Earlier reduced-grid fits; 5 outer folds; 4,815 OOF
- **Status and limits:** Verified saved analyses and score-pooling code. Permuting correlated features changes the input distribution.

### select
- **Source and field:** s5_results/part3_selective_prediction_v3.json: models[*].aurc, aurc_ci_95, accuracy_across_coverage; comparisons[*].delta_aurc, delta_ci_95; run_final_part3_selective_v3.py: compute_risk_coverage_fast
- **Population:** 1,185 held-out, positive class = unmatched
- **Status and limits:** Verified recorded AURC and coverage outcomes. Delta convention is comparator minus RTA. Figure uses full ranked curve; recorded area uses a grid.

### calibration
- **Source and field:** scripts/build_evidence.py: calibration; K5/K5b/K6 and K3 heldout_predictions: per-example score; data/processed/labeled_qa.json: label; tables/calibration.tex
- **Population:** 1,185 held-out; 863 positives; ten equal-width bins
- **Status and limits:** Verified new descriptive analysis of frozen probability scores. No calibration fit, resampling CI or applicable external threshold.

### noise
- **Source and field:** s5_results/part4_answer_side_v3.json: metadata.truncation_summary, models[*].non_truncated_subset/truncated_subset_alone; part4_label_noise_bounds_v3.json: metadata.n_draws, models[*].{conservative_bound,strict_bound,drop_ambiguous_bound}.mean; run_final_part4_v3.py: mc_draws_data
- **Population:** 4,815 development, 1,728 at cap and 3,087 below; 50 perturbations
- **Status and limits:** Verified result records. Length indicator is not a randomized change to the cap; simulated means are not identified bounds on true performance.

### patch
- **Source and field:** data/processed/matched_pairs.json: correct_prompt/confab_prompt, relation; s6_causal/run_stage4_causal_patching.py: rng.sample, correct_traj, target_layer; activation_patching.py: run_patching_experiment, answer_changed, patch_position; causal_patching_FINAL_n400_single_layer.json, causal_patching_results_n400_s7_attention.json and n120_s42_window/residual_stream: summary and *_results[*].{answer_changed,argmax_flipped}; analyse_attention_results.py; stage4_causal_summary.md
- **Population:** Matched 400/455 pairs, seed 7; two random layers per pair; 120-pair pilots seed 42
- **Status and limits:** Verified from trial records. Attention paired CI from reported analysis. Component effects can be off-distribution and donor token may be inappropriate for recipient.

### gate
- **Source and field:** s7_correction/stage6_gated_correction.json: per_example[*].{candidates,original_confab_prob,originally_correct,corrected_is_correct}; stage6_gated_correction_summary.json: threshold_results; stage6_followup_analysis.json: paired_bootstrap, oracle_and_sample_accuracy; run_stage6_gated_correction.py: generate_candidate_answers, pick_best_candidate, compute_threshold_metrics
- **Population:** Earlier test fold 1,200; 304 originally correct, 896 originally incorrect
- **Status and limits:** Verified all six gate outcomes from original rows. Gate sweep descriptive; separate selector from V3.

### candidate
- **Source and field:** s5_results/part5_knowledge_decomposition.json: within_example_auroc, between_example_auroc, selector_vs_random, oracle_rates; run_final_part5_knowledge.py: exact_match, within_aurocs, y_between; s7_correction/stage6_gated_correction.json: per_example[*].candidates
- **Population:** 351 mixed pools out of 1,200; earlier compact classifier
- **Status and limits:** Verified within-question point estimate from sampled candidates. Intervals for within/between are example bootstrap. Difficulty explanation is a hypothesis.

### deploy
- **Source and field:** s8_deployment/deploy_phi2_detector.py: extract_hidden_states_generation; reproduce_auroc_12tok_cap8_posfixed.json: variant_b_fresh_generation.{n,auroc,score_shift_vs_k5b}; deployment_config.json: layers, feature_order, C
- **Population:** 1,185 answers on RTX 2050; unchanged question set
- **Status and limits:** Verified artifact and implementation. Matching discrimination does not imply identical probabilities.

### time
- **Source and field:** s8_deployment/measure_latency_controlled.py: mode branches, cuda_sync, paired_latency_bootstrap; latency_controlled_v4.csv: example_idx, mode, latency_s, peak_vram_mb, cpu_ram_delta_mb; latency_summary_controlled_v4.json: modes, paired_differences
- **Population:** 150 RTX questions × three modes plus 10 warmups
- **Status and limits:** Verified mode medians from CSV. Memory is process/allocator measurement with models already resident. No cold-start or server throughput metric.

### sampling
- **Source and field:** s8_deployment/k7_runner.py: cluster_entropy; k7_results.json: n,k_samples,temperature,auroc_cluster_entropy; paired_auroc_diffs.json: comparisons.deployed_probe_12tok_cap8_posfixed_primary.vs_k7_strict_clustering; k7_sensitivity.json: k7_sensitivity, k7_latency_100q; cost_vs_auroc_data_v5.json: primary_points
- **Population:** 1,185 T4 scored answers, 100 RTX timing questions
- **Status and limits:** Verified artifact. String clusters differ from entailment clusters. No hardware-matched speedup claim.

### sciq
- **Source and field:** s8_deployment/ood_sciq_12tok_cap8_posfixed.json: auroc, auroc_ci_lo/hi, class_counts; ood_sciq_baselines_12tok.json: baseline_raw_confidence_mean_nll/sum_nll; sciq_length_and_nll_12tok.json: answer_length_auroc.token_len; scripts/sciq_pair.py, verification/sciq_paired_length.json: probe_minus_length, ci95
- **Population:** 1,000 SciQ test questions, 554 substring mismatches
- **Status and limits:** Verified matched question rows and exploratory paired question bootstrap. Separate matching rule and dataset.

### lit
- **Source and field:** references.bib and CITATION_VERIFICATION.md: cited key, source URL and scope of support
- **Population:** Published work, no RTA split
- **Status and limits:** Verified cited record. No external numerical benchmarking.

### review
- **Source and field:** EXPERIMENT_INVENTORY.md, MISSING_EVIDENCE.md and AUTHOR_REVIEW_CHECKLIST.md
- **Population:** Scope, implications and proposed work
- **Status and limits:** Author judgment required. Hypotheses and suggested experiments are not experimental results.

### increment
- **Source and field:** evaluation/results/K10/20261206T145045Z/{oof.csv,summary.json,fold_0..4.json}; evaluation/results/K13/{qwen,mistral}/k13_{qwen,mistral}_results.zip members oof.csv, summary.json and folds/fold_0..4.json. Columns full, full_rta, pca, pca_rta, single, single_rta and rta; summary.metrics[reader].{raw,rank_normalized,folds,mean,sd} and paired[base].{delta,ci95}.
- **Population:** Phi-2 4,815 (4,572 groups), Qwen 4,813 (4,570), Mistral 4,811 (4,568); five archived development folds.
- **Status and limits:** Verified from paired saved scores; all nine bootstrap differences and endpoints replay. Unadjusted conditional intervals. See CROSS_MODEL_AUDIT.md for individual source paths and estimates.

### crosssource
- **Source and field:** Same indexed OOF rows, columns label, full, full_rta; K13 source column; Phi-2 source joined from data/processed/labeled_qa.json on example_idx. K13 summary.metrics[reader].by_source and tables/cross_source.tex.
- **Population:** 2,397 PopQA each; TriviaQA 2,418 / 2,416 / 2,414 in model order above.
- **Status and limits:** Verified raw subgroup AUROCs; descriptive differences only. No source interaction interval.

### repdesign
- **Source and field:** scripts/k10/config.json and scripts/k10/run.py: inputs, axes, designs, fit, run. evaluation/results/K13/K13_Replication_Bundle.zip!k13.py: prepare, forward, train, validate, extract, fit, summarize. Each export: protocol.json, manifest.json, corpus.json, notebook_setup_patches.json, cpu_worker.py, cpu_fit_provenance.json, software.json. Per-fold models[reader].{C,auc_grid}.
- **Population:** K10 seven readers; K13 nine per generator, three inner folds and five outer folds.
- **Status and limits:** Verified code, notebook worker source, archived configs, fold memberships, selected settings and runtime provenance. No retraining.

### replens
- **Source and field:** Each K13 export: protocol.json, corpus.json train/validation, lens_validation.json agreement, layer_accuracy, lens_sha256; extraction_lock.json. k13.py: train, validate, extract.
- **Population:** 2,000 train and 300 validation fragments per K13 model; 36 or 32 blocks.
- **Status and limits:** Verified saved validation outputs, split lists and cross-file checksums. Standalone results exports omit lens bytes.

### repdata
- **Source and field:** Each K13 export: manifest.json, fit_lock.json records, exclusions.json example_idx/status/source, oof.csv example_idx/group/fold/source/label and verification.json. Original questions and folds in data/processed/labeled_qa.json and evaluation/results/splits.json.
- **Population:** 4,815 original development questions per run. Two Qwen exclusions and four Mistral exclusions, all TriviaQA.
- **Status and limits:** Verified eligible/excluded partition, group isolation and counts. Model-specific labels for eligible rows are archived; the original extraction backups are needed for an independent text-to-label replay.

### Abstract

> Can the layerwise evolution of a language model's support for its own answer help detect factual errors beyond what a linear hidden-state probe can read? We test this by adding tuned-lens probabilities, ranks, entropies and feed-forward output norms to the same class of probe. We evaluate greedy closed-book answers to PopQA and TriviaQA using automatic reference matching, five group-disjoint development folds and nested model selection. Adding trajectories raises pooled out-of-fold AUROC from 0.81028 to 0.82134 on Phi-2, from 0.82192 to 0.85552 on Qwen2.5-3B, and from 0.86529 to 0.90138 on Mistral-7B-v0.3. The respective gains are 0.01106, 0.03360 and 0.03609, with paired 95\% group-bootstrap intervals of [0.00442, 0.01728], [0.02544, 0.04184] and [0.02956, 0.04231]. Adding trajectories also improves the PCA-reduced and single-layer probes for each generator. The replications reuse the development questions with newly generated answers and model-specific lenses. Gains are larger on TriviaQA than PopQA for both replication models. In separate Phi-2 experiments, norm-matched noise disrupts the patching endpoint more often than a real MLP donor, and a compact trajectory reader ranks alternative answers within a question near chance. The evidence supports complementary prediction of reference mismatch across three model families while leaving factual mechanism, answer correction and external generalization open.

Evidence: [increment](#increment), [crosssource](#crosssource), [repdata](#repdata), [patch](#patch), [candidate](#candidate).

### 01_introduction, paragraph 1

> \section{Introduction} Two answers with the same final confidence can have different histories inside a language model. One answer may receive strong support throughout the later layers. Another may displace a competing token only at the final block. A tuned lens makes this distinction observable by projecting intermediate states into the generator's vocabulary. Does the history of support help identify factual errors once a detector already has access to hidden states?

Evidence: [lit](#lit), [trajectory](#trajectory).

### 01_introduction, paragraph 2

> We study closed-book answers to PopQA and TriviaQA. Recall Trajectory Analysis (RTA) records four quantities at each transformer block: the probability and rank of the generated tokens, vocabulary entropy, and the magnitude of the feed-forward output. Our primary control is a class-balanced logistic probe that reads hidden vectors at eight depths and two positions. We add the trajectory as a second feature block and fit the same class of probe. Comparing the two scores on identical answers tests incremental predictive value. Comparing standalone detectors would instead ask which representation works better by itself.

Evidence: [repdesign](#repdesign), [trajectory](#trajectory), [hidden](#hidden).

### 01_introduction, paragraph 3

> We first make this comparison on Phi-2, then repeat it on Qwen2.5-3B and Mistral-7B-v0.3. The replications preserve the questions and outer evaluation folds while changing the generator, tuned lens and detector fits. All three combined readers improve pooled out-of-fold discrimination of reference mismatches. Even on Phi-2, where the standalone trajectory ranks answers less accurately than the hidden-state probe, the combined reader improves on both. Gains persist with a single-layer probe and with a probe restricted to 256 principal components.

Evidence: [increment](#increment), [repdata](#repdata).

### 01_introduction, paragraph 4

> Two further questions concern interpretation and use. Does a sharp change in the trajectory identify an activation that carries a transferable fact? Can a detector choose a better answer for a question it flags? Earlier Phi-2 experiments provide controls for both questions. Real donor activations and norm-matched noise both disrupt predictions, and a compact trajectory reader performs near chance when ranking alternatives within the same question. These experiments qualify what an improvement in across-question detection can establish.

Evidence: [candidate](#candidate), [patch](#patch).

### 02_related_work, paragraph 1

> \section{Related work} \paragraph{Uncertainty about an answer.} Sampling can reveal disagreement that a single high-probability completion conceals. Semantic entropy groups responses by meaning before measuring dispersion \citep{farquhar}. This distinguishes linguistic variation from disagreement about content. Semantic entropy probes learn to approximate that uncertainty from internal activations \citep{kossen}. Our supervision is a match to reference answers. The two targets diverge when a model gives the same wrong answer repeatedly. Our sampling baseline also uses string-level clusters, a more restrictive approximation than semantic entailment.

Evidence: [lit](#lit), [sampling](#sampling).

### 02_related_work, paragraph 2

> \paragraph{Reading a model across layers.} Hidden-state classifiers have recovered information about the truth of supplied statements \citep{azaria}. Generating an answer changes the problem because the model chooses both the claim and its wording. In a study of generated answers, \citet{orgad} found that truth-related signals can concentrate at particular tokens and generalization depends on the skill involved. We therefore specify the readout positions and examine transfer as a separate test. The logit lens reads an intermediate state through the model's own vocabulary head. A tuned lens learns a layer-specific affine correction to approximate the final predictive distribution \citep{belrose}. TriLens constructs depth profiles of entropy from attention, feed-forward and residual readouts \citep{trilens}. We combine answer-conditioned rank and probability with entropy and write magnitude, and test whether these summaries improve the ranking obtained by a regularized probe with access to thousands of hidden coordinates. The combined reader uses a learned vocabulary projection and nonlinear summaries that can expose distinctions a linear classifier on sampled states may miss. We have no matched TriLens experiment. Differences in corpus, generator and target preclude head-to-head comparisons with externally reported AUROCs.

Evidence: [lit](#lit), [trajectory](#trajectory), [hidden](#hidden).

### 02_related_work, paragraph 3

> \paragraph{Intervening and acting on scores.} The consequences of activation patching depend on the replacement distribution, metric and site \citep{patch}. We compare real donor activations and norm-matched noise at the same site. A distinct operational use of a detector is to decline high-risk examples. Selective classification formalizes this as a trade-off between risk and the fraction accepted \citep{selective}. Replacing an answer places an additional burden on the score. In reasoning tasks, self-correction without external feedback can degrade accuracy \citep{correction}. Here we examine separately the availability of a correct alternative and the ranking of candidates within its pool.

Evidence: [lit](#lit), [patch](#patch), [gate](#gate).

### 02_related_work, paragraph 4

> \paragraph{Evaluation and cost.} Shared entities and near-duplicate questions can make random splits optimistic. Preprocessing before a split can also transfer information about the evaluation distribution \citep{leakage}. Our design groups related questions, fits PCA within training folds and identifies remaining shared feature statistics. Low-bit representations can reduce the memory required for model weights \citep{nf4}. Additional forward passes, vocabulary projections and repeated decoding still incur costs, which we measure on the device used for the end-to-end detector.

Evidence: [lit](#lit), [groups](#groups), [surface](#surface), [time](#time).

### 03_problem_and_protocol, paragraph 1

> \section{Problem setting, data and evaluation protocol} Let $q$ be a closed-book question, $a$ the greedy answer produced by a fixed language model, and $G(q)$ its set of reference aliases. We train a score $s(q,a)$ whose larger values indicate greater risk of a reference mismatch. AUROC estimates the probability that a randomly chosen unmatched answer receives a higher score than a matched answer, counting ties as one half. This target depends on both the generator and the rule used to recognize a correct answer.

Evidence: [qa](#qa), [metrics](#metrics).

### 03_problem_and_protocol, paragraph 2

> \paragraph{Generation and labels.} We use 3,000 questions each from the PopQA test set and the TriviaQA unfiltered, no-context validation set \citep{popqa,triviaqa}. The supplied loader reads examples in dataset order up to a per-source cap. This is a convenience sample. The prompt contains a question prefixed by \texttt{Q:} and a newline followed by \texttt{A:}. Phi-2 has 32 decoder blocks of width 2,560. The loader requests 4-bit NormalFloat weights, double quantization and half-precision computation. Decoding is greedy, with a limit of 12 new tokens. The first decoded line is stripped and the dataset builder filters recognized refusal phrases. Dataset revisions and an original run manifest would be needed to reconstruct the precise acquisition history from scratch.

Evidence: [qa](#qa), [lens](#lens), [repdesign](#repdesign).

### 03_problem_and_protocol, paragraph 3

> All three experiments use the same short-answer prompt, greedy decoding limit and bidirectional reference matcher. The replications exclude refusals and explicitly exclude empty normalized answers before fitting any detector. The implementation lowercases strings and removes articles, punctuation and excess whitespace. It accepts a response if either its normalized string contains a nonempty normalized alias or that alias contains the response. The rule can accept a short fragment and can miss a correct paraphrase. In particular, the function checks that the alias is nonempty before substring matching, leaving empty normalized predictions vulnerable to vacuous matches. The original Phi-2 match rate differs substantially by source (Table~\ref{tab:composition}). \input{tables/composition}

Evidence: [qa](#qa), [repdata](#repdata).

### 03_problem_and_protocol, paragraph 4

> \paragraph{Keeping related questions together.} An ordinary stratified split can put one wording of a question in training and another in evaluation. A shared PopQA subject can similarly reward recognition of an entity. The audit links questions that share a nonempty normalized subject or whose normalized question token sets have Jaccard similarity at least 0.8. Connected components keep transitive chains together. The audit found 329 near-duplicate pairs involving 429 examples. Under the older row-stratified procedure the audit counted 193 subject overlaps and 358 near-duplicate overlaps summed across folds. The stored grouping has 5,716 components. This rule captures surface duplication and some entity overlap. TriviaQA lacks comparable subject metadata, and two paraphrases with different vocabulary can escape the rule.

Evidence: [groups](#groups).

### 03_problem_and_protocol, paragraph 5

> A group shuffle split with a 20\% group fraction and seed 42 sets aside the held-out partition. Five stratified group folds partition the 4,815 development answers. Within each outer training set, three group folds select model settings by validation AUROC. Each outer validation example receives a score from a model fitted without its group. Historical Phi-2 analyses refit on the development data before scoring the held-out partition. The paired Phi-2 experiment (K10) and replications (K13) use development data exclusively. The outer stratification was constructed on Phi-2 labels. K13 preserves those assignments after its exclusions and uses the new generator's labels for inner stratification. The archived K10 design designated the full-hidden contrast as primary before fitting. K13 retained that comparison. The 1,185 held-out answers have disjoint group IDs. Investigators repeatedly evaluated this partition, including after extending regularization and network grids. It supports comparison on a common partition with some exposure to earlier results.

Evidence: [groups](#groups), [repdata](#repdata), [train](#train).

### 03_problem_and_protocol, paragraph 6

> \paragraph{Estimands and uncertainty.} We report the mean and sample SD of the five outer AUROCs, the AUROC after pooling raw outer scores, and the AUROC after pooling fold-specific percentile ranks. For a fold of size $n_f$ and average rank $r$ for ties, K10 and K13 use $(r-0.5)/n_f$. The earlier V3 analysis uses $(r-1)/(n_f-1)$. Pooled raw scores compare answers scored by different fitted models. Ranking within each fold reduces sensitivity to offsets across models while changing the cross-fold ordering. Held-out AUROC needs no such alignment. Our primary estimand is raw pooled AUROC for the combined full hidden and trajectory reader minus raw pooled AUROC for the full hidden-only reader. PCA-256 and last-block comparisons are supporting analyses. Percentile intervals use 2,000 resamples of whole connected components within each model (seed 1010 for K10/K13). Paired differences reuse the same groups for both models. Intervals condition on the fitted predictions and exclude training uncertainty. The V3 report counts 84 pairwise comparisons across models, subsets, selective risk, first differences and candidate selection. All marginal intervals are unadjusted for multiplicity. The additional descriptive analyses extend beyond that count. We interpret their sizes and precision together.

Evidence: [increment](#increment), [pairs](#pairs), [metrics](#metrics).

### 03_problem_and_protocol, paragraph 7

> \paragraph{Audit of the target.} A label-stratified audit of 100 Phi-2 answers sampled 25 of 95 unmatched cases flagged by a lenient matcher, 55 of the remaining 4,383 unmatched cases, and 20 of 1,522 matched cases. The annotations were LLM-drafted and human-reviewed. The deposited sheets contain identical final labels. The pre-review version needed to reconstruct draft--review agreement is missing. Consequently we use the final judgments for stratified estimates and provide no inter-annotator statistic. Weighting the two unmatched strata by population size gives an estimated 67.5\% incorrect, 26.9\% ambiguous and 5.6\% correct among heuristic errors. The corresponding interval for the incorrect fraction is 55.0--79.7\%. Performance against the heuristic thus answers a narrower question than expert adjudication of factual truth.

Evidence: [audit](#audit).

### 04_methodology, paragraph 1

> \section{Trajectory and hidden-state readers} \paragraph{Model-specific vocabulary readouts.} For a generator of width $d$ and depth $L$, let $h_{\ell,t}\in\mathbb R^d$ denote the state at block $\ell\in\{0,\ldots,L-1\}$ and position $t$. Each block has its own low-rank residual translator. Given down and up matrices $D_\ell\in\mathbb R^{r\times d}$ and $U_\ell\in\mathbb R^{d\times r}$ and bias $b_\ell$, its vocabulary readout is \[  T_\ell(h)=h+U_\ell D_\ell h+b_\ell,\qquad  p_{\ell,t}=\operatorname{softmax}\!\left(\operatorname{Head}(\operatorname{Norm}_f(T_\ell(h_{\ell,t})))\right). \] The normalization and vocabulary head belong to the frozen generator. Initializing the up projection to zero makes the translator initially the identity. For a batch of $B$ texts the training loss sums $\mathrm{KL}(p_{*,it}\Vert p_{\ell,it})/(BL)$ over texts $i$, positions $t$ and layers, with $p_{*,it}$ the generator's final distribution. Phi-2 uses the hidden-state tuple at index $\ell+1$ and has no separate KL padding mask. The replications mask padding and capture the raw final block output so that the lens applies the final normalization exactly once. Appendix~\ref{app:replication} describes training and validation for each generator.

Evidence: [lens](#lens), [replens](#replens).

### 04_methodology, paragraph 2

> \paragraph{Four measurements per layer.} The extractor tokenizes the generated answer with a leading space and teacher-forces its first $m\leq8$ tokens after a prompt of length $P$. The state at $t_j=P-1+j$ predicts answer token $a_j$ for $0\leq j<m$. With $u_{\ell,t}$ the MLP output and $H(p)=-\sum_v p(v)\log(p(v)+10^{-12})$ the numerically stabilized entropy in nats, the four channels are \begin{align}  P_\ell &= \exp\!\left[m^{-1}\sum_j\log\max\{p_{\ell,t_j}(a_j),10^{-12}\}\right],&  H_\ell &=m^{-1}\sum_j H(p_{\ell,t_j}),\\  M_\ell &=m^{-1}\sum_j\Vert u_{\ell,t_j}\Vert_2,&  R_\ell &=\max_j\sum_v{\bf 1}\{p_{\ell,t_j}(v)>p_{\ell,t_j}(a_j)\}. \end{align} The full trajectory concatenates the channels in the order $P,H,M,R/50000$. The probability channel measures geometric mean support across answer tokens. The rank channel records the worst-ranked token, with rank zero for a top prediction. There are $4L$ features: 128 for Phi-2 and Mistral, 144 for Qwen. The last-layer control uses the final value of each channel.

Evidence: [trajectory](#trajectory), [repdesign](#repdesign).

### 04_methodology, paragraph 3

> \paragraph{Compact trajectory.} For $d_\ell=P_{\ell+1}-P_\ell$, the crystallization descriptor is the earliest $\ell/L$ from which $P_k\geq0.5$ at every remaining layer, with value one if no such layer exists. The smoothness descriptor is $\max_\ell|d_\ell|/\sum_\ell|d_\ell|$ (zero for total variation below $10^{-8}$). Large values correspond to concentrated changes. The third descriptor standardizes $M_{j^*}$ at $j^*=\arg\max_\ell d_\ell$, the lower index of the largest signed jump. The other three record whether the first answer token appears in the top ten in the first $\lfloor0.33L\rfloor$ blocks, final entropy and scaled final rank. The K13 compact reader estimates the layerwise MLP norm moments on training rows. The earlier Phi-2 compact experiment used moments pooled across the archived trajectories. The full trajectory requires no such moments.

Evidence: [compact](#compact), [repdesign](#repdesign).

### 04_methodology, paragraph 4

> \paragraph{Static hidden features.} At each of eight sampled depths, the probe takes two vectors from the model's hidden-state tuple. The positions are $t_0-1$ (the penultimate prompt token) and $t_{m-1}$ (the position predicting the final tracked answer token). The single-layer reader takes the two vectors from the last block. The full reader concatenates all sixteen vectors, giving 40,960 coordinates for Phi-2, 32,768 for Qwen and 65,536 for Mistral. The Qwen and Mistral probes use the returned, normalized final hidden state at the last block. The lens uses the separately captured raw output there. The term \emph{full hidden} refers to the unreduced concatenation at these selected sites.

Evidence: [hidden](#hidden), [repdesign](#repdesign).

### 04_methodology, paragraph 5

> \paragraph{Fitting the paired readers.} Within each training split, we center the hidden block and express it in the nonzero principal axes of its training Gram matrix. Keeping its entire numerical span preserves the training representation up to rotation and numerical tolerance. For PCA-256 we retain only the leading 256 axes. We project validation rows relative to the training mean and axes. Each hidden block is divided by the root mean squared training row norm. Each trajectory coordinate is standardized on training rows and the block is divided by $\sqrt{4L}$. Thus a block with many coordinates does not acquire a large total scale solely from its width. For transformed hidden and trajectory vectors $x$ and $z$, the combined decision score is \[  s(x,z)=\beta_0+\beta_h^\top x+\beta_t^\top z. \] The control omits $z$. Both readers minimize class-balanced logistic loss with an L2 penalty on the coefficients and an intercept. Equalizing block scales matters because the penalty depends on the coordinates in which the reader is fitted.

Evidence: [repdesign](#repdesign).

### 04_methodology, paragraph 6

> For each reader and outer fold, three shuffled stratified group folds select $C\in\{0.01,0.1,1,10,100\}$ by mean inner AUROC (seed 1010, first maximum in ascending grid order). All transformations are fitted again on the outer training fold. Phi-2 used L-BFGS. Qwen and Mistral used Newton-CG with the same objective, tolerance $10^{-8}$ and limit of 3,000 iterations. The compact and last-layer K13 controls use the same classifier and search. The earlier Phi-2 studies used separate trajectory networks, hidden-state standardizers and grids, documented in Appendix~\ref{app:settings}.

Evidence: [repdesign](#repdesign), [train](#train).

### 05_results, paragraph 1

> \section{Results} \subsection{Incremental value on Phi-2 and cross-model replication}\label{sec:replication} We used Qwen2.5-3B and Mistral-7B-v0.3 to test whether the paired Phi-2 result persisted under a change of model family, including a change in network depth or width. Each base model generated fresh answers to the 4,815 development questions. We trained a lens for each generator on generic text, then evaluated its readers on the archived group folds. This design holds question membership and source composition nearly fixed while allowing the generator to change which answers receive error labels.

Evidence: [repdata](#repdata), [repdesign](#repdesign).

### 05_results, paragraph 2

> Qwen excluded one refusal and one empty normalized answer. Mistral excluded two of each. All six exclusion records concerned TriviaQA. Qwen contributed 4,813 answers from 4,570 groups, including 3,356 reference mismatches. Mistral contributed 4,811 answers from 4,568 groups, with 2,896 mismatches. Phi-2 contributed all 4,815 answers from 4,572 groups, with 3,615 mismatches. Every comparison within a model uses exactly the same scored rows. \input{tables/cross_auc}

Evidence: [repdata](#repdata), [increment](#increment).

### 05_results, paragraph 3

> The full hidden-state probe on Phi-2 reached 0.81028 pooled out-of-fold AUROC. The standalone trajectory reader reached only 0.77978, yet adding its features raised the probe to 0.82134. On Qwen and Mistral the standalone trajectory already exceeded the full hidden probe. Combining the representations further improved the ranking in each case (Table~\ref{tab:cross_auc}). The primary paired gains were 0.01106, 0.03360 and 0.03609 for Phi-2, Qwen and Mistral, respectively. Each marginal interval lay above zero (Table~\ref{tab:primary}). These are within-generator comparisons. Absolute AUROCs across columns concern different generated answers and different distributions of errors. \input{tables/primary}

Evidence: [increment](#increment).

### 05_results, paragraph 4

> \begin{figure}[htbp]\centering\includegraphics[width=.83\linewidth]{figures/paired_trajectories.pdf} \caption{Change in raw pooled out-of-fold AUROC after adding the full trajectory to each hidden representation. Points compare readers on identical answers within a generator. Bars are marginal 95\% paired group-bootstrap intervals conditional on the fitted scores. Zero denotes no change.}\label{fig:forest}\end{figure} Adding the trajectory improved the PCA-256 and final-block readers in all three model families (Figure~\ref{fig:forest} and Appendix Table~\ref{tab:supporting}). Every primary within-fold difference was positive. Within-fold rank normalization also preserved the gain (Appendix Tables~\ref{tab:cross_pooling} and~\ref{tab:cross_folds}). The folds share training examples.

Evidence: [increment](#increment).

### 05_results, paragraph 5

> \paragraph{Where did the gains occur?} For Qwen the observed full-probe gain was 0.0120 within PopQA and 0.0552 within TriviaQA. For Mistral it was 0.0041 and 0.1054, respectively (Table~\ref{tab:cross_source}). Pooled AUROC includes comparisons between answers from different sources and therefore need not equal a weighted mean of the two source AUROCs. Both replications show the larger within-source improvement on TriviaQA. The experiments did not test a source-by-representation interaction. Source differences in wording, answer form, or which answers each generator gets wrong could contribute. \input{tables/cross_source}

Evidence: [crosssource](#crosssource).

### 05_results, paragraph 6

> \subsection{What the earlier Phi-2 comparisons establish} The historical experiment used nonlinear trajectory readers and repeatedly examined the same 1,185 held-out answers. Its separate readers address what the trajectory retains. The 128-feature reader reached 0.7952 AUROC against 0.6738 for its last-layer control. The six descriptors reached 0.7070 against 0.6986 for the surface baseline. The full hidden probe reached 0.8233, exceeding the standalone 128-feature reader by 0.0281. These historical fits use different preprocessing and regularization from the paired development experiment. They give no held-out estimate for the combined reader.

Evidence: [metrics](#metrics), [pairs](#pairs).

### 05_results, paragraph 7

> The ablations suggest one reason to keep the entire profile. Removing MLP norm reduced mean fold AUROC from 0.7804 to 0.7615 in an earlier fit. Replacing levels with first differences also reduced raw pooled AUROC. Surface features improved the compact reader appreciably, while their effect on the full trajectory was small and uncertain. Correlated channels, truncation and sensitivity to heuristic labels qualify any attribution to a particular feature. Appendix~\ref{app:legacy} gives the paired comparisons, popularity strata, selective prediction curves, calibration and label-noise analyses for these Phi-2 experiments.

Evidence: [importance](#importance), [surface](#surface), [noise](#noise), [select](#select).

### 06_causal_analysis, paragraph 1

> \section{Intervening at the peak confidence jump} A landmark in a probability trace need not identify a computation whose factual content can be transferred. In a separate Phi-2 experiment, we examine pairs of correct and incorrect generations for different subjects under the same relation template. Sampling 400 of the 455 archived pairs with seed seven reproduces the prompt sequence for the principal run. A shared template controls aspects of wording while allowing familiarity and answer tokens to differ. For each correct donor, we compute its own answer trajectory and select $j^*$, the lower index of its largest signed probability increase. This peak can differ from the suffix-threshold crystallization descriptor.

Evidence: [patch](#patch), [compact](#compact).

### 06_causal_analysis, paragraph 2

> At the donor's final prompt position we capture the MLP output. A hook replaces the corresponding output in the incorrect recipient at its first-answer prediction position. Two control patches use real donor outputs at other layers. Another replaces the peak-layer vector by norm-matched noise. Attention-output, neighboring-layer window and whole-block interventions examine how the result depends on the granularity of replacement.

Evidence: [patch](#patch).

### 06_causal_analysis, paragraph 3

> The recorded answer-change flag is a composite. It fires when the first-token argmax changes, when probability on the original incorrect token falls by at least 0.10, or when probability on the donor's correct token rises by at least 0.05. An answer can count as changed even with the same top token. Moreover, a token appropriate to the donor subject can be wrong for the recipient. The endpoint measures local disruption and donor-token movement. Factual correction would require scoring the recipient's complete answer. \begin{figure}[htbp]\centering\includegraphics[width=.76\linewidth]{figures/patching.pdf} \caption{Composite response rates and recorded marginal bootstrap intervals from the four patching runs. The MLP and attention results share 400 pairs. Window and residual conditions use 120 pairs. Random-layer controls include two trials per recipient.}\label{fig:patch} \end{figure}

Evidence: [patch](#patch).

### 06_causal_analysis, paragraph 4

> For the 400-pair MLP run, 27.5\% respond at the selected layer versus 11.6\% of 800 random-layer patches. Norm-matched noise at the selected layer yields 35.5\%. Restricting the endpoint to top-token changes yields 83/400 for the donor and 114/400 for noise (Appendix Table~\ref{tab:patch_endpoints}). The attention intervention has smaller effects in all three conditions. The paired target-minus-noise difference for attention is $-1.0$ percentage point [$-4.5$, 2.5]. The window pilot increases both donor and noise response. Replacing the entire block makes nearly every recipient respond, including every noise control. These results support sensitivity to the site and extent of replacement. They leave the transfer of specific factual content unestablished. Norm matching preserves magnitude while scrambling direction, and both interventions can move a state outside its usual conditional distribution. Reusing a recipient across random controls makes independent-trial tests inappropriate.

Evidence: [patch](#patch).

### 07_gated_correction, paragraph 1

> \section{Detection-gated answer correction}\label{sec:correction} A score can identify questions on which resampling is worth considering without identifying which alternative to return. We test these decisions on Phi-2 using an earlier six-feature classifier and its 1,200-example test split. This classifier predates the nested-grid refit in Table~\ref{tab:detectors}. For a score above the gate, the policy replaces the greedy answer by the sampled candidate with the lowest predicted error. Up to five continuations are sampled at temperature 0.8 with a 12-token cap. Five questions yielded four candidates. The greedy answer has no guaranteed place in the pool. Candidates were generated in advance, allowing identical pools to be evaluated under every gate. \input{tables/correction}

Evidence: [gate](#gate), [candidate](#candidate).

### 07_gated_correction, paragraph 2

> The ungated selector fixes 53 errors and loses 128 correct answers. Raising the gate to 0.70 reduces both kinds of change, leaving eight fixes and fourteen losses. Relative to leaving answers alone, the resulting change is $-0.50$ percentage points with a paired example-bootstrap interval of [$-1.33$, 0.25]. The threshold sweep is descriptive on this split. A gate can improve on unconditional replacement while still reducing accuracy relative to greedy decoding.

Evidence: [gate](#gate).

### 07_gated_correction, paragraph 3

> Only 169 of 896 initially incorrect answers have any reference-matching alternative in their sampled pool. That limits the gain even with an oracle. Among initially incorrect PopQA answers, a correct alternative occurs in 15.8\% of 488 pools, versus 22.5\% of 408 TriviaQA pools. The corresponding PopQA rates are 13.4\%, 11.7\% and 23.3\% from low to high popularity. These are opportunities for correction under this particular sampler, not direct measurements of stored knowledge. We then restrict to the 351 questions with both matched and unmatched candidates. For each question, we compute the AUROC of negative error score against candidate correctness and average equally over questions. This gives 0.4891 [0.4499, 0.5271]. The original greedy scores discriminate across all 1,200 questions at 0.7254 [0.6903, 0.7586]. These intervals resample questions. Selecting the lowest-risk candidate succeeds on 37.6\% of mixed pools, versus 42.9\% expected under uniform within-pool choice. Across-question difficulty could account for part of the detector's performance. This experiment cannot establish the candidate-ranking ability of RTA-128 or the full probe.

Evidence: [gate](#gate), [candidate](#candidate).

### 08_deployment, paragraph 1

> \section{Resource-efficient deployment}\label{sec:deploy} The full hidden-state probe from the historical Phi-2 comparison requires internal vectors but no learned lens or alternative generations. After greedy decoding, the implementation retokenizes the extracted answer and makes one additional teacher-forced model pass to obtain the two probe positions at each selected layer. It applies the saved development standardizer and linear coefficients. The single pass refers to detection after the answer is available. Generation still requires autoregressive decoding. Matching the 12-token generation cap, eight-token feature cap and penultimate-prompt indexing recovers the offline AUROC of 0.8233 on fresh outputs from the same 1,185 questions. The mean absolute difference between the new and archived probe scores is 0.00091, despite agreement in AUROC. This tests implementation fidelity on known questions. \input{tables/latency}

Evidence: [deploy](#deploy).

### 08_deployment, paragraph 2

> On a 4\,GB GeForce RTX 2050 with a Ryzen 7 5800HS CPU and about 15.4\,GB of system RAM, the benchmark cycles the order of three modes on each query, synchronizes the GPU for timing and warms up on ten other queries before measuring 150. The laptop is on AC power. Median generation time is 0.914\,s. Generation plus the probe takes 1.055\,s. The median within-query difference is 0.138\,s [0.133, 0.143]. Mean peak allocated GPU memory increases by about 6.3\,MB. The full lens timing path takes 1.308\,s end to end and adds a paired median 0.389\,s. It uses the compact classifier and a 12-token extraction limit. Assigning it the K6 RTA-128 accuracy would combine different systems. Timings exclude model loading and do not measure concurrent throughput.

Evidence: [time](#time).

### 08_deployment, paragraph 3

> \paragraph{Sampling and transfer.} Five temperature-0.8 continuations on a Kaggle T4, limited to eight new tokens each, give a strict string-cluster entropy of 0.6619 AUROC. Grouping by a normalized three-word prefix gives 0.5915. Merging strings under containment raises AUROC to 0.7175. Entropy is $-\sum_c(n_c/k)\log(n_c/k)$ over observed clusters. String clustering can split paraphrases or merge distinct answers. Median latency is 2.995\,s on the T4. The aligned probe exceeds strict cluster entropy by 0.1614 [0.1240, 0.1991] on matched held-out rows in a separate 5,000-draw paired example bootstrap. This compares risk rankings with common labels. A separate 100-query RTX sampling benchmark gives 3.898\,s. Different devices, decoding limits and question sets preclude a matched speedup estimate.

Evidence: [sampling](#sampling).

### 08_deployment, paragraph 4

> Without refitting, the position-aligned probe reaches 0.7191 [0.6876, 0.7492] on 1,000 SciQ test questions \citep{sciq}. A case-insensitive substring check against the reference labels 554 generated responses as errors. In the 12-token baseline analysis, mean token negative log probability scores 0.5050 while summed negative log probability scores 0.6951. Token length alone attains 0.7285, numerically above the aligned probe. In an exploratory comparison on the same 1,000 generations, probe minus token length is $-0.0094$ [$-0.0392$, 0.0196] (5,000 paired question resamples). The interval permits an advantage for either reader. Summation retains answer length, making the definition of confidence consequential on this transfer task. A change of task also changes the interpretation of a numerical risk score. Figure~\ref{fig:cost} identifies the hardware and dataset associated with each measurement. \begin{figure}[htbp]\centering\includegraphics[width=.67\linewidth]{figures/cost.pdf} \caption{Measured operating points. Horizontal bars span latency quartiles and vertical bars show each run's marginal 95\% AUROC interval. The two RTX points concern different datasets. The T4 sampling point uses shorter generations. Connecting these points would suggest a trade-off under matched conditions that the experiments did not measure.}\label{fig:cost}\end{figure}

Evidence: [sciq](#sciq), [time](#time).

### 09_discussion, paragraph 1

> \section{Discussion} A trajectory can help a linear probe even when the trajectory is a weaker predictor by itself. Phi-2 illustrates the point: a probe retaining hidden-state directions ranks mismatches more accurately than the standalone trajectory, yet its ranking improves when the two blocks are fitted together. The same paired comparison has a positive outcome on Qwen and Mistral, where the standalone ordering reverses. The relevant empirical claim is about the change in discrimination after adding a specified readout to a specified classifier.

Evidence: [increment](#increment).

### 09_discussion, paragraph 2

> What might the readout supply? A hidden probe samples two positions at eight depths. The trajectory follows all blocks, incorporates MLP writes, aggregates over the tracked answer tokens and evaluates the actual emitted token against its vocabulary competitors. Two representations with similar projection on a linear probe can differ in how strongly a generated token outcompetes alternatives. A trajectory can thus make part of the generator's computation more accessible to a linear reader. This explanation involves layer coverage, position coverage, learned vocabulary projections and nonlinear aggregation. Our comparisons do not isolate their individual contributions or establish information-theoretic independence.

Evidence: [trajectory](#trajectory), [repdesign](#repdesign), [review](#review).

### 09_discussion, paragraph 3

> The distinction between ranking questions and choosing among answers matters in practice. The compact detector could separate questions by risk yet failed to select reference-matching alternatives reliably within a question. The patching controls likewise show that disrupting a high-sensitivity layer can change a token without transferring the desired fact. The laptop experiment measures a useful low-overhead hidden-only implementation. The extra accuracy of the combined reader has no matched latency measurement. Choosing which detector to deploy requires both the operating cost and the consequence of the intended action.

Evidence: [candidate](#candidate), [patch](#patch), [deploy](#deploy), [time](#time).

### 10_limitations, paragraph 1

> \section{Limitations} The three generators share the PopQA and TriviaQA development questions and outer folds. Each replication starts from a question pool assembled in the original Phi-2 study and fits its own readers. This replicates a comparison across model families within two benchmarks. It leaves performance on unseen question sources, cross-model transfer of one fitted detector, and long-form generation unresolved. No prospectively locked independent evaluation was conducted (K11). The historical Phi-2 held-out set informed repeated analyses and extensions of search grids. Overlap with pretraining is unknown. Grouping addresses lexical duplication and recorded subjects, but incomplete entity metadata and paraphrases can leave related questions in different groups.

Evidence: [groups](#groups), [repdata](#repdata), [review](#review).

### 10_limitations, paragraph 2

> Normalized alias containment can accept underspecified fragments and reject valid paraphrases. The short decoding limit can change both the available evidence and the assigned label. The earlier audit comprised 100 LLM-drafted, human-reviewed Phi-2 judgments. No independent blinded human annotation study was conducted (K12), including for the replication outputs. Models generate different answers, with different error rates and exclusion patterns. Source-specific differences in gains are descriptive. An absolute AUROC difference between generators cannot establish a quality ranking.

Evidence: [qa](#qa), [audit](#audit), [noise](#noise), [repdata](#repdata).

### 10_limitations, paragraph 3

> All primary intervals resample connected components with fitted predictions fixed. They omit uncertainty from retraining the lenses, selecting hyperparameters again or drawing an entirely new benchmark. Intervals are marginal, including those for the supporting probes. Fold estimates have overlapping training samples. Numerical solvers differ between Phi-2 and the replications even though the objective is shared. The primary full-trajectory comparisons fit their transformations on training folds, whereas some historical controls use shared feature statistics. The experiments cover three quantized base models with one short-answer prompting scheme. Neither scaling to larger models nor equivalence across quantization settings follows from the observed gains.

Evidence: [increment](#increment), [repdesign](#repdesign), [grid](#grid).

### 10_limitations, paragraph 4

> The mechanistic, correction and deployment studies concern Phi-2 under separate protocols. Donor replacement and random directions can both produce off-distribution activations. A first-token change is insufficient evidence of corrected factual content. Correction was tested with one compact selector, and the original timing measurements do not cover the combined readers on Qwen or Mistral.

Evidence: [patch](#patch), [gate](#gate), [deploy](#deploy), [time](#time).

### 11_conclusion, paragraph 1

> \section{Conclusion} Adding layerwise trajectory features to a full hidden-state logistic probe improved out-of-fold detection of reference mismatches on Phi-2, Qwen2.5-3B and Mistral-7B-v0.3. The gain persisted for single-layer and PCA-reduced controls. Its size depended on the source of the questions, particularly for Mistral. These comparisons support predictive complementarity on the shared benchmarks. The evidence for detecting risky answers is stronger than the evidence for identifying a transferable factual mechanism or selecting a correct replacement.

Evidence: [increment](#increment), [crosssource](#crosssource), [candidate](#candidate), [patch](#patch).

### 11_conclusion, paragraph 2

> \paragraph{Reproducibility.} The archived predictions identify each question, group and outer fold. The analysis scripts replay all primary and supporting intervals, reconstruct fold and source summaries, and generate the paper's exhibits on CPU. The K13 result exports include protocol and data hashes, model revisions, fold-level searches and lens diagnostics. The full successful notebooks and their logs are retained for provenance. Appendix~\ref{app:replication} distinguishes what can be checked from the exports from what would require the original extraction files.

Evidence: [repdesign](#repdesign), [repdata](#repdata), [replens](#replens).

### 11_conclusion, paragraph 3

> \paragraph{Ethics and broader impact.} A risk ranking can prioritize answers for verification. A low score can also lend credibility to a consistently generated falsehood. A threshold chosen on popular entities may disproportionately reject correct answers about less familiar ones. Applications should measure errors among both accepted and rejected answers on their own population and provide a way to verify or contest a decision.

Evidence: [review](#review), [dataset](#dataset), [select](#select).

### details, paragraph 1

> \section{Historical Phi-2 configurations and robustness analyses}\label{app:settings} \paragraph{Fitting the readers.} In the historical Phi-2 experiment, each trajectory network uses one hidden layer of width 8, 16, 32 or 64. Seven learning rates span $10^{-5},3\cdot10^{-5},10^{-4},3\cdot10^{-4},10^{-3},3\cdot10^{-3},10^{-2}$. Four positive-weight multipliers (0.5, 1, 2 and 3) give 112 candidate settings. Training uses Adam, shuffled batches of 64 and 150 epochs. The RTA-6 run resumed from cached inner-search winners. For other expanded-grid fits the scripts aggregate inner-validation AUROCs across development splits for the final setting. Each deployment refit uses its own training statistics. Original class weights and the absence of a separate calibration fit matter when interpreting thresholds.

Evidence: [train](#train).

### details, paragraph 2

> The historical full probe uses balanced logistic regression with the L-BFGS solver and 2,000 iterations allowed. The final unreduced search includes inverse penalties $10^{-6},10^{-5},10^{-4},10^{-3}$. All five outer fits select $10^{-4}$. The 256-component model and layer-31 probe use the longer grid from $10^{-4}$ through $10^{2}$ in powers of ten. The PCA fit precedes standardization of the resulting coordinates. Earlier globally fitted PCA predictions serve only as a historical sensitivity. A global covariance matrix can contain information about the evaluation questions even when it uses no labels.

Evidence: [hidden](#hidden), [grid](#grid).

### details, paragraph 3

> \paragraph{Historical trajectory and surface controls.} The trajectory networks use a ReLU hidden layer and a sigmoid output with weighted binary cross-entropy. The positive weight is the negative-to-positive count ratio times a tuned scale. Question-side controls include character and word counts, dataset, log-transformed popularity and subject frequency. Answer-side features encode character and token counts, reaching the decoding cap, question--answer word-set overlap (Jaccard at least 0.4), and a 51-way first-token bucket. Historical subject frequencies use the whole corpus and the top-50 token dictionary uses all development answers. The three simple risk signals are negative peak answer probability across layers, mean entropy across layers, and final-layer mean negative log answer-token probability.

Evidence: [surface](#surface), [train](#train).

### details, paragraph 4

> \paragraph{Later confound runs.} The historical V3 paired analysis predates the K8/K9 regularization checks. K8 held-out AUROCs are 0.6303 for the three-score regression, 0.6712 for question features, 0.6346 for answer features and 0.6999 for their surface union. K9 expands the latter grid to $10^4$ and again scores 0.6999. Its final selected value is at the upper search boundary. Table~\ref{tab:paired} retains the paired comparisons against the V3 predictions. A confidence interval for their difference cannot be transferred to a different fit even when the point estimates are close.

Evidence: [grid](#grid).

### details, paragraph 5

> \paragraph{How to reproduce a ranking.} Join each saved score to its example index in the labeled dataset. Check for duplicate or missing indices and verify that connected components do not cross the evaluation boundary. For each development fold, rank its held-back scores with average ranks for ties, then concatenate folds for rank-pooled AUROC. Compare raw scores for the held-out set. To reproduce a paired interval, draw components with replacement within the analysis population, include all rows of every drawn component with multiplicity, evaluate both models on the same rows, and take the 2.5th and 97.5th percentiles of the replicate differences. Discard draws lacking either class. The analysis leaves model fitting fixed.

Evidence: [groups](#groups), [metrics](#metrics), [pairs](#pairs).

### details, paragraph 6

> \input{tables/calibration} \paragraph{Calibration estimands.} For a probability $s_i$ and label $y_i$, the Brier score is $n^{-1}\sum_i(s_i-y_i)^2$. Expected calibration error (ECE) weights $|\bar s_b-\bar y_b|$ by the fraction of answers in each bin $b$. ECE varies with binning. Both measures here concern heuristic errors under the observed prevalence. A class-balanced probe trained for ranking can incur large probability loss. For instance, the PCA probe ranks answers well but assigns a mean score near one half on this predominantly unmatched set.

Evidence: [calibration](#calibration).

### details, paragraph 7

> \begin{figure}[htbp]\centering\includegraphics[width=.82\linewidth]{figures/detectors.pdf} \caption{Held-out detector AUROC on identical questions. Individual intervals describe uncertainty for each fixed detector. Paired differences in Table~\ref{tab:paired} are the relevant comparisons between detectors.}\end{figure}

Evidence: [metrics](#metrics).

### details, paragraph 8

> \section{Source, label and intervention diagnostics} Table~\ref{tab:datasets} reports within-source discrimination for all fifteen readers. The joint reader with surface and compact trajectory inputs gains especially on TriviaQA. The answer-only reader scores below 0.5 on held-out PopQA, illustrating how an aggregate surface baseline can obscure differences in answer style. \input{tables/datasets} Table~\ref{tab:robustness} compares changes in the evaluation population with changes in the target. Restricting to answers below the decoding cap selects a different mix of questions. The last three columns keep the score vector fixed and alter the labels or omit simulated ambiguous cases. Neither comparison estimates the result of generating longer answers. \input{tables/robustness} \paragraph{Interpreting intervention response.} The two 400-pair experiments use the same donor and recipient prompts. Table~\ref{tab:patch} gives trial denominators and the response rates plotted in Figure~\ref{fig:patch}. Table~\ref{tab:patch_endpoints} counts top-token changes separately. For the MLP donor intervention, 27 of the 110 composite responses meet a probability-shift criterion without changing the top token. A test of whole-answer correction would need further generation and scoring. \input{tables/patch} \input{tables/patch_endpoints}

Evidence: [dataset](#dataset), [noise](#noise), [patch](#patch).

### historical_results, paragraph 1

> \section{Additional Phi-2 results on the historical protocol}\label{app:legacy} \paragraph{What is gained by reading the trajectory?} RTA-128 attains held-out AUROC 0.7952, compared with 0.6738 from the four last-layer coordinates (Table~\ref{tab:detectors}). Their paired difference is 0.1214 [0.0882, 0.1574]. The comparison holds the four signal types and classifier family fixed while changing the number of layer observations. It supports retaining intermediate information in this readout. RTA-6 reaches 0.7070. Its difference from the surface baseline is 0.0084 [$-0.0359$, 0.0490], leaving room for a modest effect in either direction. Scalar summaries discard both the depth profile of write magnitudes and the absolute level of confidence through much of the network. \input{tables/detectors}

Evidence: [metrics](#metrics), [pairs](#pairs), [compact](#compact).

### historical_results, paragraph 2

> \paragraph{Standalone hidden-state comparators.} The full linear probe reaches 0.8233 and the fold-strict PCA probe reaches 0.8165. For RTA-128 minus the full probe the paired interval is $-0.0281$ [$-0.0536$,$-0.0028$]. Against the PCA probe the difference is $-0.0213$ [$-0.0465$,0.0018]. The latter interval includes a meaningful trajectory deficit and a small positive effect. Against the single-layer probe the difference is $-0.0060$ [$-0.0329$,0.0219]. These comparisons evaluate alternative readers of the same generator. These historical contrasts use separate readers. The paired development experiment in Table~\ref{tab:primary} evaluates their combination. Table~\ref{tab:paired} gives the complete pooled contrasts. \input{tables/paired}

Evidence: [metrics](#metrics), [pairs](#pairs), [hidden](#hidden), [increment](#increment).

### historical_results, paragraph 3

> Regularization matters when the number of hidden coordinates exceeds the number of training answers. An earlier grid stopped at $C=0.01$ and the full probe scored 0.7880 on the same held-out partition. Extending the grid selected $10^{-4}$, and a further extension retained that interior value. A comparison restricted to the earlier grid would have reversed the ordering of the full probe and RTA-128. Score scales also vary across fits. For RTA-128, pooling raw development predictions yields 0.7685 while pooling fold percentiles yields 0.7858. The SD across folds describes fold heterogeneity, not a confidence interval for another training run.

Evidence: [grid](#grid), [metrics](#metrics).

### historical_results, paragraph 4

> \paragraph{Metadata, dataset and popularity.} Adding the surface features to RTA-6 increases held-out AUROC by 0.0859 [0.0589, 0.1171]. The corresponding change for RTA-128 is $-0.0051$ [$-0.0213$, 0.0104]. Conversely, the joint 128-feature-plus-surface classifier exceeds the surface-only regression by 0.0915 [0.0619, 0.1186]. That contrast changes both features and classifier family. Later extended-penalty fits of the surface controls are reported separately in the appendix. Across held-out PopQA answers RTA-128 scores 0.7087 against 0.7610 for the full probe, a paired difference of $-0.0523$ [$-0.0988$,$-0.0072$]. The analogous TriviaQA values are 0.8327 and 0.8523, with difference $-0.0196$ [$-0.0533$,0.0139]. A formal interaction would be needed to establish a difference between the two gaps. Within PopQA, the development trajectory AUROCs rise across popularity terciles (Figure~\ref{fig:subgroups}). Popularity measures exposure only indirectly and differs with relation and answer type. \begin{figure}[htbp]\centering \includegraphics[width=.48\linewidth]{figures/popularity.pdf}\hfill\includegraphics[width=.48\linewidth]{figures/importance.pdf} \caption{Left, PopQA development AUROCs with marginal component-bootstrap intervals. Right, mean AUROC loss after permuting a block of coordinates on outer validation folds. Bars show one fold SD. Importance uses the earlier reduced-grid architecture.}\label{fig:subgroups}\end{figure}

Evidence: [surface](#surface), [pairs](#pairs), [dataset](#dataset), [grid](#grid).

### historical_results, paragraph 5

> \paragraph{Which coordinates carry the signal?} In the fixed reduced-grid ablation, removing rank raised mean fold AUROC from 0.7804 to 0.7906, whereas removing MLP norm reduced it to 0.7615. Permuting the last eight layers reduced AUROC by 0.1443 on average, compared with 0.0423 for the first eight. Permutation disturbs correlations among features and estimates reliance of the fitted classifier. It does not identify a necessary component of factual recall. Replacing each four-channel profile by its 31 consecutive differences gave 0.7645 against 0.7790 for absolute levels in the companion comparison using raw pooled out-of-fold probabilities. The paired change was $-0.0145$ [$-0.0237$,$-0.0053$]. Differencing removes each channel's initial level and changes its conditioning. This experiment cannot distinguish those explanations.

Evidence: [importance](#importance).

### historical_results, paragraph 6

> \paragraph{Coverage and calibration.} Retaining low-scoring answers makes the choice of detector consequential even when no answer is changed (Figure~\ref{fig:risk}). At 20\% coverage, retained accuracy is 66.2\% for RTA-128 and 70.0\% for the full probe. The recorded trapezoidal area under the risk--coverage curve (AURC, lower is better), evaluated every 11 retained answers starting at 11 and including full coverage, is 0.5121 and 0.4946, respectively. The paired full-minus-RTA difference is $-0.01746$ [$-0.03471$,0.00005]. Surface-minus-RTA is 0.06797 [0.04707,0.09185]. These comparisons use the entire curve. Deployment also requires knowing what score warrants action. From the same held-out probabilities, the full probe's mean predicted error is 0.6115 against an observed 0.7283. RTA-128's mean is 0.6823. The ordering by squared probability loss differs from the ordering by AUROC (Table~\ref{tab:calibration}). Class weighting, which changes the fitted prior, is one possible contributor. No recalibrator was fitted on these answers. \begin{figure}[htbp]\centering\includegraphics[width=.69\linewidth]{figures/risk.pdf} \caption{Empirical held-out risk among the lowest-scored answers at each coverage. The horizontal line is full-coverage risk. The first few retained answers can cause large changes at very low coverage.}\label{fig:risk}\end{figure}

Evidence: [select](#select), [calibration](#calibration).

### historical_results, paragraph 7

> \paragraph{Sensitivity to length and labels.} Of 4,815 development answers, 1,728 reach the 12-token cap. Their heuristic error rate is 82.64\%, versus 70.85\% among shorter answers. RTA-128 AUROC is 0.7238 and 0.8044 in these subsets. Conditioning on length changes the population, so this result does not estimate the effect of raising the cap. Dropping 93 development answers flagged by a separate lenient rematching rule changes RTA-128 AUROC from 0.7858 to 0.7897. This narrower check misses ambiguities outside the flag set. Under 50 simulated target perturbations with predictions frozen, the conservative audit-based scenario treats ambiguous cases as acceptable. Mean RTA-128 AUROC falls to 0.6278 and full-probe AUROC to 0.6401. This sensitivity depends on random relabeling within strata. If ambiguous answers concentrate near a score threshold, actual adjudicated AUROC could differ. Candidate-level discrimination presents a further test that holds the question fixed (Section~\ref{sec:correction}).

Evidence: [noise](#noise), [audit](#audit), [candidate](#candidate).

### replication, paragraph 1

> \section{Replication configurations and diagnostics}\label{app:replication} \paragraph{Model and corpus provenance.} The Qwen2.5-3B base checkpoint (revision \texttt{3aab1f1954e9}) has 36 blocks of width 2,048. Its eight zero-based probe blocks are 4, 8, 13, 17, 22, 26, 31 and 35. Mistral-7B-v0.3 (revision \texttt{caa1feb0e54d}) has 32 blocks of width 4,096 and uses 3, 7, 11, 15, 19, 23, 27 and 31, also used for Phi-2. The K13 rule selects block $\lceil jL/8\rceil-1$ for $j=1,\ldots,8$. Each experiment used 4-bit NF4 weights with double quantization and float16 computation. Both replications ran their extraction smoke test on a Tesla T4. The archived GPU environments record PyTorch 2.11.0+cu130, Transformers 4.49.0 and bitsandbytes 0.49.0. The isolated CPU fitting environments record NumPy 2.2.6, SciPy 1.16.3 and scikit-learn 1.7.2. Following a numerical failure in the Mistral fitting environment, the successful workers used single-threaded Newton-CG. Qwen used that same solver configuration. The workers retain the class weights, intercept, penalty, search grid and selection rule.

Evidence: [repdesign](#repdesign).

### replication, paragraph 2

> \paragraph{Lens diagnostics.} The replication lenses each used rank 256, Adam with learning rate $10^{-4}$, two epochs, batches of two and a maximum of 128 tokens. The corpus comprises 2,000 training and 300 validation fragments from separate official WikiText-2 raw splits \citep{wikitext} (dataset revision \texttt{b08601e04326}). The sampler removes normalized exact duplicates across both lists and against development question strings. The last lens agrees with the generator's top-token prediction at 98.07\% of validation positions on Qwen and 98.20\% on Mistral. Figure~\ref{fig:lens} scores the observed next token instead. A lens can track a generator accurately even when the generator predicts that token incorrectly.

Evidence: [replens](#replens).

### replication, paragraph 3

> The historical Phi-2 training command specifies rank 256, 8,000 fragments and five epochs. The training code defaults to a learning rate of $10^{-4}$ and batch size four. The stored diagnostic gives 95.52\% final-layer top-token agreement. Its validation routine draws from the same ordered training-stream constructor. The available artifacts do not establish a disjoint validation corpus or supply the original Phi-2 checkpoint for a weight-hash comparison. \begin{figure}[htbp]\centering\includegraphics[width=.65\linewidth]{figures/lens_replication.pdf} \caption{Top-1 accuracy against the observed next token at each tuned-lens readout on the 300 validation fragments for each replication. Each position with a subsequent token contributes once. The horizontal axis uses actual block indices. These curves assess vocabulary readouts on generic text before factual-answer scoring.}\label{fig:lens}\end{figure}

Evidence: [lens](#lens), [replens](#replens).

### replication, paragraph 4

> \paragraph{Regularization and uncertainty.} Every Phi-2 K10 outer fit selected $C=1$. All full-plus-trajectory fits also selected 1 on Qwen and Mistral. The corresponding full hidden-only fits selected $(1,10,10,10,10)$ on Qwen and 10 in every Mistral fold. Some compact or last-layer controls selected a search boundary. All reported estimates retain their selected settings. Table~\ref{tab:cross_pooling} reports alternative pooling summaries, Table~\ref{tab:supporting} gives supporting intervals, and Table~\ref{tab:cross_folds} gives all paired fold differences. Sampling groups with replacement weights each answer by its group's multiplicity. Within each replicate we compute both AUROCs on those same weighted answers, subtract, and take percentiles across replicate differences. There is no combined estimate across model families. \input{tables/cross_pooling} \input{tables/supporting} \input{tables/cross_folds}

Evidence: [increment](#increment), [repdesign](#repdesign).

### replication, paragraph 5

> \paragraph{What the archive preserves.} The replication exports contain the question and corpus manifests, exclusions, checksums for individual extraction records, a checksum for each lens, inner validation indices and grid scores, and predictions from all nine readers. The successful notebooks bind the CPU worker to the extraction protocol. These files suffice to reproduce the statistical comparisons. The results-only ZIPs omit the per-question extraction arrays and lens weights themselves. For the eligible rows they do not contain the complete decoded answers, so reconstruction of every replication label from text requires the original extraction backups.

Evidence: [repdata](#repdata), [replens](#replens).

### Table calibration

> Model & Mean score & Error rate & Brier & ECE \\ \midrule All surface & 0.5372 & 0.7283 & 0.2166 & 0.1968 \\ RTA-6 & 0.7321 & 0.7283 & 0.1749 & 0.0387 \\ RTA-128 & 0.6823 & 0.7283 & 0.1523 & 0.0472 \\ PCA probe & 0.5101 & 0.7283 & 0.2311 & 0.2440 \\ Full probe & 0.6115 & 0.7283 & 0.1557 & 0.1168 \\

Evidence: [calibration](#calibration).

### Table composition

> Partition & Source & Answers & Matched & Unmatched & Unmatched (\%) \\ \midrule Development & PopQA & 2397 & 398 & 1999 & 83.4 \\ Development & TriviaQA & 2418 & 802 & 1616 & 66.8 \\ Development & Both & 4815 & 1200 & 3615 & 75.1 \\ Held-out & PopQA & 603 & 119 & 484 & 80.3 \\ Held-out & TriviaQA & 582 & 203 & 379 & 65.1 \\ Held-out & Both & 1185 & 322 & 863 & 72.8 \\ Total & PopQA & 3000 & 517 & 2483 & 82.8 \\ Total & TriviaQA & 3000 & 1005 & 1995 & 66.5 \\ Total & Both & 6000 & 1522 & 4478 & 74.6 \\

Evidence: [qa](#qa), [groups](#groups).

### Table correction

> Gate & Triggered & Fixed & Lost & Accuracy (\%) & Change (pp) \\ \midrule 0.00 & 1200 & 53 & 128 & 19.08 & -6.25 \\ 0.30 & 1086 & 49 & 110 & 20.25 & -5.08 \\ 0.40 & 948 & 44 & 95 & 21.08 & -4.25 \\ 0.50 & 757 & 35 & 73 & 22.17 & -3.17 \\ 0.60 & 481 & 20 & 41 & 23.58 & -1.75 \\ 0.70 & 194 & 8 & 14 & 24.83 & -0.50 \\

Evidence: [gate](#gate).

### Table cross_auc

> Reader & Phi-2 & Qwen2.5-3B & Mistral-7B-v0.3 \\ \midrule Full trajectory & 0.77978 & 0.83874 & 0.88468 \\ Single-layer hidden & 0.79777 & 0.79717 & 0.86500 \\ PCA-256 hidden & 0.80686 & 0.81195 & 0.86364 \\ Full hidden & 0.81028 & 0.82192 & 0.86529 \\ Single-layer hidden + trajectory & 0.81704 & 0.84797 & 0.90131 \\ PCA-256 hidden + trajectory & 0.81836 & 0.85258 & 0.89954 \\ Full hidden + trajectory & 0.82134 & 0.85552 & 0.90138 \\ Last-layer trajectory (4) & --- & 0.75095 & 0.83528 \\ Compact trajectory (6) & --- & 0.72662 & 0.82425 \\

Evidence: [increment](#increment), [repdesign](#repdesign).

### Table cross_folds

> Model & Hidden block & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 \\ \midrule Phi-2 & Full hidden & +0.0221 & +0.0021 & +0.0146 & +0.0120 & +0.0048 \\ Phi-2 & PCA-256 & +0.0222 & +0.0050 & +0.0137 & +0.0129 & +0.0038 \\ Phi-2 & Single layer & +0.0368 & +0.0114 & +0.0233 & +0.0167 & +0.0055 \\ Qwen2.5-3B & Full hidden & +0.0372 & +0.0354 & +0.0272 & +0.0282 & +0.0301 \\ Qwen2.5-3B & PCA-256 & +0.0388 & +0.0423 & +0.0346 & +0.0331 & +0.0475 \\ Qwen2.5-3B & Single layer & +0.0571 & +0.0509 & +0.0474 & +0.0478 & +0.0504 \\ Mistral-7B-v0.3 & Full hidden & +0.0354 & +0.0381 & +0.0329 & +0.0354 & +0.0378 \\ Mistral-7B-v0.3 & PCA-256 & +0.0314 & +0.0393 & +0.0356 & +0.0400 & +0.0368 \\ Mistral-7B-v0.3 & Single layer & +0.0356 & +0.0383 & +0.0332 & +0.0356 & +0.0381 \\

Evidence: [increment](#increment).

### Table cross_pooling

> Model & Reader & Raw & Rank & Fold mean & Fold SD \\ \midrule Phi-2 & Full hidden & 0.81028 & 0.81084 & 0.81084 & 0.01794 \\ Phi-2 & Full hidden + trajectory & 0.82134 & 0.82196 & 0.82196 & 0.01675 \\ Qwen2.5-3B & Full hidden & 0.82192 & 0.82421 & 0.82418 & 0.01077 \\ Qwen2.5-3B & Full hidden + trajectory & 0.85552 & 0.85587 & 0.85581 & 0.01285 \\ Mistral-7B-v0.3 & Full hidden & 0.86529 & 0.86561 & 0.86564 & 0.01142 \\ Mistral-7B-v0.3 & Full hidden + trajectory & 0.90138 & 0.90153 & 0.90156 & 0.01202 \\

Evidence: [increment](#increment).

### Table cross_source

> Model & Source & Answers & Errors & Hidden & + trajectory & $\Delta$ \\ \midrule Phi-2 & PopQA & 2397 & 1999 & 0.7643 & 0.7724 & +0.0081 \\ Phi-2 & TriviaQA & 2418 & 1616 & 0.8143 & 0.8310 & +0.0167 \\ Qwen2.5-3B & PopQA & 2397 & 1979 & 0.7673 & 0.7792 & +0.0120 \\ Qwen2.5-3B & TriviaQA & 2416 & 1377 & 0.8146 & 0.8699 & +0.0552 \\ Mistral-7B-v0.3 & PopQA & 2397 & 2008 & 0.8277 & 0.8318 & +0.0041 \\ Mistral-7B-v0.3 & TriviaQA & 2414 & 888 & 0.7665 & 0.8719 & +0.1054 \\

Evidence: [crosssource](#crosssource).

### Table datasets

> Reader & Dev PopQA & Dev TriviaQA & Held PopQA & Held TriviaQA \\ \midrule Peak probability & 0.6241 & 0.6283 & 0.6241 & 0.6484 \\ Mean entropy & 0.5200 & 0.6113 & 0.5637 & 0.5922 \\ Final token NLL & 0.6199 & 0.6288 & 0.6101 & 0.6492 \\ Three scores & 0.6240 & 0.6211 & 0.6160 & 0.6481 \\ Question & 0.5906 & 0.5655 & 0.6265 & 0.6373 \\ Answer & 0.4858 & 0.7069 & 0.4798 & 0.7013 \\ All surface & 0.5831 & 0.7156 & 0.6054 & 0.7295 \\ Last layer & 0.6498 & 0.6709 & 0.6281 & 0.6837 \\ RTA-6 & 0.6592 & 0.7214 & 0.6286 & 0.7402 \\ Surface + RTA-6 & 0.6799 & 0.7939 & 0.7025 & 0.8359 \\ RTA-128 & 0.7127 & 0.8061 & 0.7087 & 0.8327 \\ Surface + RTA-128 & 0.7071 & 0.8112 & 0.6857 & 0.8382 \\ Layer 31 probe & 0.7694 & 0.7908 & 0.7265 & 0.8367 \\ PCA probe & 0.7662 & 0.8096 & 0.7555 & 0.8452 \\ Full probe & 0.7748 & 0.8100 & 0.7610 & 0.8523 \\

Evidence: [dataset](#dataset).

### Table detectors

> Representation & Fold mean (SD) & Raw OOF & Rank OOF & Held-out & 95\% CI \\ \midrule Peak probability & 0.6111 (0.0227) & 0.6112 & 0.6111 & 0.6250 & [0.5892, 0.6588] \\ Mean entropy & 0.5297 (0.0118) & 0.5298 & 0.5297 & 0.5276 & [0.4908, 0.5650] \\ Final token NLL & 0.6146 (0.0217) & 0.6148 & 0.6146 & 0.6234 & [0.5871, 0.6582] \\ Three scores & 0.6159 (0.0241) & 0.6152 & 0.6159 & 0.6303 & [0.5947, 0.6648] \\ Question & 0.6495 (0.0091) & 0.6476 & 0.6495 & 0.6712 & [0.6378, 0.7069] \\ Answer & 0.6501 (0.0350) & 0.6472 & 0.6501 & 0.6380 & [0.6013, 0.6761] \\ All surface & 0.6981 (0.0262) & 0.6976 & 0.6981 & 0.6986 & [0.6647, 0.7334] \\ Last layer & 0.6770 (0.0158) & 0.6324 & 0.6770 & 0.6738 & [0.6365, 0.7092] \\ RTA-6 & 0.7164 (0.0127) & 0.7048 & 0.7164 & 0.7070 & [0.6736, 0.7411] \\ Surface + RTA-6 & 0.7702 (0.0141) & 0.7498 & 0.7702 & 0.7929 & [0.7621, 0.8225] \\ RTA-128 & 0.7858 (0.0163) & 0.7685 & 0.7858 & 0.7952 & [0.7662, 0.8238] \\ Surface + RTA-128 & 0.7873 (0.0180) & 0.7842 & 0.7873 & 0.7901 & [0.7602, 0.8188] \\ Layer 31 probe & 0.7963 (0.0166) & 0.7961 & 0.7963 & 0.8012 & [0.7712, 0.8316] \\ PCA probe & 0.8074 (0.0170) & 0.7827 & 0.8074 & 0.8165 & [0.7896, 0.8439] \\ Full probe & 0.8102 (0.0193) & 0.8097 & 0.8102 & 0.8233 & [0.7962, 0.8506] \\

Evidence: [metrics](#metrics).

### Table latency

> Mode & Queries & Median (s) & IQR (s) & GPU peak (MB) & Host delta (MB) \\ \midrule Baseline & 150 & 0.914 & 0.898--0.938 & 2070.3 & 0.004 \\ Detector & 150 & 1.055 & 1.035--1.076 & 2076.6 & 0.009 \\ Rta & 150 & 1.308 & 1.273--1.340 & 2077.6 & 0.042 \\

Evidence: [time](#time).

### Table paired

> First & Second & Dev. & Held-out & 95\% CI \\ \midrule RTA-128 & Full probe & -0.0244 & -0.0281 & [-0.0536, -0.0028] \\ RTA-128 & Layer 31 probe & -0.0105 & -0.0060 & [-0.0329, +0.0219] \\ RTA-128 & PCA probe & -0.0216 & -0.0213 & [-0.0465, +0.0018] \\ RTA-128 & All surface & +0.0877 & +0.0966 & [+0.0630, +0.1286] \\ RTA-128 & Last layer & +0.1088 & +0.1214 & [+0.0882, +0.1574] \\ RTA-6 & All surface & +0.0183 & +0.0084 & [-0.0359, +0.0490] \\ RTA-6 & Last layer & +0.0394 & +0.0332 & [+0.0011, +0.0644] \\ RTA-128 & RTA-6 & +0.0694 & +0.0882 & [+0.0575, +0.1168] \\ Surface + RTA-6 & All surface & +0.0721 & +0.0943 & [+0.0652, +0.1208] \\ Surface + RTA-128 & All surface & +0.0892 & +0.0915 & [+0.0619, +0.1186] \\ Surface + RTA-128 & RTA-128 & +0.0015 & -0.0051 & [-0.0213, +0.0104] \\ Surface + RTA-6 & RTA-6 & +0.0538 & +0.0859 & [+0.0589, +0.1171] \\

Evidence: [pairs](#pairs).

### Table patch

> Patched output & Pairs & Donor at peak & Random layers & Noise at peak \\ \midrule MLP & 400 & 27.5 & 11.6 & 35.5 \\ Attention & 400 & 10.5 & 8.6 & 11.5 \\ MLP window & 120 & 59.2 & 20.4 & 62.5 \\ Residual & 120 & 97.5 & 47.5 & 100.0 \\

Evidence: [patch](#patch).

### Table patch_endpoints

> Output & Condition & Trials & Top-token flips & Composite responses \\ \midrule MLP & Donor & 400 & 83 & 110 \\ MLP & Random layer & 800 & 80 & 93 \\ MLP & Noise & 400 & 114 & 142 \\ Attention & Donor & 400 & 34 & 42 \\ Attention & Random layer & 800 & 62 & 69 \\ Attention & Noise & 400 & 39 & 46 \\

Evidence: [patch](#patch).

### Table primary

> Generator & Hidden & Combined & $\Delta$AUROC & 95\% paired interval \\ \midrule Phi-2 & 0.81028 & 0.82134 & +0.01106 & [0.00442, 0.01728] \\ Qwen2.5-3B & 0.82192 & 0.85552 & +0.03360 & [0.02544, 0.04184] \\ Mistral-7B-v0.3 & 0.86529 & 0.90138 & +0.03609 & [0.02956, 0.04231] \\

Evidence: [increment](#increment).

### Table robustness

> Reader & All & At cap & Below cap & Strict & Lenient & Omit ambiguous \\ \midrule All surface & 0.6981 & 0.5764 & 0.7229 & 0.6639 & 0.5894 & 0.6616 \\ RTA-6 & 0.7164 & 0.6885 & 0.7387 & 0.6793 & 0.5970 & 0.6763 \\ RTA-128 & 0.7858 & 0.7238 & 0.8044 & 0.7369 & 0.6278 & 0.7327 \\ Layer 31 probe & 0.7963 & 0.7409 & 0.8103 & 0.7461 & 0.6333 & 0.7421 \\ PCA probe & 0.8074 & 0.7416 & 0.8254 & 0.7549 & 0.6386 & 0.7508 \\ Full probe & 0.8102 & 0.7535 & 0.8240 & 0.7572 & 0.6401 & 0.7533 \\

Evidence: [noise](#noise).

### Table supporting

> Generator & Hidden representation & $\Delta$AUROC & 95\% paired interval \\ \midrule Phi-2 & PCA-256 & +0.01150 & [0.00516, 0.01746] \\ Qwen2.5-3B & PCA-256 & +0.04064 & [0.03332, 0.04831] \\ Mistral-7B-v0.3 & PCA-256 & +0.03590 & [0.02971, 0.04205] \\ Phi-2 & Single layer & +0.01927 & [0.01114, 0.02653] \\ Qwen2.5-3B & Single layer & +0.05080 & [0.04281, 0.05900] \\ Mistral-7B-v0.3 & Single layer & +0.03631 & [0.02975, 0.04257] \\

Evidence: [increment](#increment).

## Figure provenance

Forest plot: increment (all nine contrasts). Layerwise lens curves: replens, layer_accuracy (observed next-token target). Detector intervals: metrics. Popularity and importance: dataset and importance. Empirical risk–coverage: select and held-out scores. Intervention figure: patch. Cost figure: time, sampling and sciq; x and y measurement cohorts are identified in the caption. The figure-generation commands and JSON keys are in scripts/build_evidence.py and scripts/verify_details.py.
