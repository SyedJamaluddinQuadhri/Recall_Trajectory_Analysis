# Experiment inventory

The canonical unit for the primary analysis is the original row index of data/processed/labeled_qa.json. Kaggle outputs reside in evaluation/kaggle results/ unless otherwise specified. The s3–s8 folders are under paper_drafting_inputs/. See source_manifest.csv for content hashes.

| Study | Actual protocol and status | Evidence and use |
|---|---|---|
| Stage 1 / 1b | Completed lens fitting and readout diagnostic. History reports 8,000 fragments, 5 epochs, rank 256, superseding defaults. Corpus split independence unsupported. | s4_detectors/tuned_lens.py, run_stage1b_validate_lens.py, lens_validation.json. Missing checkpoint. |
| Stage 2 | Completed greedy 12-token generation and reference matcher, teacher-forced feature span capped at eight. | data/processed/labeled_qa.json, kaggle_package/data/trajectories/all_trajectories.pkl, s3_protocol. |
| Stage 3 and early Stage 5 | Exploratory classifier grid, resampling, feature interactions, flat and sequential classifiers, early baseline comparison. Row-based splitting predates grouped V3. | evaluation/results/stage3_improvement_results.json, full_evaluation.json, ablation_corrected.json. The compact checkpoint is the Stage 6 selector. The early probe implementation does not establish superiority to published semantic entropy probes. |
| K1 | Completed extraction at eight blocks, two positions per block, sixteen fp16 arrays. | K1_hidden_states and run_final_hidden_states.py; preserved input to linear readers. |
| K2a / K2b | Completed smaller MLP grid, out-of-fold ensembles. | K2_results, reduced-grid comparisons. Not the headline neural fits. |
| K3 | Completed early probes and controls, importance, knowledge decomposition. Earlier concatenated PCA preprocessing is transductive. | K3_analysis and V3 aggregation script. Three raw scores and original surface baselines supply the V3 paired analyses. Importance uses earlier models. |
| K4 | Completed unreduced and fold-strict PCA reruns. Full probe reached lower edge of inverse-penalty grid. | K4/m14_k4_* and run_final_part1_m14_k4.py. Sensitivity only. |
| K5 and K5b | Completed extended-C searches. K5 supplies single-block and PCA readers. K5b supplies full reader. | K5/k5_*predictions.json and K5b/k5b_*predictions.json. |
| K6a and K6b | Completed expanded MLP grid. K6a restarted after interrupted checkpointing, with cached compact-model settings; part 2 supplies joint surface and trajectory fits. | K6_part1/k6a_mlp_part1_results.json and K6_part2/k6b_mlp_part2_results.json. |
| K7 | Completed repeated generation on T4, five samples at T=0.8 and eight new tokens. Short smoke run superseded. Alternative clustering and local latency sensitivity are distinct. | s8_deployment/k7_results.json, k7_checkpoint.json, k7_sensitivity.json. |
| K7b / SciQ | Completed CPU transfer run plus separate laptop runs. Model revision of the feature extractor, decoding span and placement changed over time. | s8_deployment/sciq_ood_kaggle.json and ood_sciq_*; the position-aligned RTX run supplies the primary transfer value. |
| K8 | Completed wider penalty search for question, answer, combined confounds and three-score logistic model. | s5_results/nested_cv_results_k8.json, K8 score files. Subsequent sensitivity, outside original paired matrix. |
| K9 | Completed further extension for the 60-feature surface baseline up to C=10,000. Boundary persists. | evaluation/results/K9, s5_results/nested_cv_results_k9_all_confounds.json. |
| Stage 4 | Two 400-pair sublayer runs and two 120-pair pilots. Smaller pilots superseded. Residual replacement saturates noise endpoint. | s6_causal/causal_patching_*.json, activation_patching.py, actual cached pairs. |
| Stage 6 | Completed earlier 1,200-example correction test with separate compact model, six gate policies; repeated candidate scoring is observational across pools. | s7_correction/stage6_gated_correction.json, summary and followup; s5_results/part5_knowledge_decomposition.json. |
| Deployment | Completed fit, span and position diagnostics, paired laptop timing, exact-position rerun, OOD evaluation. Earlier versions retained as sensitivities. | s8_deployment/reproduce_auroc_12tok_cap8_posfixed.json, latency_controlled_v4.csv, cost_vs_auroc_data_v5.json. |
| K10 | Completed. Seven block-scaled class-balanced logistic fits and three paired contrasts on original development folds. | evaluation/results/K10/20261206T145045Z. Independent saved-score verification. |
| K11 and K12 | Halted before independent evaluation and before blinded human annotation, respectively. | No completed outcomes. Neither contributes observations or statistical claims. |
| K13-A / K13-B | Completed on Qwen2.5-3B and Mistral-7B-v0.3 using indexed original development questions and model-specific generations. Nine fits per generator. | evaluation/results/K13/{qwen,mistral}. See CROSS_MODEL_AUDIT.md and cross_model_provenance.json. |
| Matched external detector | No matched contemporary multi-stream detector run. | Related work only. |

The original evaluation/figures/ and historical reviews are preserved. Manuscript visuals read the corresponding numerical records. The off-scope pilot is excluded from the manuscript.
