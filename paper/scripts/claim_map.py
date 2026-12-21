"""Build the manuscript evidence crosswalk and a full-precision numeric ledger."""
from pathlib import Path
import json, re, csv
P=Path(__file__).resolve().parents[1]
R=P.parent
D=R/"paper_drafting_inputs"
def load(stem):
    return json.loads(next(D.rglob(stem+".json")).read_text(encoding="utf-8-sig"))
# The short keys point to the detailed locators in the same document.
index={
"qa":("data/processed/labeled_qa.json (source, label, question, subject, model_answer, gold_answers); s3_protocol/build_factual_qa.py: build_labeled_dataset, exact_match, normalize_answer, load_popqa, load_triviaqa_closed_book; model_loader.py: load_phi2; configs/config.yaml","6,000 greedy answers; 3,000/source","Verified labels and source counts. Exact model/dataset revisions and acquisition cache history require author confirmation."),
"groups":("s3_protocol/group_ids.json: group_ids; splits.json: held_out_indices, dev_folds[*].train_indices/test_indices; data_audit_results.json: part_a; data_audit_report.md: Part A","4,815 development / 1,185 held-out; 5,716 components","Verified outer partitions and component disjointness. Lexical grouping cannot guarantee semantic disjointness."),
"audit":("s3_protocol/label_audit_sheet_reviewed.csv: id, label, human_label, lenient_match_flag; s5_results/part4_audit_v3.json: stratum_sizes, class_level_rates; run_final_part4_v3.py: audit integration","25 flagged unmatched, 55 other unmatched, 20 matched","Verified reviewed rates. Independent annotations unavailable; 84% and kappa are not reproducible from supplied versions."),
"lens":("s4_detectors/tuned_lens.py: LowRankTranslator, TunedLens.project, train_tuned_lens, build_training_corpus; run_stage1_train_lens.py: main; run_stage1b_validate_lens.py: main; lens_validation.json: final_layer_agreement_rate, first_third_avg_accuracy, last_third_avg_accuracy; historical PDF pp. 6–7","32 blocks; validation constructor requests 300 fragments","Verified implementation and recorded agreement. Historical command partially supported; missing checkpoint prevents linking the passing run to all feature rows."),
"trajectory":("s4_detectors/trajectory_extractor.py: tokenize_answer, build_teacher_forced_input, project_trajectory_from_hidden_states, MLPNormCapture, extract_trajectory; run_final_part1_mlp_union_part1.py: X_128, X_final_only","32 × 4 aggregated signals per answer, up to eight feature tokens","Verified from source. Scoring sees the answer prefix; model errors use the whole first decoded line."),
"compact":("s4_detectors/shape_descriptors.py: crystallization_layer, trajectory_smoothness, find_peak_confidence_layer, mlp_spike_alignment, early_topk_presence; run_final_part1_mlp_union_part1.py: extract_all_descriptors, FEAT_ORDER; s3_protocol/run_stage2_build_dataset.py: compute_baseline_norms call","6 descriptors per archived answer","Verified definitions. Full-corpus unlabeled norm moments preclude complete fold-locality."),
"hidden":("s4_detectors/run_final_hidden_states.py: LAYERS_TO_SAVE, extract_hidden_states_for_example; run_final_part1_k5.py: pca_inner.fit_transform, fit_eval_logreg; run_final_part1_k5b.py: EXTENDED_C_GRID; s8_deployment/deployment_config.json: feature_order","5,120 / 40,960 / 256 coordinates; same V3 split","Verified pipeline. Represents two token positions, eight sampled blocks in the full model."),
"train":("s4_detectors/run_final_part1_mlp_union_part1.py and part2.py: UNION_GRID, NestedMLP, train_mlp, inner_splits, best_heldout_cfg; K6_part1/k6a_mlp_part1_results.json: best_outer_configs, selected_heldout_config; K5 and K5b: outer_folds","5 outer, 3 inner group folds; primary holdout 1,185","Verified code and outputs. Some RTA-6 winners reused from a previous execution. Holdout repeatedly evaluated."),
"surface":("s4_detectors/run_final_part1_nested_cv.py: raw_max_prob, raw_entropy, raw_mean_logprob, X_q, X_a, subj_freq_map, dev_first_tokens; s4_detectors/run_final_part1_k9_extended_c.py: X_q and X_a","3 single scores; 5 question / 55 answer / 60 combined features","Verified implementation. Counts/dictionary can use unlabeled evaluation distribution."),
"metrics":("s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[model_key].{mean_fold_auroc,std_fold_auroc,raw_pooled_auroc,rank_norm_pooled_auroc,heldout_auroc,heldout_ci_95}; original scores under evaluation/kaggle results/K3_analysis, K5, K5b, K6_part1, K6_part2. See NUMERICAL_VERIFICATION.md and numerical_ledger.csv for each model and CI.","4,815 OOF / 1,185 held-out","Verified from original score vectors. Held-out component intervals independently reproduced. No training rerun."),
"pairs":("s5_results/part1_paired_comparisons_v3.json: [A__vs__B].dev[subset].rank_norm_pooled_delta/rank_norm_pooled_95_ci and held_out[subset].delta/ci_95; run_final_part1_paired_v3.py: bootstrap_paired_diff","Pooled 4,815 / 1,185; held-out PopQA 603, TriviaQA 582","Verified original paired point estimates and all pooled held-out intervals. Marginal, unadjusted group bootstrap."),
"dataset":("s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[*].{dev,heldout}_{popqa,triviaqa}_auroc; pop_terciles_rank_norm_v3.json: [model][low/mid/high].auroc/ci_95; compute_pop_terciles_rank_norm_v3.py: bounds, terciles","2,397/2,418 PopQA/TriviaQA development, 603/582 held-out","Verified result keys. No formal dataset-interaction test. Popularity is observational."),
"grid":("s5_results/all_models_fold_and_rank_norm_metrics_v3.json: models[m14_full_40k__K4, m14_full_40k__K5, m14_full_40k__K5b]; nested_cv_results_k8.json: models[*].heldout_metrics; nested_cv_results_k9_all_confounds.json: models.all_confounds.best_overall_config, heldout_metrics","Same grouped split, different regularization runs","Verified records. Repeated use limits independence. K9 is not a member of the V3 paired matrix."),
"importance":("s5_results/part6_importance.json: mean_baseline_auroc, ablations, layer_block_permutation_importance, signal_type_permutation_importance; run_final_part6_importance.py: perm_importance, mean_preds_multi_seed; diff_vs_raw_paired.json: auc_raw, auc_diff, paired_diff; compute_diff_paired_ci.py: raw_preds, diff_preds","Earlier reduced-grid fits; 5 outer folds; 4,815 OOF","Verified saved analyses and score-pooling code. Permuting correlated features changes the input distribution."),
"select":("s5_results/part3_selective_prediction_v3.json: models[*].aurc, aurc_ci_95, accuracy_across_coverage; comparisons[*].delta_aurc, delta_ci_95; run_final_part3_selective_v3.py: compute_risk_coverage_fast","1,185 held-out, positive class = unmatched","Verified recorded AURC and coverage outcomes. Delta convention is comparator minus RTA. Figure uses full ranked curve; recorded area uses a grid."),
"calibration":("scripts/build_evidence.py: calibration; K5/K5b/K6 and K3 heldout_predictions: per-example score; data/processed/labeled_qa.json: label; tables/calibration.tex","1,185 held-out; 863 positives; ten equal-width bins","Verified new descriptive analysis of frozen probability scores. No calibration fit, resampling CI or applicable external threshold."),
"noise":("s5_results/part4_answer_side_v3.json: metadata.truncation_summary, models[*].non_truncated_subset/truncated_subset_alone; part4_label_noise_bounds_v3.json: metadata.n_draws, models[*].{conservative_bound,strict_bound,drop_ambiguous_bound}.mean; run_final_part4_v3.py: mc_draws_data","4,815 development, 1,728 at cap and 3,087 below; 50 perturbations","Verified result records. Length indicator is not a randomized change to the cap; simulated means are not identified bounds on true performance."),
"patch":("data/processed/matched_pairs.json: correct_prompt/confab_prompt, relation; s6_causal/run_stage4_causal_patching.py: rng.sample, correct_traj, target_layer; activation_patching.py: run_patching_experiment, answer_changed, patch_position; causal_patching_FINAL_n400_single_layer.json, causal_patching_results_n400_s7_attention.json and n120_s42_window/residual_stream: summary and *_results[*].{answer_changed,argmax_flipped}; analyse_attention_results.py; stage4_causal_summary.md","Matched 400/455 pairs, seed 7; two random layers per pair; 120-pair pilots seed 42","Verified from trial records. Attention paired CI from reported analysis. Component effects can be off-distribution and donor token may be inappropriate for recipient."),
"gate":("s7_correction/stage6_gated_correction.json: per_example[*].{candidates,original_confab_prob,originally_correct,corrected_is_correct}; stage6_gated_correction_summary.json: threshold_results; stage6_followup_analysis.json: paired_bootstrap, oracle_and_sample_accuracy; run_stage6_gated_correction.py: generate_candidate_answers, pick_best_candidate, compute_threshold_metrics","Earlier test fold 1,200; 304 originally correct, 896 originally incorrect","Verified all six gate outcomes from original rows. Gate sweep descriptive; separate selector from V3."),
"candidate":("s5_results/part5_knowledge_decomposition.json: within_example_auroc, between_example_auroc, selector_vs_random, oracle_rates; run_final_part5_knowledge.py: exact_match, within_aurocs, y_between; s7_correction/stage6_gated_correction.json: per_example[*].candidates","351 mixed pools out of 1,200; earlier compact classifier","Verified within-question point estimate from sampled candidates. Intervals for within/between are example bootstrap. Difficulty explanation is a hypothesis."),
"deploy":("s8_deployment/deploy_phi2_detector.py: extract_hidden_states_generation; reproduce_auroc_12tok_cap8_posfixed.json: variant_b_fresh_generation.{n,auroc,score_shift_vs_k5b}; deployment_config.json: layers, feature_order, C","1,185 answers on RTX 2050; unchanged question set","Verified artifact and implementation. Matching discrimination does not imply identical probabilities."),
"time":("s8_deployment/measure_latency_controlled.py: mode branches, cuda_sync, paired_latency_bootstrap; latency_controlled_v4.csv: example_idx, mode, latency_s, peak_vram_mb, cpu_ram_delta_mb; latency_summary_controlled_v4.json: modes, paired_differences","150 RTX questions × three modes plus 10 warmups","Verified mode medians from CSV. Memory is process/allocator measurement with models already resident. No cold-start or server throughput metric."),
"sampling":("s8_deployment/k7_runner.py: cluster_entropy; k7_results.json: n,k_samples,temperature,auroc_cluster_entropy; paired_auroc_diffs.json: comparisons.deployed_probe_12tok_cap8_posfixed_primary.vs_k7_strict_clustering; k7_sensitivity.json: k7_sensitivity, k7_latency_100q; cost_vs_auroc_data_v5.json: primary_points","1,185 T4 scored answers, 100 RTX timing questions","Verified artifact. String clusters differ from entailment clusters. No hardware-matched speedup claim."),
"sciq":("s8_deployment/ood_sciq_12tok_cap8_posfixed.json: auroc, auroc_ci_lo/hi, class_counts; ood_sciq_baselines_12tok.json: baseline_raw_confidence_mean_nll/sum_nll; sciq_length_and_nll_12tok.json: answer_length_auroc.token_len; scripts/sciq_pair.py, verification/sciq_paired_length.json: probe_minus_length, ci95","1,000 SciQ test questions, 554 substring mismatches","Verified matched question rows and exploratory paired question bootstrap. Separate matching rule and dataset."),
"lit":("references.bib and CITATION_VERIFICATION.md: cited key, source URL and scope of support","Published work, no RTA split","Verified cited record. No external numerical benchmarking."),
"review":("EXPERIMENT_INVENTORY.md, MISSING_EVIDENCE.md and AUTHOR_REVIEW_CHECKLIST.md","Scope, implications and proposed work","Author judgment required. Hypotheses and suggested experiments are not experimental results.")}
# One evidence tuple per prose paragraph. Exact sentences remain traceable even after pagination.
mapping={
"01":["lit","qa trajectory compact hidden","review","metrics pairs candidate"],
"02":["lit sampling","lit trajectory hidden","lit patch gate","lit groups surface time"],
"03":["qa metrics","qa lens","qa audit","groups","groups train","metrics pairs","audit"],
"04":["lens trajectory hidden","trajectory","compact","hidden","surface","train sampling"],
"05":["metrics pairs compact","metrics pairs hidden","grid metrics","surface pairs dataset grid","importance","select calibration","noise audit candidate"],
"06":["patch compact","patch","patch","patch"],
"07":["gate candidate","gate","gate candidate"],
"08":["deploy","time","sampling","sciq time"],
"09":["metrics pairs hidden trajectory review","candidate review","patch review","deploy time select gate calibration"],
"10":["qa groups review","audit noise review","train groups surface compact pairs grid","patch candidate sciq time review"],
"11":["metrics pairs patch candidate review","metrics groups train time","review dataset select"],
"de":["train","hidden grid","grid","groups metrics pairs","calibration","metrics","dataset noise patch"]}
# Extend the paragraph-level audit to the final joint-fit and replication analyses.
index.update({
    "increment": ("evaluation/results/K10/20261206T145045Z/{oof.csv,summary.json,fold_0..4.json}; evaluation/results/K13/{qwen,mistral}/k13_{qwen,mistral}_results.zip members oof.csv, summary.json and folds/fold_0..4.json. Columns full, full_rta, pca, pca_rta, single, single_rta and rta; summary.metrics[reader].{raw,rank_normalized,folds,mean,sd} and paired[base].{delta,ci95}.",
                  "Phi-2 4,815 (4,572 groups), Qwen 4,813 (4,570), Mistral 4,811 (4,568); five archived development folds.",
                  "Verified from paired saved scores; all nine bootstrap differences and endpoints replay. Unadjusted conditional intervals. See CROSS_MODEL_AUDIT.md for individual source paths and estimates."),
    "crosssource": ("Same indexed OOF rows, columns label, full, full_rta; K13 source column; Phi-2 source joined from data/processed/labeled_qa.json on example_idx. K13 summary.metrics[reader].by_source and tables/cross_source.tex.",
                    "2,397 PopQA each; TriviaQA 2,418 / 2,416 / 2,414 in model order above.",
                    "Verified raw subgroup AUROCs; descriptive differences only. No source interaction interval."),
    "repdesign": ("scripts/k10/config.json and scripts/k10/run.py: inputs, axes, designs, fit, run. evaluation/results/K13/K13_Replication_Bundle.zip!k13.py: prepare, forward, train, validate, extract, fit, summarize. Each export: protocol.json, manifest.json, corpus.json, notebook_setup_patches.json, cpu_worker.py, cpu_fit_provenance.json, software.json. Per-fold models[reader].{C,auc_grid}.",
                  "K10 seven readers; K13 nine per generator, three inner folds and five outer folds.",
                  "Verified code, notebook worker source, archived configs, fold memberships, selected settings and runtime provenance. No retraining."),
    "replens": ("Each K13 export: protocol.json, corpus.json train/validation, lens_validation.json agreement, layer_accuracy, lens_sha256; extraction_lock.json. k13.py: train, validate, extract.",
                "2,000 train and 300 validation fragments per K13 model; 36 or 32 blocks.",
                "Verified saved validation outputs, split lists and cross-file checksums. Standalone results exports omit lens bytes."),
    "repdata": ("Each K13 export: manifest.json, fit_lock.json records, exclusions.json example_idx/status/source, oof.csv example_idx/group/fold/source/label and verification.json. Original questions and folds in data/processed/labeled_qa.json and evaluation/results/splits.json.",
                "4,815 original development questions per run. Two Qwen exclusions and four Mistral exclusions, all TriviaQA.",
                "Verified eligible/excluded partition, group isolation and counts. Model-specific labels for eligible rows are archived; the original extraction backups are needed for an independent text-to-label replay.")
})
mapping.update({
    "01":["lit trajectory","repdesign trajectory hidden","increment repdata","candidate patch"],
    "03":["qa metrics","qa lens repdesign","qa repdata","groups","groups repdata train","increment pairs metrics","audit"],
    "04":["lens replens","trajectory repdesign","compact repdesign","hidden repdesign","repdesign","repdesign train"],
    "05":["repdata repdesign","repdata increment","increment","increment","crosssource","metrics pairs","importance surface noise select"],
    "09":["increment","trajectory repdesign review","candidate patch deploy time"],
    "10":["groups repdata review","qa audit noise repdata","increment repdesign grid","patch gate deploy time"],
    "11":["increment crosssource candidate patch","repdesign repdata replens","review dataset select"],
    "re":["repdesign","replens","lens replens","increment repdesign","repdata replens"],
    "hi":["metrics pairs compact","metrics pairs hidden increment","grid metrics","surface pairs dataset grid","importance","select calibration","noise audit candidate"],
    "de":["train","hidden grid","surface train","grid","groups metrics pairs","calibration","metrics","dataset noise patch"],
})
output=["# Claim–evidence map","","The exact manuscript text is grouped by paragraph; each paragraph is followed by its source locators, sample and verification limits. Display-specific numerical claims are listed below and in numerical_ledger.csv at recorded precision. An interpretation marked as a hypothesis requires author judgment even when its motivating observation is verified.","","## Evidence locators",""]
for k,(src,n,status) in index.items():
    output.extend([f"### {k}",f"- **Source and field:** {src}",f"- **Population:** {n}",f"- **Status and limits:** {status}",""])
def para_block(title,quote,ids):
    text=quote.replace("\n"," ").strip()
    output.extend([f"### {title}","","> "+text,"","Evidence: "+", ".join("["+k+"](#"+k+")" for k in ids.split())+".",""])
abstract=(P/"main.tex").read_text(encoding="utf8").split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
para_block("Abstract",abstract,"increment crosssource repdata patch candidate")
for file in [*sorted((P/"sections").glob("*.tex")),*sorted((P/"appendices").glob("*.tex"))]:
    blocks=file.read_text(encoding="utf8").strip().split("\n\n")
    ids=mapping[file.stem[:2]]
    assert len(blocks)==len(ids),(file,len(blocks),len(ids))
    for i,(b,k) in enumerate(zip(blocks,ids),1):
        para_block(f"{file.stem}, paragraph {i}",b,k)
display={"composition":"qa groups","detectors":"metrics","paired":"pairs","calibration":"calibration","datasets":"dataset","robustness":"noise","patch":"patch","patch_endpoints":"patch","correction":"gate","latency":"time"}
display.update({"cross_auc":"increment repdesign","primary":"increment","supporting":"increment","cross_source":"crosssource","cross_folds":"increment","cross_pooling":"increment"})
for file in sorted((P/"tables").glob("*.tex")):
    tab=file.read_text(encoding="utf8").split(r"\toprule")[1].split(r"\bottomrule")[0]
    para_block("Table "+file.stem,tab,display[file.stem])
output.append("## Figure provenance\n\nForest plot: increment (all nine contrasts). Layerwise lens curves: replens, layer_accuracy (observed next-token target). Detector intervals: metrics. Popularity and importance: dataset and importance. Empirical risk–coverage: select and held-out scores. Intervention figure: patch. Cost figure: time, sampling and sciq; x and y measurement cohorts are identified in the caption. The figure-generation commands and JSON keys are in scripts/build_evidence.py and scripts/verify_details.py.")
(P/"verification/CLAIM_EVIDENCE_MAP.md").write_text("\n".join(output)+"\n",encoding="utf8")
with (P/"verification/numerical_ledger.csv").open("w",encoding="utf8",newline="") as h:
    out=csv.writer(h);out.writerow(["file","key","sample","metric","point","interval_low","interval_high","status"])
    def row(file,key,n,metric,val,ci=(None,None),status="checked against recorded artifact"):
        out.writerow([file,key,n,metric,val,*ci,status])
    f="all_models_fold_and_rank_norm_metrics_v3"
    for k,v in load(f)["models"].items():
        for stat,cikey,n in [("mean_fold_auroc",None,4815),("std_fold_auroc",None,4815),("raw_pooled_auroc","raw_pooled_ci_95",4815),("rank_norm_pooled_auroc","rank_norm_pooled_ci_95",4815),("heldout_auroc","heldout_ci_95",1185),("dev_triviaqa_auroc",None,2418),("dev_popqa_auroc",None,2397),("heldout_triviaqa_auroc",None,582),("heldout_popqa_auroc",None,603)]:
            row(f,"models."+k+"."+stat,n,stat,v[stat],v[cikey] if cikey else (None,None))
        for j,val in enumerate(v['per_fold_auroc']):
            row(f,"models."+k+".per_fold_auroc."+str(j),len(load("splits")["dev_folds"][j]["test_indices"]),"outer-fold AUROC",val)
    f="part1_paired_comparisons_v3"
    for k,v in load(f).items():
        if "held_out" not in v:continue
        for split in ["dev","held_out"]:
            for sub,x in v[split].items():
                stat,ci=("delta","ci_95") if split=="held_out" else ("rank_norm_pooled_delta","rank_norm_pooled_95_ci")
                row(f,k+"."+split+"."+sub,x["n"],stat,x[stat],x[ci])
    for m,v in load("pop_terciles_rank_norm_v3").items():
        for tercile,x in v.items():
            row("pop_terciles_rank_norm_v3",m+"."+tercile,"PopQA development tercile","AUROC",x["auroc"],x["ci_95"])
print("Claim map and numerical ledger written.")

