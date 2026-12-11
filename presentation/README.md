# RTA research presentation

## Template analysis

UA.zip contains six top-level files. main.tex is a single 10-point Beamer source using CambridgeUS and the dolphin color theme with a custom crimson palette. It contains a cover, outline, sections for introduction, literature, methodology, setup, results, future work and conclusion, and a closing Q&A frame. It ships four image files. Only LOGO.jpg is called by the source. The remaining artwork is unused and readme.txt is empty. The sample contains HalluDet-Lite content and template-specific credits.

The RTA deck keeps the Beamer structure, theme and crimson visual identity, with 16:9 slide dimensions and compact booktabs tables. Content is organized into four editable source sections. The cover uses neutral project credits because the supplied names, institution and logo appeared on the HalluDet-Lite title slide. The original ZIP was left intact.

## Compile

From this directory, use tectonic main.tex or run pdflatex main.tex twice so the outline and page totals resolve. The PDF figure and generated K10 table are included. To regenerate these two exhibits inside the original RTA repository, run python build_exhibits.py with Matplotlib installed.

## Evidence map

Paths below are relative to the RTA repository root unless stated otherwise. The archive does not duplicate raw research data.

| Slides | Evidence |
|---|---|
| Dataset counts, source-label balance, example and grouped protocol | data/processed/labeled_qa.json, evaluation/results/splits.json, evaluation/results/data_audit_report.md, paper/tables/composition.tex |
| Lens, trajectory summaries and probe positions | src/instrumentation/tuned_lens.py, src/instrumentation/trajectory_extractor.py, scripts/run_final_hidden_states.py, paper/sections/04_methodology.tex |
| Historical benchmark and source comparisons | evaluation/results/final_protocol_report_v3.md, paper/tables/detectors.tex, paper/tables/paired.tex, paper/sections/05_results.tex |
| K10 metrics, interval plot and C selections | evaluation/results/K10/20261206T145045Z/summary.json, REPORT.md, oof.csv and fold_0.json through fold_4.json from the same folder |
| Activation patching | paper/tables/patch.tex and evaluation/results/causal_patching_FINAL_n400_single_layer.json |
| Correction and candidate ranking | evaluation/results/stage6_gated_correction_summary.json, evaluation/results/stage6_gated_correction_report.md, paper/sections/07_gated_correction.tex |
| Deployment and SciQ | evaluation/results/latency_summary_controlled_v4.json, paper/tables/latency.tex, paper/verification/sciq_paired_length.json |
| Final three-model comparisons | Verified K10 and K13 predictions, paper/tables/{primary,cross_auc,cross_source}.tex and paper/figures/paired_trajectories.pdf. The manuscript generator is paper/scripts/cross_model.py. |
| Supporting intervals and provenance | paper/verification/CROSS_MODEL_AUDIT.md and cross_model_provenance.json |
| External reading | paper/references.bib |

The ZIP includes every figure and table needed to compile main.tex without the research repository.
