# Recall Trajectory Analysis • TMLR manuscript

Open `output/main.pdf` for the paper and appendices. The source entry point is `main.tex`. The main paired comparisons are the Phi-2 K10 development experiment and the Qwen and Mistral K13 replications. The historical Phi-2 results use separate readers and protocols.

## Compile the anonymous manuscript

From this directory, run:

```sh
tectonic --outdir output main.tex
```

The anonymous source ZIP includes every LaTeX input, the official style and BibTeX style, and the vector figures. The generated tables and figures are sufficient for compilation. For TeX Live use `latexmk -pdf -outdir=output main.tex`.

## Verify results and regenerate the exhibits

From the repository's `paper/` directory:

```sh
python scripts/verify_details.py
python scripts/sciq_pair.py
python scripts/cross_model.py
python scripts/claim_map.py
```

These are CPU analyses of archived observations. They require NumPy, SciPy, pandas, scikit-learn and Matplotlib. The original folder structure matters, including the space in `evaluation/kaggle results`. Complete numerical inputs for these commands are in the private author-review evidence bundle. No detector fitting or model inference is needed. To reproduce the archived K13 bootstrap stream, preserve its string-valued group IDs. K10 uses numeric IDs.

## Author review

Start with `verification/REVISION_REPORT.md` and `verification/CROSS_MODEL_AUDIT.md`. The paragraph-by-paragraph crosswalk is in `verification/CLAIM_EVIDENCE_MAP.md`. The audit directory also contains numeric ledgers, output provenance, limitations and a final author checklist. The private author-review bundle contains original notebook/log metadata and is intended for internal review. The anonymous LaTeX bundle contains manuscript inputs only.

