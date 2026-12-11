# Final build and layout audit

- Compiled `main.tex` in the official anonymous review style using Tectonic's cached bundle and BibTeX. The research text through the conclusion occupies 11 pages. References and appendices are included in the 20-page PDF.
- Checked 15 cited bibliography keys, 28 unique LaTeX labels, the cross-references and the existence of every included TeX/figure file. All 16 tables and 8 vector figure assets are present. The two historical subgroup panels share one figure number.
- Rechecked the 15 abstract quantities (six AUROCs, three gains and six CI endpoints) against the three archived summaries after independent prediction-based replay. Checked the rounded values in the PDF text.
- Rendered all 20 pages, inspected the figures, tables, first-page disclosure, page boundaries and main paired-comparison page. The PDF has anonymous author metadata. The default TMLR review header is present.
- No undefined references or citations, missing-character diagnostics, overfull boxes, duplicate labels or BibTeX warnings. Tectonic reported underfull boxes and a host Fontconfig configuration warning during startup. Text and vector graphics rendered successfully.
- Figures and tables are generated from fixed observations. Compilation requires no data, GPU, or fitting.
- PDF SHA-256: `148dc0a9913cf5778214ace3199921bc54fc4e5811aca85bee030f3a4361dc85`
- TMLR style SHA-256: `816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002`
- TMLR bibliography style SHA-256: `306fd454cf40771bee01293eeb98d2c1cd5f4e11ed0cd7296b335f354fc45206`

The anonymous package is assembled from a manuscript-input allowlist. The private evidence package includes original notebooks and research logs with their provenance intact. The source and audit packages are separate from earlier releases.

[Official TMLR template](https://github.com/JmlrOrg/tmlr-style-file) · [Author guidelines](https://www.jmlr.org/tmlr/author-guide.html) · [Journal FAQ](https://www.jmlr.org/tmlr/faq.html)
