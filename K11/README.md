# K11 prospectively locked independent evaluation

The statistical protocol in protocol.json was fixed before fresh detector scores existed. Its SHA-256 is 6f2b22778206bded4e3bee32a938aceff2054c56242415b6e48aca02251fd1c1. The final evaluation manifest and execution lock have separate hashes and must be created before generation. Preserve the locked files in a dated read-only archive or commit before the run.

K11 uses 1,000 randomly sampled eligible questions per source. The K10 paired interval implies a planning half-width near 0.010 at 2,000 examples under comparable grouping and error prevalence. Refusals, empty answers and failed extractions reduce the realized sample. Keep the same successful examples across all seven models and disclose all exclusions. Empty answers are excluded because the historical substring heuristic can count an empty prediction as correct. Every other label uses the existing automatic matcher. No thresholds or model parameters are tuned on the new set.

## Inputs and execution

Run from the repository root. Use Python with NumPy, SciPy, scikit-learn, threadpoolctl and Hugging Face datasets. Extraction also needs the repository GPU requirements, a supported CUDA NF4 setup, a complete local Phi-2 snapshot, and the original low-rank tuned-lens checkpoint used to create the archived trajectories. The supplied archive does not include that checkpoint. Retraining a lens creates a different experiment. Keep the K10 archive and archived feature files at their original paths. K11 preserves the K1 prompt/answer positional convention and archives the original manifest IDs for all feature rows.

Download pinned candidates and optionally audit known history.

    python K11/export.py 098765c79ea10a2cb19c828324e33281b8336ec0 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f K11/candidates.json
    python K11/audit.py K11/candidates.json K11/known_history_audit.json

Provide prior.json with keys complete (true), attested_by, basis, and rows. Rows add prior questions beyond the built-in 6,000, each with question and, when available, subject and entity_id. Include all prior pilot, OOD and scanned/rejected source questions where applicable. Provide asset_evidence.json with attested_by, original_lens_basis and phi2_snapshot_basis documenting how the checkpoint and Phi-2 snapshot were identified. Missing historical model revision evidence must be disclosed as a deviation. User-cache presence alone does not establish equivalence to the original snapshot.

    python K11/manifest.py K11/candidates.json prior.json K11/run01
    python K11/lock.py K11/run01 models/tuned_lens_phi2.pt PATH_TO_PHI2_SNAPSHOT asset_evidence.json
    python K11/extract.py K11/run01 models/tuned_lens_phi2.pt PATH_TO_PHI2_SNAPSHOT
    python K11/evaluate.py K11/run01
    python K11/results.py K11/run01
    python K11/verify.py K11/run01 K11/candidates.json prior.json

Expected outputs under K11/run01 are overlap.json, manifest.json, manifest.sha256, execution_lock.json, features.npz, extraction.json, predictions.csv, fit.json, results.json, results.csv, RESULTS.md and VERIFICATION.md. Output files use exclusive creation where practical. Use a new run path for a restart, preserving the same input locks and the failed attempt. The verification stage refits the seven detectors using development data and independently recomputes weighted pair-count AUROCs and the paired bootstrap intervals. Allow several GiB of CPU RAM and plan for GPU generation plus two teacher-forced feature passes per evaluated item. The local RTX 2050 has 4 GiB of VRAM. Actual NF4 compatibility and capacity remain untested for K11. Use an equivalent CUDA environment with sufficient memory if the local setup fails.

## Proposed manuscript update after verification

Report the development finding as K10. Add a K11 protocol paragraph describing prospective sample lock, previously exposed questions and group filtering. Present the pooled full-state increment as the sole confirmatory comparison. Treat source-specific results and other incremental comparisons as exploratory. Report a positive interval as supporting incremental ranking under the locked protocol, an interval crossing zero as inconclusive, and a negative point estimate as failure to reproduce the positive point estimate. Discuss uncertainty around the negative estimate separately. Report actual sample, group, exclusion and extraction counts and retain the limitations of automated labels and single-model evaluation.
