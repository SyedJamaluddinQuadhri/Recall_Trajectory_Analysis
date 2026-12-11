# Discrepancies and resolutions

| Issue | Investigation | Manuscript decision |
|---|---|---|
| Meaning of “leak-free” | Group IDs are disjoint in stored evaluation splits. Stage 2 computes norm moments over all examples. K3 uses full-corpus subject counts and a development-wide first-token vocabulary. | Describe group-disjoint evaluation, distinguish split-local PCA and classifier scaling from shared features. |
| Lens command versus defaults | The historical user records 8,000 fragments, five epochs and rank 256 alongside the matching diagnostic. YAML and training defaults give 2,000, two and 128. | Attribute the actual command to the history. Confirmation of its checkpoint hash is outstanding. |
| Validation called held-out | build_training_corpus always starts the same WikiText-2 train stream. The 300-fragment call has no disjoint offset. A first-third versus last-third average test also does not test layerwise monotonicity. | Describe a readout diagnostic. |
| Exact match | The matcher uses bidirectional substring containment after normalization. All 6,000 recorded labels reproduce. Short normalized strings can overmatch. | Describe the algorithm and heuristic endpoint. |
| 2,999/3,001 in audit narrative | Source fields give 3,000 questions each. A missing subject is not a source reassignment. | Use the counted source fields. The history mentions a 3,500-per-source plan and cached Stage 2 data. Acquisition manifest still needed. |
| Digest mismatch | The split identifier 3302f2f5… is stored inside JSON. Packaged LF split bytes hash to 5457931b… and CRLF bytes to 4aedd897…. LF reviewed CSV hashes to 2a1817de…; converting LF to CRLF in memory reproduces the report's ace3dc5b… exactly. | Retain original data. For reproducing the legacy audit script, check serialized line endings in a scratch copy. |
| 84% and kappa 0.744 | The V3 generator inserts constants. V2 can read a prior Git revision or substitute constants. All packaged audit sheets have identical labels by question ID. Weighted final judgments reproduce. | Do not present draft-review agreement as independently verified or as human inter-rater agreement. |
| MLP search resume | V3 text lists fold-zero compact width 16 in one passage. K6a resume configurations in code specify width 32 there. | Use predictions and stored settings rather than the narrative fit counts. |
| Baseline names | The V3 maximum-probability signal takes the maximum of the answer probability over layers. Its entropy baseline takes a mean over layers. | Reserve final-layer terminology for the four last-layer features and final-token NLL where appropriate. |
| K8/K9 postdate V3 | K9 gives 0.699891, while V3 surface comparisons used 0.698632. Different prediction vectors. | Preserve V3 pairing and disclose later estimates separately. |
| Raw versus differences | compute_diff_paired_ci.py reads K3 raw OOF probabilities, trains a three-seed difference reader, and passes both raw score vectors to AUROC. V3 prose calls these rank-normalized. | Report raw pooled AUROCs. Treat the permutation experiment separately from this comparison. |
| Patching necessity claim | Target is the donor's largest signed jump, distinct from suffix-threshold crystallization. Flag can fire on probability change alone. MLP noise yields 142 composite events vs 110 real donor events, and 114 vs 83 top-token flips. | Report perturbation sensitivity. No necessity or content-specific transfer claim. |
| Stage 6 test | The set of 1,200 is an earlier test fold. Part 5 within-question CI resamples mixed questions, while V3 general prose describes component bootstraps throughout. | Local descriptions name their sampling units. Gate was swept on this earlier test fold. |
| Deployment portability | After correcting caps and token position, fresh AUROC matches K5b yet individual probabilities differ (MAE 0.000909). The RTA timing route uses six descriptors and passes a 12-token cap to the extractor. | No cross-protocol AUROC attached to the RTA timing route. Report paired marginal overhead and total time separately. |
| Transfer | Older RTX and Kaggle CPU results use different extractor settings. On 12-token SciQ, token length alone scores 0.728463. | Use the position-fixed result, identify the stronger length control and refrain from a transfer advantage claim. |

The original audit flags 95 unmatched answers for stratified review. The V3 answer-side analysis separately constructs 113 regex-based flags, including 93 on development. They are different rematching rules and sample sizes.

The project history contextualizes decisions; it does not supply independent confirmation of runs. No changes were made to the experimental files.

The recorded K6a held-out last-layer configuration has width 16, learning rate 0.01 and positive-weight scale 0.5, although V3 describes width 64 in one passage. The RTA-128 fit has width 32, learning rate 0.0001 and scale 2.0. The main tables use the predictions stored with these fits.

## Resolutions in the final three-model revision

- The earlier shorthand “RTA-128” for all replications is dimensionally incorrect for Qwen. Its frozen protocol and extraction routine give 4 × 36 = 144. Qwen’s final single block is 35. Mistral and Phi-2 have 128 trajectory features and final block 31.
- Standalone RTA changes ordering relative to the full probe across generators. The paired incremental result is positive in all three. Separate V3 held-out readers do not determine this incremental effect.
- The recovery workers override the solver in the shared runner. The executed K13 solver was Newton-CG, with the same class-balanced L2 objective as K10’s L-BFGS. A common C grid does not imply every reader selected C=1.
- Model-specific exclusion counts and labels change across generators. The Phi-2 values in the main table come from all 4,815 K10 rows. K13 verification.json includes additional Phi-2 values on matched subsets of 4,813 or 4,811; those are different populations.
- V3 and K10/K13 use different fold-rank conventions. The main table uses raw pooled decision scores in all three columns.
- The headline values supplied for the final revision agree with the original OOF archives at the requested rounding precision. Missing extraction payloads limit an end-to-end replay and do not create a numerical disagreement in the archived comparisons.
