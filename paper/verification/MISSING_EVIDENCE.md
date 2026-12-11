# Remaining evidence limitations

| Scope | Available | Consequence for the paper |
|---|---|---|
| Independent questions (K11) | No confirmation set or executed evaluation. | All paired three-model claims concern the shared development question pool. |
| Independent human judgments (K12) | No completed blinded annotation. The older 100-case Phi-2 audit used LLM drafts and human review. The earlier draft label version is missing. | The measured outcome is automatic reference mismatch. No human inter-rater agreement or independently adjudicated AUROC is claimed. |
| K13 extraction | Indexed predictions, fold fits, exclusions, per-record hashes, lens diagnostics and lens hashes exist. The supplied results-only archives omit the eligible answer texts, arrays and lens weights. | The CPU analysis reproduces metric and CI values. Rechecking every generated label against its raw answer, or reading the original fitted lens weights, would need the original extraction backups. |
| Historical Phi-2 provenance | Cached trajectories, hidden features and all 6,000 answers exist. A passing lens command and diagnostic are recorded. The actual checkpoint-to-extraction hash and full acquisition history are missing. | Numeric reader comparisons can be replayed from the archived evidence. An exact end-to-end regeneration of the historical acquisition is unverified. |
| Scope of mechanism and deployment | Patching, gated correction, laptop performance and SciQ transfer are Phi-2 results. The timed lens route used the compact classifier. | No claim of content-specific causal transfer, improved correction, or measured deployment cost of the combined three-model readers. |
| Source and model effects | Raw within-source scores and model-specific labels exist. | Source differences are descriptive. Absolute AUROC differences across generators are not a controlled quality comparison. |

These are boundaries of the completed research. K11 and K12 remain halted. All four authors still need to confirm scientific responsibility, disclosure accuracy and release permissions.

