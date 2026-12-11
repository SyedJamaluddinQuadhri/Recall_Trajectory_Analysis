# Historical registry completeness

Use historical_registry_review.json as the review starting point. The companion inventory records artifact hashes and parser exceptions. The registry contains 17,549 rows and 16,918 distinct normalized strings. Multiple rows can document different provenance or entity metadata for one question. The inventory covers 769 text artifacts, plus the extracted historical conversation and three relevant Arrow files.

| Registry source | Rows | Evidence |
|---|---:|---|
| PopQA | 3,527 | Historical QA and additional recovered artifact strings or entity metadata |
| TriviaQA | 3,010 | Historical QA and archived result strings |
| SciQ | 1,000 | OOD outputs, checkpoints and cached test split |
| HaluEval | 10,000 | Conservative exclusions from cached QA and QA-sample variants |
| Unknown | 12 | Explicit archived or literal example questions without secure dataset attribution |

Verified coverage of all 6,000 archived PopQA and TriviaQA questions. The K1 index, archived trajectories, frozen splits and K2–K10 indexed results refer back to that source table. Their repeated appearances do not add independent questions. SciQ OOD runs include smoke, Kaggle, 12-token and baseline variants. Source manifests for the public K11 candidate pool were used for entity enrichment only. They were not treated as exposed simply because they were downloaded.

The scan inspected JSON, JSONL, CSV, notebooks, Python, reports and logs under the extracted repository, along with the conversation text and relevant Hugging Face caches. The original repository ZIP and both manuscript archive inventories were also inspected. The classifier checkpoint was the only model checkpoint in those ZIP inventories. Two K3-style protocol logs contain multiple concatenated records on one line and remain flagged in the inventory. Their readable content concerns fit/protocol events. Text literals are conservative exclusions, including examples documented in source. They do not prove execution. The extractor does not recover every dynamically formatted prompt from code or infer a dataset from an ambiguous question. HaluEval cache presence likewise does not establish actual inclusion in an experiment.

## Author review still required

Supply any Stage 2 pre-filter candidate and refusal logs, original sampled row IDs and source revisions, and records of retries or expanded source sweeps. Provide Stage 4 scratch and pilot prompt or subject logs for generated templates whose final question strings were never archived, including rejected pairs and few-shot exemplars. Supply the external HalluDet-Lite 50-item pilot row list or archived predictions and confirm whether the pilot exclusively reused the original 6,000. Provide any alternative SciQ subsets and external experiment versions, cloud notebook outputs, previously explored PopQA or TriviaQA subsets, and associated question IDs. The local cache cannot establish the scope of these experiments.

For review, copy historical_registry_review.json to prior_reviewed.json. Preserve its rows, append recovered exclusions with question, normalized_question, source, subject and entity_id where available, and include experiment and artifact provenance. Set registry_sha256 to the original review registry hash from its inventory. Record your name in attested_by and the checked artifacts and residual limitations in basis. Set complete to true only if you can substantiate the registry for confirmatory use. Keep the sample unselected if material prior exposure remains unresolved.
