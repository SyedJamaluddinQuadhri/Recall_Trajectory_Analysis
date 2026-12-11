# K11 Kaggle execution guide

## Private upload layout

Create a private Kaggle dataset with slug rta-k11-private, using the following root layout. The archive already carries the pinned public candidate snapshots, the untouched K11 code and the archived K10/K1 data needed to fit all detectors. The candidate pool is not the confirmatory manifest.

    rta-k11-private/
      rta_k11_gpu_input.zip
      prior_reviewed.json
      tuned_lens_phi2.pt
      asset_evidence.json
      phi2/
        <40-character-model-revision>/
          config.json
          tokenizer.json
          tokenizer_config.json
          ...all original tokenizer files, model shards and index...

Supply the full local Hugging Face snapshot with actual files rather than broken links. The asset_evidence.json object has attested_by, original_lens_basis, phi2_snapshot_basis, phi2_revision and lens_sha256. Use the original checkpoint and record the provenance discussed in CHECKPOINT_REQUIREMENTS.md. See HISTORICAL_REGISTRY_REPORT.md for how to build prior_reviewed.json and the user records still needed. Keep the data and outputs private.

## Notebook

Import K11_Independent_Evaluation.ipynb. Select GPU T4 and turn Internet on for pinned dependency installation only. The notebook sets Hugging Face offline modes and reads the model from the uploaded snapshot. Run setup, install and historical smoke cells first. A smoke failure means stop before the freeze cell. Leave AUTHORIZE_LOCKED_RUN false until the historical registry and model lineage are reviewed. After review, run Freeze, Extract, Score and Export in order. The sample is selected once from a jointly audited graph and stored with its digest and inputs. Preserve the freeze outputs before extraction.

## Standalone

Unzip rta_k11_gpu_input.zip to a repository directory and run from its root on Linux with Python 3.11 or 3.12. Use a dedicated environment with the documented compatible CUDA driver.

    python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124
    python -m pip install -r K11B/requirements-k11.txt
    export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python K11B/execute.py smoke --inputs /kaggle/input/rta-k11-private --run /kaggle/working/k11-run01
    python K11B/execute.py freeze --inputs /kaggle/input/rta-k11-private --run /kaggle/working/k11-run01
    python K11B/execute.py extract --inputs /kaggle/input/rta-k11-private --run /kaggle/working/k11-run01
    python K11B/execute.py score --inputs /kaggle/input/rta-k11-private --run /kaggle/working/k11-run01
    python K11B/execute.py export --inputs /kaggle/input/rta-k11-private --run /kaggle/working/k11-run01

To rebuild the upload archive from the original repository root run python K11B/package.py rta_k11_gpu_input.zip. Use one extraction worker per run. The seven detectors and their fold-trained transformations are inherited from K10, with C=1 and development-only fitting. The score stage reruns failed score/report stages in isolated attempt directories and verifies final predictions independently. Neither the historical held-out nor candidate results serve as training or tuning inputs.

## Resume and download

For a same-session interruption, rerun Extract with the same run directory. Committed rows are restored verbatim. An uncommitted row is recomputed under the locked greedy generation and environment. A runtime exception stops the run at that row with completed rows intact. An invalid feature row is recorded as a failed extraction. Do not switch assets or adjust model settings mid-run.

For a new session, first stop extraction and run Export while the working directory is still available. Save k11-run01-checkpoint.zip or download it. Upload it to a private resume dataset or attach a saved notebook output. Set RESUME in the notebook and run Restore before Freeze and Extract. Restore to the same run ID and use identical package, assets and GPU environment. Export again after Score. Kaggle working storage is ephemeral, so a session that is reclaimed before export can lose unexported progress.

Download the final k11-run01-checkpoint.zip and the notebook logs. The archive contains the manifest and hash, overlap audit, execution lock, extraction journal and feature arrays, software and GPU metadata, predictions, fit metadata, JSON and CSV results, Markdown report, separate verification report and export hashes. An interim archive contains only the stages reached. Keep checkpoint and evidence files with the archived outputs for reproducibility.
