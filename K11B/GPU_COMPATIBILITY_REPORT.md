# GPU compatibility report

Local validation used CPU PyTorch 2.10.0 and an NVIDIA RTX 2050 visible through nvidia-smi. CUDA was unavailable to this PyTorch installation. The bundled synthetic smoke passed using archived-compatible scoring logic. The real CUDA smoke remains pending original assets and Kaggle execution.

The target is Kaggle GPU T4. The package exposes one GPU even on a dual-T4 allocation. It pins PyTorch 2.6.0 with CUDA 12.4, Transformers 4.49.0 and bitsandbytes 0.45.5. NumPy, SciPy and scikit-learn match the archived K10 versions. This is a proposed compatible stack. Run the NF4 quantization and dequantization check and the repeated historical-question smoke before freezing the fresh manifest. Model loading fails if it falls back to CPU or if the requested NF4 configuration is absent. Check the residual memory after the historical probe before a full run.

The extraction checkpoint records package versions, CUDA build, driver, GPU model, architecture, VRAM, inference seed and source hashes. The manifest and lock record the data revisions, Phi-2 snapshot hashes and the original lens hash. Resume enforces the same recorded environment and assets. GPU checkpoints have not been exercised locally. Library version or hardware differences from the original extraction remain potential numerical deviations and must be recorded.

Package references: [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) and [bitsandbytes 0.45.5](https://pypi.org/project/bitsandbytes/0.45.5/).
