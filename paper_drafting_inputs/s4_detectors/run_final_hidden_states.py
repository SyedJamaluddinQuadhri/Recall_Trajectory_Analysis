"""
run_final_hidden_states.py — Step 0 of the RTA final protocol.

Extracts raw hidden states at 8 sampled transformer layers (indices 3, 7,
11, 15, 19, 23, 27, 31) for every one of the 6,000 labeled QA examples,
using a single teacher-forced forward pass per example.

No TunedLens is used here — this script captures raw residual-stream
activations at the last prompt token and the last answer token for each
sampled layer, stored as fp16 numpy arrays.

Designed to run both locally (python scripts/run_final_hidden_states.py)
and as the body of a Kaggle notebook cell (KAGGLE_MODE=1).
"""

# ---------------------------------------------------------------------------
# 0. Environment bootstrapping — MUST happen before any src import so that
#    setup_environment() (called at module level in src/utils.py) is already
#    monkey-patched when src first loads.
# ---------------------------------------------------------------------------
import os
import sys

# Suppress tokenizer parallelism warnings early.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── Detect Kaggle ────────────────────────────────────────────────────────────
KAGGLE_MODE: bool = (
    os.environ.get("KAGGLE_MODE", "0") == "1"
    or os.path.exists("/kaggle")
)

# ── Path setup ───────────────────────────────────────────────────────────────
# Resolve the project root so that `src` is importable regardless of CWD.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # …/scripts/
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)                       # …/rta_project/

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

if KAGGLE_MODE and "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")

# ── Model-cache / HF home ────────────────────────────────────────────────────
if KAGGLE_MODE:
    _phi2_kaggle_cache = "/kaggle/input/phi2-model-cache"
    if os.path.exists(_phi2_kaggle_cache):
        MODEL_CACHE = _phi2_kaggle_cache
    else:
        MODEL_CACHE = "/root/.cache/huggingface"
else:
    MODEL_CACHE = os.path.join(_PROJECT_ROOT, ".hf_cache")

os.environ.setdefault("HF_HOME", MODEL_CACHE)
os.environ.setdefault("TRANSFORMERS_CACHE", MODEL_CACHE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

# ── Monkey-patch src.utils.setup_environment before src loads ─────────────
# src/utils.py calls setup_environment() at module level (line 77).  On
# Kaggle we want that call to be silent (no "RTX 2050" print/log).  We
# pre-register the patched version so that when `import src.utils` happens
# inside src/instrumentation/model_loader.py the patched name is already in
# sys.modules if we import src.utils first.
import importlib
import types

# Force-import src.utils so we can patch it before model_loader touches it.
import src.utils as _src_utils  # noqa: E402 — intentional early import

if KAGGLE_MODE:
    # Replace setup_environment with a silent no-op on Kaggle.
    def _silent_setup_environment():  # type: ignore[override]
        """No-op replacement for setup_environment() when KAGGLE_MODE=1.

        Preserves the env-var defaults that downstream code may rely on,
        but does NOT emit the "Environment configured for RTX 2050" message.
        """
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("TRANSFORMERS_CACHE", MODEL_CACHE)
        os.environ.setdefault("HF_HOME", MODEL_CACHE)

    _src_utils.setup_environment = _silent_setup_environment  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 1. Standard-library and third-party imports
# ---------------------------------------------------------------------------
import gc
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 2. Project imports  (src.utils already imported above)
# ---------------------------------------------------------------------------
from src.utils import get_logger
from src.instrumentation.model_loader import load_phi2, get_model_structure
from src.instrumentation.trajectory_extractor import (
    build_teacher_forced_input,
    LayerTrajectory,
)

# ---------------------------------------------------------------------------
# 3. Logger
# ---------------------------------------------------------------------------
log = get_logger("rta.run_final_hidden_states")

# ---------------------------------------------------------------------------
# 4. Constants
# ---------------------------------------------------------------------------
N_EXAMPLES: int = 6_000
HIDDEN_DIM: int = 2_560          # Phi-2 residual-stream width
N_TOTAL_LAYERS: int = 32         # Phi-2 transformer blocks

# Every 4th layer, 0-indexed.  hidden_states[L+1] in the HF output tuple
# corresponds to transformer layer L (hidden_states[0] is the embedding).
LAYERS_TO_SAVE: List[int] = [3, 7, 11, 15, 19, 23, 27, 31]

CHECKPOINT_INTERVAL: int = 100   # Save checkpoint every N examples

# ---------------------------------------------------------------------------
# 5. Path configuration (local vs Kaggle)
# ---------------------------------------------------------------------------
if KAGGLE_MODE:
    DATASET_DIR = Path(os.environ.get("DATASET_DIR", "/kaggle/input/rta-final-data"))
    OUTPUT_DIR  = Path("/kaggle/working")
else:
    DATASET_DIR = Path(_PROJECT_ROOT)
    OUTPUT_DIR  = Path(_PROJECT_ROOT)

LABELED_QA_PATH    = DATASET_DIR / "data" / "processed" / "labeled_qa.json"
TRAJECTORIES_PATH  = DATASET_DIR / "data" / "trajectories" / "all_trajectories.pkl"
HIDDEN_STATES_DIR  = OUTPUT_DIR  / "hidden_states"
CHECKPOINT_PATH    = HIDDEN_STATES_DIR / "checkpoint.json"
INDEX_PATH         = HIDDEN_STATES_DIR / "index.json"
RUN_LOG_PATH       = HIDDEN_STATES_DIR / "run_log.json"


# ---------------------------------------------------------------------------
# 6. Helper utilities
# ---------------------------------------------------------------------------

def _npy_path(layer_idx: int, pos: str) -> Path:
    """Return path to hidden_layer_{L}_{pos}.npy (pos = 'prompt' or 'answer')."""
    return HIDDEN_STATES_DIR / f"hidden_layer_{layer_idx}_{pos}.npy"


def _load_checkpoint() -> int:
    """Return last completed index from checkpoint, or -1 if none exists."""
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            idx = int(data.get("last_completed_idx", -1))
            log.info("Resuming from checkpoint: last_completed_idx=%d", idx)
            return idx
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            log.warning("Checkpoint file corrupt (%s); starting from scratch.", exc)
    return -1


def _save_checkpoint(last_idx: int) -> None:
    """Persist checkpoint JSON atomically (write-then-rename not available on
    all platforms, so we write directly — acceptable for this use-case)."""
    HIDDEN_STATES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"last_completed_idx": last_idx}, fh)


def _disk_gb(directory: Path) -> float:
    """Return total size of all files under *directory* in gigabytes."""
    total_bytes = sum(
        f.stat().st_size
        for f in directory.rglob("*")
        if f.is_file()
    )
    return round(total_bytes / 1e9, 4)


def _peak_vram_gb() -> float:
    """Return peak CUDA memory allocated (device 0) in gigabytes."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(0) / 1e9, 4)
    return 0.0


# ---------------------------------------------------------------------------
# 7. Data-loading helpers
# ---------------------------------------------------------------------------

def load_labeled_qa(path: Path) -> List[Dict[str, Any]]:
    """Load labeled_qa.json; validate shape."""
    log.info("Loading labeled QA from %s", path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    log.info("Loaded %d examples from labeled_qa.json", len(data))
    if len(data) != N_EXAMPLES:
        log.warning(
            "Expected %d examples, got %d — proceeding with actual count.",
            N_EXAMPLES, len(data),
        )
    return data


def load_trajectories(path: Path):
    """Load all_trajectories.pkl.

    Expected structure: dict with keys 'trajectories' (list of
    LayerTrajectory) and 'labels' (list of int).
    """
    log.info("Loading trajectories from %s", path)
    with open(path, "rb") as fh:
        bundle = pickle.load(fh)
    trajectories: List[LayerTrajectory] = bundle["trajectories"]
    labels: List[int] = bundle["labels"]
    log.info(
        "Loaded %d trajectories, %d labels",
        len(trajectories), len(labels),
    )
    return trajectories, labels


# ---------------------------------------------------------------------------
# 8. Array management
# ---------------------------------------------------------------------------

def load_or_create_arrays(
    resume_from: int,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Return (prompt_arrays, answer_arrays) pre-allocated or loaded from disk.

    On a fresh run each value is np.zeros((N_EXAMPLES, HIDDEN_DIM), fp16).
    On resume, existing .npy files are memory-mapped so only the new rows
    need to be written, avoiding a full reload.
    """
    HIDDEN_STATES_DIR.mkdir(parents=True, exist_ok=True)
    prompt_arrays: Dict[int, np.ndarray] = {}
    answer_arrays: Dict[int, np.ndarray] = {}

    for layer_idx in LAYERS_TO_SAVE:
        p_path = _npy_path(layer_idx, "prompt")
        a_path = _npy_path(layer_idx, "answer")

        if resume_from >= 0 and p_path.exists() and a_path.exists():
            # Memory-map existing arrays; we will overwrite rows from
            # (resume_from + 1) onward.
            log.info("Memory-mapping existing array for layer %d", layer_idx)
            prompt_arrays[layer_idx] = np.load(str(p_path), mmap_mode="r+")
            answer_arrays[layer_idx] = np.load(str(a_path), mmap_mode="r+")
        else:
            # Allocate fresh zero arrays and immediately save to disk so
            # that mmap'ing works on subsequent checkpoint resumes.
            log.info("Allocating fresh arrays for layer %d", layer_idx)
            arr_p = np.zeros((N_EXAMPLES, HIDDEN_DIM), dtype=np.float16)
            arr_a = np.zeros((N_EXAMPLES, HIDDEN_DIM), dtype=np.float16)
            np.save(str(p_path), arr_p)
            np.save(str(a_path), arr_a)
            # Open the saved files in read-write mmap mode.
            prompt_arrays[layer_idx] = np.load(str(p_path), mmap_mode="r+")
            answer_arrays[layer_idx] = np.load(str(a_path), mmap_mode="r+")

    return prompt_arrays, answer_arrays


# ---------------------------------------------------------------------------
# 9. Single-example extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_hidden_states_for_example(
    model,
    tokenizer,
    trajectory: LayerTrajectory,
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Run one forward pass and return per-layer hidden states as fp16 numpy.

    Uses the stored prompt and answer_text from *trajectory* — no
    re-generation is performed.

    Returns:
        prompt_vecs: {layer_idx: np.ndarray shape (2560,) fp16}
        answer_vecs: {layer_idx: np.ndarray shape (2560,) fp16}

    Raises:
        ValueError if answer_token_ids is empty after tokenisation.
    """
    answer_token_ids = trajectory.answer_token_ids
    if not answer_token_ids:
        raise ValueError(
            "trajectory.answer_token_ids is empty; cannot determine positions."
        )

    # Build teacher-forced input tensor and position list.
    input_ids, predict_positions = build_teacher_forced_input(
        tokenizer,
        trajectory.prompt,
        answer_token_ids,
        device,
    )

    # predict_positions: list of positions where the model predicts each
    # answer token (i.e., the positions that receive the context of
    # prompt + preceding answer tokens).
    #
    # Per spec:
    #   last_prompt_pos  = predict_positions[0] - 1
    #   last_answer_pos  = predict_positions[-1]
    last_prompt_pos = predict_positions[0] - 1
    last_answer_pos = predict_positions[-1]

    # Single forward pass with hidden states.
    out = model(input_ids=input_ids, output_hidden_states=True)

    # hidden_states is a tuple of length 33:
    #   [0]    -> embedding output
    #   [1..32] -> transformer layer outputs (0-indexed layer L ↔ index L+1)
    hidden_states = out.hidden_states

    prompt_vecs: Dict[int, np.ndarray] = {}
    answer_vecs: Dict[int, np.ndarray] = {}

    for layer_idx in LAYERS_TO_SAVE:
        hs = hidden_states[layer_idx + 1]  # shape: (1, seq_len, 2560)
        # Extract the single position, squeeze batch dim -> (2560,)
        p_vec = hs[0, last_prompt_pos, :].cpu().to(torch.float16).numpy()
        a_vec = hs[0, last_answer_pos, :].cpu().to(torch.float16).numpy()
        prompt_vecs[layer_idx] = p_vec
        answer_vecs[layer_idx] = a_vec

    return prompt_vecs, answer_vecs


# ---------------------------------------------------------------------------
# 10. Main extraction loop
# ---------------------------------------------------------------------------

def run_extraction() -> None:
    """End-to-end hidden-state extraction pipeline."""
    t_start = time.time()
    HIDDEN_STATES_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=== run_final_hidden_states.py  START ===")
    log.info("KAGGLE_MODE=%s", KAGGLE_MODE)
    log.info("DATASET_DIR=%s", DATASET_DIR)
    log.info("OUTPUT_DIR=%s", OUTPUT_DIR)
    log.info("HIDDEN_STATES_DIR=%s", HIDDEN_STATES_DIR)
    log.info("Layers to save: %s", LAYERS_TO_SAVE)

    # ── Load data ────────────────────────────────────────────────────────────
    labeled_qa = load_labeled_qa(LABELED_QA_PATH)
    n_examples_actual = len(labeled_qa)

    trajectories, labels = load_trajectories(TRAJECTORIES_PATH)

    if len(trajectories) != n_examples_actual:
        log.warning(
            "Mismatch: labeled_qa has %d rows, trajectories has %d. "
            "Using min of the two.",
            n_examples_actual, len(trajectories),
        )
        n_examples_actual = min(n_examples_actual, len(trajectories))

    # ── Load model ───────────────────────────────────────────────────────────
    log.info("Loading Phi-2 (4-bit GPU)…")
    model, tokenizer = load_phi2(device="cuda", use_4bit=True)
    structure = get_model_structure(model)

    # VRAM guard: assert < 2.5 GB immediately after loading.
    if torch.cuda.is_available():
        vram_allocated_gb = torch.cuda.memory_allocated(0) / 1e9
        log.info("VRAM allocated after model load: %.3f GB", vram_allocated_gb)
        assert vram_allocated_gb < 2.5, (
            f"VRAM guard failed: {vram_allocated_gb:.3f} GB >= 2.5 GB after "
            "loading the 4-bit model. Check quantisation config."
        )
    else:
        vram_allocated_gb = 0.0
        log.warning("CUDA not available — VRAM guard skipped.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Checkpoint resume ────────────────────────────────────────────────────
    last_completed = _load_checkpoint()
    start_idx = last_completed + 1
    log.info("Starting extraction from example index %d", start_idx)

    # ── Pre-allocate / load output arrays ────────────────────────────────────
    prompt_arrays, answer_arrays = load_or_create_arrays(last_completed)

    # ── Build index list (populated regardless of resume state) ──────────────
    # Load existing index if resuming, otherwise build from scratch.
    index_list: List[Dict[str, Any]] = []
    if INDEX_PATH.exists() and start_idx > 0:
        try:
            with open(INDEX_PATH, "r", encoding="utf-8") as fh:
                index_list = json.load(fh)
            log.info("Loaded %d existing index entries from %s", len(index_list), INDEX_PATH)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Could not load existing index (%s); rebuilding from scratch.", exc)
            index_list = []

    # Ensure index_list has entries for already-processed rows.
    # If it's shorter than start_idx, fill from labeled_qa.
    while len(index_list) < start_idx:
        i = len(index_list)
        row = labeled_qa[i]
        index_list.append({
            "row": i,
            "example_idx": i,
            "source": row.get("source", ""),
            "label": int(labels[i]) if i < len(labels) else (1 if str(row.get("label", "")).strip().lower() == "confabulated" else 0),
        })

    # ── Extraction loop ───────────────────────────────────────────────────────
    model.eval()
    n_errors = 0

    for i in range(start_idx, n_examples_actual):
        row = labeled_qa[i]
        traj = trajectories[i]

        # Append index entry for this row.
        index_list.append({
            "row": i,
            "example_idx": i,
            "source": str(row.get("source", "")),
            "label": int(labels[i]) if i < len(labels) else (1 if str(row.get("label", "")).strip().lower() == "confabulated" else 0),
        })

        try:
            prompt_vecs, answer_vecs = extract_hidden_states_for_example(
                model, tokenizer, traj, device
            )
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Error on example %d (%s): %s — filling with zeros.",
                i, row.get("source", "?"), exc,
            )
            n_errors += 1
            # Leave the pre-allocated zeros in place; continue processing.
            prompt_vecs = {L: np.zeros(HIDDEN_DIM, dtype=np.float16) for L in LAYERS_TO_SAVE}
            answer_vecs = {L: np.zeros(HIDDEN_DIM, dtype=np.float16) for L in LAYERS_TO_SAVE}

        # Write into the memory-mapped arrays.
        for layer_idx in LAYERS_TO_SAVE:
            prompt_arrays[layer_idx][i] = prompt_vecs[layer_idx]
            answer_arrays[layer_idx][i] = answer_vecs[layer_idx]

        # ── Checkpoint every CHECKPOINT_INTERVAL examples ─────────────────
        if (i + 1) % CHECKPOINT_INTERVAL == 0 or i == n_examples_actual - 1:
            # Flush mmap arrays to disk.
            for layer_idx in LAYERS_TO_SAVE:
                prompt_arrays[layer_idx].flush()
                answer_arrays[layer_idx].flush()

            # Persist index JSON.
            with open(INDEX_PATH, "w", encoding="utf-8") as fh:
                json.dump(index_list, fh)

            # Persist checkpoint.
            _save_checkpoint(i)

            # Free GPU memory cache.
            torch.cuda.empty_cache()

            elapsed = time.time() - t_start
            log.info(
                "Checkpoint: completed=%d/%d  errors=%d  elapsed=%.1fs",
                i + 1, n_examples_actual, n_errors, elapsed,
            )

    # ── Final flush (ensure last batch is written) ────────────────────────
    for layer_idx in LAYERS_TO_SAVE:
        prompt_arrays[layer_idx].flush()
        answer_arrays[layer_idx].flush()

    with open(INDEX_PATH, "w", encoding="utf-8") as fh:
        json.dump(index_list, fh)

    _save_checkpoint(n_examples_actual - 1)

    # ── Save run_log.json ─────────────────────────────────────────────────
    duration_s = round(time.time() - t_start, 2)
    peak_vram = _peak_vram_gb()
    disk_gb   = _disk_gb(HIDDEN_STATES_DIR)

    run_log = {
        "n_examples": n_examples_actual,
        "layers_saved": LAYERS_TO_SAVE,
        "disk_gb": disk_gb,
        "peak_vram_gb": peak_vram,
        "duration_s": duration_s,
        "n_errors": n_errors,
        "kaggle_mode": KAGGLE_MODE,
    }
    with open(RUN_LOG_PATH, "w", encoding="utf-8") as fh:
        json.dump(run_log, fh, indent=2)

    log.info("run_log.json written: %s", run_log)

    # ── Print sizes of all output files ──────────────────────────────────
    print("\n=== Output file sizes ===")
    for f in sorted(HIDDEN_STATES_DIR.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / 1e6
            print(f"  {f.name:50s}  {size_mb:8.2f} MB")
    print(f"\n  Total: {disk_gb:.3f} GB")
    print(f"  Duration: {duration_s:.1f}s")
    print(f"  Peak VRAM: {peak_vram:.3f} GB")
    print(f"  Errors: {n_errors}")
    print("=== Done ===\n")

    log.info("=== run_final_hidden_states.py  DONE ===")


# ---------------------------------------------------------------------------
# 11. Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract hidden states from Phi-2")
    parser.add_argument("--data-dir", default=None, help="Dataset directory")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    args, _ = parser.parse_known_args()

    if args.data_dir:
        DATASET_DIR = Path(args.data_dir)
        LABELED_QA_PATH = DATASET_DIR / "data" / "processed" / "labeled_qa.json"
        TRAJECTORIES_PATH = DATASET_DIR / "data" / "trajectories" / "all_trajectories.pkl"
    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        HIDDEN_STATES_DIR = OUTPUT_DIR / "hidden_states"
        CHECKPOINT_PATH = HIDDEN_STATES_DIR / "checkpoint.json"
        INDEX_PATH = HIDDEN_STATES_DIR / "index.json"
        RUN_LOG_PATH = HIDDEN_STATES_DIR / "run_log.json"

    run_extraction()
else:
    # Allow the script body to be executed when pasted into a Kaggle notebook
    # cell (where __name__ == '__main__' is not True but the cell IS executed
    # top-to-bottom).  In that context the caller imports this module or runs
    # it via exec(); calling run_extraction() explicitly is the safest pattern.
    # We do NOT auto-run here to avoid side-effects on bare import.
    pass
