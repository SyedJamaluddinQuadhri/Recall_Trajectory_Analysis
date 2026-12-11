"""Generate answers and extract the archived K10 feature blocks in manifest order."""
import sys
import time
from pathlib import Path

import numpy as np

from manifest import ROOT, PROTOCOL, digest, read, write

sys.path.insert(0, str(ROOT))
from src.dataset.build_factual_qa import exact_match, generate_answer, is_refusal
from src.instrumentation import model_loader
from src.instrumentation.trajectory_extractor import build_teacher_forced_input, extract_trajectory
from src.instrumentation.tuned_lens import load_tuned_lens
import torch


def main():
    run, checkpoint, snapshot = map(Path, sys.argv[1:])
    started = time.perf_counter()
    lock = read(run/"execution_lock.json")
    assert lock["lens_sha256"] == digest(checkpoint)
    assert lock["manifest_sha256"] == digest(run/"manifest.json")
    assert lock["protocol_sha256"] == digest(PROTOCOL)
    assert not (run/"extraction.json").exists() and not (run/"features.npz").exists()
    assert snapshot.name == lock["snapshot_revision"]
    assert all(digest(snapshot/name) == sha for name,sha in lock["snapshot_sha256"].items())
    assert all(digest(PROTOCOL.parent/name) == sha for name,sha in lock["implementation_sha256"].items())
    model_loader.MODEL_ID = str(snapshot.resolve())
    model, tokenizer = model_loader.load_phi2(device="cuda", use_4bit=True)
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Frozen extraction requires CUDA NF4. CPU fallback is incompatible.")
    structure = model_loader.get_model_structure(model)
    device = next(model.parameters()).device
    lens = load_tuned_lens(2560, 32, path=str(checkpoint), device=str(device))
    rows = read(run/"manifest.json")["rows"]
    layers = (3, 7, 11, 15, 19, 23, 27, 31)
    records, ids, hidden, trajectories = [], [], [], []
    with torch.inference_mode():
        for row in rows:
            record = dict(id=row["id"], source=row["source"])
            records.append(record)
            try:
                prompt = f"Q: {row['question']}\nA:"
                answer = generate_answer(model, tokenizer, row["question"], max_new_tokens=12)
                record["answer"] = answer
                if is_refusal(answer) or not answer.strip():
                    record["status"] = "refusal" if answer.strip() else "empty_answer"
                    continue
                trajectory = extract_trajectory(model, tokenizer, lens, structure, prompt, answer,
                                                max_answer_tokens=8)
                inputs, positions = build_teacher_forced_input(tokenizer, prompt,
                                                               trajectory.answer_token_ids, device)
                states = model(input_ids=inputs, output_hidden_states=True).hidden_states
                block = np.stack([states[layer+1][0, pos].to(torch.float16).cpu().numpy()
                                  for layer in layers for pos in (positions[0]-1, positions[-1])])
                signals = np.r_[trajectory.prob_trajectory, trajectory.entropy_trajectory,
                                trajectory.mlp_norm_trajectory, np.asarray(trajectory.rank_trajectory)/50000]
                if block.shape != (16, 2560) or signals.shape != (128,) or not (
                    np.isfinite(block).all() and np.isfinite(signals).all()
                ):
                    raise ValueError("Invalid feature shape or nonfinite value")
                record.update(status="ok", label=int(not exact_match(answer, row["gold_answers"])),
                              answer_tokens=trajectory.answer_token_ids)
                ids.append((row["source"], row["id"]))
                hidden.append(block)
                trajectories.append(signals)
            except (RuntimeError, ValueError, IndexError) as error:
                record.update(status="failed", error=str(error))
    with (run/"features.npz").open("xb") as stream:
        np.savez(stream, ids=np.asarray(ids, dtype=str).reshape(-1,2),
                 hidden=np.asarray(hidden, dtype=np.float16).reshape(-1,16,2560),
                 rta=np.asarray(trajectories).reshape(-1,128))
    write(run/"extraction.json", dict(records=records, features_sha256=digest(run/"features.npz"),
          seconds=time.perf_counter()-started, gpu=torch.cuda.get_device_name(),
          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()

