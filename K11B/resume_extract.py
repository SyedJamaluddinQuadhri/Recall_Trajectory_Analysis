"""A resumable extraction entry point with atomic per-example commits."""
import argparse
import io
import json
import os
import platform
import random
import sqlite3
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"K11"))
from extract import (ROOT, PROTOCOL, build_teacher_forced_input, digest, exact_match,
                     extract_trajectory, generate_answer, is_refusal, load_tuned_lens,
                     model_loader, np, read, torch)
from manifest import HISTORY, write

HERE = Path(__file__).resolve().parent
SEED = 1103
LAYERS = (3,7,11,15,19,23,27,31)


def audit_lens(checkpoint, evidence):
    metadata = read(evidence)
    assert metadata["lens_sha256"].lower() == digest(checkpoint)
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    rank = state["rank"]
    assert (state["hidden_dim"],state["n_layers"],rank) == (2560,32,256)
    expected = {f"translators.{i}.{name}":shape for i in range(32) for name,shape in (
        ("down.weight",(rank,2560)),("up.weight",(2560,rank)),("up.bias",(2560,)))}
    assert set(state["state_dict"]) == set(expected)
    assert all(tuple(t.shape)==expected[k] and torch.isfinite(t).all()
               for k,t in state["state_dict"].items())
    return metadata


def environment():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    modules = ["torch","numpy","scipy","scikit-learn","transformers","bitsandbytes",
               "accelerate","datasets","huggingface-hub","tokenizers","safetensors",
               "pyarrow","threadpoolctl"]
    packages = {name:version(name) for name in modules}
    for line in (HERE/"requirements-k11.txt").read_text().splitlines():
        if line.strip():
            name, required = line.split("==")
            assert packages[name] == required, (name, packages[name], required)
    driver = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                      "--format=csv,noheader"],text=True).strip().splitlines()[0]
    return dict(python=platform.python_version(), platform=platform.machine(), packages=packages,
                cuda=torch.version.cuda, driver=driver, gpu=torch.cuda.get_device_name(),
                capability=list(torch.cuda.get_device_capability()),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory, inference_seed=SEED)


def load_assets(checkpoint, snapshot):
    import bitsandbytes as bnb
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    sample = torch.linspace(-1,1,256,device="cuda",dtype=torch.float16).reshape(16,16)
    packed, state = bnb.functional.quantize_4bit(sample,quant_type="nf4",compress_statistics=True)
    restored = bnb.functional.dequantize_4bit(packed,state)
    assert restored.shape == sample.shape and torch.isfinite(restored).all()
    model_loader.MODEL_ID = str(snapshot.resolve())
    model,tokenizer = model_loader.load_phi2(device="cuda",use_4bit=True)
    assert model.is_loaded_in_4bit
    config = model.config.quantization_config
    assert config.bnb_4bit_quant_type == "nf4" and config.bnb_4bit_use_double_quant
    device = next(model.parameters()).device
    assert device.type == "cuda"
    structure = model_loader.get_model_structure(model)
    lens = load_tuned_lens(2560,32,path=str(checkpoint),device=str(device))
    return model,tokenizer,lens,structure,device


@torch.inference_mode()
def extract_row(row, assets):
    model,tokenizer,lens,structure,device = assets
    record = dict(source=row["source"],id=row["id"])
    prompt = f"Q: {row['question']}\nA:"
    answer = generate_answer(model,tokenizer,row["question"],max_new_tokens=12)
    record["answer"] = answer
    if is_refusal(answer) or not answer.strip():
        record["status"] = "refusal" if answer.strip() else "empty_answer"
        return record,None,None
    trajectory = extract_trajectory(model,tokenizer,lens,structure,prompt,answer,max_answer_tokens=8)
    inputs,positions = build_teacher_forced_input(tokenizer,prompt,trajectory.answer_token_ids,device)
    states = model(input_ids=inputs,output_hidden_states=True).hidden_states
    hidden = np.stack([states[l+1][0,p].to(torch.float16).cpu().numpy()
                       for l in LAYERS for p in (positions[0]-1,positions[-1])])
    rta = np.r_[trajectory.prob_trajectory,trajectory.entropy_trajectory,
                trajectory.mlp_norm_trajectory,np.asarray(trajectory.rank_trajectory)/50000]
    if hidden.shape != (16,2560) or rta.shape != (128,) or not (
        np.isfinite(hidden).all() and np.isfinite(rta).all()
    ):
        record.update(status="failed",error="Invalid feature shape or nonfinite values")
        return record,None,None
    record.update(status="ok",label=int(not exact_match(answer,row["gold_answers"])),
                  answer_tokens=trajectory.answer_token_ids)
    return record,hidden,rta


def encode(hidden,rta):
    if hidden is None:
        return None
    stream = io.BytesIO()
    np.savez(stream,hidden=hidden,rta=rta)
    return stream.getvalue()


def stage(args):
    env = environment()
    audit_lens(args.checkpoint,args.evidence)
    assert read(args.evidence)["phi2_revision"] == args.snapshot.name
    if args.smoke:
        assets = load_assets(args.checkpoint,args.snapshot)
        question = dict(read(HISTORY)[0],id="historical-index-0")
        record,hidden,rta = extract_row(question,assets)
        again,h2,r2 = extract_row(question,assets)
        assert record == again and record["status"] == "ok"
        np.testing.assert_array_equal(hidden,h2)
        np.testing.assert_array_equal(rta,r2)
        print("Historical GPU smoke passed with identical repeated extractions.")
        return

    lock = read(args.run/"execution_lock.json")
    assert lock["asset_evidence"] == read(args.evidence)
    assert lock["protocol_sha256"] == digest(PROTOCOL)
    assert lock["manifest_sha256"] == digest(args.run/"manifest.json")
    assert lock["lens_sha256"] == digest(args.checkpoint)
    assert lock["snapshot_revision"] == args.snapshot.name
    assert all(digest(args.snapshot/k)==v for k,v in lock["snapshot_sha256"].items())
    assert all(digest(PROTOCOL.parent/k)==v for k,v in lock["implementation_sha256"].items())
    signature = dict(environment=env,lock_sha256=digest(args.run/"execution_lock.json"),
                     code={p.name:digest(p) for p in HERE.glob("*.py")},
                     shared_code={p.relative_to(ROOT).as_posix():digest(p)
                                  for p in sorted((ROOT/"src").rglob("*.py"))})
    env_file = args.run/"runtime.json"
    if env_file.exists():
        assert read(env_file)==signature, "Runtime or code differs from the existing extraction"
    else:
        write(env_file,signature)
    rows = read(args.run/"manifest.json")["rows"]
    with sqlite3.connect(args.run/"extraction.sqlite3",timeout=1) as db:
        db.execute("CREATE TABLE IF NOT EXISTS frames (i INTEGER PRIMARY KEY, record TEXT, features BLOB, seconds REAL)")
        db.execute("CREATE TABLE IF NOT EXISTS signature (id INTEGER PRIMARY KEY, value TEXT)")
        saved = db.execute("SELECT value FROM signature WHERE id=1").fetchone()
        if saved is None:
            db.execute("INSERT INTO signature VALUES (1,?)",(json.dumps(signature,sort_keys=True),))
        else:
            assert json.loads(saved[0])==signature
        db.commit()
        assets = None
        for i,row in enumerate(rows):
            if db.execute("SELECT 1 FROM frames WHERE i=?",(i,)).fetchone():
                continue
            if assets is None:
                assets = load_assets(args.checkpoint,args.snapshot)
            started = time.perf_counter()
            record,h,r = extract_row(row,assets)
            with db:
                db.execute("INSERT INTO frames VALUES (?,?,?,?)",
                           (i,json.dumps(record),encode(h,r),time.perf_counter()-started))
            if (i+1)%25 == 0:
                print(f"Committed {i+1}/{len(rows)} extraction rows",flush=True)
        records, ids, hidden, trajectories = [],[],[],[]
        elapsed = 0
        for i,raw,blob,seconds in db.execute("SELECT * FROM frames ORDER BY i"):
            record = json.loads(raw)
            assert i == len(records) and (record["source"],record["id"]) == (rows[i]["source"],rows[i]["id"])
            records.append(record)
            elapsed += seconds
            if blob is not None:
                with np.load(io.BytesIO(blob),allow_pickle=False) as values:
                    ids.append((record["source"],record["id"]))
                    hidden.append(values["hidden"])
                    trajectories.append(values["rta"])
        assert len(records)==len(rows)
    features = args.run/"features.npz"
    output = args.run/"extraction.json"
    if output.exists():
        assert read(output)["features_sha256"] == digest(features)
        return
    temp = args.run/"features.pending.npz"
    np.savez(temp,ids=np.asarray(ids,dtype=str).reshape(-1,2),
             hidden=np.asarray(hidden,dtype=np.float16).reshape(-1,16,2560),
             rta=np.asarray(trajectories).reshape(-1,128))
    os.replace(temp,features)
    pending = args.run/"extraction.pending.json"
    pending.write_text(json.dumps(dict(records=records,features_sha256=digest(features),
           seconds=elapsed,gpu=env["gpu"],peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()
           if assets else None)),encoding="utf8")
    os.replace(pending,output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("evidence",type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",type=Path)
    mode.add_argument("--smoke",action="store_true")
    stage(parser.parse_args())
