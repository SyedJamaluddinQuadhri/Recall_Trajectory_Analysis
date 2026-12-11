"""Drive the approved run and archive outputs without resampling."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"K11"))
from manifest import HISTORY, PROTOCOL, ROOT, digest, norm, read, write

PROTOCOL_SHA = "6f2b22778206bded4e3bee32a938aceff2054c56242415b6e48aca02251fd1c1"


def execute(script, *args):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)


def run_stage(run, output_names, script, *args):
    marker = run/(Path(script).stem+".complete.json")
    if marker.exists():
        assert all(digest(run/name)==sha for name,sha in read(marker).items())
        return
    # The stage receives immutable inputs and writes to an isolated attempt directory.
    # A failed fit or report can be rerun while preserving all previous attempt files.
    attempt = Path(tempfile.mkdtemp(prefix=Path(script).stem+"-",dir=run))
    for p in run.iterdir():
        if p.is_file() and p.name not in output_names and p.suffix != ".sqlite3":
            (attempt/p.name).hardlink_to(p)
    execute(script,attempt,*args)
    for name in output_names:
        (attempt/name).replace(run/name)
    write(marker,{name:digest(run/name) for name in output_names})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","freeze","extract","score","export"])
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    assets,run = args.inputs.resolve(),args.run.resolve()
    checkpoint, evidence = assets/"tuned_lens_phi2.pt",assets/"asset_evidence.json"
    snapshot = assets/"phi2"/read(evidence)["phi2_revision"]
    prior = assets/"prior_reviewed.json"
    pool = ROOT/"K11/candidates.json"
    assert digest(PROTOCOL) == PROTOCOL_SHA
    if args.stage=="smoke":
        execute("K11/smoke.py")
        execute("K11B/resume_extract.py",checkpoint,snapshot,evidence,"--smoke")
    elif args.stage=="freeze":
        from resume_extract import audit_lens,environment
        environment()
        audit_lens(checkpoint,evidence)
        reviewed = read(prior)
        assert reviewed["complete"] is True and reviewed["attested_by"] and reviewed["basis"]
        assert reviewed["registry_sha256"] == digest(HERE/"historical_registry_review.json")
        retained = {(r["source"],r["question"],r.get("entity_id","")) for r in reviewed["rows"]}
        assert all((r["source"],r["question"],r.get("entity_id","")) in retained
                   for r in read(HERE/"historical_registry_review.json")["rows"])
        assert all(norm(r["question"]) for r in reviewed["rows"])
        if not (run/"manifest.json").exists():
            execute("K11/manifest.py",pool,prior,run)
        manifest = read(run/"manifest.json")
        assert manifest["input_sha256"] == dict(pool=digest(pool),prior=digest(prior),
                                               historical_qa=digest(HISTORY),protocol=digest(PROTOCOL))
        if not (run/"execution_lock.json").exists():
            execute("K11/lock.py",run,checkpoint,snapshot,evidence)
    elif args.stage=="extract":
        execute("K11B/resume_extract.py",checkpoint,snapshot,evidence,"--run",run)
    elif args.stage=="score":
        run_stage(run,["predictions.csv","fit.json"],"K11/evaluate.py")
        run_stage(run,["results.json","results.csv","RESULTS.md"],"K11/results.py")
        run_stage(run,["VERIFICATION.md"],"K11/verify.py",pool,prior)
    else:
        assert (run/"execution_lock.json").exists()
        archive = run.parent/(run.name+"-checkpoint")
        bundle = Path(tempfile.mkdtemp(prefix="k11-export-",dir=run.parent))
        for p in run.iterdir():
            if p.is_file() and not p.name.endswith(("-journal","-wal","-shm")) and ".pending." not in p.name:
                shutil.copy2(p,bundle/p.name)
        shutil.copy2(prior,bundle/"prior_reviewed.json")
        shutil.copy2(PROTOCOL,bundle/"protocol.json")
        shutil.copy2(evidence,bundle/"asset_evidence.json")
        write(bundle/"export_hashes.json",{p.name:digest(p) for p in sorted(bundle.iterdir())})
        with tempfile.TemporaryDirectory(dir=run.parent) as tempdir:
            zipped = shutil.make_archive(str(Path(tempdir)/archive.name),"zip",root_dir=bundle)
            Path(zipped).replace(archive.with_suffix(".zip"))
        shutil.rmtree(bundle)
        print(archive.with_suffix(".zip"))


if __name__=="__main__":
    main()


