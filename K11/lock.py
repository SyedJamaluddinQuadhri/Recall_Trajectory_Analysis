"""Lock the manifest, code and extraction assets before generation."""
import re
import sys
from pathlib import Path

from manifest import HERE, PROTOCOL, digest, read, write

run, checkpoint, snapshot, evidence = map(Path, sys.argv[1:])
assert re.fullmatch(r"[0-9a-f]{40}", snapshot.name)
assert (snapshot/"config.json").is_file()
assert (snapshot/"tokenizer.json").is_file()
assert read(snapshot/"config.json")["model_type"] == "phi"
assert list(snapshot.glob("*.safetensors")) or list(snapshot.glob("pytorch_model*.bin"))
note = read(evidence)
assert note["attested_by"] and note["original_lens_basis"] and note["phi2_snapshot_basis"]
assert digest(run/"manifest.json") == (run/"manifest.sha256").read_text().strip()
assert not (run/"extraction.json").exists()
write(run/"execution_lock.json", dict(
    manifest_sha256=digest(run/"manifest.json"), protocol_sha256=digest(PROTOCOL),
    lens_sha256=digest(checkpoint), snapshot_revision=snapshot.name,
    snapshot_sha256={p.name:digest(p) for p in sorted(snapshot.iterdir()) if p.is_file()},
    implementation_sha256={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},
    asset_evidence=note))
