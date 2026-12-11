"""Synthetic checks for component exclusion and an independent AUROC cross-check."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

import manifest
from results import statistics
from verify import pair_auc

with tempfile.TemporaryDirectory() as temporary:
    archive = Path(temporary)/"history.json"
    manifest.write(archive, [{"question":"Alpha bravo charlie delta echo","subject":"Used entity"}])
    rows = [{"source":"popqa","question":"Alpha bravo charlie delta echo fox","id":"a","subject":"Bridge"},
            {"source":"popqa","question":"Who painted the gate?","id":"b","subject":"Bridge"},
            {"source":"popqa","question":"How far is Saturn?","id":"c"},
            {"source":"triviaqa","question":"Where is the mountain?","id":"d"}]
    cfg = manifest.read(manifest.PROTOCOL)
    cfg["targets"] = {"popqa":1,"triviaqa":1}
    prior = dict(complete=True,attested_by="synthetic",basis="synthetic",rows=[])
    original_read = manifest.read
    with patch.object(manifest,"HISTORY",archive), patch.object(
        manifest,"read", side_effect=lambda path: cfg if path == manifest.PROTOCOL else original_read(path)
    ):
        picked, audit = manifest.construct(
            dict(rows=rows,sources={k:{"revision":"a"*40} for k in cfg["targets"]}), prior)
    assert [row["id"] for row in picked] == ["c","d"]
    assert audit["popqa"]["overlap"] == 2

rng = np.random.default_rng(81)
rows = [dict(source=source,group=str(i//2),label=i%3>0,
             **dict(zip(cfg["models"],rng.integers(0,5,len(cfg["models"])))))
        for source in cfg["targets"] for i in range(12)]
with patch("results.read", return_value=dict(cfg,bootstrap_replicates=50)):
    x = statistics(rows,pair_auc)
    y = statistics(rows,lambda a,b,w:roc_auc_score(a,b,sample_weight=w))
for source in x:
    for model, values in x[source]["paired"].items():
        expected = y[source]["paired"][model]
        np.testing.assert_allclose([values["delta"], *values["ci95"]], [expected["delta"], *expected["ci95"]])
print("Synthetic component exclusion and paired bootstrap checks passed.")
