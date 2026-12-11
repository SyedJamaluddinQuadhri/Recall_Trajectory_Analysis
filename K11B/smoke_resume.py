"""Check journal persistence without loading a model or a fresh dataset."""
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from resume_extract import encode

with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)/"test.sqlite3"
    h = np.arange(16*2560,dtype=np.float32).astype("float16").reshape(16,2560)
    r = np.arange(128,dtype=float)
    record = dict(id="synthetic",source="synthetic",status="ok")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE frames (i INTEGER PRIMARY KEY, record TEXT, features BLOB, seconds REAL)")
        db.execute("INSERT INTO frames VALUES (?,?,?,?)",(0,json.dumps(record),encode(h,r),1))
    db.close()
    with sqlite3.connect(path) as db:
        try:
            with db:
                db.execute("INSERT INTO frames VALUES (?,?,?,?)",(1,"{}",None,1))
                raise RuntimeError("synthetic interruption")
        except RuntimeError:
            pass
    db.close()
    with sqlite3.connect(path) as db:
        [(i,raw,blob,_)] = db.execute("SELECT * FROM frames").fetchall()
        assert i==0 and json.loads(raw)==record
        with np.load(io.BytesIO(blob),allow_pickle=False) as v:
            np.testing.assert_array_equal(v["hidden"],h)
            np.testing.assert_array_equal(v["rta"],r)
    db.close()
print("Synthetic SQLite resume test passed.")
