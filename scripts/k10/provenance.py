import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy
import scipy
import sklearn
from threadpoolctl import threadpool_info

root = Path.cwd()
folder = root/"evaluation/kaggle results/K1_hidden_states/hidden-states"
inputs = [*sorted(folder.glob("hidden_layer_*.npy")), folder/"index.json",
          root/"kaggle_package/data/trajectories/all_trajectories.pkl",
          root/"data/processed/labeled_qa.json", root/"evaluation/results/splits.json"]
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
out = Path(sys.argv[1])
with (out/"provenance.json").open("x") as f:
    json.dump(dict(inputs={p.relative_to(root).as_posix(): digest(p) for p in inputs},
                   protocol={p.name: digest(p) for p in (out/"config.json",out/"run.py",out/"README.md")},
                   python=platform.python_version(), numpy=numpy.__version__,
                   scipy=scipy.__version__, sklearn=sklearn.__version__), f, indent=2)
