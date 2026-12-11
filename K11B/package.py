"""Build the private Kaggle input archive from required repository files."""
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
output = Path(sys.argv[1])
trees = ("src","K10","K11","K11B","evaluation/results/K10/20261206T145045Z",
         "evaluation/kaggle results/K1_hidden_states/hidden-states")
paths = [p for name in trees for p in (root/name).rglob("*")
         if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".zip",".pyc")]
paths += [root/p for p in ("data/processed/labeled_qa.json",
          "evaluation/results/splits.json","kaggle_package/data/trajectories/all_trajectories.pkl",
          "configs/config.yaml")]
with ZipFile(output,"x",compression=ZIP_DEFLATED,compresslevel=2) as archive:
    for p in sorted(set(paths)):
        archive.write(p,p.relative_to(root).as_posix())
print(output)
