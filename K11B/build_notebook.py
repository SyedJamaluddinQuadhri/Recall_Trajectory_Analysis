"""Generate the Kaggle notebook from executable standalone stages."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent

def md(text):
    return dict(cell_type="markdown",metadata={},source=text.splitlines(keepends=True))

def code(text):
    return dict(cell_type="code",metadata={},source=text.splitlines(keepends=True),outputs=[],execution_count=None)

cells = [
    md("# K11 independent evaluation\n\nUse a Kaggle GPU T4 runtime. Attach your private input dataset before running. Run the historical smoke before enabling manifest selection."),
    code("""from pathlib import Path
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile

MOUNTS = Path('/kaggle/input')
INPUT_OVERRIDE = None  # Optional Path to the directory containing the uploaded assets.
if INPUT_OVERRIDE is None:
    roots = {p.parent for p in MOUNTS.rglob('rta_k11_gpu_input.zip')}
    roots.update(p.parent.parent for p in MOUNTS.rglob('K11/protocol.json'))
    if len(roots) != 1:
        raise FileNotFoundError(
            f'Expected one K11 upload, found {sorted(map(str, roots))}. '
            f'Mounted entries: {sorted(p.name for p in MOUNTS.iterdir()) if MOUNTS.exists() else []}. '
            'Attach the private dataset via Add Input, or set INPUT_OVERRIDE.'
        )
    INPUT = next(iter(roots))
else:
    INPUT = Path(INPUT_OVERRIDE)
print('K11 input:', INPUT)
WORK = Path('/kaggle/working')
REPO = WORK / 'rta-k11-repo'
RUN = WORK / 'k11-run01'
VENV = WORK / 'rta-k11-venv'
PYTHON = VENV / 'bin/python'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
if not (REPO / 'K11B/execute.py').is_file():
    if not REPO.exists():
        if (INPUT / 'rta_k11_gpu_input.zip').is_file():
            with ZipFile(INPUT / 'rta_k11_gpu_input.zip') as archive:
                archive.extractall(REPO)
        elif (INPUT / 'K11B/execute.py').is_file():
            shutil.copytree(INPUT, REPO, ignore=shutil.ignore_patterns(
                'phi2', 'tuned_lens_phi2.pt', 'prior_reviewed.json', 'asset_evidence.json'))
    if not (REPO / 'K11B/execute.py').is_file():
        raise FileNotFoundError(f'K11 code missing from {INPUT} or partial checkout at {REPO}.')
def call(*args):
    subprocess.run([str(PYTHON), *map(str,args)],cwd=REPO,check=True)
def stage(name):
    call(REPO/'K11B/execute.py',name,'--inputs',INPUT,'--run',RUN)
"""),
    md("## Install pinned dependencies\n\nInstall in an isolated virtual environment. The remaining cells use fresh Python subprocesses."),
    code("""if not PYTHON.exists():
    base = next((p for v in ('python3.12', 'python3.11') if (p := shutil.which(v))), None)
    if base is None:
        raise RuntimeError('Install Python 3.12 or 3.11 in this runtime before creating the pinned CUDA environment.')
    subprocess.run([base,'-m','venv',str(VENV)],check=True)
call('-m','pip','install','--index-url','https://download.pytorch.org/whl/cu124','torch==2.6.0+cu124')
call('-m','pip','install','-r',REPO/'K11B/requirements-k11.txt')
subprocess.run(['nvidia-smi'],check=True)
"""),
    md("## Validate CUDA, NF4, the original lens and historical extraction\n\nThis runs only on an archived historical question and tests repeated generation and feature equality."),
    code('''import json
import re

required = [INPUT/'asset_evidence.json', INPUT/'tuned_lens_phi2.pt']
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError(
        'Add these original run assets to the private dataset and refresh its version: '
        + ', '.join(missing)
    )
evidence = json.loads(required[0].read_text(encoding='utf8'))
for key in ('attested_by', 'original_lens_basis', 'phi2_snapshot_basis'):
    if not isinstance(evidence.get(key), str) or not evidence[key].strip():
        raise ValueError(f'Fill {key} in asset_evidence.json from your original run records.')
for key, length in [('phi2_revision', 40), ('lens_sha256', 64)]:
    if not re.fullmatch(r'[0-9a-f]{' + str(length) + '}', str(evidence.get(key, ''))):
        raise ValueError(f'Enter the actual lowercase hexadecimal {key} in asset_evidence.json.')
snapshot = INPUT/'phi2'/evidence['phi2_revision']
if not all((snapshot/name).is_file() for name in ('config.json', 'tokenizer.json')):
    raise FileNotFoundError(f'Upload the complete Phi-2 snapshot to {snapshot}.')
if not (list(snapshot.glob('*.safetensors')) or list(snapshot.glob('pytorch_model*.bin'))):
    raise FileNotFoundError(f'Model weights are missing from {snapshot}.')
stage('smoke')
'''),
    md("## Restore an interrupted run, if applicable\n\nAttach your private resume dataset and fill RESUME. Use the bundle from the same run and don't mix files across runs."),
    code("""RESUME = None  # Example: Path('/kaggle/input/rta-k11-resume/k11-run01-checkpoint.zip')
if RESUME and not RUN.exists():
    with ZipFile(RESUME) as archive:
        archive.extractall(RUN)
"""),
    md("## Validate the reviewed registry and freeze the final manifest\n\nEnable only after the historical registry and asset provenance are reviewed. Both source quotas must be satisfied before any generation."),
    code("""AUTHORIZE_LOCKED_RUN = False
if AUTHORIZE_LOCKED_RUN:
    stage('freeze')
"""),
    md("## Generate and extract\n\nEach committed example can be resumed verbatim from SQLite. Export a checkpoint between sessions."),
    code("""if AUTHORIZE_LOCKED_RUN:
    stage('extract')
"""),
    md("## Fit, score and independently verify\n\nAll fitting uses the archived development indices. The score stage produces AUROCs, paired group-bootstrap intervals and an independent verification report."),
    code("""if AUTHORIZE_LOCKED_RUN:
    stage('score')
"""),
    md("## Export\n\nRun after verification for the final archive, or after stopping extraction for a resume archive."),
    code("""if (RUN/'execution_lock.json').exists():
    stage('export')
"""),
]
for i,cell in enumerate(cells):
    cell["id"] = f"k11b-{i:02d}"
notebook = dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
                                        language_info=dict(name="python",version="3.11")),
                nbformat=4,nbformat_minor=5)
(here/"K11_Independent_Evaluation.ipynb").write_text(json.dumps(notebook,indent=2)+"\n",encoding="utf8")

