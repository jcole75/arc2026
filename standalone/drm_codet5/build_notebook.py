"""Build the distributable notebook from this small reviewable source folder."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    cells = []

    def markdown(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)})

    def code(text):
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': text.splitlines(True),
                      'outputs': [], 'execution_count': None})

    markdown('''# DRM + CodeT5-large: standalone ARC ensemble

This notebook contains all custom solver code as readable Python cells. The
attached datasets contain model weights only. It does not clone or import the
research repository, and does not depend on a solution-code dataset.

Enable either DRM width, CodeT5-large, or any combination in **Settings**.
Each model adapts separately using training examples from each task cohort;
test outputs are removed before workers are created. Two guesses are selected
from model ranks, with duplicate grids combined. Raw confidence values from
different model families are never compared.

The visible run defaults to an **eight-task wiring smoke** with shortened
training and inference budgets. It does not measure the full recipe's quality.
A competition rerun always uses all competition test inputs and full budgets.
Keep this notebook private until checkpoint, runtime, and score validation
are complete. A successful visible run is not a scored competition submission.
''')
    code('''import os, sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", USE_TF="0")
SOURCE_DIR = Path("/kaggle/working/arc_ensemble")
SOURCE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOURCE_DIR))
''')
    headings = {
        'config.py': 'Settings',
        'ensemble.py': 'Grid validation and two-guess selection',
        'preflight.py': 'Offline inputs and checkpoint identity',
        'drm_model.py': 'DRM model',
        'drm_engine.py': 'DRM adaptation and augmented inference',
        'codet5_engine.py': 'CodeT5-large adaptation and augmented inference',
        'runtime.py': 'GPU workers, deadlines, and incremental output',
    }
    required = ['config.py', 'ensemble.py', 'preflight.py']
    model_files = sorted(p.name for p in ROOT.glob('drm_*.py') if not p.name.startswith('test_'))
    if 'drm_engine.py' not in model_files or 'drm_model.py' not in model_files:
        raise FileNotFoundError('DRM model and engine must both be completed')
    codet5_files = sorted(p.name for p in ROOT.glob('codet5_*.py'))
    if 'codet5_engine.py' not in codet5_files:
        raise FileNotFoundError('CodeT5 engine has not been completed')
    modules = (required + sorted(model_files, key=lambda n: (n == 'drm_engine.py', n))
               + sorted(codet5_files, key=lambda n: (n == 'codet5_engine.py', n)) + ['runtime.py'])
    hashes = {}
    for name in modules:
        source = (ROOT / name).read_text()
        ast.parse(source, filename=name)
        hashes[name] = hashlib.sha256(source.encode()).hexdigest()
        markdown('## ' + headings.get(name, name.replace('_', ' ')) + '\n\n'
                 + 'This cell writes the displayed source into the working directory for isolated GPU workers.\n')
        code(f'%%writefile /kaggle/working/arc_ensemble/{name}\n' + source)
    markdown('''## Run and inspect

The scheduler creates separate cohorts, keeps every task's test inputs
together, and uses one worker per GPU. Each worker owns its model and releases
it on exit. Only predictions and small reports are persisted; no intermediate
training checkpoints accumulate. A deadline stops the owned worker processes
and preserves completed candidates. `coverage.json` explicitly reports any
queries filled by the input-grid fallback; those are not model predictions.
''')
    code('''import json
from config import resolved_config
from preflight import validate
from runtime import run
settings = validate(resolved_config())
print(json.dumps(settings, indent=2))
report = run(settings)
print(json.dumps(report, indent=2))
assert Path(settings["submission_path"]).is_file()
''')
    provenance = []
    for name in ('provenance.md', 'provenance_codet5.md'):
        path = ROOT / name
        if path.exists():
            provenance.append(path.read_text())
    markdown('## Recipe provenance and limitations\n\n' + '\n\n'.join(provenance)
             + '\n\nThe three-model fusion rule has not yet demonstrated a score improvement. '
               'Original DRM components retain their upstream notices below.\n')
    license_file = ROOT / 'DRM_LICENSE.txt'
    if license_file.exists():
        markdown('### DRM license notice\n\n```text\n' + license_file.read_text() + '\n```\n')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python', 'version': '3.12'},
                             'kaggle': {'accelerator': 'nvidiaL4', 'isInternetEnabled': False},
                             'source_sha256': hashes}}
    for index, cell in enumerate(cells):
        cell['id'] = f'cell-{index:03d}'
    destination = ROOT / 'drm_codet5_ensemble.ipynb'
    destination.write_text(json.dumps(notebook, indent=1) + '\n')
    print(f'{destination}: {len(cells)} cells, {destination.stat().st_size:,} bytes')
    return destination


if __name__ == '__main__':
    build()
