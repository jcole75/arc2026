"""Box entry point: fetch the public Kaggle assets (parallel ranged reads), build the CP312 notebook interpreter,
then run driver.py. Adapted from experiments/box-full-12/run.py (Astra's box runner) and
results-20261105/tools/fast_fetch.py. Model files live under /tmp; nothing large is written to /kaggle/working.
"""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

START = time.time()
ROOT = Path('/kaggle/input/job')
WORK = Path('/kaggle/working')
ASSETS = Path('/tmp/arc-evaluation-assets')
INPUT = ASSETS / 'input'
MODEL = 'dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1'
DRAFT = 'dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1'


def fetch(url, path, size=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            partial = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(url, timeout=300) as src, open(partial, 'wb') as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 ** 2)
            if size is not None and partial.stat().st_size != size:
                raise ValueError(f'Wrong download size: {path.name}')
            partial.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def model():
    sys.path.insert(0, str(ROOT))
    import fast_fetch
    dest = INPUT / 'models' / MODEL
    files = json.loads((ROOT / 'model-files.json').read_text())['files']
    t = time.time()
    fast_fetch.fetch_model(MODEL, files, dest)
    fast_fetch.fetch_model(DRAFT, json.loads((ROOT / 'draft-files.json').read_text()), INPUT / 'models' / DRAFT, workers=16)
    (WORK / 'asset-fetch.json').write_text(json.dumps({'model_seconds': time.time() - t}))


def wheelhouse():
    dest = INPUT / 'datasets/dfranzen/pennyroyal-v253'
    dest.mkdir(parents=True, exist_ok=True)
    archive = ASSETS / 'wheels.zip'
    fetch('https://www.kaggle.com/api/v1/datasets/download/dfranzen/pennyroyal-v253?datasetVersionNumber=1',
          archive, size=6640272567)
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)
    archive.unlink()
    print('Public offline wheels ready', flush=True)


def python312():
    wh = next((INPUT / 'datasets').rglob('wheels'))
    uv = ASSETS / 'uv'
    with zipfile.ZipFile(next(wh.glob('uv-*.whl'))) as z:
        member = next(n for n in z.namelist() if Path(n).name == 'uv' and not n.endswith('/'))
        uv.write_bytes(z.read(member))
    uv.chmod(0o755)
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(ASSETS / 'python'), UV_CACHE_DIR=str(ASSETS / 'uv-cache'))
    if sys.version_info[:2] == (3, 12):
        interpreter = sys.executable
    else:
        subprocess.run([str(uv), 'python', 'install', '3.12'], env=env, check=True, timeout=300)
        interpreter = subprocess.check_output([str(uv), 'python', 'find', '3.12'], env=env, text=True).strip()
    venv = ASSETS / 'notebook-python'
    python = venv / 'bin/python'
    subprocess.run([str(uv), 'venv', '--python', interpreter, str(venv)], env=env, check=True, timeout=60)
    subprocess.run([str(uv), 'pip', 'install', '--python', str(python), '--no-index', '--find-links', str(wh),
                    'numpy', 'scipy', 'pillow', 'tokenizers', 'psutil'], env=env, check=True, timeout=300)
    return str(python)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    INPUT.mkdir(parents=True, exist_ok=True)
    print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv'], text=True), flush=True)
    print(Path('/proc/meminfo').read_text().splitlines()[:3], os.cpu_count(), flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        a = pool.submit(model)
        b = pool.submit(wheelhouse)
        a.result()
        b.result()
    python = python312()
    prep = time.time() - START
    allocation = json.loads((ROOT / 'box-allocation.json').read_text())['hours']
    end = START + allocation * 3600 - 300
    print('Public asset preparation seconds', round(prep, 1), flush=True)
    (WORK / 'box-timing.json').write_text(json.dumps({'asset_preparation_seconds': prep}))
    guard = WORK / 'offline-guard'
    sys.path.insert(0, str(ROOT))
    from arcsolver.offline_guard import SOURCE
    guard.mkdir(exist_ok=True)
    (guard / 'sitecustomize.py').write_text(SOURCE)
    env = dict(os.environ, ARC_INPUT_ROOT=str(INPUT), ARC_WORKDIR=str(WORK), ARC_BOX_END_EPOCH=str(end),
               PYTHONPATH=str(guard) + os.pathsep + str(ROOT), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with open(WORK / 'driver.log', 'w', buffering=1) as log:
        proc = subprocess.Popen([python, '-u', str(ROOT / 'driver.py')], env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        last = 0
        while proc.poll() is None and time.time() < end + 120:
            time.sleep(30)
            if time.time() - last > 300:
                last = time.time()
                for name in ('driver.log', 'solve/solver.log', 'solve/server-0.log', 'calibration/server-0.log'):
                    p = WORK / name
                    if p.exists():
                        with p.open('rb') as h:
                            h.seek(max(0, p.stat().st_size - 1500))
                            print(name, '|', ' | '.join(h.read().decode(errors='replace').splitlines()[-3:])[-1200:], flush=True)
        if proc.poll() is None:
            os.killpg(proc.pid, 15)
            time.sleep(20)
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
    print('driver exit', proc.returncode, 'box seconds', round(time.time() - START), flush=True)


if __name__ == '__main__':
    main()
