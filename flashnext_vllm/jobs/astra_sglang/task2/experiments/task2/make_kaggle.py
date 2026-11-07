#!/usr/bin/env python3
"""Private Kaggle validation of a Task 2 job folder (same driver as the boxes, on real Kaggle 4x L4).

  make_kaggle.py build --job experiments/task2/jobs/<name> --hours 2.0 --out experiments/task2/kaggle/<name>
  then: kaggle kernels push -p <abs out dir>      (private, internet off, never a competition submission)

The notebook embeds the job's source files as text, writes them to /kaggle/working/job, and runs driver.py
with the attached public inputs. It never reads evaluation solutions; the submission is scored locally after
download.
"""
import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c'


def code(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}


def build(job, hours, out, title):
    job, out = Path(job), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in sorted(job.rglob('*')):
        rel = p.relative_to(job).as_posix()
        if p.is_dir() or rel in ('run.py', 'fast_fetch.py', 'model-files.json', 'draft-files.json', 'box-allocation.json'):
            continue
        if rel.startswith('data/'):
            continue  # the attached competition data provides the challenge file (1 MB notebook source limit)
        if 'solution' in rel.lower():
            raise SystemExit('solutions must not travel: ' + rel)
        files[rel] = p.read_text()
    cells = [code('''import base64, json, os, subprocess, sys, time
from pathlib import Path
START = time.time()
HOURS = %r
FILES = %s
JOB = Path("/kaggle/working/job")
for rel, data in FILES.items():
    path = JOB/rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(data)
import glob
challenges = [p for n in ("arc-agi_evaluation_challenges.json", "arc-agi-2_evaluation_challenges.json")
              for p in sorted(glob.glob("/kaggle/input/*/" + n) + glob.glob("/kaggle/input/competitions/*/" + n))][0]
(JOB/"data").mkdir(exist_ok=True); (JOB/"data/arc-agi-2_evaluation_challenges.json").symlink_to(challenges)
print("Job files:", len(FILES), "Python", sys.version.split()[0], "challenges", challenges)
''' % (hours, json.dumps(files))),
             code('''WORK = Path("/kaggle/working"); WORK.mkdir(exist_ok=True)
sys.path.insert(0, str(JOB))
from arcsolver.offline_guard import SOURCE
guard = WORK/"offline-guard"; guard.mkdir(exist_ok=True); (guard/"sitecustomize.py").write_text(SOURCE)
end = START + HOURS*3600 - 600
env = dict(os.environ, ARC_INPUT_ROOT="/kaggle/input", ARC_WORKDIR=str(WORK), ARC_BOX_END_EPOCH=str(end),
           PYTHONPATH=str(guard)+os.pathsep+str(JOB), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
log = open(WORK/"driver.log", "w", buffering=1)
proc = subprocess.Popen([sys.executable, "-u", str(JOB/"driver.py")], env=env, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
while proc.poll() is None and time.time() < end + 300:
    time.sleep(60)
    for name in ("driver.log", "solve/solver.log", "solve/server-0.log", "calibration/server-0.log"):
        p = WORK/name
        if p.exists():
            with p.open("rb") as h:
                h.seek(max(0, p.stat().st_size-1200))
                print(round(time.time()-START), name, "|", " | ".join(h.read().decode(errors="replace").splitlines()[-2:])[-900:], flush=True)
if proc.poll() is None:
    os.killpg(proc.pid, 15); time.sleep(20)
    try: os.killpg(proc.pid, 9)
    except ProcessLookupError: pass
print("driver exit", proc.returncode, "seconds", round(time.time()-START))
import shutil
shutil.rmtree(JOB, ignore_errors=True)
for p in WORK.rglob("*"):
    if p.is_dir() and p.name in ("sandboxes", "equivariance-sandboxes", "probe-sandbox"):
        shutil.rmtree(p, ignore_errors=True)
''')]
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
          'nbformat': 4, 'nbformat_minor': 5}
    (out / 'validation.ipynb').write_text(json.dumps(nb))
    username = json.loads((Path.home() / '.kaggle/kaggle.json').read_text())['username']
    slug = title.lower().replace(' ', '-')
    meta = {'id': f'{username}/{slug}', 'title': title, 'code_file': 'validation.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_internet': False,
            'enable_tpu': False, 'dataset_sources': ['dfranzen/pennyroyal-v253/1'],
            'model_sources': ['dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1',
                              'dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1'],
            'competition_sources': ['arc-prize-2026-arc-agi-2'], 'kernel_sources': [],
            'machine_shape': 'NvidiaL4', 'docker_image': IMAGE, 'docker_image_pinning_type': 'original'}
    assert meta['is_private'] and not meta['enable_internet'] and len(title) <= 50
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('built', out, (out / 'validation.ipynb').stat().st_size / 1e6, 'MB', meta['id'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['build'])
    ap.add_argument('--job', required=True)
    ap.add_argument('--hours', type=float, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='ARC Astra T2 Validation')
    a = ap.parse_args()
    build(a.job, a.hours, a.out, a.title)
