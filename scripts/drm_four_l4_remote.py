"""Challenge-only four-L4 integration run; no scoring or solution inputs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    plan = json.loads((ROOT / 'plan.json').read_text())
    assert not (ROOT / 'STARTED').exists(), 'Do not duplicate a started test'
    for path, digest in plan['input_hashes'].items():
        assert sha(ROOT / path) == digest, path
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total',
                                      '--format=csv,noheader'], text=True).strip().splitlines()
    assert len(devices) == 4 and all('L4' in d for d in devices), devices
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                        '--format=csv,noheader']).strip(), 'GPU already owned'
    versions = {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'hydra-core', 'pydantic']}
    (ROOT / 'STARTED').write_text(json.dumps({'time': time.time(), 'devices': devices, 'versions': versions}))
    env = {k: v for k, v in os.environ.items() if not k.startswith('DRM_')}
    env.update(plan['settings'])
    env.update(DRM_NUM_GPUS='4', DRM_CHALLENGES_PATH=str(ROOT / 'arc-agi_test_challenges.json'),
        DRM_CHECKPOINT_PATH=str(ROOT / 'step_1600000'), DRM_OUTPUT_DIR=str(ROOT / 'output'),
        DRM_SUBMISSION_PATH=str(ROOT / 'submission.json'), DRM_SCORE_REPORT_PATH=str(ROOT / 'runner_score.json'),
        KAGGLE_IS_COMPETITION_RERUN='true', CUDA_VISIBLE_DEVICES='0,1,2,3',
        WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'runtime'))
    (ROOT / 'effective_settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith('DRM_')}, indent=2))
    done = threading.Event()

    def observe():
        with (ROOT / 'gpu_activity.jsonl').open('x') as log:
            while not done.is_set():
                sample = {'time': time.time()}
                for key, query in [('devices', '--query-gpu=index,uuid,utilization.gpu,memory.used'),
                                   ('processes', '--query-compute-apps=gpu_uuid,pid,used_memory')]:
                    try:
                        sample[key] = subprocess.check_output(['nvidia-smi', query, '--format=csv,noheader'],
                                                              text=True, timeout=10)
                    except Exception as exc:
                        sample[key + '_error'] = str(exc)
                log.write(json.dumps(sample) + '\n'); log.flush()
                done.wait(5)
    observer = threading.Thread(target=observe)
    observer.start()
    try:
        with (ROOT / 'driver.log').open('x') as log:
            result = subprocess.run(['timeout', '--signal=TERM', '--kill-after=20', '5800',
                sys.executable, '-u', str(ROOT / 'runtime/kaggle_drm_runner.py')],
                cwd=ROOT / 'runtime', env=env, stdout=log, stderr=subprocess.STDOUT)
        (ROOT / 'GENERATION_FROZEN').write_text(json.dumps({'returncode': result.returncode, 'time': time.time()}))
        from audit_drm_multigpu_integration import audit
        assert result.returncode == 0, result.returncode
        receipt = audit(ROOT)
        (ROOT / 'integration_audit.json').write_text(json.dumps(receipt, indent=2))
        (ROOT / 'COMPLETE').write_text(str(time.time()))
    except BaseException as exc:
        (ROOT / 'FAILED').write_text(repr(exc))
        raise
    finally:
        done.set(); observer.join(timeout=25)


if __name__ == '__main__':
    main()
