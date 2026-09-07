"""Run unchanged notebook settings locally, scoring only after completion."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_drm_g3_airv128_replay import sha, SOURCE
from stage_drm569_local_reproduction import ROOT

OWNER = 3335249
OWNER_ARG = b'/home/jcole75/arc2026/scripts/wait_run_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.sh'
CHILD = None


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + '\n')


def main():
    global CHILD
    assert not (ROOT / 'STARTED').exists()
    plan = json.loads((ROOT / 'plan.json').read_text())
    runtime = ROOT / 'runtime'
    for name, digest in plan['runtime_sha256'].items():
        assert sha(runtime / name) == digest, name
    checkpoint = Path('/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000')
    assert sha(checkpoint) == 'd4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00'
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip()
    challenges = ROOT / 'arc-agi_test_challenges.json'
    challenges.write_bytes(Path(plan['challenge_path']).read_bytes())
    env = {k: v for k, v in os.environ.items() if not k.startswith('DRM_')}
    env.update(plan['original_user_config'])
    env.update(DRM_NUM_GPUS='1', DRM_CHALLENGES_PATH=str(challenges),
        DRM_CHECKPOINT_PATH=str(checkpoint), DRM_OUTPUT_DIR=str(ROOT / 'output'),
        DRM_SUBMISSION_PATH=str(ROOT / 'submission.json'), DRM_SCORE_REPORT_PATH=str(ROOT / 'runner_score_report.json'),
        KAGGLE_IS_COMPETITION_RERUN='true', PYTHONPATH=str(runtime), CUDA_VISIBLE_DEVICES='0',
        WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
    write('effective_settings.json', {k:v for k,v in env.items() if k.startswith('DRM_')})
    write('STARTED', {'time': time.time(), 'challenge_sha256': sha(challenges)})
    with (ROOT / 'driver.log').open('w') as log:
        CHILD = subprocess.Popen([sys.executable, '-u', str(runtime / 'kaggle_drm_runner.py')],
            cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = CHILD.wait(timeout=43500)
            assert code == 0, code
        finally:
            if CHILD.poll() is None:
                os.killpg(CHILD.pid, signal.SIGTERM)
                try:
                    CHILD.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(CHILD.pid, signal.SIGKILL)
                    CHILD.wait()
    write('GENERATION_COMPLETE', {'time': time.time()})
    report = json.loads((ROOT / 'output/run_report.json').read_text())
    assert all(c['status'] == 'complete' for c in report['cohorts'].values()), 'Incomplete reproduction; do not score as full'
    predictions = json.loads((ROOT / 'submission.json').read_text())
    solutions = json.loads((SOURCE / 'suite/solutions.json').read_text())
    assert set(predictions) == set(solutions)
    score = sum(sum(any(row[a] == gold for a in ['attempt_1','attempt_2'])
        for row, gold in zip(predictions[t], golds, strict=True))/len(golds)
        for t,golds in solutions.items())
    write('result.json', {'official_points_out_of_30': score, 'interpretation': 'Local notebook recipe reproduction, not Kaggle score'})
    write('COMPLETE', {'time': time.time()})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except BaseException as exc:
        write('FAILED', {'error': repr(exc)})
        raise
    finally:
        path = Path(f'/proc/{OWNER}/cmdline')
        if path.exists() and OWNER_ARG in path.read_bytes().split(b'\0'):
            os.kill(OWNER, signal.SIGCONT)
            write('OWNER_RESTORED', {'pid': OWNER, 'time': time.time()})
