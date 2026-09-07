"""Replay frozen AIRV128 at batch128; score only after generation freezes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import run_drm_g3_airv128_replay as h

BASE = h.DEST
DEST = BASE.with_name('drm_w1280_g3_s1750_airv128_batch128_20260904')


def main():
    assert (BASE / 'COMPLETE').exists()
    DEST.mkdir(exist_ok=False)
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip()
    plan = json.loads((BASE / 'plan.json').read_text())
    runtime_hashes = json.loads((BASE / 'runtime_hashes.json').read_text())
    for name, digest in runtime_hashes.items():
        assert h.sha(h.RUNTIME / name) == digest
    hashes = {}
    for cohort in plan['cohorts']:
        assert h.sha(Path(cohort['checkpoint'])) == cohort['checkpoint_sha256']
        for p in (BASE / cohort['name'] / 'extended128').rglob('*'):
            if p.is_file():
                hashes[str(p)] = h.sha(p)
    h.write(DEST / 'plan.json', {'baseline': str(BASE), 'batch_size': 128,
        'dataset_hashes': hashes, 'runtime_hashes': runtime_hashes,
        'cohorts': plan['cohorts'], 'wall_bound_seconds': 7000})
    h.write(DEST / 'STARTED', {'time': time.time()})
    predictions = {}
    elapsed = 0.0
    for cohort in plan['cohorts']:
        name = cohort['name']
        data = BASE / name / 'extended128'
        output = DEST / name
        print(f'START {name} batch128', flush=True)
        started = time.monotonic()
        h.command([sys.executable, '-u', 'evaluate_checkpoint.py', '--config-name',
            'cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval',
            '--checkpoint', cohort['checkpoint'], '--step', '1750', '--output-dir', str(output),
            'global_batch_size=128', f'data_paths=[{data}]', f'data_paths_test=[{data}]',
            'eval_seed=20260817', 'eval_trajectory_mode=off', 'support_aux_loss=none',
            'support_aux_weight=0.0'], DEST / f'{name}.log')
        elapsed += time.monotonic() - started
        rows = json.loads((output / 'step_1750/evaluators/ARC/submission.json').read_text())
        assert set(rows) == set(cohort['task_ids']) and not set(rows) & set(predictions)
        predictions.update(rows)
        h.write(DEST / 'submission.json', predictions)
        print(f'DONE {name}', flush=True)
    h.write(DEST / 'GENERATION_COMPLETE', {'time': time.time()})
    solutions = json.loads((h.SOURCE / 'suite/solutions.json').read_text())
    assert set(predictions) == set(solutions)
    score = sum(sum(any(row[a] == gold for a in ['attempt_1', 'attempt_2'])
        for row, gold in zip(predictions[t], golds, strict=True))/len(golds)
        for t, golds in solutions.items())
    baseline = json.loads((BASE / 'result.json').read_text())
    h.write(DEST / 'result.json', {'official_points_out_of_30': score,
        'inference_seconds': elapsed, 'baseline': baseline,
        'submission_equal_batch32': predictions == json.loads((BASE / 'submission_airv128.json').read_text()),
        'training_performed': False})
    h.write(DEST / 'COMPLETE', {'time': time.time()})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except BaseException as exc:
        if DEST.exists():
            h.write(DEST / 'FAILED', {'error': repr(exc)})
        raise
    finally:
        p = Path(f'/proc/{h.OWNER}/cmdline')
        if p.exists() and h.OWNER_SCRIPT in p.read_bytes().split(b'\0'):
            os.kill(h.OWNER, signal.SIGCONT)
            if DEST.exists():
                h.write(DEST / 'OWNER_RESTORED', {'pid': h.OWNER, 'time': time.time()})
