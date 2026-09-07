"""Bounded inference-only saved-weight AIRV8/128 comparison with owner restore."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from prepare_drm_g3_airv128_replay import DEST, SOURCE, sha

REPO = Path(__file__).resolve().parents[1] / 'drm/DenoisingRecursionModels'
OWNER = 3335249
OWNER_SCRIPT = b'/home/jcole75/arc2026/scripts/wait_run_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.sh'
RUNTIME = DEST / 'runtime'
START = time.monotonic()
CHILD = None


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def command(args, log):
    global CHILD
    with log.open('w') as stream:
        CHILD = subprocess.Popen(args, cwd=RUNTIME, env={**os.environ, 'PYTHONPATH': str(RUNTIME),
            'CUDA_VISIBLE_DEVICES': '0', 'DISABLE_COMPILE': '1', 'WANDB_MODE': 'disabled',
            'PYTHONDONTWRITEBYTECODE': '1'}, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = CHILD.wait(timeout=max(1, 7000 - (time.monotonic() - START)))
            if code:
                raise RuntimeError(f'child exit {code}: {log}')
        finally:
            if CHILD.poll() is None:
                os.killpg(CHILD.pid, signal.SIGTERM)
                try:
                    CHILD.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(CHILD.pid, signal.SIGKILL)
                    CHILD.wait()
            CHILD = None


def extend(old, fresh, target, task_ids):
    """Retain each old view verbatim, append unique new transform names."""
    roots = [old, fresh]
    names = [json.loads((p / 'identifiers.json').read_text()) for p in roots]
    selected, sizes = [], []
    for task in task_ids:
        prior = [(0, i, name) for i, name in enumerate(names[0]) if name.split('|||')[0] == task]
        seen = {x[2] for x in prior}
        extra = [(1, i, name) for i, name in enumerate(names[1]) if name.split('|||')[0] == task and name not in seen]
        values = prior + extra[:max(0, 129-len(prior))]
        assert len(prior) == 9 and len(values) == 129
        selected.extend(values)
        sizes.append(len(values))
    target.mkdir()
    write(target / 'identifiers.json', [names[0][0]] + [x[2] for x in selected])
    shutil.copy2(old / 'test_puzzles.json', target / 'test_puzzles.json')
    for split in ['train', 'test']:
        dest = target / split
        dest.mkdir()
        data = []
        for root in roots:
            p = root / split
            ids = np.load(p / 'all__puzzle_identifiers.npy')
            data.append((dict((int(v), i) for i, v in enumerate(ids)), np.load(p / 'all__puzzle_indices.npy'),
                         np.load(p / 'all__inputs.npy'), np.load(p / 'all__labels.npy')))
        ins, labs, offsets = [], [], [0]
        for origin, ident, _ in selected:
            positions, spans, inputs, labels = data[origin]
            index = positions[ident]
            a, b = map(int, spans[index:index+2])
            ins.append(inputs[a:b]); labs.append(labels[a:b]); offsets.append(offsets[-1]+b-a)
        np.save(dest / 'all__inputs.npy', np.concatenate(ins))
        np.save(dest / 'all__labels.npy', np.concatenate(labs))
        np.save(dest / 'all__puzzle_identifiers.npy', np.arange(1, len(selected)+1, dtype=np.int32))
        np.save(dest / 'all__puzzle_indices.npy', np.array(offsets, dtype=np.int32))
        np.save(dest / 'all__group_indices.npy', np.cumsum([0]+sizes, dtype=np.int32))
        meta = json.loads((old / split / 'dataset.json').read_text())
        meta.update(num_puzzle_identifiers=len(selected)+1, total_puzzles=len(selected),
                    total_groups=len(sizes), mean_puzzle_examples=offsets[-1]/len(selected))
        write(dest / 'dataset.json', meta)
    manifest = json.loads((old / 'submission_dataset_manifest.json').read_text())
    manifest.update(num_aug=128, requested_augmentations_per_parent=128,
                    query_labels_available=False, original_eight_views_preserved=True,
                    realized_parent_views=len(selected))
    write(target / 'submission_dataset_manifest.json', manifest)


def main():
    lock = (DEST / 'replay.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (DEST / 'STARTED').exists(), 'Use a new output for any retry'
    plan = json.loads((DEST / 'plan.json').read_text())
    assert sha(SOURCE / 'suite/challenges.json') == plan['challenge_sha256']
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip()
    RUNTIME.mkdir()
    for p in REPO.glob('*.py'):
        shutil.copy2(p, RUNTIME / p.name)
    for name in ['configs','models','utils','dataset','evaluators','diffusion']:
        shutil.copytree(REPO / name, RUNTIME / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write(DEST / 'runtime_hashes.json', {str(p.relative_to(RUNTIME)): sha(p) for p in RUNTIME.rglob('*') if p.is_file()})
    write(DEST / 'STARTED', {'time': time.time(), 'paused_owner': OWNER, 'wall_bound_seconds': 7000})
    sys.path.insert(0, str(RUNTIME))
    from dataset.build_arc_submission_dataset import build_submission_dataset
    predictions = {'8': {}, '128': {}}
    timings = {'8': 0., '128': 0.}
    for cohort in plan['cohorts']:
        checkpoint = Path(cohort['checkpoint'])
        assert sha(checkpoint) == cohort['checkpoint_sha256']
        base = DEST / cohort['name']; base.mkdir()
        old = Path(cohort['original_airv_data'])
        fresh = base / 'fresh128'
        build_submission_dataset(challenges_path=Path(plan['challenge_path']), output_dir=fresh,
                                 task_ids=cohort['task_ids'], num_aug=128, seed=plan['seed'])
        expanded = base / 'extended128'
        extend(old, fresh, expanded, cohort['task_ids'])
        for arm, data in [('8', old), ('128', expanded)]:
            output = base / f'eval{arm}'
            started = time.monotonic()
            print(f'START {cohort["name"]} AIRV{arm}', flush=True)
            command([sys.executable, '-u', 'evaluate_checkpoint.py', '--config-name',
                     'cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval', '--checkpoint', str(checkpoint),
                     '--step', '1750', '--output-dir', str(output), 'global_batch_size=32',
                     f'data_paths=[{data}]', f'data_paths_test=[{data}]', 'eval_seed=20260817',
                     'eval_trajectory_mode=off', 'support_aux_loss=none', 'support_aux_weight=0.0'], base / f'airv{arm}.log')
            timings[arm] += time.monotonic() - started
            matches = list(output.glob('step_1750/evaluators/ARC/submission.json'))
            assert len(matches) == 1
            result = json.loads(matches[0].read_text())
            assert set(result) == set(cohort['task_ids'])
            assert not set(result) & set(predictions[arm])
            predictions[arm].update(result)
            write(DEST / f'submission_airv{arm}.json', predictions[arm])
            print(f'DONE {cohort["name"]} AIRV{arm}', flush=True)
    write(DEST / 'GENERATION_COMPLETE', {'time': time.time(), 'timings_seconds': timings})
    # Labels are opened only after both complete prediction arms have frozen.
    solutions = json.loads((SOURCE / 'suite/solutions.json').read_text())
    scores = {}
    for arm, pred in predictions.items():
        assert set(pred) == set(solutions)
        scores[arm] = sum(sum(any(row[a] == gold for a in ['attempt_1','attempt_2'])
                         for row, gold in zip(pred[t], golds, strict=True))/len(golds) for t, golds in solutions.items())
    write(DEST / 'result.json', {'official_points_out_of_30': scores, 'timings_seconds': timings,
          'airv8_matches_historical_submission': predictions['8'] == json.loads((SOURCE / 'submission.json').read_text()),
          'delta': scores['128']-scores['8'], 'training_performed': False})
    write(DEST / 'COMPLETE', {'time': time.time()})
    print('RESULT', scores, flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except BaseException as exc:
        write(DEST / 'FAILED', {'error': repr(exc), 'time': time.time()})
        raise
    finally:
        p = Path(f'/proc/{OWNER}/cmdline')
        if p.exists() and OWNER_SCRIPT in p.read_bytes().split(b'\0'):
            os.kill(OWNER, signal.SIGCONT)
            write(DEST / 'OWNER_RESTORED', {'pid': OWNER, 'time': time.time()})
