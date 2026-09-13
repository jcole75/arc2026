#!/usr/bin/env python3
"""Host-only incremental verification and score for the owned clean code run."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from diffusiongemma_current_status import diffusiongemma_current_snapshot
from score_diffusiongemma_code_multisample_holdout15 import (
    protocol, score_choices, select_verified, sha_bytes, source_from_raw, verify_one,
)


ROOT = Path('/home/jcole75/arc2026')
LOCAL = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-clean-arc1eval15-20260913')
PANEL = ROOT / 'eval_out/diffusiongemma_code_arc1_eval15_disjoint_normalized_20260913'
SOLUTIONS = ROOT / 'data/arc-agi-1_evaluation_solutions.json'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_code_clean_arc1eval15_20260913'
HOST = 'ubuntu@192.222.56.189'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
       '-i', '/home/jcole75/.ssh/tpu_key', HOST]
SCP = ['scp', '-q', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes']
JOB_KEY = 'code_clean_arc1_eval'


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def read_new_records(start_line: int) -> list[dict]:
    proc = subprocess.run(
        [*SSH, f'tail -n +{start_line} {REMOTE}/generation/records.jsonl'],
        text=True, capture_output=True, timeout=30,
    )
    if proc.returncode:
        if 'No such file' in proc.stderr:
            return []
        raise RuntimeError(f'remote record tail failed: {proc.stderr[-400:]}')
    return [json.loads(line) for line in proc.stdout.splitlines() if line]


def copy_terminal_generation() -> None:
    target = LOCAL / 'generation'
    target.mkdir(exist_ok=True)
    for name in ('STARTED', 'COMPLETED', 'CONFIG.json', 'records.jsonl'):
        proc = subprocess.run(
            [*SCP, f'{HOST}:{REMOTE}/generation/{name}', str(target / name)],
            text=True, capture_output=True, timeout=90,
        )
        if proc.returncode:
            raise RuntimeError(f'copy terminal {name} failed: {proc.stderr[-400:]}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=20.0)
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'WATCH.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args) -> None:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    challenges = json.loads((PANEL / 'challenges.json').read_text())
    solutions = json.loads(SOLUTIONS.read_text())
    assert plan['schema'] == 'diffusiongemma-code-multisample-panel-v1'
    assert plan['challenge_sha256'] == hashlib.sha256((PANEL / 'challenges.json').read_bytes()).hexdigest()
    assert plan['panel_ids'] == list(challenges) and len(challenges) == 15
    assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
    assert sum(len(task['test']) for task in challenges.values()) == plan['query_count']
    assert plan['query_count'] == 16 and plan['samples_per_task'] == 256
    assert set(challenges).issubset(solutions)
    scratch = LOCAL / 'score-scratch'
    scratch.mkdir(exist_ok=True)
    probe = protocol._run_solver_command(
        scratch, ['/usr/bin/python3', '-c', 'import numpy, scipy; print("ARC_DEPS_OK")'],
        bwrap_bin=str(ROOT / 'scripts/bwrap_arc_python_deps.py'),
        sandbox=True, sandbox_network_mode='isolated', timeout_s=20,
    )
    if probe.returncode != 0 or 'ARC_DEPS_OK' not in probe.stdout:
        detail = (probe.stdout + probe.stderr)[-800:]
        atomic_json(LOCAL / 'WATCH_BLOCKED.json', {
            'reason': 'host_sandbox_preflight_failed', 'detail': detail,
        })
        raise RuntimeError(f'host sandbox preflight failed: {detail}')
    atomic_json(LOCAL / 'SANDBOX_PREFLIGHT.json', {
        'status': 'passed', 'numpy_scipy_imported': True,
        'network_mode': 'isolated', 'query_labels_available_only_host': True,
    })
    verification = LOCAL / 'VERIFICATION.jsonl'
    prior = [json.loads(line) for line in verification.read_text().splitlines()] if verification.exists() else []
    expected_count = 15 * 256
    assert len(prior) <= expected_count
    cache = {(r['task_id'], r['source_sha256']): r for r in prior if r.get('source_sha256')}
    seen = {tid: set() for tid in plan['panel_ids']}
    selected = {tid: [] for tid in plan['panel_ids']}
    for outcome in prior:
        predictions = outcome.get('predictions')
        if outcome['training_ok'] and isinstance(predictions, list):
            key = json.dumps(predictions, separators=(',', ':'))
            tid = outcome['task_id']
            seen[tid].add(key)
    selected = select_verified(prior, plan['panel_ids'])
    live_path = LOCAL / 'LIVE_SCORE.json'
    old_live = json.loads(live_path.read_text()) if live_path.exists() else None
    curve = old_live.get('curve', []) if old_live else []
    if not curve:
        curve = [{'elapsed_seconds_since_generator_start': 0.0,
                  'verified_samples': 0, 'top1_query_hits': 0,
                  'top2_query_hits': 0, 'query_denominator': plan['query_count']}]
    consecutive_missing = 0
    while True:
        snapshot = diffusiongemma_current_snapshot()
        if snapshot.get('status') == 'unavailable':
            print(json.dumps({'observation_error': snapshot.get('error')}), flush=True)
            if args.once:
                return
            time.sleep(args.interval)
            continue
        job = next(j for j in snapshot['jobs'] if j['key'] == JOB_KEY)
        status = job['status']
        if status in ('failed', 'paused'):
            atomic_json(LOCAL / 'WATCH_BLOCKED.json', {'job_status': status,
                        'observed_utc': snapshot['observed_utc']})
            raise RuntimeError(f'owned code run {status}')
        if status == 'prepared' and not job['queue_process_live']:
            consecutive_missing += 1
            if consecutive_missing >= 3:
                atomic_json(LOCAL / 'WATCH_BLOCKED.json', {'job_status': status,
                            'reason': 'queue process absent on three observations'})
                raise RuntimeError('owned code queue process absent')
        else:
            consecutive_missing = 0
        new = read_new_records(len(prior) + 1) if status in ('running', 'completed') else []
        if new:
            with verification.open('a') as stream:
                for raw in new:
                    count = len(prior)
                    if count >= expected_count:
                        raise ValueError('more samples than frozen plan')
                    tid = plan['panel_ids'][count // 256]
                    index = count % 256
                    if (raw['task_id'], raw['sample_index']) != (tid, index):
                        raise ValueError('remote sample order differs from frozen plan')
                    code = source_from_raw(raw.get('raw_code') or '')
                    key = (tid, sha_bytes(code.encode())) if code else None
                    if key and key in cache:
                        outcome = dict(cache[key])
                        outcome['sample_index'] = index
                        outcome['elapsed_seconds_since_start'] = raw['elapsed_seconds_since_start']
                        outcome['duplicate_source'] = True
                    else:
                        stale = scratch / f'{tid}-{index:04d}'
                        if stale.exists():
                            shutil.rmtree(stale)
                        outcome = verify_one(raw, challenges, scratch,
                                             str(ROOT / 'scripts/bwrap_arc_python_deps.py'))
                        if key:
                            cache[key] = outcome
                    stream.write(json.dumps(outcome, separators=(',', ':')) + '\n')
                    stream.flush()
                    prior.append(outcome)
                    predictions = outcome.get('predictions')
                    if outcome['training_ok'] and isinstance(predictions, list):
                        pred_key = json.dumps(predictions, separators=(',', ':'))
                        if pred_key not in seen[tid]:
                            seen[tid].add(pred_key)
                            if len(selected[tid]) < 2:
                                selected[tid].append({'sample_index': index,
                                                       'source_sha256': outcome['source_sha256'],
                                                       'predictions': predictions})
                                top1, top2 = score_choices(selected, solutions, plan['panel_ids'])
                                curve.append({'elapsed_seconds_since_generator_start': raw['elapsed_seconds_since_start'],
                                              'verified_samples': len(prior), 'top1_query_hits': top1,
                                              'top2_query_hits': top2, 'query_denominator': plan['query_count']})
                    if len(prior) % 16 == 0 or count == expected_count - 1:
                        top1, top2 = score_choices(selected, solutions, plan['panel_ids'])
                        atomic_json(live_path, {
                            'schema': 'diffusiongemma-code-live-host-score-v1',
                            'run_id': plan['run_id'], 'task_count': 15,
                            'query_count': plan['query_count'],
                            'verified_samples': len(prior),
                            'planned_samples': expected_count,
                            'top1_query_hits': top1, 'top2_query_hits': top2,
                            'training_verified_samples': sum(x['training_ok'] for x in prior),
                            'generation_seconds': raw['elapsed_seconds_since_start'],
                            'curve': curve,
                            'clock_basis': 'generator candidate time, with host verification performed separately',
                        })
                        print(json.dumps({'verified_samples': len(prior),
                                          'top2_query_hits': top2, 'query_count': plan['query_count']}),
                              flush=True)
        if status == 'completed' and len(prior) == expected_count:
            copy_terminal_generation()
            command = [str(ROOT / '.venv/bin/python'),
                       str(ROOT / 'scripts/score_diffusiongemma_code_multisample_holdout15.py'),
                       '--generated-root', str(LOCAL / 'generation'),
                       '--challenges', str(PANEL / 'challenges.json'),
                       '--plan', str(LOCAL / 'PLAN.json'),
                       '--solutions', str(SOLUTIONS),
                       '--output', str(LOCAL / 'HOST_SCORE.json'),
                       '--scratch-root', str(scratch)]
            proc = subprocess.run(command, text=True, capture_output=True, timeout=600)
            if proc.returncode:
                raise RuntimeError(f'final host score failed: {(proc.stdout + proc.stderr)[-1000:]}')
            print(proc.stdout, flush=True)
            return
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
