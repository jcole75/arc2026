#!/usr/bin/env python3
"""Mirror a label-free GH200 base 30-task run and score saved outputs locally."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/jcole75/arc2026')
LOCAL = ROOT / 'eval_out/qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1'
HOST = 'ubuntu@192.222.56.189'
UNIT = 'arc-qwen38-swift-clean-gh200-n30-20260913.service'


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def sync():
    subprocess.run([
        'rsync', '-a', '--exclude=/bundle', '--exclude=/cache', '--exclude=/http_capture',
        '--exclude=/pilot/scratch', '--exclude=*.log',
        HOST + ':' + REMOTE + '/', str(LOCAL) + '/',
    ], check=True, capture_output=True, timeout=30)


def score(challenges, solutions):
    submission_path = LOCAL / 'pilot/submission.json'
    records_path = LOCAL / 'pilot/records.json'
    if not submission_path.exists() or not records_path.exists():
        return None
    submission, records = load(submission_path), load(records_path)
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if digest != records.get('metadata', {}).get('last_checkpoint_submission_sha256'):
        return None
    by_id = {row['task_id']: row for row in records.get('records', [])}
    rows = []
    for task_id, task in challenges.items():
        targets = solutions[task_id]
        attempts = submission.get(task_id, [])
        if len(targets) != len(task['test']):
            raise RuntimeError('Query cardinality mismatch')
        top1 = sum(q < len(attempts) and attempts[q].get('attempt_1') == target
                   for q, target in enumerate(targets))
        top2 = sum(q < len(attempts) and any(
            attempts[q].get(f'attempt_{k}') == target for k in (1, 2))
            for q, target in enumerate(targets))
        rows.append({'task_id': task_id, 'query_count': len(targets),
                     'complete': task_id in by_id,
                     'top1_hits': top1, 'top2_hits': top2,
                     'status': by_id.get(task_id, {}).get('status'),
                     'error': by_id.get(task_id, {}).get('error')})
    total = sum(row['query_count'] for row in rows)
    started = load(LOCAL / 'STARTED.json').get('unix') if (LOCAL / 'STARTED.json').exists() else None
    state = {
        'run_id': LOCAL.name, 'checkpoint_unix': time.time(),
        'elapsed_seconds_approx': None if started is None else time.time() - started,
        'task_count': len(rows), 'query_count': total,
        'complete_tasks': sum(row['complete'] for row in rows),
        'top1_hits': sum(row['top1_hits'] for row in rows),
        'top2_hits': sum(row['top2_hits'] for row in rows),
        'top1_rate': sum(row['top1_hits'] for row in rows) / total,
        'top2_rate': sum(row['top2_hits'] for row in rows) / total,
        'submission_sha256': digest, 'task_rows': rows,
        'labels_used_only_in_local_host_scorer': True,
    }
    prior = load(LOCAL / 'HOST_SCORE.json') if (LOCAL / 'HOST_SCORE.json').exists() else {}
    if (prior.get('submission_sha256'), prior.get('complete_tasks')) != (digest, state['complete_tasks']):
        with (LOCAL / 'score_curve.jsonl').open('a') as handle:
            handle.write(json.dumps(state) + '\n')
    write(LOCAL / 'HOST_SCORE.json', state)
    return state


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    source_bundle = Path('/media/jcole75/8T/arc2026-runs/qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1_prepared/bundle')
    challenges = load(source_bundle / 'challenges.json')
    solutions = load(ROOT / 'data/arc-agi-2_evaluation_solutions.json')
    if len(challenges) != 30 or sum(len(t['test']) for t in challenges.values()) != 43:
        raise RuntimeError('Panel cardinality changed')
    misses = 0
    while True:
        try:
            sync()
            score(challenges, solutions)
            state = subprocess.check_output([
                'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST,
                'systemctl --user show ' + UNIT + ' -p ActiveState --value'],
                text=True, timeout=15).strip()
            misses = 0
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            misses += 1
            write(LOCAL / 'OBSERVER_WARNING.json', {'unix': time.time(),
                  'consecutive_failures': misses, 'error': repr(exc)})
            if misses >= 10:
                raise
            time.sleep(15)
            continue
        terminal = LOCAL / 'TERMINAL.json'
        if terminal.exists():
            write(LOCAL / 'OBSERVER_TERMINAL.json', {'unix': time.time(),
                  'remote_status': load(terminal).get('status'),
                  'host_score': load(LOCAL / 'HOST_SCORE.json') if (LOCAL / 'HOST_SCORE.json').exists() else None})
            break
        if state not in ('active', 'activating'):
            write(LOCAL / 'OBSERVER_TERMINAL.json', {'unix': time.time(),
                  'remote_status': 'inactive_without_terminal', 'unit_state': state})
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
