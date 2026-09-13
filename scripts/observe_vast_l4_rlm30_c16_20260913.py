#!/usr/bin/env python3
"""Mirror completed L4 task checkpoints and score them on the host only.

This observer never sends solution data to Vast. It scores only submission and
records snapshots with matching checkpoint digests; missing outputs count zero.
The launcher owns the instance lifecycle and final archive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from score_opencode_query_weighted import score_submission

ROOT = Path('/home/jcole75/arc2026')
RUNS = Path('/media/jcole75/8T/arc2026-runs')
RUN_ID = 'opencode_rlm30_c16_l4_vast_20260913_v2'
ARCHIVE = RUNS / RUN_ID
MIRROR = RUNS / (RUN_ID + '_live_mirror')
CONTROL = ROOT / 'eval_out' / RUN_ID
BUNDLE = RUNS / 'opencode_rlm30_c16_l4_landlock_v2_20260913/bundle'
SOLUTIONS = ROOT / 'data/arc-agi-2_evaluation_solutions.json'
KEY = Path('/home/jcole75/.ssh/vast_ai_ed25519')


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    temp.replace(path)


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def copy_control() -> tuple[dict, dict]:
    plan = read(BUNDLE / 'PLAN.json')
    challenges = read(BUNDLE / 'challenges.json')
    if (len(challenges) != 30 or
            sum(len(x['test']) for x in challenges.values()) != 43 or
            hashlib.sha256((BUNDLE / 'challenges.json').read_bytes()).hexdigest()
            != plan['challenge_sha256']):
        raise RuntimeError('L4 source panel is not the frozen 30/43 panel')
    CONTROL.mkdir(parents=True, exist_ok=True)
    for name in ('PLAN.json', 'challenges.json'):
        dest = CONTROL / name
        if not dest.exists():
            dest.write_bytes((BUNDLE / name).read_bytes())
        elif dest.read_bytes() != (BUNDLE / name).read_bytes():
            raise RuntimeError('host control panel changed: ' + name)
    return plan, challenges


def mirror_once() -> tuple[bool, str]:
    ready_path = ARCHIVE / 'INSTANCE_READY.json'
    if not ready_path.is_file():
        return False, 'instance_not_ready'
    ready = read(ready_path)
    if (ready.get('instance_id') != 50192591 or
            ready.get('expected_label') != 'arc-l4-deadline-debug-20260907'):
        raise RuntimeError('provider identity differs from frozen L4 instance')
    host, port = ready.get('ssh_host'), int(ready.get('ssh_port'))
    if not host or not 1 <= port <= 65535:
        raise RuntimeError('invalid SSH endpoint receipt')
    ssh = shlex.join([
        'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ConnectTimeout=10', '-o', 'IdentitiesOnly=yes',
        '-i', str(KEY), '-p', str(port),
    ])
    MIRROR.mkdir(parents=True, exist_ok=True)
    command = [
        'rsync', '-az', '--timeout=30', '-e', ssh,
        '--exclude=bundle/', '--exclude=scratch/', '--exclude=http_capture/',
        '--exclude=*.log',
        f'root@{host}:/workspace/arc2026-runs/{RUN_ID}/', str(MIRROR) + '/',
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    return result.returncode == 0, result.stderr[-500:]


def checkpoint(root: Path, challenges: dict, solutions: dict) -> dict | None:
    subpath = root / 'text/pilot/submission.json'
    recordpath = root / 'text/pilot/records.json'
    if not subpath.is_file() or not recordpath.is_file():
        return None
    submission = read(subpath)
    records = read(recordpath)
    digest = canonical_sha(submission)
    metadata = records.get('metadata') or {}
    if metadata.get('last_checkpoint_submission_sha256') != digest:
        return None
    if metadata.get('checkpoint_sequence') is None or metadata.get('last_checkpoint_unix') is None:
        return None
    score = score_submission(submission, challenges, solutions)
    intent = read(ARCHIVE / 'DISPATCH_INTENT.json')
    started = datetime.fromisoformat(intent['created_utc']).timestamp()
    checkpoint_unix = float(metadata['last_checkpoint_unix'])
    score.update({
        'schema': 'vast-l4-rlm30-host-checkpoint-v1',
        'run_id': RUN_ID, 'submission_sha256': digest,
        'checkpoint_sequence': int(metadata['checkpoint_sequence']),
        'checkpoint_unix': checkpoint_unix,
        'startup_inclusive_seconds': checkpoint_unix - started,
        'completed_tasks': len({x.get('task_id') for x in records.get('records', [])}),
        'query_labels_used_only_host_side': True,
        'source': str(root),
    })
    target = CONTROL / 'live_score/checkpoints' / (
        f"{score['checkpoint_sequence']:08d}-{digest}.json"
    )
    if not target.exists():
        write(target, score)
    else:
        prior = read(target)
        if {k: v for k, v in prior.items() if k != 'source'} != {
                k: v for k, v in score.items() if k != 'source'}:
            # Final archive may repeat a live checkpoint under a new path,
            # but all scored and timing fields must remain identical.
            raise RuntimeError('previous checkpoint digest has changed')
    return score


def publish(current: dict | None, state: str, error: str | None = None) -> None:
    curve = [read(p) for p in sorted((CONTROL / 'live_score/checkpoints').glob('*.json'))]
    write(CONTROL / 'live_score/LIVE_SCORE.json', {
        'schema': 'vast-l4-rlm30-host-live-score-v1',
        'run_id': RUN_ID, 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'state': state, 'current': current or (curve[-1] if curve else None),
        'curve': curve, 'error': error,
        'full_panel_task_count': 30, 'full_panel_query_count': 43,
        'query_labels_used_only_host_side': True,
    })


def final_state(root: Path) -> str:
    """Separate a task-wide protocol failure from a measured zero score."""
    path = root / 'text/pilot/records.json'
    if not path.is_file():
        return 'infrastructure_failure'
    records = read(path).get('records') or []
    if (len({row.get('task_id') for row in records}) == 30
            and all(row.get('error') and not row.get('attempt_1')
                    and not row.get('attempt_2') for row in records)):
        return 'infrastructure_failure'
    return 'terminal'


def main() -> None:
    global RUN_ID, ARCHIVE, MIRROR, CONTROL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=RUN_ID)
    args = parser.parse_args()
    if not args.run_id.startswith('opencode_rlm30_c16_l4_vast_20260913'):
        raise RuntimeError('unexpected L4 calibration run ID')
    RUN_ID = args.run_id
    ARCHIVE = RUNS / RUN_ID
    MIRROR = RUNS / (RUN_ID + '_live_mirror')
    CONTROL = ROOT / 'eval_out' / RUN_ID
    if not Path('/media/jcole75/8T').is_mount():
        raise RuntimeError('8T archive volume is not mounted')
    _, challenges = copy_control()
    solutions = read(SOLUTIONS)
    if not set(challenges).issubset(solutions):
        raise RuntimeError('host solutions lack frozen task IDs')
    intent_path = ARCHIVE / 'DISPATCH_INTENT.json'
    preparation_wait = time.monotonic() + 120
    while not intent_path.is_file() and time.monotonic() < preparation_wait:
        time.sleep(2)
    if not intent_path.is_file():
        publish(None, 'not_dispatched', 'launcher did not publish dispatch intent')
        return
    deadline = float(read(intent_path)['lifecycle_deadline_unix']) + 180
    last: dict | None = None
    while time.time() < deadline:
        if (ARCHIVE / 'FINAL_RECEIPT.json').is_file():
            last = checkpoint(ARCHIVE, challenges, solutions) or last
            publish(last, final_state(ARCHIVE))
            return
        try:
            ok, error = mirror_once()
            if ok:
                last = checkpoint(MIRROR, challenges, solutions) or last
            publish(last, 'running' if (MIRROR / 'STARTED').is_file() else 'starting',
                    None if ok else error)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            publish(last, 'observing', type(exc).__name__ + ': ' + str(exc)[-300:])
        time.sleep(30)
    publish(last, 'observation_deadline_reached')


if __name__ == '__main__':
    main()
