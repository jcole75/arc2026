#!/usr/bin/env python3
"""Bounded current observer for the public vision random15 run.

The original bundle observer rsyncs the whole run tree before it scores.  A
large native ``pilot/records.json`` can therefore prevent it from ever
publishing the terminal score.  This observer synchronizes only lifecycle,
clock, and submission artifacts first.  Raw records remain optional archive
material and are never a prerequisite for the dashboard score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_HOST = 'ubuntu@192.222.56.189'
DEFAULT_REMOTE_KEY = Path('/home/jcole75/.ssh/tpu_key')
DEFAULT_ARM = 'vision_public'
DEFAULT_INTERVAL_SECONDS = 30.0
FOCUSED_ROOT_FILES = (
    'DISPATCH.json', 'DISPATCH_RECEIPT.json', 'STARTED', 'TERMINAL',
    'COMPLETED', 'ALL_ARMS_FROZEN', 'FINAL_STATUS.json', 'STATUS.json',
)
FOCUSED_ARM_FILES = (
    'STARTED', 'TERMINAL', 'COMPLETED', 'GENERATION_TERMINAL',
    'GENERATION_FROZEN', 'GENERATION_EXIT_CODE', 'READY',
    'GLOBAL_STARTED_UNIX', 'ARM_CLOCK.json', 'CLOCK.json',
    'STARTUP_STATUS.json', 'command.json', 'pilot.log',
    'pilot/submission.json',
)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None


def read_json_with_bytes(path: Path):
    """Parse one immutable read so scoring and its raw hash share the bytes."""
    try:
        raw = Path(path).read_bytes()
        return json.loads(raw), raw
    except (OSError, ValueError, TypeError):
        return None, None


def _atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def focused_file_list(arm: str = DEFAULT_ARM) -> tuple[str, ...]:
    """Return the bounded remote artifact set needed for current scoring."""
    return tuple(FOCUSED_ROOT_FILES) + tuple(
        f'{arm}/{name}' for name in FOCUSED_ARM_FILES
    )


def focused_sync(*, remote_root: str, archive: Path, arm: str = DEFAULT_ARM,
                 remote_host: str = DEFAULT_REMOTE_HOST,
                 remote_key: Path = DEFAULT_REMOTE_KEY,
                 timeout_seconds: float = 60.0) -> dict:
    """Sync only small lifecycle/clock/submission files.

    ``--files-from`` intentionally excludes ``pilot/records.json``.  Rsync
    still creates the destination directories, but a stalled raw journal
    cannot block the score publication.
    """
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    files = focused_file_list(arm)
    ssh = f'ssh -i {remote_key} -o BatchMode=yes -o ConnectTimeout=10'
    command = [
        'rsync', '-az', '--files-from=-', '--ignore-missing-args',
        '--timeout=30', '-e', ssh,
        f'{remote_host}:{remote_root.rstrip("/")}/', str(archive) + '/',
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            input=''.join(f'{name}\n' for name in files),
            text=True, capture_output=True, timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            'status': 'error', 'error': repr(exc), 'files': list(files),
            'elapsed_seconds': time.monotonic() - started,
        }
    return {
        'status': 'ok' if completed.returncode == 0 else 'error',
        'returncode': completed.returncode,
        'stderr': completed.stderr[-2000:],
        'files': list(files),
        'elapsed_seconds': time.monotonic() - started,
    }


def _marker(path: Path) -> bool:
    return path.is_file()


def _marker_unix(*paths: Path):
    for path in paths:
        if not path.is_file():
            continue
        try:
            value = float(path.read_text(encoding='utf-8').strip())
            if math.isfinite(value) and value > 0:
                return value
        except (OSError, TypeError, ValueError):
            pass
        try:
            value = float(path.stat().st_mtime)
            if math.isfinite(value) and value > 0:
                return value
        except (OSError, TypeError, ValueError):
            pass
    return None


def _task_points(guesses, expected, attempts: int) -> float:
    if not expected:
        return 0.0
    points = 0
    for index, target in enumerate(expected):
        row = guesses[index] if index < len(guesses) else {}
        if not isinstance(row, dict):
            row = {}
        if any(row.get(f'attempt_{attempt}') == target
               for attempt in range(1, attempts + 1)):
            points += 1
    return points / len(expected)


def _canonical_sha256(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def _clock_payload(arm_root: Path, archive: Path) -> dict:
    value = read_json(arm_root / 'ARM_CLOCK.json') or read_json(arm_root / 'CLOCK.json')
    if not isinstance(value, dict):
        value = read_json(archive / 'CLOCK.json')
    return value if isinstance(value, dict) else {}


def _answered_query_rows(guesses, expected_query_count: int) -> bool:
    """Require a full, non-preallocated query frontier."""
    if not isinstance(guesses, list) or len(guesses) != expected_query_count:
        return False
    for row in guesses:
        if not isinstance(row, dict):
            return False
        if not any(str(key).startswith('attempt_') and value is not None
                   for key, value in row.items()):
            return False
    return True


def score_submission_only(*, control: Path, archive: Path,
                          arm: str = DEFAULT_ARM,
                          solutions_path: Path | None = None,
                          sync_status: dict | None = None) -> dict:
    """Score a coherent submission without requiring the raw records journal."""
    control = Path(control)
    archive = Path(archive)
    plan = read_json(control / 'PLAN.json') or {}
    challenges = read_json(control / 'challenges.json') or {}
    if not isinstance(plan, dict) or not isinstance(challenges, dict):
        raise ValueError('control PLAN.json/challenges.json are unavailable')
    challenge_bytes = (control / 'challenges.json').read_bytes()
    challenge_sha = hashlib.sha256(challenge_bytes).hexdigest()
    if plan.get('challenge_sha256') and plan['challenge_sha256'] != challenge_sha:
        raise ValueError('control challenge hash does not match PLAN.json')
    task_ids = [str(task_id) for task_id in
                (plan.get('task_ids') or list(challenges))]
    solutions = read_json(solutions_path or ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}
    if not all(task_id in solutions for task_id in task_ids):
        raise ValueError('host evaluation solutions are incomplete')

    arm_root = archive / arm
    submission, submission_bytes = read_json_with_bytes(
        arm_root / 'pilot/submission.json'
    )
    submission = submission if isinstance(submission, dict) else {}
    submission_path = arm_root / 'pilot/submission.json'
    submission_file_sha256 = (
        hashlib.sha256(submission_bytes).hexdigest()
        if submission_bytes is not None else None
    )
    terminal = _marker(archive / 'TERMINAL') or _marker(arm_root / 'TERMINAL')
    completed_marker = _marker(archive / 'COMPLETED') or _marker(arm_root / 'COMPLETED')
    started = _marker(archive / 'STARTED') or _marker(arm_root / 'STARTED')
    rows = []
    top_points = {1: 0.0, 2: 0.0}
    complete_tasks = 0
    available_queries = 0
    for task_id in task_ids:
        guesses = submission.get(task_id)
        guesses = guesses if isinstance(guesses, list) else []
        expected_query_count = len(
            (challenges.get(task_id) or {}).get('test') or []
        )
        # Before native terminal evidence exists, this observer cannot know
        # whether a submission row came from a completed task or a preallocated
        # placeholder.  Once terminal is present, require every query row to
        # contain an actual attempt before scoring it.
        ready = bool(terminal) and _answered_query_rows(
            guesses, expected_query_count,
        )
        if ready:
            complete_tasks += 1
            available_queries += len(guesses)
        expected = solutions[task_id]
        points = {
            f'top{attempts}_points': _task_points(guesses, expected, attempts)
            if ready else 0.0
            for attempts in (1, 2)
        }
        for attempts in (1, 2):
            top_points[attempts] += points[f'top{attempts}_points']
        rows.append({
            'task_id': task_id, 'ready': ready,
            'status': 'complete' if ready else 'pending', **points,
            'query_count': len((challenges.get(task_id) or {}).get('test') or []),
        })
    all_ready = complete_tasks == len(task_ids) and bool(task_ids)
    status = ('complete' if completed_marker and all_ready else
              'terminal_incomplete' if terminal else
              'running' if started else 'queued')
    clock = _clock_payload(arm_root, archive)
    terminal_unix = _marker_unix(archive / 'TERMINAL', arm_root / 'TERMINAL',
                                 arm_root / 'GENERATION_TERMINAL')
    if terminal_unix is not None:
        clock = dict(clock)
        clock.setdefault('frozen_unix', terminal_unix)
    tokens = {
        'available': False, 'exact': False, 'incomplete': True,
        'basis': 'raw records were intentionally excluded from current sync',
    }
    payload = {
        'arm': arm, 'status': status,
        'panel_task_count': len(task_ids),
        'complete_tasks': complete_tasks,
        'available_query_rows': available_queries,
        'official_top1_points': top_points[1],
        'official_top2_points': top_points[2],
        'official_top1_rate': top_points[1] / len(task_ids) if task_ids else 0.0,
        'official_top2_rate': top_points[2] / len(task_ids) if task_ids else 0.0,
        'submission_snapshot': 'available' if submission else 'unavailable_or_partial',
        'submission_sha256': _canonical_sha256(submission) if submission else None,
        'submission_file_sha256': submission_file_sha256,
        'query_labels_used_only_host_side': True,
        'task_rows': rows, 'clock': clock, 'tokens': tokens,
        'frozen': status == 'complete', 'started': bool(started),
        'terminal_marker_present': bool(terminal),
        'completed_marker_present': bool(completed_marker),
        'checkpoint_unix': terminal_unix,
    }
    result = {
        'schema_version': 'opencode-eval15-live-host-score-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'run_id': plan.get('run_id'), 'panel_ids': task_ids,
        'remote_run_root': plan.get('remote_output'),
        'all_arms_frozen': status == 'complete',
        'run_terminal': bool(terminal), 'status': status,
        'score_is_diagnostic_until_frozen': status != 'complete',
        'query_outputs_and_labels_absent_from_remote': True,
        'submission_only_projection': True,
        'submission_hash_basis': 'submission_sha256 is canonical JSON; submission_file_sha256 is raw bytes',
        'raw_records_sync': 'not_required_for_score',
        'arms': {arm: payload},
    }
    if sync_status is not None:
        result['focused_sync'] = sync_status
    return result


def run_once(*, control: Path, archive: Path, remote_root: str,
             arm: str = DEFAULT_ARM, remote_host: str = DEFAULT_REMOTE_HOST,
             remote_key: Path = DEFAULT_REMOTE_KEY,
             solutions_path: Path | None = None) -> dict:
    sync_status = focused_sync(
        remote_root=remote_root, archive=archive, arm=arm,
        remote_host=remote_host, remote_key=remote_key,
    )
    if sync_status.get('status') != 'ok':
        # Never replace a frozen score with a fresh timestamp when the remote
        # sync failed.  The existing receipt remains the only trustworthy
        # dashboard state until a later focused sync succeeds.
        existing = read_json(Path(control) / 'live_score/LIVE_SCORE.json')
        if isinstance(existing, dict) and existing:
            return existing
        raise RuntimeError('focused artifact sync failed: ' + str(sync_status))
    result = score_submission_only(
        control=control, archive=archive, arm=arm,
        solutions_path=solutions_path, sync_status=sync_status,
    )
    live_score = Path(control) / 'live_score/LIVE_SCORE.json'
    _atomic_json(live_score, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--arm', default=DEFAULT_ARM)
    parser.add_argument('--remote-host', default=DEFAULT_REMOTE_HOST)
    parser.add_argument('--remote-key', type=Path, default=DEFAULT_REMOTE_KEY)
    parser.add_argument('--solutions', type=Path)
    parser.add_argument('--interval', type=float, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    while True:
        result = {'status': 'observer_error'}
        try:
            result = run_once(
                control=args.control, archive=args.archive,
                remote_root=args.remote_root, arm=args.arm,
                remote_host=args.remote_host, remote_key=args.remote_key,
                solutions_path=args.solutions,
            )
            print(json.dumps({
                'time': result['generated_utc'], 'status': result['status'],
                'complete_tasks': result['arms'][args.arm]['complete_tasks'],
                'top1_points': result['arms'][args.arm]['official_top1_points']
                if 'official_top1_points' in result['arms'][args.arm] else None,
                'top2_points': result['arms'][args.arm]['official_top2_points']
                if 'official_top2_points' in result['arms'][args.arm] else None,
                'focused_sync': result.get('focused_sync', {}).get('status'),
            }), flush=True)
        except Exception as exc:
            print(json.dumps({'status': 'observer_error', 'error': repr(exc)}), flush=True)
        if args.once or result.get('status') in {'complete', 'terminal_incomplete'}:
            break
        time.sleep(max(1.0, args.interval))


if __name__ == '__main__':
    main()
