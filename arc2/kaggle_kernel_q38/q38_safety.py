"""Stdlib safety boundary for the ARC-2 notebook (also exercised without GPUs)."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def atomic_json(value, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name + '.', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, separators=(',', ':'))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def competition_rerun(raw, test_ids, train_ids):
    if raw is None:
        return not set(test_ids) <= set(train_ids)
    if raw.strip().lower() in ('1', 'true', 'yes'):
        return True
    if raw.strip().lower() in ('', '0', 'false', 'no'):
        return False
    raise ValueError('Unrecognized KAGGLE_IS_COMPETITION_RERUN value')


def valid_grid(grid):
    return (isinstance(grid, list) and 1 <= len(grid) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
            and len({len(row) for row in grid}) == 1
            and all(type(c) is int and 0 <= c <= 9 for row in grid for c in row))


def validate_submission(submission, tasks):
    if not isinstance(submission, dict) or set(submission) != set(tasks):
        raise ValueError('Submission IDs differ from challenges')
    for tid, task in tasks.items():
        answers = submission[tid]
        if not isinstance(answers, list) or len(answers) != len(task['test']):
            raise ValueError(f'{tid}: wrong test count')
        for answer in answers:
            if not isinstance(answer, dict) or set(answer) != {'attempt_1', 'attempt_2'}:
                raise ValueError(f'{tid}: wrong attempt keys')
            if not all(valid_grid(g) for g in answer.values()):
                raise ValueError(f'{tid}: invalid grid')


def initial_submission(tasks):
    result = {tid: [{'attempt_1': test['input'], 'attempt_2': test['input']}
                    for test in task['test']] for tid, task in tasks.items()}
    validate_submission(result, tasks)
    return result


def supervise(source, work_dir, timeout, env=None):
    """Enforce wall time outside the worker; kill its entire process group on every exit."""
    work_dir = Path(work_dir)
    worker_file = work_dir / 'q38_worker.py'
    worker_file.write_text(source)
    started = time.monotonic()
    timed_out = False
    with (work_dir / 'q38_worker.log').open('w') as log:
        proc = subprocess.Popen([sys.executable, '-u', str(worker_file)], cwd=work_dir,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=env)
        try:
            while proc.poll() is None:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    proc.wait(timeout=min(30, remaining))
                except subprocess.TimeoutExpired:
                    print('[supervisor] worker active; checkpoint preserved', flush=True)
        finally:
            # Server/restarts inherit this group; none may escape into a new session.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)
    result = {'returncode': proc.returncode, 'timed_out': timed_out,
              'elapsed_seconds': time.monotonic() - started}
    atomic_json(result, work_dir / 'execution_status.json')
    print('[supervisor]', result, flush=True)
    if proc.returncode or timed_out:
        print((work_dir / 'q38_worker.log').read_text(errors='replace')[-6000:], flush=True)
    return result
