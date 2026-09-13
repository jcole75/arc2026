#!/usr/bin/env python3
"""Archive and host-score exact-length SFT in-sample diagnostic after it finishes."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


LOCAL = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913')
REMOTE = ('/lambda/nfs/east-3/arc2026-drm/runs/'
          'opencode_diffusiongemma_direct_eos_exact2_recon15_20260913')
HOST = 'ubuntu@192.222.56.189'
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=8', HOST]


def command(argv: list[str], *, timeout: int = 60) -> str:
    proc = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f'command failed ({proc.returncode}): {proc.stderr[-500:]}')
    return proc.stdout.strip()


def remote_state() -> str:
    result = command([*SSH,
        f'if test -f {REMOTE}/QUEUE_TERMINAL; then echo completed; '
        f'elif test -f {REMOTE}/QUEUE_BLOCKED; then echo blocked; '
        f'elif test -f {REMOTE}/generation/STARTED; then echo running; '
        f'elif test -f {REMOTE}/QUEUED; then echo queued; '
        'else echo missing; fi'])
    if result not in {'completed', 'blocked', 'running', 'queued', 'missing'}:
        raise ValueError(f'unexpected remote state: {result!r}')
    return result


def finish() -> None:
    assert (LOCAL / 'TARGETS_HOST_ONLY.json').is_file()
    remote_sha = command([*SSH, f'sha256sum {REMOTE}/generation/records.jsonl']).split()[0]
    existing_score = LOCAL / 'HOST_DIAGNOSTIC.json'
    if existing_score.is_file():
        score = json.loads(existing_score.read_text())
        assert score['not_an_arc_evaluation_score'] is True
        assert score['records_sha256'] == remote_sha
        if not (LOCAL / 'REPORT_RECEIPT.json').is_file():
            command(['/usr/bin/python3',
                     '/home/jcole75/arc2026/scripts/report_diffusiongemma_direct_exact2_reconstruction.py'],
                    timeout=120)
        (LOCAL / 'WATCH_TERMINAL').write_text(str(time.time()) + '\n')
        return
    local_records = LOCAL / 'generation/records.jsonl'
    local_records.parent.mkdir(parents=True, exist_ok=True)
    remote_plan_sha = command([*SSH, f'sha256sum {REMOTE}/PLAN.json']).split()[0]
    local_plan = LOCAL / 'PLAN.json'
    temp_plan = LOCAL / 'PLAN.copying'
    command(['scp', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
             '-o', 'ConnectTimeout=8', f'{HOST}:{REMOTE}/PLAN.json', str(temp_plan)],
            timeout=120)
    if hashlib.sha256(temp_plan.read_bytes()).hexdigest() != remote_plan_sha:
        raise ValueError('remote/local plan SHA-256 mismatch')
    temp_plan.replace(local_plan)
    temp = local_records.with_suffix('.copying')
    command(['scp', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
             '-o', 'ConnectTimeout=8', f'{HOST}:{REMOTE}/generation/records.jsonl', str(temp)],
            timeout=120)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != remote_sha:
        raise ValueError('remote/local records SHA-256 mismatch')
    temp.replace(local_records)
    (LOCAL / 'generation/COMPLETED').write_text(str(time.time()) + '\n')
    command(['/usr/bin/python3',
             '/home/jcole75/arc2026/scripts/score_diffusiongemma_direct_exact2_reconstruction.py'])
    score = json.loads((LOCAL / 'HOST_DIAGNOSTIC.json').read_text())
    assert score['not_an_arc_evaluation_score'] is True
    assert score['records_sha256'] == remote_sha
    command(['/usr/bin/python3',
             '/home/jcole75/arc2026/scripts/report_diffusiongemma_direct_exact2_reconstruction.py'],
            timeout=120)
    assert (LOCAL / 'REPORT_RECEIPT.json').is_file()
    (LOCAL / 'WATCH_TERMINAL').write_text(str(time.time()) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=float, default=30.0)
    args = parser.parse_args()
    assert args.interval >= 1
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'WATCH.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (LOCAL / 'WATCH_TERMINAL').is_file():
            return
        while True:
            state = remote_state()
            if state == 'blocked':
                (LOCAL / 'WATCH_BLOCKED').write_text(str(time.time()) + '\n')
                raise RuntimeError('remote in-sample diagnostic blocked')
            if state == 'completed':
                finish()
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
