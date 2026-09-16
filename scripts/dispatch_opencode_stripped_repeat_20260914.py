#!/usr/bin/env python3
"""Queue the frozen stripped-prompt repeat behind the active c15 control."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
PREDECESSOR_UNIT = 'arc-rlm27-c15-repeat-n30-20260913.service'
UNIT = 'arc-prompt-short-stripped-repeat-n30-c16-20260914'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, *argv], text=True, timeout=30).strip()


def main() -> None:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    assert plan['run_id'] == RUN_ID
    assert plan['predecessor'].endswith('/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1')
    assert plan['external_budget_seconds'] == 3600
    assert plan['capture_strip_opencode_boilerplate'] is True
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=LOCAL, check=True)
    state = remote('systemctl', '--user', 'show', PREDECESSOR_UNIT,
                   '-p', 'ActiveState', '--value')
    if state != 'active':
        raise RuntimeError(f'Expected live predecessor service, got {state!r}')
    if subprocess.run([*SSH, 'test', '-e', REMOTE], timeout=15).returncode == 0:
        raise FileExistsError(f'Remote output already exists: {REMOTE}')
    if remote('systemctl', '--user', 'show', UNIT + '.service',
              '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'Remote unit already exists: {UNIT}')
    remote('mkdir', '-p', REMOTE + '/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(LOCAL) + '/', f'{HOST}:{REMOTE}/bundle/'], check=True, timeout=300)
    remote(f'cd {REMOTE}/bundle && sha256sum -c --quiet SHA256SUMS')
    result = remote('systemd-run', '--user', '--unit=' + UNIT,
                    '--property=KillMode=control-group',
                    '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                    REMOTE + '/bundle/scripts/run_opencode_fixed_run_budget.py',
                    '--bundle', REMOTE + '/bundle', '--run')
    runtime_max = remote('systemctl', '--user', 'show', UNIT + '.service',
                         '-p', 'RuntimeMaxUSec', '--value')
    if runtime_max != 'infinity':
        raise RuntimeError(f'Unsafe queue-inclusive service lifetime: {runtime_max}')
    print(json.dumps({'run_id': RUN_ID, 'unit': UNIT + '.service',
                      'runtime_max': runtime_max, 'dispatch': result}))


if __name__ == '__main__':
    main()
