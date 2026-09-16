#!/usr/bin/env python3
"""Start the matched base arm after the owned Swift GH200 arm terminates."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

HOST = 'ubuntu@192.222.56.189'
ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SWIFT = ROOT / 'qwen38_swift_gh200_opencode_n30_c16_hour_20260913_v1'
BASE = ROOT / 'qwen38_base_gh200_opencode_n30_c16_hour_20260913_v1'
SWIFT_UNIT = 'arc-qwen38-swift-gh200-n30-20260913.service'
BASE_UNIT = 'arc-qwen38-base-gh200-n30-20260913.service'
OBSERVER_UNIT = 'arc-qwen38-base-gh200-n30-observer-20260913.service'
LOCAL = Path('/media/jcole75/8T/arc2026-runs/qwen38_base_gh200_opencode_n30_c16_hour_20260913_v1_prepared')


def remote(*args):
    return subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                    HOST, *args], text=True, timeout=30)


def write(value):
    path = LOCAL / 'BASE_DISPATCH.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def main():
    if not (LOCAL / 'PLAN.json').is_file():
        raise RuntimeError('Base plan missing')
    deadline = time.monotonic() + 4500
    while time.monotonic() < deadline:
        state = remote('systemctl', '--user', 'show', SWIFT_UNIT,
                       '-p', 'ActiveState', '--value').strip()
        if state in ('active', 'activating'):
            time.sleep(15)
            continue
        terminal = json.loads(remote('cat', str(SWIFT / 'TERMINAL.json')))
        if terminal.get('status') not in ('complete', 'budget_censored') or terminal.get('responses_with_generated_tokens', 0) < 1:
            raise RuntimeError('Swift arm lacked valid inference; base control not dispatched')
        if remote('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader').strip():
            raise RuntimeError('GH200 has an active compute workload after Swift arm')
        if remote('systemctl', '--user', 'show', BASE_UNIT, '-p', 'LoadState', '--value').strip() not in ('', 'not-found'):
            raise RuntimeError('Base unit already exists; refusing duplicate dispatch')
        if remote('find', str(BASE), '-maxdepth', '1', '-name', 'STARTED.json', '-print').strip():
            raise RuntimeError('Base has a prior start receipt')
        command = [
            'systemd-run', '--user', f'--unit={BASE_UNIT}', '--collect',
            '--property=KillMode=control-group', '--property=RuntimeMaxSec=4500',
            f'--property=StandardOutput=append:{BASE / "controller.log"}',
            f'--property=StandardError=append:{BASE / "controller.log"}',
            '/usr/bin/python3', '-u', str(BASE / 'controller.py'), str(BASE),
        ]
        output = remote(*command)
        # systemd-run can write its acknowledgment to stderr over SSH.  The
        # authoritative post-launch check is the named unit's active state;
        # never start a second copy merely because stdout was empty.
        launched_state = remote('systemctl', '--user', 'show', BASE_UNIT,
                                '-p', 'ActiveState', '--value').strip()
        if launched_state not in ('active', 'activating'):
            raise RuntimeError('Base unit did not become active: ' +
                               repr((output, launched_state)))
        subprocess.run([
            'systemd-run', '--user', f'--unit={OBSERVER_UNIT}', '--collect',
            '--property=RuntimeMaxSec=4500',
            f'--property=StandardOutput=append:{LOCAL / "observer.log"}',
            f'--property=StandardError=append:{LOCAL / "observer.log"}',
            '/usr/bin/python3', '-u',
            '/home/jcole75/arc2026/scripts/observe_qwen38_base_gh200_30_20260913.py',
        ], check=True)
        write({'status': 'base_dispatched', 'unix': time.time(), 'swift_terminal': terminal,
               'remote_unit': BASE_UNIT, 'observer_unit': OBSERVER_UNIT})
        return
    raise TimeoutError('Swift arm did not terminate within dispatch gate')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        write({'status': 'blocked', 'unix': time.time(), 'error': repr(exc)})
        raise
