#!/usr/bin/env python3
"""Dispatch the frozen ARC cleanup only after the matched base control ends."""
import json
from pathlib import Path
import subprocess
import time

HOST = 'ubuntu@192.222.56.189'
NAME = 'qwen38_swift_clean_gh200_opencode_n30_c16_hour_20260913_v1'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/' + NAME
PREDECESSOR = '/lambda/nfs/east-3/arc2026-drm/runs/qwen38_base_gh200_opencode_n30_c16_hour_20260913_v1'
UNIT = 'arc-qwen38-swift-clean-gh200-n30-20260913.service'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / (NAME + '_prepared')


def remote(*args):
    return subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST, *args],
                                   text=True, timeout=45)


def main():
    deadline = time.monotonic() + 4500
    while time.monotonic() < deadline:
        state = remote('systemctl', '--user', 'show', 'arc-qwen38-base-gh200-n30-20260913.service',
                       '-p', 'ActiveState', '--value').strip()
        if state not in ('active', 'activating'):
            break
        time.sleep(10)
    else:
        raise TimeoutError('Base control has not terminated')
    terminal = json.loads(remote('cat', PREDECESSOR + '/TERMINAL.json'))
    if terminal.get('status') not in ('complete', 'budget_censored'):
        raise RuntimeError('Base control failed; inspect before dispatching')
    smoke = json.loads(remote('cat', REMOTE + '/native_recovery_smoke/RECEIPT.json'))
    if smoke.get('status') != 'passed' or not smoke.get('same_session_thinking_recovery_tested'):
        raise RuntimeError('Native recovery canary not passed')
    if remote('systemctl', '--user', 'show', UNIT, '-p', 'LoadState', '--value').strip() not in ('', 'not-found'):
        raise RuntimeError('Cleanup unit already exists; refusing duplicate launch')
    if remote('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader').strip():
        raise RuntimeError('GH200 has another compute owner')
    remote('systemd-run', '--user', '--collect', '--unit=' + UNIT,
           '--property=KillMode=control-group', '--property=RuntimeMaxSec=4500',
           '--property=StandardOutput=append:' + REMOTE + '/controller.log',
           '--property=StandardError=append:' + REMOTE + '/controller.log',
           '/usr/bin/python3', '-u', REMOTE + '/controller.py', REMOTE)
    state = remote('systemctl', '--user', 'show', UNIT, '-p', 'ActiveState', '--value').strip()
    if state not in ('active', 'activating'):
        raise RuntimeError('Cleanup controller did not start')
    subprocess.run(['systemd-run', '--user', '--collect',
        '--unit=arc-qwen38-swift-clean-gh200-n30-observer-20260913.service',
        '--property=RuntimeMaxSec=4500',
        '--property=StandardOutput=append:' + str(LOCAL / 'observer.log'),
        '--property=StandardError=append:' + str(LOCAL / 'observer.log'),
        '/usr/bin/python3', '-u', '/home/jcole75/arc2026/scripts/observe_qwen38_swift_clean_gh200_30_20260913.py'], check=True)
    receipt = {'status': 'dispatched', 'unix': time.time(), 'unit': UNIT, 'predecessor_terminal': terminal,
               'native_smoke': smoke}
    (LOCAL / 'DISPATCH.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
