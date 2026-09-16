#!/usr/bin/env python3
"""Queue the frozen call-specific loop recovery without GPU overlap."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1'
PREDECESSOR_UNIT = 'arc-c15-challenge-seed20260911-20260914.service'
UNIT = 'arc-c15-identified-loop-after-seed2-20260914'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE = f'{REMOTE_ROOT}/{RUN_ID}'


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def main() -> None:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    receipt = json.loads((LOCAL.parent / 'PREPARATION_RECEIPT.json').read_text())
    if not (plan['run_id'] == RUN_ID and plan['predecessor'] == f'{REMOTE_ROOT}/{PREDECESSOR}'
            and receipt['run_id'] == RUN_ID and receipt['predecessor_run_id'] == PREDECESSOR
            and receipt['status'] == 'prepared_not_dispatched'
            and plan['source_run_id'] == receipt['matched_control_run_id']
            and plan['seed'] == 20260910 and plan['task_order_seed'] == 20260912
            and plan['external_budget_seconds'] == 3600 and plan['concurrency'] == 15
            and plan['repeated_observation_guard'] is True
            and plan['query_labels_deployed'] is False):
        raise ValueError('frozen loop-recovery contract changed')
    import hashlib
    if hashlib.sha256((LOCAL / 'SHA256SUMS').read_bytes()).hexdigest() != receipt['manifest_sha256']:
        raise ValueError('prepared receipt manifest differs')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=LOCAL, check=True)
    state = remote('systemctl', '--user', 'show', PREDECESSOR_UNIT, '-p', 'ActiveState', '--value')
    if state not in ('active', 'inactive'):
        raise RuntimeError(f'unexpected predecessor state: {state}')
    if state == 'inactive':
        remote('test', '-f', f'{REMOTE_ROOT}/{PREDECESSOR}/TERMINAL')
    if subprocess.run([*SSH, shlex.join(['test', '-e', REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE)
    if remote('systemctl', '--user', 'show', UNIT + '.service', '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'unit already exists: {UNIT}')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if (source['Image'] != plan['expected_source_image']
            or source['Config']['Entrypoint'] != ['vllm', 'serve']
            or source['Config']['Cmd'] != plan['expected_source_command']
            or mounts != [tuple(item) for item in plan['expected_source_mounts']]):
        raise RuntimeError('source model container differs from frozen plan')
    remote('mkdir', '-p', REMOTE + '/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(LOCAL) + '/', f'{HOST}:{REMOTE}/bundle/'], check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(REMOTE + "/bundle")} && sha256sum -c --quiet SHA256SUMS')
    dispatch = remote('systemd-run', '--user', '--unit=' + UNIT,
                      '--property=KillMode=control-group',
                      '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                      REMOTE + '/bundle/scripts/run_opencode_fixed_run_budget.py',
                      '--bundle', REMOTE + '/bundle', '--run')
    lifetime = remote('systemctl', '--user', 'show', UNIT + '.service',
                      '-p', 'RuntimeMaxUSec', '--value')
    if lifetime != 'infinity':
        raise RuntimeError(f'unsafe queue-inclusive service lifetime: {lifetime}')
    print(json.dumps({'run_id': RUN_ID, 'unit': UNIT + '.service',
                      'predecessor_run_id': PREDECESSOR, 'dispatch': dispatch,
                      'runtime_max': lifetime}))


if __name__ == '__main__':
    main()
