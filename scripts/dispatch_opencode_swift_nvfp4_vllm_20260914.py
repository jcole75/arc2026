#!/usr/bin/env python3
"""Queue pinned Swift NVFP4/vLLM after the frozen prompt comparisons."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
RUN_ID = 'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1'
PREDECESSOR_UNIT = 'arc-prompt-short-stripped-repeat-n30-c16-20260914.service'
UNIT = 'arc-swift-nvfp4-vllm-n30-c15-20260914'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def main() -> None:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    assert plan['run_id'] == RUN_ID
    assert plan['predecessor'].endswith('/opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1')
    assert plan['external_budget_seconds'] == 3600
    assert plan['concurrency'] == 15
    assert plan['model_revision'] == 'c282aa2636bd4f7efbbced64b55271d62b326f9b'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=LOCAL, check=True)
    model_dir = plan['expected_source_mounts'][0][0]
    ready = json.loads(remote('cat', model_dir + '/MODEL_READY.json'))
    if ready['repo'] != plan['model_repo'] or ready['revision'] != plan['model_revision']:
        raise RuntimeError('Pinned Swift model receipt mismatch')
    if ready['weight_bytes'] != 28551791200:
        raise RuntimeError('Pinned Swift weight size mismatch')
    predecessor_state = remote('systemctl', '--user', 'show', PREDECESSOR_UNIT,
                               '-p', 'ActiveState', '--value')
    if predecessor_state not in ('active', 'inactive'):
        raise RuntimeError(f'Unexpected predecessor service state: {predecessor_state}')
    if predecessor_state == 'inactive':
        terminal = subprocess.run([*SSH, shlex.join(['test', '-e', plan['predecessor'] + '/TERMINAL'])],
                                  timeout=15)
        if terminal.returncode != 0:
            raise RuntimeError('Predecessor service ended without terminal marker')
    if subprocess.run([*SSH, shlex.join(['test', '-e', REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(f'Remote output already exists: {REMOTE}')
    if remote('systemctl', '--user', 'show', UNIT + '.service',
              '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'Remote unit already exists: {UNIT}')
    source_name = plan['source_container']
    source_exists = subprocess.run([*SSH, shlex.join(['sudo', '-n', 'docker', 'inspect', source_name])],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode == 0
    if not source_exists:
        command = ['sudo', '-n', 'docker', 'create', '--name', source_name,
                   '--gpus', 'all', '--ipc', 'host', '--network', 'host',
                   '-v', f'{model_dir}:{plan["expected_source_mounts"][0][1]}:ro',
                   plan['expected_source_image'], *plan['expected_source_command']]
        remote(*command)
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', source_name))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if source['Image'] != plan['expected_source_image'] or source['Config']['Entrypoint'] != ['vllm', 'serve']:
        raise RuntimeError('Swift vLLM template image or entrypoint differs from frozen plan')
    if source['Config']['Cmd'] != plan['expected_source_command'] or mounts != [tuple(m) for m in plan['expected_source_mounts']]:
        raise RuntimeError('Swift vLLM template command or mount differs from frozen plan')
    remote('mkdir', '-p', REMOTE + '/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(LOCAL) + '/', f'{HOST}:{REMOTE}/bundle/'], check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(REMOTE + "/bundle")} && sha256sum -c --quiet SHA256SUMS')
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
                      'runtime_max': runtime_max, 'model_revision': ready['revision'],
                      'dispatch': result}))


if __name__ == '__main__':
    main()
