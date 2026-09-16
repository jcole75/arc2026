#!/usr/bin/env python3
"""Queue the frozen generic ARC-DSL arm after visible-size ordering terminates."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
PREDECESSOR_UNIT = 'arc-c15-visible-sjf-20260914.service'
UNIT = 'arc-c15-generic-dsl-20260914'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def main() -> None:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    assert plan['run_id'] == RUN_ID
    assert plan['predecessor'].endswith('/' + PREDECESSOR_ID)
    assert plan['source_run_id'] == 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
    assert plan['external_budget_seconds'] == 3600 and plan['concurrency'] == 15
    assert plan['generic_arc_dsl_bundle_subdir'] == 'generic_arc_dsl'
    assert plan['generic_arc_dsl_source_commit'] == '635de4902a5fb4e376f27333feaa396d3f5dfdcb'
    assert plan['query_labels_deployed'] is False
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=LOCAL, check=True)
    predecessor_state = remote('systemctl', '--user', 'show', PREDECESSOR_UNIT,
                               '-p', 'ActiveState', '--value')
    if predecessor_state not in ('active', 'inactive'):
        raise RuntimeError(f'unexpected predecessor service state: {predecessor_state}')
    if predecessor_state == 'inactive':
        subprocess.run([*SSH, shlex.join(['test', '-f', plan['predecessor'] + '/TERMINAL'])],
                       check=True, timeout=15)
    if subprocess.run([*SSH, shlex.join(['test', '-e', REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(f'remote run output already exists: {REMOTE}')
    if remote('systemctl', '--user', 'show', UNIT + '.service',
              '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'unit already exists: {UNIT}')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if source['Image'] != plan['expected_source_image']:
        raise RuntimeError('source image differs from frozen plan')
    if source['Config']['Entrypoint'] != ['vllm', 'serve']:
        raise RuntimeError('source entrypoint differs from frozen plan')
    if source['Config']['Cmd'] != plan['expected_source_command']:
        raise RuntimeError('source command differs from frozen plan')
    if mounts != [tuple(m) for m in plan['expected_source_mounts']]:
        raise RuntimeError('source model mounts differ from frozen plan')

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
        raise RuntimeError(f'unsafe queue-inclusive service lifetime: {runtime_max}')
    print(json.dumps({'run_id': RUN_ID, 'unit': UNIT + '.service',
                      'runtime_max': runtime_max, 'dispatch': result}))


if __name__ == '__main__':
    main()
