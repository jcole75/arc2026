#!/usr/bin/env python3
"""Queue frozen seed-2 SJF then challenge controls after the DSL arm."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
PAIRS = (
    ('opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
     'arc-c15-sjf-seed20260911-20260914',
     'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1',
     'arc-c15-generic-dsl-20260914.service', 'visible-sjf'),
    ('opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
     'arc-c15-challenge-seed20260911-20260914',
     'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
     'arc-c15-sjf-seed20260911-20260914.service', None),
)


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def queue_one(run_id: str, unit: str, predecessor_id: str,
              predecessor_unit: str, job_order: str | None,
              *, expected_seed: int = 20260911) -> dict:
    bundle = RUNS / f'{run_id}_prepared/bundle'
    plan = json.loads((bundle / 'PLAN.json').read_text())
    remote_run = f'{REMOTE_ROOT}/{run_id}'
    if (plan['run_id'] != run_id or plan['predecessor'] != f'{REMOTE_ROOT}/{predecessor_id}'
            or plan.get('job_order') != job_order or plan['seed'] != expected_seed
            or plan['task_order_seed'] != 20260912
            or plan['external_budget_seconds'] != 3600 or plan['concurrency'] != 15
            or plan['query_labels_deployed'] is not False):
        raise ValueError(f'frozen seed-{expected_seed} run contract changed')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    predecessor_state = remote('systemctl', '--user', 'show', predecessor_unit,
                               '-p', 'ActiveState', '--value')
    if predecessor_state not in {'active', 'inactive'}:
        raise RuntimeError(f'unexpected predecessor state: {predecessor_unit} {predecessor_state}')
    if predecessor_state == 'inactive':
        remote('test', '-f', f'{REMOTE_ROOT}/{predecessor_id}/TERMINAL')
    if subprocess.run([*SSH, shlex.join(['test', '-e', remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(f'remote run already exists: {remote_run}')
    if remote('systemctl', '--user', 'show', unit + '.service',
              '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'remote unit already exists: {unit}')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if (source['Image'] != plan['expected_source_image']
            or source['Config']['Entrypoint'] != ['vllm', 'serve']
            or source['Config']['Cmd'] != plan['expected_source_command']
            or mounts != [tuple(item) for item in plan['expected_source_mounts']]):
        raise RuntimeError('source model container differs from frozen plan')
    remote('mkdir', '-p', remote_run + '/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(bundle) + '/', f'{HOST}:{remote_run}/bundle/'],
                   check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(remote_run + "/bundle")} && sha256sum -c --quiet SHA256SUMS')
    result = remote('systemd-run', '--user', '--unit=' + unit,
                    '--property=KillMode=control-group',
                    '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                    remote_run + '/bundle/scripts/run_opencode_fixed_run_budget.py',
                    '--bundle', remote_run + '/bundle', '--run')
    if remote('systemctl', '--user', 'show', unit + '.service',
              '-p', 'RuntimeMaxUSec', '--value') != 'infinity':
        raise RuntimeError(f'queue-inclusive RuntimeMax on {unit}')
    return {'run_id': run_id, 'unit': unit + '.service', 'dispatch': result,
            'predecessor': predecessor_id}


def main() -> None:
    receipt = json.loads((Path(__file__).resolve().parents[1] / 'docs/experiments'
                          / 'opencode_c15_visible_sjf_seed2_pair_preparation_20260914.json').read_text())
    if (receipt.get('status') != 'prepared_not_dispatched_or_scored'
            or receipt.get('command_diff_only_job_order') is not True
            or [row['run_id'] for row in receipt['rows']] != [row[0] for row in PAIRS]):
        raise ValueError('preparation receipt does not match queue order')
    for row in PAIRS:
        print(json.dumps(queue_one(*row)), flush=True)


if __name__ == '__main__':
    main()
