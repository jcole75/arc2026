#!/usr/bin/env python3
"""Queue the pinned three-arm shared GH200 pilot after the current DSL pilot."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path('/home/jcole75/arc2026')
RUN_ID = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1'
BUNDLE = Path('/media/jcole75/8T/arc2026-runs') / (RUN_ID + '_prepared/bundle')
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs/' + RUN_ID
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
UNIT = 'arc-shared3-micro12-20260914-v2'
OBSERVER = 'arc-shared3-micro12-observer-20260914-v2'


def remote(*command):
    result = subprocess.run(['ssh', '-i', KEY, '-o', 'BatchMode=yes',
                             '-o', 'ConnectTimeout=8', HOST, *command],
                            capture_output=True, text=True, timeout=35, check=True)
    return result.stdout.strip()


def preflight():
    receipt = json.loads((ROOT / 'docs/experiments/opencode_public_shared3_micro12_preparation_20260914.json').read_text())
    plan = json.loads((BUNDLE / 'PLAN.json').read_text())
    if receipt['run_id'] != RUN_ID or plan['run_id'] != RUN_ID:
        raise ValueError('Run identity mismatch')
    if hashlib.sha256((BUNDLE / 'SHA256SUMS').read_bytes()).hexdigest() != receipt['manifest_sha256']:
        raise ValueError('Prepared manifest changed')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=BUNDLE, check=True)
    if plan['predecessor'] != '/lambda/nfs/east-3/arc2026-drm/runs/' + PREDECESSOR:
        raise ValueError('Unexpected predecessor')
    if (plan['shared_budget_seconds'] != 3600.0 or plan['concurrency'] != 5
        or plan['shared_task_slots'] != 15 or plan['query_count'] != 18
        or plan['query_labels_deployed'] is not False):
        raise ValueError('Microbatch protocol changed')
    from run_rlm_shared_pair import validate_shared_plan
    from run_rlm_vision_pair import validate_public_inputs
    validate_shared_plan(plan)
    validate_public_inputs(plan, BUNDLE)
    predecessor_state = remote('systemctl', '--user', 'show',
        'arc-c15-generic-dsl-index-six-20260914-v1.service', '-p', 'ActiveState', '--value')
    if predecessor_state not in ('active', 'inactive'):
        raise RuntimeError('Predecessor service is neither active nor terminal')
    if predecessor_state == 'inactive' and remote('test', '-f',
        '/lambda/nfs/east-3/arc2026-drm/runs/' + PREDECESSOR + '/TERMINAL') != '':
        raise RuntimeError('Unexpected predecessor terminal check output')
    existing = remote('systemctl', '--user', 'show', UNIT + '.service', '-p', 'LoadState', '--value')
    if existing != 'not-found':
        raise RuntimeError(f'Successor unit already exists: {existing}')
    staged = bool(remote(f'test -e {shlex.quote(REMOTE_ROOT)} && echo exists || true'))
    if staged:
        if remote(f'test -e {shlex.quote(REMOTE_ROOT + "/QUEUED")} && echo exists || true'):
            raise RuntimeError('Remote successor already queued')
        remote(f'cd {shlex.quote(REMOTE_ROOT + "/bundle")} && sha256sum -c --quiet SHA256SUMS')
    source = json.loads(remote('sudo', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if (source['Image'] != plan['expected_source_image'] or
        source['Config']['Cmd'] != plan['expected_source_command'] or
        mounts != [tuple(m) for m in plan['expected_source_mounts']]):
        raise RuntimeError('Pinned server source identity differs')
    return {'run_id': RUN_ID, 'predecessor_state': predecessor_state,
            'query_count': 18, 'arms': [a['name'] for a in plan['arms']],
            'source_image': source['Image'], 'already_staged': staged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    result = preflight()
    if not args.run:
        print(json.dumps({**result, 'status': 'preflight_only'}, sort_keys=True))
        return
    remote('mkdir', '-p', REMOTE_ROOT + '/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(BUNDLE) + '/', HOST + ':' + REMOTE_ROOT + '/bundle/'],
                   check=True, timeout=180)
    remote(f'cd {shlex.quote(REMOTE_ROOT + "/bundle")} && sha256sum -c --quiet SHA256SUMS')
    dispatch = remote('systemd-run', '--user', '--unit=' + UNIT,
                      '--property=KillMode=control-group',
                      '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                      REMOTE_ROOT + '/bundle/scripts/run_rlm_vision_pair.py',
                      '--bundle', REMOTE_ROOT + '/bundle')
    runtime_max = remote('systemctl', '--user', 'show', UNIT + '.service',
                         '-p', 'RuntimeMaxUSec', '--value')
    if runtime_max != 'infinity':
        raise RuntimeError(f'Queue-inclusive lifetime is not infinity: {runtime_max}')
    subprocess.run(['systemd-run', '--user', '--unit', OBSERVER, '--collect',
                    '--working-directory=' + str(ROOT), '/usr/bin/python3',
                    str(ROOT / 'scripts/observe_opencode_shared3_micro12_20260914.py')],
                   check=True, capture_output=True, text=True)
    report = {**result, 'status': 'queued', 'remote_unit': UNIT + '.service',
              'local_observer': OBSERVER + '.service', 'remote_dispatch': dispatch,
              'runtime_max': runtime_max}
    target = ROOT / 'docs/experiments/opencode_public_shared3_micro12_dispatch_20260914.json'
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
