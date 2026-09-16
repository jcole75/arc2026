#!/usr/bin/env python3
"""Dispatch the frozen six-task DSL-index discovery run after predecessor seal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1'
PREDECESSOR_UNIT = 'arc-c15-native-continue-treatment-20260914-v1.service'
UNIT = 'arc-c15-generic-dsl-index-six-20260914-v1'
LOCAL = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
EXPECTED_TASKS = ['38007db0', '446ef5d2', 'cbebaa4b',
                  '80a900e0', '7b0280bc', '58f5dbd5']


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def preflight() -> dict:
    plan = json.loads((LOCAL / 'PLAN.json').read_text())
    if (plan['run_id'] != RUN_ID or not plan['predecessor'].endswith('/'+PREDECESSOR_ID)
            or plan['source_run_id'] != 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_pilot_20260914_v1'
            or plan['external_budget_seconds'] != 3600 or plan['concurrency'] != 15
            or plan['pilot_allowed_task_ids'] != EXPECTED_TASKS
            or plan['pilot_task_count'] != 6
            or plan['query_labels_deployed'] is not False):
        raise ValueError('frozen six-task pilot plan differs')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=LOCAL, check=True)
    state = remote('systemctl', '--user', 'show', PREDECESSOR_UNIT,
                   '-p', 'ActiveState', '--value')
    if state != 'inactive':
        raise RuntimeError(f'predecessor still active or unavailable: {state}')
    subprocess.run([*SSH, shlex.join(['test', '-f', plan['predecessor']+'/TERMINAL'])],
                   check=True, timeout=15)
    if subprocess.run([*SSH, shlex.join(['test', '-e', REMOTE])],
                      capture_output=True, timeout=15).returncode == 0:
        raise FileExistsError(REMOTE)
    if remote('systemctl', '--user', 'show', UNIT+'.service', '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError('pilot service already exists')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if (source['Image'] != plan['expected_source_image']
            or source['Config']['Entrypoint'] != ['vllm', 'serve']
            or source['Config']['Cmd'] != plan['expected_source_command']
            or mounts != [tuple(m) for m in plan['expected_source_mounts']]):
        raise RuntimeError('source image, command or mounts differ')
    # A six-task pilot must never interrupt another GPU owner's workload.
    active_gpu = remote('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader').strip()
    if active_gpu:
        raise RuntimeError(f'GPU compute process already active: {active_gpu}')
    return {'run_id': RUN_ID, 'unit': UNIT+'.service', 'predecessor_unit': PREDECESSOR_UNIT,
            'predecessor_state': state, 'source_container': plan['source_container'],
            'tasks': EXPECTED_TASKS, 'gpu_compute_processes': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='stage and launch after preflight')
    args = parser.parse_args()
    report = preflight()
    if not args.run:
        print(json.dumps({**report, 'status': 'preflight_only'}, sort_keys=True))
        return
    remote('mkdir', '-p', REMOTE+'/bundle')
    subprocess.run(['rsync', '-a', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    str(LOCAL)+'/', f'{HOST}:{REMOTE}/bundle/'], check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(REMOTE+"/bundle")} && sha256sum -c --quiet SHA256SUMS')
    result = remote('systemd-run', '--user', '--unit='+UNIT,
                    '--property=KillMode=control-group',
                    '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                    REMOTE+'/bundle/scripts/run_opencode_fixed_run_budget.py',
                    '--bundle', REMOTE+'/bundle', '--run')
    runtime_max = remote('systemctl', '--user', 'show', UNIT+'.service',
                         '-p', 'RuntimeMaxUSec', '--value')
    if runtime_max != 'infinity':
        raise RuntimeError(f'unsafe queue-inclusive service lifetime: {runtime_max}')
    print(json.dumps({**report, 'status': 'dispatched',
                      'runtime_max': runtime_max, 'dispatch': result}, sort_keys=True))


if __name__ == '__main__':
    main()
