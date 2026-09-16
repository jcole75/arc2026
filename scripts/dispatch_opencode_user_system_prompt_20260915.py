#!/usr/bin/env python3
"""Upload and dispatch the frozen user system-prompt treatment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1'
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1'
BUNDLE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
PREP = ROOT / 'docs/experiments/opencode_user_system_prompt_preparation_20260915.json'
RECEIPT = ROOT / 'docs/experiments/opencode_user_system_prompt_dispatch_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prep = json.loads(PREP.read_text())
    plan = json.loads((BUNDLE / 'PLAN.json').read_text())
    if (prep.get('status') != 'prepared_not_dispatched'
            or prep.get('run_id') != RUN_ID
            or prep.get('manifest_sha256') != sha(BUNDLE / 'SHA256SUMS')
            or plan.get('run_id') != RUN_ID
            or plan.get('source_run_id') != SOURCE_ID
            or plan.get('concurrency') != 15 or plan.get('task_count') != 30
            or plan.get('query_count') != 49
            or plan.get('external_budget_seconds') != 3600
            or plan.get('system_prompt_sha256') != prep.get('system_prompt_sha256')
            or plan.get('query_labels_deployed') is not False):
        raise RuntimeError('prepared prompt treatment contract changed')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=BUNDLE, check=True)
    remote('test', '-f', f'{REMOTE_ROOT}/{SOURCE_ID}/TERMINAL')
    remote_run = f'{REMOTE_ROOT}/{RUN_ID}'
    if subprocess.run([*SSH, shlex.join(['test', '-e', remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(remote_run)
    unit = str(plan['container'])
    if remote('systemctl', '--user', 'show', unit + '.service', '-p', 'LoadState', '--value') != 'not-found':
        raise RuntimeError(f'remote unit already exists: {unit}')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((item['Source'], item['Destination'], item['Type']) for item in source['Mounts'])
    if (source['Image'] != plan['expected_source_image']
            or source['Config']['Entrypoint'] != ['vllm', 'serve']
            or source['Config']['Cmd'] != plan['expected_source_command']
            or mounts != [tuple(item) for item in plan['expected_source_mounts']]):
        raise RuntimeError('source model container differs from frozen plan')
    remote('mkdir', '-p', remote_run + '/bundle')
    subprocess.run([
        'rsync', '-a', '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
        str(BUNDLE) + '/', f'{HOST}:{remote_run}/bundle/',
    ], check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(remote_run + "/bundle")} '
           '&& sha256sum -c --quiet SHA256SUMS')
    dispatch = remote(
        'systemd-run', '--user', '--unit=' + unit,
        '--property=KillMode=control-group',
        '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
        remote_run + '/bundle/scripts/run_opencode_fixed_run_budget.py',
        '--bundle', remote_run + '/bundle', '--run')
    if remote('systemctl', '--user', 'show', unit + '.service',
              '-p', 'RuntimeMaxUSec', '--value') != 'infinity':
        raise RuntimeError('queue-inclusive RuntimeMax unexpectedly set')
    observer = 'arc-observe-c15-user-system-prompt-s18.service'
    subprocess.run([
        'systemd-run', '--user', '--unit=' + observer.removesuffix('.service'),
        '--property=KillMode=control-group',
        str(ROOT / '.venv/bin/python'), '-u',
        str(ROOT / 'scripts/observe_opencode_prompt_ablation_20260913.py'),
        '--run-id', RUN_ID, '--unit', unit + '.service',
    ], check=True)
    observer_state = subprocess.check_output([
        'systemctl', '--user', 'show', observer, '-p', 'ActiveState', '--value',
    ], text=True).strip()
    if observer_state not in {'active', 'activating'}:
        raise RuntimeError(f'observer failed to stay live: {observer_state}')
    receipt = {
        'schema': 'opencode-user-system-prompt-dispatch-v1',
        'status': 'running_or_queued_unscored',
        'dispatched_unix': time.time(),
        'run_id': RUN_ID,
        'unit': unit + '.service',
        'observer_unit': observer,
        'predecessor': SOURCE_ID,
        'dispatch': dispatch,
        'preparation_sha256': sha(PREP),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'system_prompt_sha256': prep['system_prompt_sha256'],
        'query_labels_deployed': False,
        'promotion_authorized': False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
