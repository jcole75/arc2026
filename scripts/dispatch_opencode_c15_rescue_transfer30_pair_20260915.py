#!/usr/bin/env python3
"""Upload and queue the preregistered two-seed transfer30 ON/OFF block."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

from observe_opencode_prompt_ablation_20260913 import is_rescue_replication_run_id


ROOT = Path(__file__).resolve().parents[1]
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
PRO = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_three_seed_adjudication/receipt.json'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_dispatch_20260915.json'
INITIAL_PREDECESSOR_UNIT = 'arc-c15-onoff-s16-b.service'


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value


def validate() -> tuple[dict, list[dict]]:
    prereg = read(PREREG)
    pro = read(PRO)
    rows = prereg.get('runs') or []
    if (prereg.get('status') != 'prepared_not_uploaded_queued_run_or_scored'
            or prereg.get('execution_order') != [row.get('run_id') for row in rows]
            or prereg.get('pair_orders') != {
                '20260917': ['on', 'off'], '20260918': ['off', 'on']}
            or prereg.get('arm_order_counterbalanced') is not True
            or prereg.get('query_labels_deployed') is not False
            or prereg.get('independent_confirmation') is not False
            or len(rows) != 4):
        raise ValueError('transfer preregistration changed or is incomplete')
    if (pro.get('status') != 'complete'
            or pro.get('displayed_model') != '6 Pro'
            or pro.get('decision') != ('accept_rescue_on_as_replicated_development_winner_then_'
                                       'run_two_seed_matched_on_off_exposed_transfer30')):
        raise ValueError('completed GPT-6 Pro decision does not authorize this design')
    predecessor = prereg['initial_predecessor']
    for row in rows:
        rid = str(row['run_id'])
        if not is_rescue_replication_run_id(rid) or row.get('predecessor') != predecessor:
            raise ValueError(f'invalid run identity or predecessor chain: {rid}')
        bundle = Path(row['bundle'])
        plan = read(bundle / 'PLAN.json')
        if (plan.get('run_id') != rid or plan.get('seed') != row.get('seed')
                or plan.get('transfer_arm') != row.get('arm')
                or plan.get('transfer_pair_position') != row.get('pair_position')
                or plan.get('predecessor') != f'{REMOTE_ROOT}/{predecessor}'
                or plan.get('challenge_sha256') != prereg.get('panel_sha256')
                or plan.get('task_count') != 30 or plan.get('query_count') != 49
                or plan.get('concurrency') != 15
                or plan.get('external_budget_seconds') != 3600
                or plan.get('task_order_seed') is not None
                or plan.get('policy_frozen') is not True
                or plan.get('query_labels_deployed') is not False
                or plan.get('dispatch_status') != 'prepared_not_dispatched'):
            raise ValueError(f'frozen transfer contract changed: {rid}')
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
        predecessor = rid
    return prereg, rows


def queue_one(row: dict, predecessor_unit: str) -> dict:
    rid = str(row['run_id'])
    bundle = Path(row['bundle'])
    plan = read(bundle / 'PLAN.json')
    unit = str(plan['container'])
    remote_run = f'{REMOTE_ROOT}/{rid}'
    predecessor_id = str(row['predecessor'])
    predecessor_state = remote('systemctl', '--user', 'show', predecessor_unit,
                               '-p', 'ActiveState', '--value')
    if predecessor_state not in {'active', 'inactive'}:
        raise RuntimeError(f'unexpected predecessor state: {predecessor_unit} {predecessor_state}')
    if predecessor_state == 'inactive':
        remote('test', '-f', f'{REMOTE_ROOT}/{predecessor_id}/TERMINAL')
    if subprocess.run([*SSH, shlex.join(['test', '-e', remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(f'remote run already exists: {rid}')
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
    subprocess.run([
        'rsync', '-a', '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
        str(bundle) + '/', f'{HOST}:{remote_run}/bundle/'
    ], check=True, timeout=300)
    remote('sh', '-c', f'cd {shlex.quote(remote_run + "/bundle")} '
           '&& sha256sum -c --quiet SHA256SUMS')
    dispatch = remote(
        'systemd-run', '--user', '--unit=' + unit,
        '--property=KillMode=control-group',
        '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
        remote_run + '/bundle/scripts/run_opencode_fixed_run_budget.py',
        '--bundle', remote_run + '/bundle', '--run',
    )
    if remote('systemctl', '--user', 'show', unit + '.service',
              '-p', 'RuntimeMaxUSec', '--value') != 'infinity':
        raise RuntimeError(f'queue-inclusive RuntimeMax on {unit}')
    observer = 'arc-observe-' + unit.removeprefix('arc-') + '.service'
    subprocess.run([
        'systemd-run', '--user', '--unit=' + observer.removesuffix('.service'),
        '--property=KillMode=control-group',
        str(ROOT / '.venv/bin/python'), '-u',
        str(ROOT / 'scripts/observe_opencode_prompt_ablation_20260913.py'),
        '--run-id', rid, '--unit', unit + '.service',
    ], check=True)
    observer_state = subprocess.check_output([
        'systemctl', '--user', 'show', observer, '-p', 'ActiveState', '--value'
    ], text=True).strip()
    if observer_state not in {'active', 'activating'}:
        raise RuntimeError(f'observer did not remain live: {observer} {observer_state}')
    return {
        'run_id': rid, 'arm': row['arm'], 'seed': row['seed'],
        'unit': unit + '.service', 'observer_unit': observer,
        'predecessor': predecessor_id, 'dispatch': dispatch,
    }


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prereg, rows = validate()
    initial = str(prereg['initial_predecessor'])
    if subprocess.run([*SSH, shlex.join([
        'test', '-f', f'{REMOTE_ROOT}/{initial}/TERMINAL'
    ])], timeout=15).returncode != 0:
        raise RuntimeError('initial predecessor is not terminal on the GH200')
    dispatched = []
    predecessor_unit = INITIAL_PREDECESSOR_UNIT
    for row in rows:
        result = queue_one(row, predecessor_unit)
        dispatched.append(result)
        predecessor_unit = result['unit']
    receipt = {
        'schema': 'opencode-c15-rescue-transfer30-pair-dispatch-v1',
        'status': 'four_preregistered_arms_queued_not_scored',
        'preregistration_path': str(PREREG.relative_to(ROOT)),
        'preregistration_sha256': __import__('hashlib').sha256(PREREG.read_bytes()).hexdigest(),
        'runs': dispatched,
        'query_labels_deployed': False,
        'independent_confirmation': False,
        'promotion_authorized': False,
        'limit': ('Queue and frozen identity evidence only. No transfer result, target-runtime '
                  'validation, unexposed confirmation, or promotion claim.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
