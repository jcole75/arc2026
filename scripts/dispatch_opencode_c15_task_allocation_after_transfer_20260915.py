#!/usr/bin/env python3
"""Conditionally queue the frozen allocation block after the transfer result."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

try:
    from observe_opencode_prompt_ablation_20260913 import is_rescue_replication_run_id
except ModuleNotFoundError:
    from scripts.observe_opencode_prompt_ablation_20260913 import is_rescue_replication_run_id


ROOT = Path(__file__).resolve().parents[1]
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
PREP = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'
TRANSFER_RESULT = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json'
PRO = ROOT / 'docs/experiments/pro_reviews/20260915_task_allocation_adjudication/decision.json'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_dispatch_20260915.json'
STATUS = ROOT / 'eval_out/opencode_c15_task_allocation_dispatch_status.json'
INITIAL_PREDECESSOR_UNIT = 'arc-c15-transfer-on-s18.service'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected JSON object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_status(status: str, **extra) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({
        'schema': 'opencode-c15-task-allocation-dispatch-status-v1',
        'status': status, 'updated_unix': time.time(), **extra,
    }, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def wait_for_transfer(wait: bool, poll_seconds: float) -> dict | None:
    while True:
        try:
            result = read(TRANSFER_RESULT)
        except (OSError, ValueError, RuntimeError):
            if not wait:
                return None
            write_status('waiting_for_transfer_result')
            time.sleep(poll_seconds)
            continue
        if result.get('status') != 'terminal_host_scored_exposed_task_transfer':
            raise RuntimeError('transfer result has an unexpected terminal status')
        return result


def validate(result: dict) -> tuple[dict, list[dict]]:
    prep, pro = read(PREP), read(PRO)
    rows = prep.get('runs') or []
    if (prep.get('schema') != 'opencode-c15-task-allocation-pair-preparation-v2'
            or prep.get('status') != 'conditional_prepared_waiting_for_transfer_gate'
            or prep.get('query_labels_deployed') is not False
            or prep.get('promotion_authorized') is not False
            or len(rows) != 4
            or prep.get('execution_order') != [
                'challenge_seed20260917', 'random_seed20260917',
                'reverse_random_seed20260918', 'challenge_seed20260918']):
        raise RuntimeError('allocation preparation changed')
    decision = pro.get('decision') or {}
    if (pro.get('status') != 'gpt6_pro_task_allocation_adjudication_complete'
            or decision.get('next_post_freeze_experiment') !=
            'two_seed_counterbalanced_challenge_vs_seeded_random_admission'):
        raise RuntimeError('GPT-6 Pro allocation decision changed')
    gate = ((result.get('aggregate') or {}).get('promotion_gate') or {})
    if result.get('query_labels_deployed') is not False:
        raise RuntimeError('transfer result does not prove query labels stayed host-only')
    if gate.get('passes') is not True:
        return prep, []
    predecessor = prep['initial_predecessor']
    for row in rows:
        rid = str(row['run_id'])
        bundle = Path(row['bundle'])
        plan = read(bundle / 'PLAN.json')
        if (not is_rescue_replication_run_id(rid)
                or row.get('predecessor') != predecessor
                or plan.get('run_id') != rid
                or plan.get('predecessor') != f'{REMOTE_ROOT}/{predecessor}'
                or plan.get('dispatch_status') !=
                'conditional_prepared_waiting_for_transfer_gate'
                or plan.get('concurrency') != 15 or plan.get('task_count') != 30
                or plan.get('query_count') != 43
                or plan.get('external_budget_seconds') != 3600
                or plan.get('job_order') != 'explicit'
                or plan.get('job_order_manifest') != 'task_order_manifest.json'
                or plan.get('query_labels_deployed') is not False
                or sha(bundle / 'SHA256SUMS') != row.get('manifest_sha256')):
            raise RuntimeError(f'frozen allocation contract changed: {rid}')
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
        predecessor = rid
    return prep, rows


def queue_one(row: dict, predecessor_unit: str) -> dict:
    rid = str(row['run_id'])
    bundle = Path(row['bundle'])
    plan = read(bundle / 'PLAN.json')
    unit = str(plan['container'])
    remote_run = f'{REMOTE_ROOT}/{rid}'
    predecessor_id = str(row['predecessor'])
    state = remote('systemctl', '--user', 'show', predecessor_unit,
                   '-p', 'ActiveState', '--value')
    if state not in {'active', 'inactive'}:
        raise RuntimeError(f'unexpected predecessor state: {predecessor_unit} {state}')
    if state == 'inactive':
        remote('test', '-f', f'{REMOTE_ROOT}/{predecessor_id}/TERMINAL')
    if subprocess.run([*SSH, shlex.join(['test', '-e', remote_run])],
                      timeout=15).returncode == 0:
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
        raise RuntimeError('source model container differs from frozen allocation plan')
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
        '--bundle', remote_run + '/bundle', '--run')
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
        'run_id': rid, 'role': row['role'], 'seed': row['seed'],
        'unit': unit + '.service', 'observer_unit': observer,
        'predecessor': predecessor_id, 'dispatch': dispatch,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    result = wait_for_transfer(args.wait, args.poll_seconds)
    if result is None:
        write_status('transfer_result_unavailable_no_dispatch')
        return
    prep, rows = validate(result)
    if not rows:
        receipt = {
            'schema': 'opencode-c15-task-allocation-pair-dispatch-v1',
            'status': 'not_dispatched_transfer_gate_failed',
            'transfer_result_sha256': sha(TRANSFER_RESULT),
            'runs': [], 'query_labels_deployed': False,
        }
        RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        write_status(receipt['status'], receipt=str(RECEIPT.relative_to(ROOT)))
        return
    initial = prep['initial_predecessor']
    remote('test', '-f', f'{REMOTE_ROOT}/{initial}/TERMINAL')
    dispatched = []
    predecessor_unit = INITIAL_PREDECESSOR_UNIT
    for row in rows:
        item = queue_one(row, predecessor_unit)
        dispatched.append(item)
        predecessor_unit = item['unit']
        write_status('dispatching_after_transfer_gate_pass', dispatched=len(dispatched),
                     total=len(rows))
    receipt = {
        'schema': 'opencode-c15-task-allocation-pair-dispatch-v1',
        'status': 'four_preregistered_allocation_arms_queued_not_scored',
        'preparation_path': str(PREP.relative_to(ROOT)),
        'preparation_sha256': sha(PREP),
        'transfer_result_path': str(TRANSFER_RESULT.relative_to(ROOT)),
        'transfer_result_sha256': sha(TRANSFER_RESULT),
        'transfer_gate_passed': True,
        'runs': dispatched,
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'limit': ('Queue and frozen-identity evidence only. This is an exposed development '
                  'allocation screen, not an independent confirmation or deployment result.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    write_status(receipt['status'], receipt=str(RECEIPT.relative_to(ROOT)),
                 run_ids=[row['run_id'] for row in dispatched])
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
