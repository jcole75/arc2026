#!/usr/bin/env python3
"""Dispatch exactly the terminal-selected, preregistered rescue replication branch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from dispatch_opencode_c15_sjf_seed2_pair_20260914 import queue_one
from observe_opencode_prompt_ablation_20260913 import is_rescue_replication_run_id


ROOT = Path(__file__).resolve().parents[1]
CURRENT = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
CURRENT_UNIT = 'arc-c15-rescue-only-seed20260910-20260915.service'
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'
RESULT = ROOT / 'docs/experiments/opencode_c15_rescue_only_result_20260915.json'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected JSON object: {path}')
    return value


def preregistered_rows(branch_name: str) -> list[dict]:
    prereg = read(PREREG)
    branches = [b for b in prereg.get('branches', []) if b.get('branch') == branch_name]
    if len(branches) != 1:
        raise RuntimeError('selected preregistered branch is missing or ambiguous')
    rows = branches[0].get('runs_in_dispatch_order') or []
    if len(rows) != 4 or len({row.get('seed') for row in rows}) != 2:
        raise RuntimeError('selected branch must contain two complete matched pairs')
    if rows[0].get('predecessor') != CURRENT:
        raise RuntimeError('selected branch does not follow the live isolation')
    for previous, row in zip(rows, rows[1:]):
        if row.get('predecessor') != previous.get('run_id'):
            raise RuntimeError('selected branch predecessor chain changed')
    return rows


def selected_rows() -> tuple[str, list[dict]]:
    result = read(RESULT)
    decision = result.get('replication_decision') or {}
    branch_name = decision.get('branch')
    if (result.get('status') != 'terminal_host_scored_development_result'
            or result.get('mechanical_isolation', {}).get('valid') is not True
            or decision.get('dispatch_authorized_by_frozen_rule') is not True
            or branch_name not in {'rescue_only_vs_on', 'on_vs_off'}):
        raise RuntimeError('terminal isolation does not authorize a replication branch')
    return str(branch_name), preregistered_rows(str(branch_name))


def validate_only(branch_override: str | None = None) -> dict:
    if branch_override is None:
        branch, rows = selected_rows()
    else:
        branch, rows = branch_override, preregistered_rows(branch_override)
    for row in rows:
        if not is_rescue_replication_run_id(str(row['run_id'])):
            raise RuntimeError(f"observer rejects preregistered run ID: {row['run_id']}")
        bundle = Path(row['bundle'])
        plan = read(bundle / 'PLAN.json')
        if (plan.get('run_id') != row['run_id'] or plan.get('seed') != row['seed']
                or plan.get('container') != row['container']
                or plan.get('predecessor') != '/lambda/nfs/east-3/arc2026-drm/runs/' + row['predecessor']
                or plan.get('query_labels_deployed') is not False
                or plan.get('dispatch_status') != 'prepared_not_dispatched'):
            raise RuntimeError(f"prepared run contract changed: {row['run_id']}")
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    return {'branch': branch, 'run_ids': [row['run_id'] for row in rows], 'validated': True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--validate-branch', choices=('rescue_only_vs_on', 'on_vs_off'))
    args = parser.parse_args()
    if args.validate_branch and not args.validate_only:
        parser.error('--validate-branch requires --validate-only')
    validated = validate_only(args.validate_branch)
    if args.validate_only:
        print(json.dumps(validated, indent=2))
        return
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    if subprocess.run([
        'ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8', 'ubuntu@192.222.56.189',
        'test -f /lambda/nfs/east-3/arc2026-drm/runs/' + CURRENT + '/TERMINAL',
    ], timeout=15).returncode != 0:
        raise RuntimeError('same-seed isolation is not terminal on the GH200')

    branch, rows = selected_rows()
    dispatched = []
    predecessor_unit = CURRENT_UNIT
    for row in rows:
        result = queue_one(
            row['run_id'], row['container'], row['predecessor'], predecessor_unit,
            None, expected_seed=int(row['seed']),
        )
        observer = 'arc-observe-' + row['container'].removeprefix('arc-') + '.service'
        subprocess.run([
            'systemd-run', '--user', '--unit=' + observer.removesuffix('.service'),
            '--property=KillMode=control-group',
            str(ROOT / '.venv/bin/python'), '-u',
            str(ROOT / 'scripts/observe_opencode_prompt_ablation_20260913.py'),
            '--run-id', row['run_id'], '--unit', row['container'] + '.service',
        ], check=True)
        observer_state = subprocess.check_output([
            'systemctl', '--user', 'show', observer,
            '-p', 'ActiveState', '--value',
        ], text=True).strip()
        if observer_state not in {'active', 'activating'}:
            raise RuntimeError(f'observer did not remain live: {observer} {observer_state}')
        dispatched.append({**result, 'observer_unit': observer, 'seed': row['seed'], 'arm': row['arm']})
        predecessor_unit = row['container'] + '.service'
    receipt = {
        'schema': 'opencode-c15-rescue-replication-dispatch-v1',
        'status': 'selected_branch_queued_not_scored',
        'branch': branch,
        'runs': dispatched,
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'limit': 'Queue and frozen identity evidence only; no fresh-seed result or confirmation claim.',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
