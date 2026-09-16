#!/usr/bin/env python3
"""Dispatch the staged, frozen verifier-feedback comparison after review.

This script deliberately refuses to dispatch until the passive-capture run has
sealed. Both budget wrappers then use their frozen predecessor gates, so their
queue time is outside the charged inference clock.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
RECEIPT = (Path(__file__).resolve().parents[1] / 'docs/experiments'
           / 'opencode_inline_feedback_pair_preparation_20260914.json')
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5'
UNITS = {
    CONTROL: 'arc-c15-inline-feedback-control-20260914-v1',
    TREATMENT: 'arc-c15-inline-feedback-treatment-20260914-v1',
}


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def remote_exists(path: str) -> bool:
    return subprocess.run([*SSH, shlex.join(['test', '-f', path])],
                          capture_output=True, timeout=20).returncode == 0


def validate_remote_bundle(run_id: str, predecessor: str, enabled: bool) -> dict:
    bundle = f'{ROOT}/{run_id}/bundle'
    report = json.loads(remote(
        '/lambda/nfs/east-3/arc2026-drm/venv/bin/python',
        f'{bundle}/scripts/run_opencode_fixed_run_budget.py', '--bundle', bundle))
    plan = json.loads(remote('cat', f'{bundle}/PLAN.json'))
    if (report['status'] != 'ready' or report['budget_seconds'] != 3600
            or report['run_id'] != run_id or report['launch_required'] != '--run'
            or plan['predecessor'] != f'{ROOT}/{predecessor}'
            or plan['query_labels_deployed'] is not False
            or plan['task_count'] != 30 or plan['query_count'] != 43
            or plan['concurrency'] != 15 or plan['seed'] != 20260910
            or plan['task_order_seed'] != 20260912):
        raise RuntimeError(f'{run_id}: frozen comparison contract changed')
    if (plan.get('inline_training_feedback') is not enabled
            or plan.get('inline_training_feedback_timeout') != 30.0):
        raise RuntimeError(f'{run_id}: feedback mode differs from intended arm')
    source = json.loads(remote('sudo', '-n', 'docker', 'inspect', plan['source_container']))[0]
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if (source['Image'] != plan['expected_source_image']
            or source['Config']['Entrypoint'] != ['vllm', 'serve']
            or source['Config']['Cmd'] != plan['expected_source_command']
            or mounts != [tuple(item) for item in plan['expected_source_mounts']]):
        raise RuntimeError(f'{run_id}: source model container changed')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--queue-control', action='store_true',
                        help='queue only the reference, even while passive capture runs')
    choice.add_argument('--queue-treatment', action='store_true',
                        help='queue only the feedback arm after inspecting the predecessor')
    args = parser.parse_args()
    receipt = json.loads(RECEIPT.read_text())
    if (receipt['status'] not in {'staged_remote_not_dispatched_or_scored', 'control_queued'}
            or receipt['control_run_id'] != CONTROL
            or receipt['treatment_run_id'] != TREATMENT
            or receipt['predecessor_run_id'] != PREDECESSOR
            or receipt['query_labels_deployed'] is not False):
        raise RuntimeError('staging receipt changed')
    if args.queue_control:
        predecessor_state = remote('systemctl', '--user', 'show',
                                   'arc-c15-passive-capture-treatment-v5-20260914.service',
                                   '-p', 'ActiveState', '--value')
        if predecessor_state != 'active':
            if not remote_exists(f'{ROOT}/{PREDECESSOR}/TERMINAL'):
                raise RuntimeError('passive predecessor is neither active nor terminal')
            predecessor_result = json.loads(remote('cat', f'{ROOT}/{PREDECESSOR}/BUDGET_RESULT.json'))
            if predecessor_result.get('status') not in {'budget_censored', 'natural_complete'}:
                raise RuntimeError('passive predecessor did not finish validly')
        arms = ((CONTROL, PREDECESSOR, False),)
    else:
        if not remote_exists(f'{ROOT}/{PREDECESSOR}/TERMINAL'):
            raise RuntimeError('passive treatment has not sealed; feedback treatment stays staged')
        predecessor_result = json.loads(remote('cat', f'{ROOT}/{PREDECESSOR}/BUDGET_RESULT.json'))
        if predecessor_result.get('status') not in {'budget_censored', 'natural_complete'}:
            raise RuntimeError('passive predecessor did not finish validly')
        control_state = remote('systemctl', '--user', 'show', UNITS[CONTROL] + '.service',
                               '-p', 'ActiveState', '--value')
        if control_state not in {'active', 'inactive'}:
            raise RuntimeError('feedback control is not queued or terminal')
        arms = ((TREATMENT, CONTROL, True),)
    for run_id, predecessor, enabled in arms:
        validate_remote_bundle(run_id, predecessor, enabled)
        unit = UNITS[run_id]
        if remote('systemctl', '--user', 'show', unit + '.service',
                  '-p', 'LoadState', '--value') != 'not-found':
            raise RuntimeError(f'unit already exists: {unit}')
    for run_id, predecessor, _ in arms:
        unit = UNITS[run_id]
        result = remote('systemd-run', '--user', '--unit=' + unit,
                        '--property=KillMode=control-group',
                        '/lambda/nfs/east-3/arc2026-drm/venv/bin/python', '-u',
                        f'{ROOT}/{run_id}/bundle/scripts/run_opencode_fixed_run_budget.py',
                        '--bundle', f'{ROOT}/{run_id}/bundle', '--run')
        if remote('systemctl', '--user', 'show', unit + '.service',
                  '-p', 'RuntimeMaxUSec', '--value') != 'infinity':
            raise RuntimeError(f'queue-inclusive runtime limit on {unit}')
        print(json.dumps({'run_id': run_id, 'unit': unit + '.service',
                          'predecessor': predecessor, 'dispatch': result}), flush=True)


if __name__ == '__main__':
    main()
