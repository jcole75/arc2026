#!/usr/bin/env python3
"""Collect sealed inline-feedback wire evidence and the paired host score.

Requires both budget services to have stopped and both local scoring mirrors
to be complete. It never opens the live HTTP capture directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/experiments'
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
SSH = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST]
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1'
UNITS = {
    CONTROL: 'arc-c15-inline-feedback-control-20260914-v1.service',
    TREATMENT: 'arc-c15-inline-feedback-treatment-20260914-v1.service',
}
AUDITOR = ROOT / 'scripts/audit_opencode_inline_feedback_wire_20260914.py'
REMOTE_AUDITOR = '/tmp/audit_opencode_inline_feedback_wire_20260914.py'
REMOTE_OUTPUT = '/tmp/opencode_inline_feedback_wire_terminal_20260914.json'
LOCAL_WIRE = DOCS / 'opencode_inline_feedback_wire_terminal_20260914.json'
LOCAL_JOIN = DOCS / 'opencode_inline_feedback_exposure_join_terminal_20260914.json'


def remote(*argv: str, timeout: int = 30) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True,
                                   timeout=timeout).strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote_file_exists(path: str) -> bool:
    return subprocess.run([*SSH, shlex.join(['test', '-f', path])],
                          capture_output=True, timeout=20).returncode == 0


def check_sealed(run_id: str) -> None:
    state = remote('systemctl', '--user', 'show', UNITS[run_id],
                   '-p', 'ActiveState', '--value')
    if state != 'inactive':
        raise RuntimeError(f'{run_id}: service not inactive: {state}')
    run = f'{REMOTE_ROOT}/{run_id}'
    if not remote_file_exists(f'{run}/TERMINAL'):
        raise RuntimeError(f'{run_id}: terminal marker missing')
    budget = json.loads(remote('cat', f'{run}/BUDGET_RESULT.json'))
    if (budget.get('run_id') != run_id or
            budget.get('status') not in {'budget_censored', 'natural_complete'} or
            budget.get('terminal_marker_observed') is not True):
        raise RuntimeError(f'{run_id}: invalid budget receipt')


def main() -> None:
    for run_id in (CONTROL, TREATMENT):
        check_sealed(run_id)
    # The auditor was copied before seal. Refuse a stale or substituted copy.
    recorded = remote('sha256sum', REMOTE_AUDITOR).split()[0]
    if recorded != sha(AUDITOR):
        raise RuntimeError('remote wire auditor does not match local source')
    capture = f'{REMOTE_ROOT}/{TREATMENT}/text/http_capture'
    remote('/lambda/nfs/east-3/arc2026-drm/venv/bin/python', REMOTE_AUDITOR,
           capture, '--output', REMOTE_OUTPUT, timeout=600)
    subprocess.run(['scp', '-q', '-i', KEY, '-o', 'BatchMode=yes',
                    '-o', 'ConnectTimeout=8', f'{HOST}:{REMOTE_OUTPUT}',
                    str(LOCAL_WIRE)], check=True, timeout=60)
    wire = json.loads(LOCAL_WIRE.read_text())
    if wire.get('schema') != 'opencode-inline-feedback-wire-audit-v1':
        raise RuntimeError('wrong terminal wire audit schema')
    subprocess.run(['python3', str(ROOT / 'scripts/analyze_opencode_inline_feedback_pair_20260914.py')],
                   cwd=ROOT, check=True, timeout=120)
    records = ROOT / 'eval_out' / TREATMENT / 'text/pilot/records.json'
    subprocess.run(['python3', str(ROOT / 'scripts/join_opencode_inline_feedback_exposures_20260914.py'),
                    str(LOCAL_WIRE), str(records), '--output', str(LOCAL_JOIN)],
                   cwd=ROOT, check=True, timeout=120)
    joined = json.loads(LOCAL_JOIN.read_text())
    if joined.get('wire_first_exposures') != wire.get(
            'distinct_first_exposures_with_completed_upstream_200'):
        raise RuntimeError('wire/join first-exposure count mismatch')
    print(json.dumps({
        'paired_score': str(DOCS / 'opencode_inline_feedback_pair_terminal_20260914.json'),
        'wire_audit': str(LOCAL_WIRE),
        'exposure_join': str(LOCAL_JOIN),
        'first_exposures': joined['wire_first_exposures'],
        'linked_exposures': joined['linked_first_exposures'],
    }, sort_keys=True))


if __name__ == '__main__':
    main()
