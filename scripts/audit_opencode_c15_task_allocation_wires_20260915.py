#!/usr/bin/env python3
"""Match model-facing root payloads by task across allocation-order pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs'
SUMMARY = ROOT / 'docs/experiments/opencode_c15_task_allocation_wire_audit_20260915.json'
OUT_DIR = ROOT / 'docs/experiments/opencode_c15_task_allocation_wire'
DISPATCH = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_dispatch_20260915.json'
PAIRS = (
    (20260917,
     'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1',
     'opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1'),
    (20260918,
     'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1',
     'opencode_rlm27_ctx65k_n30_c15_allocation_reverse_random_seed20260918_20260915_v1'),
)
REMOTE_CODE = r'''
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); rows=[]
for path in sorted(root.glob('*/request.body')):
    try: body=json.loads(path.read_text())
    except (OSError,ValueError): continue
    messages=body.get('messages') or []
    if [m.get('role') for m in messages] != ['system','user']:
        continue
    user=json.dumps(messages[1].get('content'),sort_keys=True,separators=(',',':'))
    normalized=dict(body); normalized['seed']='<SEED>'
    wire=json.dumps(normalized,sort_keys=True,separators=(',',':'))
    rows.append({'request_id':path.parent.name,
      'user_prompt_sha256':hashlib.sha256(user.encode()).hexdigest(),
      'normalized_body_sha256':hashlib.sha256(wire.encode()).hexdigest(),
      'seed':body.get('seed'),'model':body.get('model'),'max_tokens':body.get('max_tokens'),
      'roles':[m.get('role') for m in messages],
      'tool_names':[t.get('function',{}).get('name') for t in body.get('tools') or []]})
print(json.dumps(rows))
'''


def fetch(run_id: str) -> list[dict]:
    capture = f'{REMOTE}/{run_id}/text/http_capture'
    command = 'python3 -c ' + shlex.quote(REMOTE_CODE) + ' ' + shlex.quote(capture)
    raw = subprocess.check_output([
        'ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8', 'ubuntu@192.222.56.189', command,
    ], text=True, timeout=45)
    value = json.loads(raw)
    if not isinstance(value, list):
        raise RuntimeError('remote request inventory is not a list')
    return value


def indexed(rows: list[dict], run_id: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row['user_prompt_sha256']
        if key in result:
            prior = result[key]
            identity_keys = (
                'normalized_body_sha256', 'seed', 'model', 'max_tokens', 'roles', 'tool_names'
            )
            if any(prior.get(name) != row.get(name) for name in identity_keys):
                raise RuntimeError(f'{run_id}: conflicting duplicate root prompt hash')
            prior['request_ids'].append(row['request_id'])
            continue
        result[key] = {**row, 'request_ids': [row['request_id']]}
    return result


def compare(seed: int, control_id: str, treatment_id: str) -> dict:
    control_rows, treatment_rows = fetch(control_id), fetch(treatment_id)
    control = indexed(control_rows, control_id)
    treatment = indexed(treatment_rows, treatment_id)
    shared = sorted(set(control) & set(treatment))
    rows = [{
        'user_prompt_sha256': key,
        'control_request_id': control[key]['request_id'],
        'treatment_request_id': treatment[key]['request_id'],
        'control_request_ids': control[key]['request_ids'],
        'treatment_request_ids': treatment[key]['request_ids'],
        'normalized_body_equal': (control[key]['normalized_body_sha256'] ==
                                  treatment[key]['normalized_body_sha256']),
        'control_seed': control[key]['seed'],
        'treatment_seed': treatment[key]['seed'],
    } for key in shared]
    matched = (len(shared) == 30 and all(row['normalized_body_equal'] for row in rows)
               and all(row['control_seed'] == row['treatment_seed'] == seed for row in rows))
    return {
        'schema': 'opencode-c15-task-allocation-paired-wire-v1',
        'status': 'shared_task_payloads_match' if matched else 'paired_wire_mismatch',
        'seed': seed, 'control_run_id': control_id, 'treatment_run_id': treatment_id,
        'control_root_requests': len(control), 'treatment_root_requests': len(treatment),
        'expected_shared_task_payloads': 30,
        'control_raw_root_requests': len(control_rows),
        'treatment_raw_root_requests': len(treatment_rows),
        'control_exact_duplicate_requests': len(control_rows) - len(control),
        'treatment_exact_duplicate_requests': len(treatment_rows) - len(treatment),
        'shared_task_payloads': len(shared),
        'control_only_prompt_hashes': sorted(set(control) - set(treatment)),
        'treatment_only_prompt_hashes': sorted(set(treatment) - set(control)),
        'all_shared_normalized_bodies_equal': bool(rows) and all(
            row['normalized_body_equal'] for row in rows),
        'comparisons': rows, 'query_labels_deployed': False,
        'limit': ('Requires 30 shared initial task payloads and matches their full model-facing '
                  'bodies after normalizing only the sampling seed. Two-message helper requests '
                  'can appear in the arm-only inventories and are not treated as task matches.'),
    }


def write(value: dict) -> None:
    temporary = SUMMARY.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(SUMMARY)


def audit_once() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        dispatch = json.loads(DISPATCH.read_text())
    except (OSError, ValueError):
        dispatch = {}
    if dispatch.get('status') == 'not_dispatched_transfer_gate_failed':
        result = {
            'schema': 'opencode-c15-task-allocation-wire-summary-v1',
            'status': 'not_run_transfer_gate_failed',
            'updated_unix': time.time(), 'pairs': [],
            'query_labels_deployed': False,
            'limit': ('The conditional allocation experiment was not dispatched because its '
                      'preregistered transfer prerequisite failed.'),
        }
        write(result)
        return result
    states = []
    for seed, control, treatment in PAIRS:
        path = OUT_DIR / f'seed{seed}.json'
        if path.exists():
            states.append(json.loads(path.read_text()))
            continue
        if not all((ROOT / 'eval_out' / rid / 'OBSERVER_TERMINAL.json').exists()
                   for rid in (control, treatment)):
            states.append({'seed': seed, 'control_run_id': control,
                           'treatment_run_id': treatment, 'status': 'waiting_for_both_terminal'})
            continue
        try:
            result = compare(seed, control, treatment)
        except Exception as exc:
            states.append({'seed': seed, 'control_run_id': control,
                           'treatment_run_id': treatment, 'status': 'waiting_for_capture',
                           'last_error': f'{type(exc).__name__}: {exc}'})
            continue
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        states.append(result)
    mismatch = any(row.get('status') == 'paired_wire_mismatch' for row in states)
    complete = all(row.get('status') == 'shared_task_payloads_match' for row in states)
    result = {
        'schema': 'opencode-c15-task-allocation-wire-summary-v1',
        'status': ('wire_mismatch' if mismatch else
                   'both_pair_shared_task_payloads_match' if complete else
                   'waiting_for_allocation_runs'),
        'updated_unix': time.time(), 'pairs': states,
        'query_labels_deployed': False,
        'limit': ('Task-matched model-facing root-request identity only. Different admission '
                  'sets, batching, service exposure, later turns and outcomes are expected to differ.'),
    }
    write(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    while True:
        result = audit_once()
        print(json.dumps({'status': result['status'],
                          'updated_unix': result['updated_unix']}), flush=True)
        if result['status'] == 'wire_mismatch':
            raise SystemExit(2)
        if result['status'] in {
                'both_pair_shared_task_payloads_match', 'not_run_transfer_gate_failed'} or not args.wait:
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
