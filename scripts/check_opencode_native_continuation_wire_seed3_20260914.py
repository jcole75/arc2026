#!/usr/bin/env python3
"""Verify the actual forwarded continuation for the selected seed-3 case."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1'
TASK_ID = '136b0064'
RUNS = Path('/media/jcole75/8T/arc2026-runs')
COVERAGE = ROOT / 'docs/experiments/opencode_challenge_seed3_trace_a_20260914.coverage.json'
OUTPUT = ROOT / 'docs/experiments/opencode_seed3_native_continuation_wire_20260914.json'


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    plan_path = RUNS / f'{RUN_ID}_prepared/bundle/PLAN.json'
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    if plan.get('run_id') != RUN_ID or plan['arms'][0].get('native_compaction_continue') is not False:
        raise ValueError('seed-3 continuation plan identity changed')
    coverage_raw = COVERAGE.read_bytes()
    coverage = json.loads(coverage_raw)
    row = next((row for row in coverage['rows'] if row['task_id'] == TASK_ID), None)
    if row is None or row['http']['session_id'] != 'ses_f60480afbffeU8dZelw0g8dhPd':
        raise ValueError('selected case/session changed')
    sequences = row['http']['request_sequences']
    base = RUNS / f'{RUN_ID}_capture_archive/http_capture'
    observed = []
    for number in sequences:
        request = base / f'{number:06d}_post_2e3b96fc12/request.body'
        raw = request.read_bytes()
        payload = json.loads(raw)
        messages = payload.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError(f'forwarded request lacks messages: {number}')
        last = messages[-1]
        content = last.get('content')
        if not isinstance(content, str):
            content = ''
        observed.append({
            'sequence': number,
            'request_path': str(request),
            'request_sha256': sha(raw),
            'message_count': len(messages),
            'last_role': last.get('role'),
            'last_content_sha256': sha(content.encode()),
            'last_user_is_default_continuation': (
                last.get('role') == 'user' and content == DEFAULT_CONTINUE
            ),
            'last_user_is_arc_replacement': (
                last.get('role') == 'user' and content == ARC_CONTINUE
            ),
        })
    defaults = [x['sequence'] for x in observed if x['last_user_is_default_continuation']]
    replacements = [x['sequence'] for x in observed if x['last_user_is_arc_replacement']]
    if defaults != [410, 425] or replacements:
        raise ValueError(f'actual forwarded continuation changed: {defaults}, {replacements}')
    OUTPUT.write_text(json.dumps({
        'schema': 'opencode-native-continuation-wire-check-v1',
        'status': 'selected_case_default_forwarded_plugin_off',
        'run_id': RUN_ID,
        'task_id': TASK_ID,
        'session_id': row['http']['session_id'],
        'plan_sha256': sha(plan_raw),
        'coverage_sha256': sha(coverage_raw),
        'native_compaction_continue_plan_flag': False,
        'default_continuation_sha256': sha(DEFAULT_CONTINUE.encode()),
        'arc_replacement_sha256': sha(ARC_CONTINUE.encode()),
        'current_default_forwarded_sequences': defaults,
        'current_arc_replacement_forwarded_sequences': replacements,
        'requests': observed,
        'limits': ('Only the selected task/session and its 11 recorded requests were checked. '
                   'The default text reaching the model does not establish that replacing it '
                   'would increase official score or reduce charged time.'),
    }, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
