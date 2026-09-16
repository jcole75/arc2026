#!/usr/bin/env python3
"""Freeze six score-blind control traces for the later paired Pro review."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
RECORDS = ROOT / 'eval_out' / RUN_ID / 'text/pilot/records.json'
SELECTION = ROOT / 'docs/experiments/opencode_inline_feedback_trace_review_selection_20260914.json'
FIRST_REQUEST = Path('/tmp/opencode_inline_control_first_request_20260914.body')
BUNDLE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_prepared/bundle'
OUT = ROOT / 'docs/experiments/pro_reviews/20260914_inline_feedback_source_batch'
IMPLEMENTATION = [
    'src/modules/opencode_arc_runner.py',
    'scripts/eval_opencode_precommit_reconcile_arc2.py',
    'scripts/opencode_inline_training_verifier.py',
    'scripts/run_nvarc_opencode_fallback.py',
    'scripts/run_rlm_vision_pair.py',
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    selection = json.loads(SELECTION.read_text())
    if selection['control_records_sha256'] != sha(RECORDS):
        raise ValueError('control records changed after selection')
    records = json.loads(RECORDS.read_text())['records']
    by_task = {}
    for row in records:
        by_task.setdefault(row['task_id'], []).append(row)
    first_raw = FIRST_REQUEST.read_bytes()
    first = json.loads(first_raw)
    if ([message.get('role') for message in first.get('messages', [])] != ['system', 'user']
            or len(first.get('tools') or []) != 9):
        raise ValueError('unexpected initial model request')
    OUT.mkdir(parents=True)
    model_contract = {k: value for k, value in first.items() if k != 'messages'}
    model_contract['messages'] = [first['messages'][0]]
    contract_path = OUT / 'actual_initial_system_and_tools.json'
    contract_path.write_text(json.dumps(model_contract, ensure_ascii=False, indent=2) + '\n')
    cases = []
    for index, selected in enumerate(selection['targeted'] + selection['drawn']):
        task_id = selected['task_id']
        rows = by_task[task_id]
        first_row = rows[0]
        keys = ('prompt', 'settings', 'solver_source_initial', 'solver_source_final',
                'host_execution_feedback', 'stages')
        for other in rows[1:]:
            if any(other.get(key) != first_row.get(key) for key in keys):
                raise ValueError(f'duplicate query row differs in source trace: {task_id}')
        trace = {key: first_row.get(key) for key in keys}
        trace.update({
            'task_id': task_id,
            'control_run_id': RUN_ID,
            'duplicate_query_rows': len(rows),
            'source_first': 'No host score, hidden/query output, or result narrative included.',
            'trace_limit': 'Persisted stage content/reasoning/tool trace; raw HTTP and SQLite chronology remain to be joined after both arms seal.',
        })
        path = OUT / f'case_{chr(65 + index)}_{task_id}.json'
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + '\n')
        cases.append({'case': chr(65 + index), 'task_id': task_id,
                      'selection': 'targeted' if index < 4 else 'hash_drawn',
                      'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)})
    sources = []
    for name in IMPLEMENTATION:
        path = BUNDLE / name
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size})
    manifest = {
        'schema': 'opencode-inline-feedback-source-batch-v1',
        'control_run_id': RUN_ID,
        'selection_sha256': sha(SELECTION),
        'control_records_sha256': sha(RECORDS),
        'actual_first_request_sha256': hashlib.sha256(first_raw).hexdigest(),
        'model_contract_path': str(contract_path),
        'model_contract_sha256': sha(contract_path),
        'cases': cases,
        'implementation_sources': sources,
        'score_files_read': False,
        'query_labels_read': False,
        'review_status': 'prepared_not_yet_semantically_reviewed',
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'directory': str(OUT), 'cases': len(cases),
                      'case_bytes': sum(case['bytes'] for case in cases)}))


if __name__ == '__main__':
    main()
