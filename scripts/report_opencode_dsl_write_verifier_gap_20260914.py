#!/usr/bin/env python3
"""Join corrected local DSL solver-write and model-facing verifier timelines."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / 'docs/experiments/opencode_generic_dsl_events_a_20260914.coverage.json',
    ROOT / 'docs/experiments/opencode_generic_dsl_events_b_structural_interim_20260914.json',
)
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_write_verifier_gap_20260914.json'
HOST_RECORDS = ROOT / 'eval_out/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1/text/pilot/records.json'
FROZEN_EVALUATOR = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_prepared/bundle/scripts/eval_opencode_precommit_reconcile_arc2.py')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(row: dict) -> dict:
    return {key: row.get(key) for key in ('file', 'line', 'timestamp', 'tool', 'status',
                                           'call_id', 'input_sha256', 'output_sha256', 'verifier')}


def main() -> None:
    receipts = [json.loads(path.read_text()) for path in SOURCES]
    rows = [row for receipt in receipts for row in receipt['rows']]
    if len(rows) != 26 or len({row['task_id'] for row in rows}) != 26:
        raise ValueError('expected 26 disjoint copied task trajectories')
    stub_hashes = {row['solver']['sha256'] for row in rows if row['solver']['stub_not_implemented']}
    if len(stub_hashes) != 1:
        raise ValueError('could not establish one archived unchanged solver stub')
    stub_sha256 = next(iter(stub_hashes))
    records = json.loads(HOST_RECORDS.read_text())['records']
    completed = {}
    for record in records:
        completed.setdefault(record['task_id'], record)
    task_rows = []
    for row in rows:
        evidence = row['evidence_rows']
        writes = sorted(evidence['solver_writes'], key=lambda item: item['timestamp'])
        tests = sorted(evidence['tests'], key=lambda item: item['timestamp'])
        last_write = writes[-1] if writes else None
        later_tests = [item for item in tests if last_write and item['timestamp'] > last_write['timestamp']]
        host = completed.get(row['task_id'])
        host_journal = [item for stage in (host or {}).get('stages', [])
                        for item in (stage.get('model_result') or {}).get('training_snapshot_journal') or []]
        failed_nonstub = [item for item in host_journal if item.get('passed') is False
                          and item.get('solver_sha256') != stub_sha256]
        escrows = [stage for stage in (host or {}).get('stages', [])
                   if isinstance((stage.get('model_result') or {}).get('verified_solver_escrow'), dict)]
        final_escrow = (escrows[-1]['model_result']['verified_solver_escrow'] if escrows else None)
        final_hash = row['solver']['sha256']
        task_rows.append({
            'task_id': row['task_id'],
            'event_file_occurrences': row['event_file_occurrences'],
            'evidence_status': row['event_coverage']['evidence_status'],
            'solver_write_count': len(writes),
            'tests_execution_count': len(tests),
            'tests_after_last_solver_write': len(later_tests),
            'last_solver_write': ref(last_write) if last_write else None,
            'post_final_write_verifiers': [ref(item) for item in later_tests],
            'host_record_complete': host is not None,
            'host_training_snapshot_count': len(host_journal),
            'host_training_snapshot_passes': sum(item.get('passed') is True for item in host_journal),
            'host_failed_nonstub_snapshot_events': len(failed_nonstub),
            'host_unique_failed_nonstub_sources': len({item.get('solver_sha256') for item in failed_nonstub}),
            'host_training_ok_final': host.get('training_ok_final') if host else None,
            'final_solver_sha256': final_hash,
            'host_escrow_sha256': final_escrow.get('sha256') if final_escrow else None,
            'host_escrow_matches_final_solver': (
                final_escrow.get('sha256') == final_hash if final_escrow else None
            ),
        })
    written = [row for row in task_rows if row['solver_write_count']]
    without_post = [row for row in written if not row['tests_after_last_solver_write']]
    with_post = [row for row in written if row['tests_after_last_solver_write']]
    result = {
        'schema': 'opencode-generic-dsl-write-verifier-gap-v1',
        'scope': '26 locally copied stage-event task trees, not complete HTTP capture or hidden-test scoring',
        'source_receipts': [{'path': str(path.relative_to(ROOT)), 'sha256': sha(path)} for path in SOURCES],
        'aggregate': {
            'task_trajectories': len(task_rows),
            'tasks_with_solver_write': len(written),
            'tasks_without_solver_write': len(task_rows) - len(written),
            'tasks_with_no_model_facing_test_after_final_solver_write': len(without_post),
            'tasks_with_test_after_final_solver_write': len(with_post),
            'captured_solver_writes': sum(row['solver_write_count'] for row in task_rows),
            'captured_tests_executions': sum(row['tests_execution_count'] for row in task_rows),
            'captured_training_pass_results': sum(receipt['aggregate']['training_pass_results'] for receipt in receipts),
            'host_completed_tasks': sum(row['host_record_complete'] for row in task_rows),
            'host_completed_with_matching_training_verified_escrow': sum(
                row['host_record_complete'] and row['host_training_ok_final'] is True
                and row['host_escrow_matches_final_solver'] is True for row in task_rows
            ),
            'host_failed_nonstub_snapshot_events_on_completed_tasks': sum(
                row['host_failed_nonstub_snapshot_events'] for row in task_rows
            ),
            'host_unique_failed_nonstub_sources_on_completed_tasks': sum(
                row['host_unique_failed_nonstub_sources'] for row in task_rows
            ),
        },
        'rows': task_rows,
        'limits': [
            'A missing model-facing test is not a missing host verifier; completed host records have separate snapshot journals and escrows.',
            'This only sees saved event files. Three unclosed tails and four unadmitted tasks remain explicit gaps.',
            'Native write/edit destinations use filePath; bash-side source mutations remain heuristic.',
            'The model may reason usefully after a write. Automatic early stop has not been validated.',
            'No query labels or test outputs are used in this receipt.',
        ],
        'source_host_records_sha256': sha(HOST_RECORDS),
        'source_frozen_evaluator_sha256': sha(FROZEN_EVALUATOR),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
