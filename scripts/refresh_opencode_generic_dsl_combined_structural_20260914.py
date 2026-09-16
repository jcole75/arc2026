#!/usr/bin/env python3
"""Rebuild the two-group DSL event inventory from corrected source receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
SOURCES = (
    ROOT / 'docs/experiments/opencode_generic_dsl_events_a_20260914.coverage.json',
    ROOT / 'docs/experiments/opencode_generic_dsl_events_b_structural_interim_20260914.json',
)
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_events_combined_structural_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    a, b = (json.loads(path.read_text()) for path in SOURCES)
    ids_a, ids_b = set(a['task_ids']), set(b['task_ids'])
    if ids_a & ids_b or len(ids_a) != 13 or len(ids_b) != 13:
        raise ValueError('audit groups are not disjoint 13-task halves')
    archive = ARCHIVE / f'{RUN_ID}_trace_archive/scratch'
    scratch_ids = {path.name.removeprefix('scratch_') for path in archive.glob('scratch_*') if path.is_dir()}
    if ids_a | ids_b != scratch_ids:
        raise ValueError('audited IDs do not cover every copied scratch tree')
    panel = ARCHIVE / f'{RUN_ID}_prepared/bundle/challenges.json'
    panel_ids = set(json.loads(panel.read_text()))
    if not scratch_ids <= panel_ids or len(panel_ids) != 30:
        raise ValueError('scratch IDs do not match the frozen public30 panel')
    rows = a['rows'] + b['rows']
    if {row['task_id'] for row in rows} != scratch_ids:
        raise ValueError('receipt task IDs do not match archive')
    files = [file for row in rows for file in row['file_inventory']]
    completed = {row['task_id'] for row in (json.loads(
        (ROOT / 'eval_out' / RUN_ID / 'text/pilot/records.json').read_text()
    )['records'])}
    if not completed <= scratch_ids:
        raise ValueError('completed record without archived scratch')
    result = {
        'schema': 'opencode-generic-dsl-combined-structural-coverage-v1',
        'scope': ('Complete structural scan of locally copied stage event files only; '
                  'semantic review of all unique long payloads and full root/helper HTTP capture remain open.'),
        'run_id': RUN_ID,
        'source_panel_sha256': sha(panel),
        'source_receipts': [
            {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)} for path in SOURCES
        ],
        'event_file_occurrences': len(files),
        'global_unique_file_hashes': len({file['sha256'] for file in files}),
        'empty_event_file_occurrences': sum(file['bytes'] == 0 for file in files),
        'tool_calls_after_exact_callid_dedup_within_task': sum(
            row['event_coverage']['tool_calls_after_exact_callid_dedup'] for row in rows
        ),
        'parse_errors': sum(row['event_coverage']['json_parse_errors'] for row in rows),
        'dsl_import_reference_calls': sum(row['mechanism_counts']['dsl_import_reference_calls'] for row in rows),
        'scratch_task_ids': sorted(scratch_ids),
        'no_scratch_task_ids': sorted(panel_ids - scratch_ids),
        'completed_scratch_task_ids': sorted(completed),
        'unfinished_scratch_task_ids': sorted(scratch_ids - completed),
        'classification_note': ('Native write/edit calls count as solver mutations only when their '
                                'filePath targets solver.py; exploratory files remain file writes.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
