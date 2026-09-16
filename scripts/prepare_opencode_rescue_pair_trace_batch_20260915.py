#!/usr/bin/env python3
"""Build the preregistered score-blind rescue trace batch after both arms seal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
OFF_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1'
ON_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
PREREG = ROOT / 'docs/experiments/opencode_rescue_pair_pro_trace_selection_preregistration_20260915.json'
OUT = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_source_batch'
TRACE_KEYS = (
    'prompt', 'settings', 'solver_source_initial', 'solver_source_final',
    'host_execution_feedback', 'stages', 'usage', 'tool_trace', 'workspace',
    'source_written', 'training_ok_final', 'training_verified',
    'no_write_rescue_ran', 'no_write_rescue_session_reused',
    'no_write_rescue_source_sha256', 'no_write_rescue_thinking_override',
    'no_write_rescue_training_ok_immediate',
)
IMPLEMENTATION = (
    'scripts/eval_opencode_precommit_reconcile_arc2.py',
    'scripts/run_nvarc_opencode_fallback.py',
    'scripts/run_rlm_vision_pair.py',
    'scripts/run_opencode_fixed_run_budget.py',
    'src/modules/opencode_arc_efficiency.py',
)


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_records(run_id: str) -> tuple[dict[str, dict], dict[str, int], str]:
    path = ROOT / 'eval_out' / run_id / 'text/pilot/records.json'
    payload = read(path)
    grouped: dict[str, list[dict]] = {}
    for row in payload.get('records') or []:
        grouped.setdefault(str(row['task_id']), []).append(row)
    first: dict[str, dict] = {}
    counts: dict[str, int] = {}
    for task_id, rows in grouped.items():
        base = rows[0]
        for other in rows[1:]:
            if any(other.get(key) != base.get(key) for key in TRACE_KEYS):
                raise ValueError(f'{run_id}/{task_id}: query-row trace differs')
        first[task_id] = base
        counts[task_id] = len(rows)
    return first, counts, sha(path)


def rescued(row: dict) -> bool:
    return row.get('no_write_rescue_ran') is True


def mutated(row: dict) -> bool:
    initial = str(row.get('solver_source_initial') or '')
    final = str(row.get('solver_source_final') or '')
    return bool(final and final != initial)


def choose_targeted(rows: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    used: set[str] = set()
    selected: list[dict] = []
    gaps: list[dict] = []

    def take(rule: str, eligible: list[tuple[str, dict]]) -> None:
        ordered = [(task_id, row) for task_id, row in eligible if task_id not in used]
        if not ordered:
            gaps.append({'rule': rule, 'reason': 'no outcome-blind eligible unused returned task'})
            return
        task_id, _ = ordered[0]
        used.add(task_id)
        selected.append({'task_id': task_id, 'selection': rule})

    rescue_rows = [(task_id, row) for task_id, row in rows.items() if rescued(row)]
    take('ON rescued task with greatest recorded task seconds',
         sorted(rescue_rows, key=lambda item: (-float(item[1].get('seconds') or 0), item[0])))
    take('ON rescued task with smallest recorded task seconds',
         sorted(rescue_rows, key=lambda item: (float(item[1].get('seconds') or 0), item[0])))
    take('ON rescued task with source mutation but no training pass',
         sorted(((task_id, row) for task_id, row in rescue_rows
                 if mutated(row) and row.get('training_ok_final') is not True), key=lambda item: item[0]))
    take('ON rescued task with training pass',
         sorted(((task_id, row) for task_id, row in rescue_rows
                 if row.get('training_ok_final') is True), key=lambda item: item[0]))
    return selected, gaps


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    prereg = read(PREREG)
    if prereg.get('pair_run_ids') != [OFF_ID, ON_ID]:
        raise ValueError('preregistered pair identity changed')
    for run_id in (OFF_ID, ON_ID):
        run = ROOT / 'eval_out' / run_id
        if not (run / 'TERMINAL').is_file() or not (run / 'OBSERVER_TERMINAL.json').is_file():
            raise RuntimeError(f'{run_id} is not terminal and fully observed')
    off_rows, off_counts, off_records_sha = group_records(OFF_ID)
    on_rows, on_counts, on_records_sha = group_records(ON_ID)
    targeted, gaps = choose_targeted(on_rows)
    selected = list(targeted)
    for task_id in prereg['random_task_ids']:
        if task_id in on_rows:
            selected.append({'task_id': task_id, 'selection': 'outcome-independent hash draw'})
        else:
            gaps.append({'rule': 'outcome-independent hash draw', 'task_id': task_id,
                         'reason': 'ON task was censored or its record is missing; no substitution'})

    OUT.mkdir(parents=True)
    cases = []
    for index, item in enumerate(selected):
        task_id = item['task_id']
        row = on_rows[task_id]
        payload = {key: row.get(key) for key in TRACE_KEYS}
        payload.update({
            'run_id': ON_ID,
            'task_id': task_id,
            'duplicate_query_rows': on_counts[task_id],
            'selection': item['selection'],
            'score_files_read': False,
            'query_labels_read': False,
            'excluded_record_fields': [
                'attempt_1', 'attempt_2', 'pred', 'precommit_answer',
                'committed_candidate', 'code_candidate_final', 'code_candidates_initial',
            ],
            'evidence_gaps': [
                'Persisted record chronology is included; raw HTTP chunk boundaries and live queue telemetry are not.',
                'The packet does not establish counterfactual score under earlier slot release.',
            ],
        })
        path = OUT / f'case_{chr(65 + index)}_{task_id}.json'
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
        cases.append({'case': chr(65 + index), **item, 'path': str(path.relative_to(ROOT)),
                      'sha256': sha(path), 'bytes': path.stat().st_size})

    # Add the matched OFF chronology for selected task IDs as compact linkage,
    # without expanding the semantic case count or reading any score file.
    matched_off = {}
    for item in selected:
        task_id = item['task_id']
        if task_id not in off_rows:
            matched_off[task_id] = {'status': 'censored_or_missing', 'query_rows': 0}
            continue
        row = off_rows[task_id]
        matched_off[task_id] = {
            'status': 'returned',
            'query_rows': off_counts[task_id],
            'seconds': row.get('seconds'),
            'source_written': row.get('source_written'),
            'training_ok_final': row.get('training_ok_final'),
            'stage_names': [stage.get('name') for stage in row.get('stages') or []],
            'stage_seconds': [stage.get('seconds') for stage in row.get('stages') or []],
        }
    off_path = OUT / 'matched_off_stage_linkage.json'
    off_path.write_text(json.dumps(matched_off, indent=2, sort_keys=True) + '\n')

    source_bundle = RUNS / f'{ON_ID}_prepared/bundle'
    sources = []
    for name in IMPLEMENTATION:
        path = source_bundle / name
        sources.append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size})
    system_prompt = ROOT / 'eval_out' / ON_ID / 'SYSTEM_PROMPT.json'
    manifest = {
        'schema': 'opencode-rescue-pair-source-batch-v1',
        'preregistration_path': str(PREREG.relative_to(ROOT)),
        'preregistration_sha256': sha(PREREG),
        'run_ids': [OFF_ID, ON_ID],
        'off_records_sha256': off_records_sha,
        'on_records_sha256': on_records_sha,
        'selected_cases': cases,
        'selection_gaps': gaps,
        'matched_off_stage_linkage_path': str(off_path.relative_to(ROOT)),
        'matched_off_stage_linkage_sha256': sha(off_path),
        'system_prompt_path': str(system_prompt.relative_to(ROOT)),
        'system_prompt_sha256': sha(system_prompt),
        'implementation_sources': sources,
        'score_files_read': False,
        'query_labels_read': False,
        'review_status': 'prepared_not_yet_semantically_reviewed',
        'scope_limit': ('The six-case target can contain fewer cases when a preregistered category or '
                        'random task lacks a returned ON trace. No score-based substitution is allowed.'),
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'directory': str(OUT), 'cases': len(cases), 'gaps': gaps}, indent=2))


if __name__ == '__main__':
    main()
