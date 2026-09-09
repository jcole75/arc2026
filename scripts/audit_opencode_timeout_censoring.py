#!/usr/bin/env python3
"""Audit explicit stopping evidence without running models or rescoring labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
PATTERN = re.compile(r'time[d ]*out|deadline (?:reached|exhausted)|cutoff', re.I)
# Never interpret model-authored reasoning, prompts, tool output, or source as
# runtime control receipts. Traverse only known harness result containers.
CONTAINERS = {'model_result', 'segments', 'result', 'runtime_result', 'stages',
              'raw_records', 'airv_view_records', 'records', 'format_repair'}


def signals(obj, path=''):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f'{path}.{key}'
            if key in {'timed_out', 'timeout_reached', 'deadline_exhausted'} and value is True:
                found.append(here)
            elif key in {'error', 'worker_error', 'stderr', 'stop_reason', 'finish_reason'} and isinstance(value, str) and PATTERN.search(value):
                found.append(here + ': ' + value[-240:])
            elif key in CONTAINERS:
                found.extend(signals(value, here))
            elif path.endswith('.airv_view_records'):
                found.extend(signals(value, here))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(signals(value, f'{path}[{i}]'))
    return found


def stages(obj):
    if isinstance(obj, list):
        for value in obj:
            yield from stages(value)
    elif isinstance(obj, dict):
        if isinstance(obj.get('model_result'), dict):
            yield obj
        for key in ('raw_records', 'records', 'stages', 'format_repair'):
            yield from stages(obj.get(key))
        views = obj.get('airv_view_records')
        if isinstance(views, dict):
            for value in views.values():
                yield from stages(value)


def verified(row):
    return any(row.get(k) is True for k in ('training_ok_final', 'training_verified', 'training_ok'))


def valid_grid(value):
    return (isinstance(value, list) and bool(value) and
            all(isinstance(row, list) and bool(row) and len(row) == len(value[0])
                and all(type(cell) is int and 0 <= cell <= 9 for cell in row) for row in value))


def prediction(row):
    values = [row.get('attempt_1'), row.get('attempt_2'), row.get('pred')]
    if isinstance(row.get('candidates'), list):
        values.extend(row['candidates'])
    return any(valid_grid(value) for value in values)


def summarize(payload):
    records = payload.get('records', []) if isinstance(payload, dict) else payload
    metadata = payload.get('metadata', {}) if isinstance(payload, dict) else {}
    if not isinstance(records, list):
        raise ValueError('unsupported record schema')
    final = defaultdict(list)
    evidence_rows = defaultdict(list)
    for row in records:
        if isinstance(row, dict) and row.get('task_id'):
            final[str(row['task_id'])].append(row)
            evidence_rows[str(row['task_id'])].append(row)
    attempts = metadata.get('outer_airv_attempts') or []
    for attempt in attempts:
        if isinstance(attempt, dict) and attempt.get('task_id'):
            evidence_rows[str(attempt['task_id'])].append(attempt)
    panel = metadata.get('task_panel') or {}
    expected_ids = panel.get('task_ids') or [j.get('task_id') for j in
                    (metadata.get('resume_manifest') or {}).get('selected_jobs', []) if j.get('task_id')]
    expected = metadata.get('planned_task_count') or (len(set(expected_ids)) if expected_ids else None)
    task_details = []
    for task in sorted(set(evidence_rows) | set(expected_ids)):
        rows = evidence_rows.get(task, [])
        final_rows = final.get(task, [])
        evidence = sorted(set(e for row in rows for e in signals(row)))
        timeout_stages = set()
        token_stages = set()
        step_stages = set()
        for row in rows:
            for stage in stages(row):
                name = stage.get('name', 'unknown')
                if signals(stage):
                    timeout_stages.add(name)
                mr = stage.get('model_result') or {}
                if mr.get('finish_reason') in {'length', 'max_tokens'}:
                    token_stages.add(name)
                if mr.get('stop_reason') in {'step_cap', 'unmodified_step_cap'}:
                    step_stages.add(name)
        task_details.append({'task_id': task, 'final_record_available': bool(final_rows),
            'explicit_timeout': bool(evidence), 'timeout_stages': sorted(timeout_stages),
            'token_limit_stages': sorted(token_stages), 'step_limit_stages': sorted(step_stages),
            'training_verified': any(verified(r) for r in final_rows),
            'has_prediction': any(prediction(r) for r in final_rows),
            'seconds': final_rows[0].get('seconds') if final_rows else None,
            'evidence': evidence})
    details = task_details
    return {'tasks': len(final), 'records': len(records), 'planned_tasks': expected,
        'planned_queries': metadata.get('planned_query_count'),
        'missing_final_task_ids': sorted(set(expected_ids) - set(final)),
        'missing_final_record_count': max(0, expected - len(final)) if expected is not None else None,
        'attempts_observed': len(attempts),
        'attempt_timeout_count': sum(bool(signals(a)) for a in attempts),
        'active_workers_at_last_checkpoint': (metadata.get('outer_airv_completion') or {}).get('active_workers'),
        'explicit_scheduler_cutoff': metadata.get('progressive_cutoff_reached') is True,
        'final_metadata_written': metadata.get('finished_unix') is not None,
        'stage_budget_seconds': metadata.get('stage_timeout'),
        'concurrency': metadata.get('concurrency'),
        'task_details': details,
        'timed_out_tasks': sum(t['explicit_timeout'] for t in details),
        'timed_out_unverified_tasks': sum(t['explicit_timeout'] and not t['training_verified'] for t in details),
        'timed_out_without_prediction': sum(t['explicit_timeout'] and not t['has_prediction'] for t in details),
        'token_limited_tasks': sum(bool(t['token_limit_stages']) for t in details),
        'step_limited_tasks': sum(bool(t['step_limit_stages']) for t in details),
        'stage_counts': dict(Counter(s for t in details for s in t['timeout_stages']))}


def nearby_receipts(path, run):
    result = []
    for parent in list(path.parents)[:5]:
        for name in ('GENERATION_EXIT_CODE', 'RUNNER_EXIT_CODE', 'EXIT_CODE', 'CLOCK.json',
                     'EXECUTION_SETTINGS.json', 'SUPERSEDED_FOR_UNCAPPED_RERUN.json'):
            receipt = parent / name
            if not receipt.is_file():
                continue
            raw = receipt.read_bytes()
            if len(raw) > 100000:
                continue
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw.decode(errors='replace').strip()
            if isinstance(value, dict):
                keys = ('startup_inclusive_budget_seconds', 'startup_inclusive_elapsed_seconds',
                        'generation_exit_code', 'budget_seconds', 'policy', 'concurrency',
                        'reason', 'no_task_timeout', 'signal')
                value = {k: value[k] for k in keys if k in value}
            result.append({'path': str(receipt), 'sha256': hashlib.sha256(raw).hexdigest(), 'value': value})
        if parent.name == run:
            break
    return result


def paths():
    for base in (ARCHIVE, ROOT / 'eval_out'):
        for run in sorted(base.iterdir()):
            if not run.is_dir() or not any(d in run.name for d in ('20260907', '20260906')):
                continue
            if not any(s in run.name for s in ('opencode', 'grpo', 'distill', 'support_fold')):
                continue
            for current, dirs, files in os.walk(run):
                depth = len(Path(current).relative_to(run).parts)
                dirs[:] = [d for d in dirs if depth < 4 and d not in
                           {'scratch', 'http_capture', 'bundle', 'src', 'scripts', 'node_modules', '__pycache__'}
                           and not d.startswith('scratch_')]
                for name in files:
                    if name.endswith('.json') and 'records' in name and 'audit' not in name.lower():
                        yield run.name, Path(current) / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/experiments/opencode_timeout_censoring_audit_20260908.json')
    args = parser.parse_args()
    reports, seen, failures = [], {}, []
    for run, path in paths():
        try:
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha in seen:
                seen[sha]['duplicate_paths'].append(str(path))
                continue
            data = summarize(json.loads(raw))
            # Keep zero-record runs when their attempt or planned-task receipt
            # exists: those are precisely the cases the earlier audit omitted.
            if not (data['tasks'] or data['attempts_observed'] or data['planned_tasks']):
                continue
            evidence_path = path
            if '_uncapped_' in run:
                if not Path('/media/jcole75/8T').is_mount():
                    raise OSError('8T required for immutable live-run audit snapshots')
                snapshot_dir = ARCHIVE / 'opencode-timeout-audit-20260908' / run
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                evidence_path = snapshot_dir / (sha + '.records.json')
                if not evidence_path.exists():
                    evidence_path.write_bytes(raw)
            result = {'run': run, 'path': str(evidence_path), 'original_path': str(path), 'sha256': sha,
                      'duplicate_paths': [], **data, 'receipts': nearby_receipts(path, run)}
            reports.append(result)
            seen[sha] = result
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            failures.append({'path': str(path), 'error': str(exc)})
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).isoformat(),
        'version': 2,
        'method': 'Explicit stage/error receipts plus outer AIRV raw attempts, planned task coverage, and adjacent exit/budget receipts. Deduplicate tasks across query rows; exact duplicate files by SHA256. No elapsed-time threshold inference.',
        'scope': 'Available Sept6-7 record artifacts up to four levels, excluding scratch and HTTP captures; current uncapped runs are snapshots, not final outcomes.',
        'limitations': ['A published AIRV record may represent only verified candidates; missing final rows do not mean the task was never attempted.',
            'Active workers at the last checkpoint are a snapshot, not alone proof of interruption. Read exit receipts and per-run audit addenda.',
            'A timed-out stage can recover; final correct predictions remain valid.',
            'Token length and step-cap exits are separate from wall-clock timeouts.',
            'Successful fixed-budget scores remain legitimate; do not interpret them as uncapped ceilings.',
            'Unavailable Vast outputs, deeper archives, and Sept5 references require targeted follow-up; see historical addendum.'],
        'artifacts': reports, 'read_errors': failures}, indent=2) + '\n')
    lines = ['# OpenCode timeout audit — 2026-09-08', '',
        'Version 2 includes failed AIRV attempts, planned task counts, empty-result runs, and outer-cutoff receipts. The earlier Sept7 scan examined final rows only and therefore undercounted failures in AIRV runs. Counts identify stopping evidence, not hypothetical extra solves.', '',
        '| Run / relative artifact | Final task rows / planned | Tasks with timeout evidence | Timeout, no prediction | Token-limit tasks | Pending workers at last checkpoint |',
        '|---|---:|---:|---:|---:|---:|']
    for r in reports:
        path = str(r['path']).split(r['run'] + '/', 1)[-1]
        expected = r['planned_tasks'] if r['planned_tasks'] is not None else '?'
        active = r['active_workers_at_last_checkpoint'] if r['active_workers_at_last_checkpoint'] is not None else '—'
        lines.append(f"| {r['run']} / {path} | {r['tasks']} / {expected} | {r['timed_out_tasks']} | {r['timed_out_without_prediction']} | {r['token_limited_tasks']} | {active} |")
    lines += ['', 'Read the JSON for source hashes, explicit per-task evidence, budget/exit receipts, and missing IDs. No inference is made from similar elapsed seconds alone. Pending workers are from the last saved checkpoint; terminal receipts are needed before calling these interrupted. Valid budgeted scores are preserved. Uncapped quality, causal model rankings, and speed claims require matched controls and complete timing.', '',
        'The old full120 RLM run was intentionally superseded. The new uncapped runs are interim snapshots. This audit does not feed held-out labels to workers.']
    out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'artifacts': len(reports), 'with_explicit_timeout': sum(bool(r['timed_out_tasks']) for r in reports),
                      'with_missing_final_records': sum(bool(r['missing_final_record_count']) for r in reports),
                      'read_errors': len(failures), 'output': str(out)}))


if __name__ == '__main__':
    main()
