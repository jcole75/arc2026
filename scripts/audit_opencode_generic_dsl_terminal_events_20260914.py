#!/usr/bin/env python3
"""Inventory terminal DSL event logs and check primitive use on censored tasks.

This structural scan is not the required full sequential model-trace audit.
It never reads query labels or serializes board content.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
ARCHIVE = (Path('/media/jcole75/8T/arc2026-runs')
           / f'{RUN_ID}_trace_archive/scratch')
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_terminal_events_use_20260914.json'
STAGES = ('solver.events.jsonl', 'no_write_rescue.events.jsonl',
          'first_candidate_thinking_repair.events.jsonl')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def solver_imports_dsl(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        (isinstance(node, ast.Import) and any(
            alias.name.split('.')[0] in {'dsl', 'arc_dsl_bridge'} for alias in node.names))
        or (isinstance(node, ast.ImportFrom) and
            (node.module or '').split('.')[0] in {'dsl', 'arc_dsl_bridge'})
        for node in ast.walk(tree)
    )


def inspect_events(path: Path) -> dict:
    raw = path.read_bytes()
    seen: set[str] = set()
    calls = quickstart = dsl_source = imports = 0
    parse_errors = 0
    for line in raw.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            parse_errors += 1
            continue
        part = event.get('part', event) if isinstance(event, dict) else {}
        if not isinstance(part, dict) or part.get('type') != 'tool':
            continue
        state = part.get('state') or {}
        if not isinstance(state, dict) or state.get('status') not in ('completed', 'error'):
            continue
        identity = str(part.get('callID') or part.get('id') or '')
        if identity and identity in seen:
            continue
        if identity:
            seen.add(identity)
        arguments = state.get('input') or {}
        text = json.dumps(arguments, sort_keys=True) if isinstance(arguments, dict) else ''
        calls += 1
        quickstart += 'arc_dsl_quickstart.md' in text
        dsl_source += 'dsl.py' in text or 'arc_dsl_bridge.py' in text
        imports += any(fragment in text for fragment in (
            'import dsl', 'from dsl import', 'import arc_dsl_bridge',
            'from arc_dsl_bridge import', '__import__("dsl")', "__import__('dsl')",
        ))
    return {
        'bytes': len(raw), 'sha256': sha(raw), 'completed_or_error_tool_calls': calls,
        'quickstart_argument_calls': quickstart, 'dsl_source_argument_calls': dsl_source,
        'dsl_import_argument_calls': imports, 'json_parse_errors': parse_errors,
    }


def main() -> None:
    run = ROOT / 'eval_out' / RUN_ID
    if not (run / 'TERMINAL').is_file():
        raise RuntimeError('source run not terminal')
    budget = json.loads((run / 'BUDGET_RESULT.json').read_text())
    if budget.get('status') != 'budget_censored':
        raise ValueError('source run status changed')
    if not ARCHIVE.is_dir():
        raise FileNotFoundError(ARCHIVE)
    score = json.loads((run / 'HOST_SCORE.json').read_text())
    complete = {row['task_id']: bool(row['complete']) for row in score['task_rows']}
    rows = []
    for scratch in sorted(ARCHIVE.glob('scratch_*')):
        if not scratch.is_dir():
            continue
        task_id = scratch.name.removeprefix('scratch_')
        if task_id not in complete:
            raise ValueError(f'scratch task outside frozen panel: {task_id}')
        sandbox = scratch / '.sandbox'
        stages = {name: inspect_events(sandbox / name)
                  for name in STAGES if (sandbox / name).is_file()}
        alias = sandbox / 'opencode.events.jsonl'
        alias_info = inspect_events(alias) if alias.is_file() else None
        solver = scratch / 'solver.py'
        source = solver.read_text() if solver.is_file() else ''
        rows.append({
            'task_id': task_id, 'complete': complete[task_id],
            'stages': stages, 'opencode_event_alias': alias_info,
            'solver_source_sha256': sha(source.encode()) if solver.is_file() else None,
            'solver_imports_dsl': solver_imports_dsl(source),
            'any_dsl_import_argument': any(x['dsl_import_argument_calls'] for x in stages.values()),
            'quickstart_argument_calls': sum(x['quickstart_argument_calls'] for x in stages.values()),
        })
    # The 27th source directory is .arc-host-fixtures, not a task scratch.
    if len(rows) != 26:
        raise ValueError(f'expected 26 archived task scratches, got {len(rows)}')
    result = {
        'schema': 'opencode-generic-dsl-terminal-event-structure-v1',
        'run_id': RUN_ID, 'status': 'read_only_structural_scan_not_full_trace_audit',
        'archive': str(ARCHIVE), 'task_count': len(complete),
        'scratch_tasks': len(rows), 'non_task_fixture_directories': 1,
        'completed_scratch_tasks': sum(x['complete'] for x in rows),
        'unfinished_scratch_tasks': sum(not x['complete'] for x in rows),
        'scratch_tasks_with_dsl_import_attempt': sum(x['any_dsl_import_argument'] for x in rows),
        'scratch_tasks_with_solver_dsl_import': sum(x['solver_imports_dsl'] for x in rows),
        'quickstart_argument_calls': sum(x['quickstart_argument_calls'] for x in rows),
        'dsl_source_argument_calls': sum(
            value['dsl_source_argument_calls'] for row in rows for value in row['stages'].values()),
        'stage_event_counts': {name: sum(name in row['stages'] for row in rows) for name in STAGES},
        'rows': rows,
        'caveat': ('Counts only saved tool arguments and final solver imports. It does not '
                   'read all reasoning/outputs, establish whether attempted calls succeeded, '
                   'or infer that missing task work was impossible.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
