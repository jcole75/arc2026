#!/usr/bin/env python3
"""Read-only interim check of actual generic-DSL use in completed tasks.

The dashboard detail endpoint includes host-only query labels. This auditor
never serializes those fields or sends them to an inference process.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


ARM = 'generic_dsl_c15'
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'docs/experiments/opencode_generic_dsl_live_use_20260914.json'


def fetch_json(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def solver_imports_dsl(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name.split('.')[0] in {'dsl', 'arc_dsl_bridge'} for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in {'dsl', 'arc_dsl_bridge'}:
            return True
    return False


def inspect_detail(row: dict, detail: dict) -> dict:
    task_id = row['task_id']
    if detail.get('task_id') != task_id or detail.get('arm') != ARM:
        raise ValueError(f'dashboard task identity mismatch for {task_id}')
    source = detail.get('source') or ''
    prompts = detail.get('prompts') or []
    if not isinstance(prompts, list):
        prompts = [prompts]
    prompt_text = '\n'.join(str(value) for value in prompts)
    calls = []
    seen_call_ids = set()
    for stage in (detail.get('tool_trace') or []):
        for call in stage:
            call_id = call.get('call_id')
            if call_id and call_id in seen_call_ids:
                continue
            if call_id:
                seen_call_ids.add(call_id)
            calls.append(call)
    arguments = [json.dumps(call.get('arguments') or {}, sort_keys=True) for call in calls]
    quickstart_reads = sum('arc_dsl_quickstart.md' in value for value in arguments)
    dsl_source_reads = sum('dsl.py' in value or 'arc_dsl_bridge.py' in value for value in arguments)
    tool_imports = sum('import dsl' in value or 'from dsl import' in value
                       or 'import arc_dsl_bridge' in value or 'from arc_dsl_bridge import' in value
                       for value in arguments)
    return {
        'task_id': task_id, 'status': row.get('status'),
        'official_top1_hits': row.get('top1_hits'), 'official_top2_hits': row.get('top2_hits'),
        'query_count': row.get('query_count'), 'task_seconds': row.get('seconds'),
        'prompt_hint_present': 'Optional generic grid primitives are available in dsl.py' in prompt_text,
        'prompt_sha256': sha_text(prompt_text), 'source_sha256': sha_text(source),
        'tool_calls': len(calls), 'quickstart_argument_calls': quickstart_reads,
        'dsl_source_argument_calls': dsl_source_reads,
        'dsl_import_argument_calls': tool_imports,
        'solver_imports_dsl': solver_imports_dsl(source),
        'actual_dsl_use_observed': bool(tool_imports or solver_imports_dsl(source)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--api-base', default='http://127.0.0.1:8792')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    base = args.api_base.rstrip('/')
    data = fetch_json(base + '/api/qwen38-gh200-current')
    arm = next((item for item in data.get('arms') or [] if item.get('arm') == ARM), None)
    if arm is None:
        raise ValueError('generic-DSL arm is not on the dashboard')
    rows = []
    for row in arm.get('rows') or []:
        if not row.get('complete'):
            continue
        detail = fetch_json(base + '/api/qwen38-gh200-task?' + urlencode({'arm': ARM, 'task': row['task_id']}))
        rows.append(inspect_detail(row, detail))
    result = {
        'schema': 'opencode-generic-dsl-live-use-v1',
        'status': 'interim_read_only_usage_audit_not_a_causal_score_result',
        'run_id': arm.get('run_id'), 'arm': ARM, 'run_status': arm.get('status'),
        'phase': arm.get('phase'), 'charged_seconds': arm.get('elapsed_seconds'),
        'task_count': arm.get('task_count'), 'query_count': arm.get('query_count'),
        'complete_tasks': arm.get('complete_tasks'), 'official_top2_hits': arm.get('top2_hits'),
        'details_inspected': len(rows), 'tasks_with_actual_dsl_use': sum(x['actual_dsl_use_observed'] for x in rows),
        'rows': rows,
        'caveat': ('Counts model-facing tool arguments and saved solver imports for completed tasks only. '
                   'It does not audit full reasoning, unfinished trajectories, hidden labels, or a causal library effect.'),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f"{len(rows)} completed tasks inspected; {result['tasks_with_actual_dsl_use']} used DSL")


if __name__ == '__main__':
    main()
