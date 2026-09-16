#!/usr/bin/env python3
"""Report completed OpenCode step counters from the sealed feedback pair.

Records repeat a task-group trajectory for each test row, so deduplicate by
task ID. This deliberately excludes unfinished groups and interrupted turns.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    role: f'opencode_rlm27_ctx65k_n30_c15_inline_feedback_{role}_20260914_v1'
    for role in ('control', 'treatment')
}
FIELDS = ('input_tokens', 'output_tokens', 'reasoning_tokens', 'steps')
OUTPUT = ROOT / 'docs/experiments/opencode_inline_feedback_completed_step_usage_terminal_20260914.json'


def summarize(run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    budget = json.loads((run / 'BUDGET_RESULT.json').read_text())
    if budget.get('run_id') != run_id or not budget.get('terminal_marker_observed'):
        raise ValueError(f'run not sealed: {run_id}')
    path = run / 'text/pilot/records.json'
    raw = path.read_bytes()
    records = json.loads(raw)['records']
    by_task: dict[str, dict] = {}
    for record in records:
        usage = dict.fromkeys(FIELDS, 0)
        stages = record.get('stages') or []
        used = 0
        for stage in stages:
            model = stage.get('model_result') or {}
            current = model.get('usage') or {}
            if not current:
                continue
            if model.get('usage_accounting', {}).get('scope') != 'completed_steps_only':
                raise ValueError('unexpected accounting scope')
            if int(current.get('total_tokens') or 0) != (
                    int(current.get('input_tokens') or 0) + int(current.get('output_tokens') or 0)):
                raise ValueError('inconsistent total_tokens')
            for field in FIELDS:
                usage[field] += int(current.get(field) or 0)
            used += 1
        usage.update(stage_count=len(stages), stages_with_usage=used)
        task_id = record['task_id']
        if task_id in by_task and by_task[task_id] != usage:
            raise ValueError(f'duplicate test row differs: {task_id}')
        by_task[task_id] = usage
    return {
        'run_id': run_id,
        'records_sha256': hashlib.sha256(raw).hexdigest(),
        'returned_task_groups': len(by_task),
        'record_rows': len(records),
        'totals': {field: sum(row[field] for row in by_task.values()) for field in FIELDS},
        'by_task': by_task,
    }


def main() -> None:
    arms = {role: summarize(run_id) for role, run_id in RUNS.items()}
    result = {
        'schema': 'opencode-inline-feedback-completed-step-usage-v1',
        'arms': arms,
        'scope': 'OpenCode step_finish counters in returned task groups only',
        'limitations': (
            'Not provider invoice totals: unfinished task groups and interrupted turns are excluded. '
            'Reasoning tokens were not separately reported. Input token counters include repeated '
            'context and must not be interpreted as unique prompt text.'
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)
    for role, arm in arms.items():
        print(role, arm['returned_task_groups'], arm['totals'])


if __name__ == '__main__':
    main()
