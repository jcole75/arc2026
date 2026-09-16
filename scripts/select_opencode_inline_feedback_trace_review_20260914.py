#!/usr/bin/env python3
"""Freeze an outcome-blind bounded trace sample from the sealed control."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1'
RECORDS = ROOT / 'eval_out' / RUN_ID / 'text/pilot/records.json'
OUTPUT = ROOT / 'docs/experiments/opencode_inline_feedback_trace_review_selection_20260914.json'
DRAW_SEED = '20260914-inline-feedback-source-first'


def select(records: dict) -> dict:
    tasks: dict[str, dict] = {}
    for row in records['records']:
        task_id = row['task_id']
        stages = row.get('stages') or []
        seconds = sum(float(stage.get('seconds') or stage.get('elapsed_seconds') or 0)
                      for stage in stages)
        summary = {'task_id': task_id, 'stage_seconds_sum': seconds,
                   'stage_names': [stage.get('name') for stage in stages]}
        if task_id in tasks and tasks[task_id] != summary:
            raise ValueError(f'inconsistent duplicate query records: {task_id}')
        tasks[task_id] = summary
    if len(tasks) < 6:
        raise ValueError('insufficient completed control task groups')
    ordered = sorted(tasks.values(), key=lambda row: (-row['stage_seconds_sum'], row['task_id']))
    longest = ordered[:3]
    one_stage = [row for row in tasks.values() if len(row['stage_names']) == 1]
    shortest_one_stage = min(one_stage, key=lambda row: (row['stage_seconds_sum'], row['task_id']))
    targeted = list(dict.fromkeys([row['task_id'] for row in longest] +
                                 [shortest_one_stage['task_id']]))
    if len(targeted) != 4:
        raise ValueError('targeted selection collided')
    remaining = [task_id for task_id in tasks if task_id not in targeted]
    random_rank = lambda task_id: hashlib.sha256(f'{DRAW_SEED}:{task_id}'.encode()).hexdigest()
    drawn = sorted(remaining, key=random_rank)[:2]
    return {
        'schema': 'opencode-inline-feedback-source-first-selection-v1',
        'control_run_id': RUN_ID,
        'control_records_sha256': hashlib.sha256(RECORDS.read_bytes()).hexdigest(),
        'unique_control_task_groups': len(tasks),
        'targeted': [{'reason': 'three longest summed recorded stages' if index < 3
                      else 'shortest one-stage trajectory', **tasks[task_id]}
                     for index, task_id in enumerate(targeted)],
        'draw_seed': DRAW_SEED,
        'drawn': [{'draw_rank_sha256': random_rank(task_id), **tasks[task_id]}
                  for task_id in drawn],
        'selection_inputs': 'control task IDs, stage names and durations only; no scores or query labels',
        'limits': 'Post-run duration targets mechanism/risk cases, not an unbiased outcome sample. Two hash-ranked draws cover the remainder. Full trace content has not yet been reviewed.',
    }


def main() -> None:
    receipt = select(json.loads(RECORDS.read_text()))
    OUTPUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
