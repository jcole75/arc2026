#!/usr/bin/env python3
"""Wait for and adjudicate the inline-training-prompt matched pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
RUNS = {
    'control': 'opencode_rlm27_quickconclusion_inline_train_control_n30_c15_1200_seed18_20260919_v1',
    'inline_training': 'opencode_rlm27_quickconclusion_inline_train_treatment_n30_c15_1200_seed18_20260919_v1',
}
OUTPUT = ROOT / 'docs/experiments/opencode_quickconclusion_inline_training_pair_result_20260919.json'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected JSON object')
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    score_path = run / 'HOST_SCORE.json'
    budget_path = run / 'BUDGET_RESULT.json'
    records_path = run / 'text/pilot/records.json'
    token_path = run / 'TOKEN_SUMMARY_PER_TASK.json'
    prompt_path = run / 'SYSTEM_PROMPT.json'
    trace_path = run / 'TRACE_LATENCY_AUDIT.json'
    bundle = ARCHIVE / f'{run_id}_prepared' / 'bundle'
    plan_path = bundle / 'PLAN.json'
    order_path = bundle / 'task_order_manifest.json'
    score, budget, records = read(score_path), read(budget_path), read(records_path)
    tokens, prompt, trace = read(token_path), read(prompt_path), read(trace_path)
    plan = read(plan_path)
    if score.get('task_count') != 30 or score.get('query_count') != 43:
        raise ValueError(f'{run_id}: matched public30 denominator changed')
    if budget.get('run_id') != run_id or score.get('run_id') != run_id:
        raise ValueError(f'{run_id}: receipt run ID mismatch')
    if plan.get('task_order_manifest_sha256') != digest(order_path):
        raise ValueError(f'{run_id}: frozen task-order manifest mismatch')
    rows = score.get('task_rows') or []
    charged = float(budget['actual_elapsed_seconds'])
    official_top2 = sum(
        float(row.get('top2_hits') or 0) / int(row['query_count'])
        for row in rows if int(row.get('query_count') or 0) > 0
    )
    record_rows = records.get('records') or []
    latency = trace.get('latency') or {}
    return {
        'run_id': run_id,
        'status': budget.get('status'),
        'charged_seconds': charged,
        'returned_tasks': int(score.get('complete_tasks') or 0),
        'training_verified_tasks': len({
            row.get('task_id') for row in record_rows if row.get('training_ok_final') is True
        }),
        'top2_correct_outputs': int(score.get('top2_hits') or 0),
        'top2_correct_outputs_per_hour': float(score.get('top2_hits') or 0) * 3600 / charged,
        'official_top2_points': official_top2,
        'official_top2_points_per_hour': official_top2 * 3600 / charged,
        'input_tokens': tokens.get('input_tokens'),
        'output_tokens': tokens.get('output_tokens'),
        'total_tokens': tokens.get('total_tokens'),
        'tokens_per_completed_task': tokens.get('aggregate_total_tokens_per_returned_task'),
        'median_first_solver_mutation_seconds': (latency.get('first_any_solver_mutation_seconds') or {}).get('median'),
        'median_step_seconds': (latency.get('median_step_seconds') or {}).get('median'),
        'median_max_step_output_tokens': (latency.get('max_step_output_tokens') or {}).get('median'),
        'rlm_inline_training_prompt': plan.get('rlm_inline_training_prompt'),
        'system_prompt_sha256': prompt.get('sha256'),
        'evidence_sha256': {
            name: digest(path) for name, path in {
                'HOST_SCORE.json': score_path,
                'BUDGET_RESULT.json': budget_path,
                'records.json': records_path,
                'TOKEN_SUMMARY_PER_TASK.json': token_path,
                'SYSTEM_PROMPT.json': prompt_path,
                'TRACE_LATENCY_AUDIT.json': trace_path,
                'PLAN.json': plan_path,
                'task_order_manifest.json': order_path,
            }.items()
        },
    }


def subtract(left, right):
    return None if left is None or right is None else left - right


def main() -> int:
    while not all(
        (ROOT / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json').exists()
        for run_id in RUNS.values()
    ):
        time.sleep(15)
    for run_id in RUNS.values():
        run = ROOT / 'eval_out' / run_id
        subprocess.run([
            sys.executable, str(ROOT / 'scripts/audit_opencode_trace_latency_20260919.py'),
            str(run), '--output', str(run / 'TRACE_LATENCY_AUDIT.json'),
        ], check=True)
    arms = {role: summarize(run_id) for role, run_id in RUNS.items()}
    control, treatment = arms['control'], arms['inline_training']
    if control['system_prompt_sha256'] != treatment['system_prompt_sha256']:
        raise ValueError('paired system prompts differ')
    numeric = (
        'top2_correct_outputs', 'top2_correct_outputs_per_hour',
        'official_top2_points', 'official_top2_points_per_hour',
        'returned_tasks', 'training_verified_tasks', 'input_tokens', 'output_tokens',
        'total_tokens', 'tokens_per_completed_task',
        'median_first_solver_mutation_seconds', 'median_step_seconds',
        'median_max_step_output_tokens',
    )
    deltas = {field: subtract(treatment[field], control[field]) for field in numeric}
    gate = (
        treatment['top2_correct_outputs_per_hour'] > control['top2_correct_outputs_per_hour']
        and treatment['official_top2_points'] >= control['official_top2_points']
    )
    payload = {
        'schema': 'opencode-quickconclusion-inline-training-pair-result-v1',
        'status': 'complete',
        'scope': 'Matched 30-task/43-output public-evaluation development pair; one startup-inclusive 20-minute clock per arm.',
        'single_changed_factor': 'rlm_inline_training_prompt: false -> true',
        'arms': arms,
        'deltas_inline_training_minus_control': deltas,
        'promotion_gate_passed': gate,
        'decision': 'replicate_inline_training_on_disjoint_panel' if gate else 'reject_inline_training_prompt',
        'labels_used_only_by_host_scorer': True,
        'finished_unix': time.time(),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(OUTPUT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
