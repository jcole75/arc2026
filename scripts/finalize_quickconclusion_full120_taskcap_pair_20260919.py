#!/usr/bin/env python3
"""Wait for and adjudicate the full-public per-task-cap comparison."""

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
    'control': 'opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3',
    'taskcap1200': 'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v3',
}
OUTPUT = ROOT / 'docs/experiments/opencode_quickconclusion_full120_taskcap1200_pair_result_v3_20260919.json'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected JSON object')
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(run_id: str) -> Path:
    return ARCHIVE / f'{run_id}_prepared' / 'bundle'


def summarize(run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    score_path = run / 'HOST_SCORE.json'
    budget_path = run / 'BUDGET_RESULT.json'
    records_path = run / 'text/pilot/records.json'
    token_path = run / 'TOKEN_SUMMARY_PER_TASK.json'
    prompt_path = run / 'SYSTEM_PROMPT.json'
    legitimacy_path = run / 'LEGITIMACY_AUDIT.json'
    score = read(score_path)
    budget = read(budget_path)
    records = read(records_path)
    tokens = read(token_path)
    prompt = read(prompt_path)
    legitimacy = read(legitimacy_path)
    plan_path = bundle(run_id) / 'PLAN.json'
    order_path = bundle(run_id) / 'task_order_manifest.json'
    plan = read(plan_path)
    if score.get('task_count') != 120 or score.get('query_count') != 172:
        raise ValueError(f'{run_id}: full public denominator changed')
    if budget.get('run_id') != run_id or score.get('run_id') != run_id:
        raise ValueError(f'{run_id}: receipt run ID mismatch')
    if plan.get('task_order_manifest_sha256') != digest(order_path):
        raise ValueError(f'{run_id}: frozen task-order manifest mismatch')
    rows = score.get('task_rows') or []
    charged = float(budget['actual_elapsed_seconds'])
    official_top1 = sum(
        float(row.get('top1_hits') or 0) / int(row['query_count'])
        for row in rows if int(row.get('query_count') or 0) > 0
    )
    official_top2 = sum(
        float(row.get('top2_hits') or 0) / int(row['query_count'])
        for row in rows if int(row.get('query_count') or 0) > 0
    )
    record_rows = records.get('records') or []
    per_task_usage = tokens.get('per_task_usage') or {}
    return {
        'run_id': run_id,
        'status': budget.get('status'),
        'charged_seconds': charged,
        'returned_tasks': int(score.get('complete_tasks') or 0),
        'attempted_tasks_with_usage': len(per_task_usage),
        'record_task_count': len({row.get('task_id') for row in record_rows if row.get('task_id')}),
        'training_verified_tasks': len({
            row.get('task_id') for row in record_rows if row.get('training_ok_final') is True
        }),
        'top1_correct_outputs': int(score.get('top1_hits') or 0),
        'top2_correct_outputs': int(score.get('top2_hits') or 0),
        'top2_correct_outputs_per_hour': float(score.get('top2_hits') or 0) * 3600 / charged,
        'official_top1_points': official_top1,
        'official_top2_points': official_top2,
        'official_top2_points_per_hour': official_top2 * 3600 / charged,
        'input_tokens': tokens.get('input_tokens'),
        'output_tokens': tokens.get('output_tokens'),
        'total_tokens': tokens.get('total_tokens'),
        'per_task_budget_seconds': plan.get('per_task_budget_seconds'),
        'system_prompt_sha256': prompt.get('sha256'),
        'legitimacy_completed_tasks_audited': legitimacy.get('audited_task_count'),
        'legitimacy_passed_tasks': legitimacy.get('passed_task_count'),
        'legitimacy_gate_passed': legitimacy.get('all_completed_tasks_passed') is True,
        'evidence_sha256': {
            'HOST_SCORE.json': digest(score_path),
            'BUDGET_RESULT.json': digest(budget_path),
            'records.json': digest(records_path),
            'TOKEN_SUMMARY_PER_TASK.json': digest(token_path),
            'SYSTEM_PROMPT.json': digest(prompt_path),
            'LEGITIMACY_AUDIT.json': digest(legitimacy_path),
            'PLAN.json': digest(plan_path),
            'task_order_manifest.json': digest(order_path),
        },
    }


def main() -> int:
    while True:
        if all(
            (ROOT / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json').exists()
            for run_id in RUNS.values()
        ):
            break
        time.sleep(15)
    for run_id in RUNS.values():
        run = ROOT / 'eval_out' / run_id
        subprocess.run([
            sys.executable,
            str(ROOT / 'scripts/audit_opencode_trace_latency_20260919.py'),
            str(run), '--output', str(run / 'TRACE_LATENCY_AUDIT.json'),
        ], check=True)
        subprocess.run([
            sys.executable,
            str(ROOT / 'scripts/audit_opencode_solver_legitimacy_20260919.py'),
            '--records', str(run / 'text/pilot/records.json'),
            '--challenges', str(bundle(run_id) / 'challenges.json'),
            '--host-score', str(run / 'HOST_SCORE.json'),
            '--output', str(run / 'LEGITIMACY_AUDIT.json'),
            '--run-id', run_id,
        ], check=True)
    arms = {role: summarize(run_id) for role, run_id in RUNS.items()}
    control = arms['control']
    treatment = arms['taskcap1200']
    if control['system_prompt_sha256'] != treatment['system_prompt_sha256']:
        raise ValueError('paired system prompts differ')
    fields = (
        'top2_correct_outputs', 'top2_correct_outputs_per_hour',
        'official_top2_points', 'official_top2_points_per_hour',
        'returned_tasks', 'attempted_tasks_with_usage', 'training_verified_tasks',
    )
    deltas = {field: treatment[field] - control[field] for field in fields}
    gate = (
        treatment['top2_correct_outputs_per_hour'] > control['top2_correct_outputs_per_hour']
        and treatment['official_top2_points'] >= control['official_top2_points']
        and control['legitimacy_gate_passed']
        and treatment['legitimacy_gate_passed']
    )
    payload = {
        'schema': 'opencode-quickconclusion-full120-taskcap-pair-result-v1',
        'status': 'complete',
        'scope': ('Matched full 120-task/172-output public-evaluation comparison; '
                  'one startup-inclusive hour per arm; identical order and prompt.'),
        'arms': arms,
        'deltas_taskcap1200_minus_control': deltas,
        'promotion_gate_passed': gate,
        'decision': 'promote_taskcap1200' if gate else 'keep_uncapped_control',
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
