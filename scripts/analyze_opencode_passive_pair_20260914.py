#!/usr/bin/env python3
"""Analyze the sealed public30 passive-capture pair from host-only receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'eval_out'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
OUTPUT = ROOT / 'docs/experiments/opencode_passive_capture_terminal_20260914.json'
RUNS = {
    'control': 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4',
    'treatment': 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5',
}


def load(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm(run_id: str) -> dict:
    run = LOCAL / run_id
    bundle = ARCHIVE / f'{run_id}_prepared/bundle'
    budget = load(run / 'BUDGET_RESULT.json')
    score = load(run / 'HOST_SCORE.json')
    records = load(run / 'text/pilot/records.json')
    submission = load(run / 'text/pilot/submission.json')
    plan = load(bundle / 'PLAN.json')
    if (budget['status'] != 'budget_censored' or not budget['terminal_marker_observed']
            or not budget['queue_time_not_charged'] or budget['run_id'] != run_id
            or score['run_id'] != run_id or score['query_count'] != 43
            or score['task_count'] != 30 or plan['concurrency'] != 15
            or plan['query_labels_deployed'] is not False):
        raise ValueError(f'unsealed or incomparable run: {run_id}')
    before = budget['pre_stop_snapshot']['files']
    after = budget['post_stop_snapshot']['files']
    for name in ('records.json', 'submission.json'):
        path = run / 'text/pilot' / name
        if before[name]['sha256'] != after[name]['sha256'] or sha(path) != after[name]['sha256']:
            raise ValueError(f'unstable sealed {name}: {run_id}')
    canonical = hashlib.sha256(json.dumps(submission, sort_keys=True,
                               separators=(',', ':')).encode()).hexdigest()
    if (score['submission_sha256'] != canonical
            or records['metadata']['last_checkpoint_submission_sha256'] != canonical
            or plan['challenge_sha256'] != sha(bundle / 'challenges.json')):
        raise ValueError(f'score/plan identity mismatch: {run_id}')
    complete_tasks = sum(bool(row['complete']) for row in score['task_rows'])
    full_top1 = sum(row['top1_hits'] == row['query_count'] for row in score['task_rows'])
    full_top2 = sum(row['top2_hits'] == row['query_count'] for row in score['task_rows'])
    seconds = float(budget['actual_elapsed_seconds'])
    bank = records.get('passive_candidates', [])
    capture = records['metadata'].get('passive_candidate_capture')
    overlay = records['merge_stats'].get('passive_candidates')
    bank_same_as_final_first = sum(
        all(candidate == submission[event['task_id']][index]['attempt_1']
            for index, candidate in enumerate(event['receipt']['candidates']))
        for event in bank
    )
    curve_path = run / 'score_curve.jsonl'
    curve = []
    for line in curve_path.read_text().splitlines():
        point = json.loads(line)
        curve.append({'seconds_observed': point['elapsed_seconds_approx'],
                      'top1_hits': point['top1_hits'], 'top2_hits': point['top2_hits'],
                      'returned_tasks': point['complete_tasks']})
    result = {
        'run_id': run_id,
        'top1_hits': score['top1_hits'], 'top2_hits': score['top2_hits'],
        'query_count': score['query_count'], 'returned_tasks': complete_tasks,
        'full_top1_tasks': full_top1, 'full_top2_tasks': full_top2,
        'charged_seconds': seconds,
        'correct_top2_outputs_per_charged_hour': score['top2_hits'] * 3600 / seconds,
        'capture_stats': capture, 'overlay_stats': overlay,
        'bank_events': len(bank),
        'bank_events_identical_to_final_attempt_1': bank_same_as_final_first,
        'bank_unique_tasks': len({event['task_id'] for event in bank}),
        'bank_unreturned_tasks_at_seal': sorted(
            {event['task_id'] for event in bank}
            - {row['task_id'] for row in score['task_rows'] if row['complete']}),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'budget_sha256': sha(run / 'BUDGET_RESULT.json'),
        'score_sha256': sha(run / 'HOST_SCORE.json'),
        'score_curve_sha256': sha(curve_path),
        'score_curve': curve,
        'records_sha256': sha(run / 'text/pilot/records.json'),
        'submission_sha256': sha(run / 'text/pilot/submission.json'),
        'score_rows': {row['task_id']: row for row in score['task_rows']},
    }
    return result


def main() -> None:
    rows = {name: arm(run_id) for name, run_id in RUNS.items()}
    control, treatment = rows['control'], rows['treatment']
    deltas = []
    for task_id, base in control.pop('score_rows').items():
        other = treatment['score_rows'][task_id]
        if base['top2_hits'] != other['top2_hits'] or base['complete'] != other['complete']:
            deltas.append({'task_id': task_id,
                           'control_top2_hits': base['top2_hits'],
                           'treatment_top2_hits': other['top2_hits'],
                           'control_returned': base['complete'],
                           'treatment_returned': other['complete']})
    treatment.pop('score_rows')
    largest_positive = max((row['treatment_top2_hits']-row['control_top2_hits']
                            for row in deltas), default=0)
    result = {
        'schema': 'opencode-passive-capture-terminal-v1',
        'status': 'single_exposed_diagnostic_pair_not_promotion',
        **rows,
        'top2_hit_delta': treatment['top2_hits']-control['top2_hits'],
        'top2_rate_delta_per_hour': (treatment['correct_top2_outputs_per_charged_hour']
                                     - control['correct_top2_outputs_per_charged_hour']),
        'largest_positive_task_delta': largest_positive,
        'delta_after_removing_largest_positive_task':
            treatment['top2_hits']-control['top2_hits']-largest_positive,
        'task_deltas': deltas,
        'decision': ('No final passive candidate slot survived the normal merge; the score '
                     'difference cannot be attributed to candidate preservation. Keep the '
                     'mechanism unpromoted and compare the separate inline-feedback interface.'),
        'token_limit': 'Completed records have empty usage maps; total/per-task provider tokens are not verified.',
        'score_curve_limit': 'Observer checkpoints are sparse observations; intermediate solve times are unknown.',
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
