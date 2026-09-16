#!/usr/bin/env python3
"""Seal and compare the frozen public30 inline training-feedback pair."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'control': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1',
    'treatment': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1',
}
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
OUTPUT = ROOT / 'docs/experiments/opencode_inline_feedback_pair_terminal_20260914.json'


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(name: str, run_id: str) -> tuple[dict, dict]:
    run = ROOT / 'eval_out' / run_id
    bundle = ARCHIVE / f'{run_id}_prepared/bundle'
    budget, score, plan = (load(run / 'BUDGET_RESULT.json'),
                           load(run / 'HOST_SCORE.json'), load(bundle / 'PLAN.json'))
    record_path = run / 'text/pilot/records.json'
    submission_path = run / 'text/pilot/submission.json'
    records, submission = load(record_path), load(submission_path)
    if (budget['status'] != 'budget_censored'
            or not budget['terminal_marker_observed']
            or not budget['queue_time_not_charged']
            or budget['run_id'] != score['run_id'] or score['run_id'] != run_id
            or score['query_count'] != 43 or score['task_count'] != 30
            or plan['concurrency'] != 15 or plan['seed'] != 20260910
            or plan['task_order_seed'] != 20260912
            or plan['query_labels_deployed'] is not False
            or plan.get('inline_training_feedback') is not (name == 'treatment')
            or plan.get('inline_training_feedback_timeout') != 30.0
            or plan['challenge_sha256'] != sha(bundle / 'challenges.json')):
        raise ValueError(f'unsealed or incomparable arm: {run_id}')
    before = budget['pre_stop_snapshot']['files']
    after = budget['post_stop_snapshot']['files']
    for file_name, path in [('records.json', record_path),
                            ('submission.json', submission_path)]:
        if (not before[file_name]['sha256']
                or before[file_name]['sha256'] != after[file_name]['sha256']
                or sha(path) != after[file_name]['sha256']):
            raise ValueError(f'unstable terminal {file_name}: {run_id}')
    canonical_submission = hashlib.sha256(json.dumps(
        submission, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (score['submission_sha256'] != canonical_submission
            or records['metadata']['last_checkpoint_submission_sha256'] != canonical_submission):
        raise ValueError(f'host-score/submission mismatch: {run_id}')
    events = {}
    for record in records['records']:
        for stage in record.get('stages', []):
            for event in (stage.get('model_result') or {}).get('inline_feedback_events', []):
                key = (record['task_id'], stage['name'], event.get('source_sha256'),
                       event.get('original_request_sha256'))
                events.setdefault(key, event)
    statuses = Counter(event.get('status', 'unknown') for event in events.values())
    seconds = float(budget['actual_elapsed_seconds'])
    curve_path = run / 'score_curve.jsonl'
    curve = [json.loads(line) for line in curve_path.read_text().splitlines() if line]
    result = {
        'run_id': run_id, 'top1_hits': score['top1_hits'],
        'top2_hits': score['top2_hits'], 'query_count': score['query_count'],
        'returned_tasks': sum(bool(row['complete']) for row in score['task_rows']),
        'fully_solved_top2_tasks': sum(row['complete'] and row['top2_hits'] == row['query_count']
                                      for row in score['task_rows']),
        'charged_seconds': seconds,
        'top2_outputs_per_charged_hour': score['top2_hits'] * 3600 / seconds,
        'feedback_events': len(events), 'feedback_statuses': dict(statuses),
        'feedback_unique_task_count': len({key[0] for key in events}),
        'feedback_verifier_seconds_sum': sum(float(e.get('seconds') or 0) for e in events.values()),
        'feedback_chars_sum': sum(int(e.get('feedback_chars') or 0) for e in events.values()),
        'score_curve': curve,
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'budget_sha256': sha(run / 'BUDGET_RESULT.json'),
        'score_sha256': sha(run / 'HOST_SCORE.json'),
        'records_sha256': sha(record_path),
        'submission_sha256': sha(submission_path),
        'score_curve_sha256': sha(curve_path),
    }
    return result, {row['task_id']: row for row in score['task_rows']}


def main() -> None:
    control, base_rows = summarize('control', RUNS['control'])
    treatment, treated_rows = summarize('treatment', RUNS['treatment'])
    deltas = []
    for task_id, base in base_rows.items():
        other = treated_rows[task_id]
        if base['top2_hits'] != other['top2_hits'] or base['complete'] != other['complete']:
            deltas.append({'task_id': task_id,
                           'control_top2_hits': base['top2_hits'],
                           'treatment_top2_hits': other['top2_hits'],
                           'control_returned': base['complete'],
                           'treatment_returned': other['complete']})
    biggest = max((row['treatment_top2_hits'] - row['control_top2_hits']
                   for row in deltas), default=0)
    result = {
        'schema': 'opencode-inline-feedback-pair-terminal-v1',
        'status': 'single_exposed_diagnostic_pair_not_promotion',
        'panel_sha256': load(ARCHIVE / f'{RUNS["control"]}_prepared/bundle/PLAN.json')['challenge_sha256'],
        'control': control, 'treatment': treatment,
        'paired_top2_hit_delta': treatment['top2_hits'] - control['top2_hits'],
        'paired_top2_rate_delta_per_hour': (treatment['top2_outputs_per_charged_hour']
                                           - control['top2_outputs_per_charged_hour']),
        'largest_positive_task_delta': biggest,
        'delta_after_removing_largest_positive_task': (
            treatment['top2_hits'] - control['top2_hits'] - biggest),
        'task_deltas': deltas,
        'limit': ('One exposed paired seed cannot establish a replicated gain. '
                  'The score curves are observed checkpoints, not exact solve times. '
                  'Provider token totals require a separate verified usage audit.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
