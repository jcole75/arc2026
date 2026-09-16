#!/usr/bin/env python3
"""Seal the two-seed matched rescue ON/OFF exposed-transfer30 result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

try:
    from opencode_matched_time_observations import summarize_curve
except ModuleNotFoundError:
    from scripts.opencode_matched_time_observations import summarize_curve

try:
    from report_opencode_rescue_pair_20260915 import summarize
except ModuleNotFoundError:
    from scripts.report_opencode_rescue_pair_20260915 import summarize


ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
DISPATCH = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_dispatch_20260915.json'
WIRE = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_wire_audit_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.md'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected JSON object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rate(run: dict, key: str) -> float:
    return float(run[key]) * 3600 / float(run['charged_seconds'])


def pooled_rate(runs: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in runs) * 3600 / sum(
        float(row['charged_seconds']) for row in runs
    )


def complete_token_sum(runs: list[dict], key: str) -> int | None:
    values = [row.get(key) for row in runs]
    return sum(values) if all(type(value) is int for value in values) else None


def score_curve_last_change(run_id: str) -> dict:
    path = ROOT / 'eval_out' / run_id / 'score_curve.jsonl'
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    changed = []
    previous = None
    for row in rows:
        state = (row.get('submission_sha256'), row.get('complete_tasks'),
                 row.get('top1_hits'), row.get('top2_hits'))
        if state != previous:
            changed.append(row)
            previous = state
    last = changed[-1] if changed else None
    return {
        'path': str(path.relative_to(ROOT)),
        'observation_count': len(rows),
        'state_change_count': len(changed),
        'last_observed_state_change_unix': last.get('checkpoint_unix') if last else None,
        'last_observed_state_change_elapsed_seconds_approx': (
            last.get('elapsed_seconds_approx') if last else None
        ),
        'interpretation': ('Observer upper bound for the last detected submission/completion/score '
                           'state change; not an exact prediction commit time.'),
    }


def deadline_audit(run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    budget = read(run / 'BUDGET_RESULT.json')
    started = float(budget['started_unix'])
    configured_cutoff = float(budget.get('cutoff_unix') or
                              (started + float(budget['budget_seconds'])))
    release_unix = started + float(budget['actual_elapsed_seconds'])
    frozen_path = run / 'text/GENERATION_FROZEN'
    frozen_unix = float(frozen_path.read_text().strip()) if frozen_path.exists() else None
    final_submission = run / 'text/pilot/submission.json'
    final_sha = sha(final_submission)
    status = budget['status']
    evidence = {
        'run_id': run_id,
        'budget_status': status,
        'started_unix': started,
        'configured_cutoff_unix': configured_cutoff,
        'generation_frozen_unix': frozen_unix,
        'resource_release_unix': release_unix,
        'charged_seconds_through_cleanup': float(budget['actual_elapsed_seconds']),
        'final_submission_sha256': final_sha,
        'score_curve_last_change': score_curve_last_change(run_id),
    }
    if status == 'natural_complete':
        proven = release_unix <= configured_cutoff
        evidence.update({
            'proof_method': 'natural completion and resource release before configured cutoff',
            'post_cutoff_scored_prediction_count': 0 if proven else None,
            'post_cutoff_count_proven': proven,
        })
        return evidence
    if status != 'budget_censored':
        evidence.update({'proof_method': 'unsupported terminal status',
                         'post_cutoff_scored_prediction_count': None,
                         'post_cutoff_count_proven': False})
        return evidence
    before = read(run / 'external_budget_snapshots/before_stop/SNAPSHOT.json')
    after = read(run / 'external_budget_snapshots/after_stop/SNAPSHOT.json')
    before_row = before.get('files', {}).get('submission.json', {})
    after_row = after.get('files', {}).get('submission.json', {})
    proven = (
        before_row.get('available') is True and before_row.get('stable_read') is True
        and after_row.get('available') is True and after_row.get('stable_read') is True
        and before_row.get('sha256') == after_row.get('sha256') == final_sha
        and float(before.get('observed_unix')) >= configured_cutoff
    )
    evidence.update({
        'proof_method': ('stable submission snapshot at cutoff equals post-stop and final scored '
                         'submission'),
        'before_stop_snapshot': before,
        'after_stop_snapshot': after,
        'post_cutoff_scored_prediction_count': 0 if proven else None,
        'post_cutoff_count_proven': proven,
    })
    return evidence


def pair_row(seed: int, on: dict, off: dict) -> dict:
    if on['panel_sha256'] != off['panel_sha256']:
        raise RuntimeError(f'seed {seed}: paired panel mismatch')
    contributions = {}
    for task_id in sorted(on['task_rows']):
        left, right = on['task_rows'][task_id], off['task_rows'][task_id]
        count = int(left['query_count'])
        if count != int(right['query_count']):
            raise RuntimeError(f'seed {seed}/{task_id}: query denominator mismatch')
        contributions[task_id] = (
            int(left.get('top2_hits') or 0) - int(right.get('top2_hits') or 0)
        ) / count
    return {
        'seed': seed,
        'on': on,
        'off': off,
        'delta_on_minus_off': {
            'top1_correct_outputs': on['top1_correct_outputs'] - off['top1_correct_outputs'],
            'top2_correct_outputs': on['top2_correct_outputs'] - off['top2_correct_outputs'],
            'official_top1_points': on['official_top1_points'] - off['official_top1_points'],
            'official_top2_points': on['official_top2_points'] - off['official_top2_points'],
            'complete_tasks': on['complete_tasks'] - off['complete_tasks'],
            'charged_seconds': on['charged_seconds'] - off['charged_seconds'],
            'top2_correct_outputs_per_charged_hour': (
                rate(on, 'top2_correct_outputs') - rate(off, 'top2_correct_outputs')
            ),
            'official_top2_points_per_charged_hour': (
                rate(on, 'official_top2_points') - rate(off, 'official_top2_points')
            ),
        },
        'task_official_point_contributions': contributions,
        'matched_elapsed_observations': {
            'on': summarize_curve(ROOT, on['run_id']),
            'off': summarize_curve(ROOT, off['run_id']),
        },
        'deadline_audit': {
            'on': deadline_audit(on['run_id']),
            'off': deadline_audit(off['run_id']),
        },
    }


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError('transfer30 pair result already exists')
    prereg, dispatch, wire = read(PREREG), read(DISPATCH), read(WIRE)
    rows = dispatch.get('runs') or []
    if (prereg.get('status') != 'prepared_not_uploaded_queued_run_or_scored'
            or dispatch.get('status') != 'four_preregistered_arms_queued_not_scored'
            or wire.get('status') != 'both_pair_first_waves_match'
            or dispatch.get('preregistration_sha256') != sha(PREREG)
            or [row.get('run_id') for row in rows] != prereg.get('execution_order')
            or len(rows) != 4):
        raise RuntimeError('preregistration, dispatch, or wire gate failed')
    runs = {row['run_id']: summarize(row['run_id'], expected_query_count=49)
            for row in rows}
    grouped: dict[int, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(int(row['seed']), {})[str(row['arm'])] = runs[row['run_id']]
    if set(grouped) != {20260917, 20260918} or any(set(arms) != {'on', 'off'}
                                                    for arms in grouped.values()):
        raise RuntimeError('two complete matched seed pairs are not present')
    pairs = [pair_row(seed, grouped[seed]['on'], grouped[seed]['off'])
             for seed in sorted(grouped)]
    on_runs = [row['on'] for row in pairs]
    off_runs = [row['off'] for row in pairs]
    rate_deltas = [row['delta_on_minus_off']['top2_correct_outputs_per_charged_hour']
                   for row in pairs]
    on_rate = pooled_rate(on_runs, 'top2_correct_outputs')
    off_rate = pooled_rate(off_runs, 'top2_correct_outputs')
    pooled_gain = on_rate - off_rate
    on_points = sum(row['official_top2_points'] for row in on_runs)
    off_points = sum(row['official_top2_points'] for row in off_runs)
    gate_passes = pooled_gain >= 1.0 and all(value > 0 for value in rate_deltas) and on_points > off_points
    task_sums = {
        task_id: sum(pair['task_official_point_contributions'][task_id] for pair in pairs)
        for task_id in pairs[0]['task_official_point_contributions']
    }
    largest = max(task_sums, key=lambda task_id: abs(task_sums[task_id]))
    total_delta = on_points - off_points
    deadline_valid = all(
        audit['post_cutoff_count_proven']
        and audit['post_cutoff_scored_prediction_count'] == 0
        for pair in pairs for audit in pair['deadline_audit'].values()
    )
    result = {
        'schema': 'opencode-c15-rescue-transfer30-two-seed-result-v1',
        'status': 'terminal_host_scored_exposed_task_transfer',
        'generated_unix': time.time(),
        'seeds': [20260917, 20260918],
        'pairs': pairs,
        'aggregate': {
            'on_top1_correct_outputs': sum(row['top1_correct_outputs'] for row in on_runs),
            'off_top1_correct_outputs': sum(row['top1_correct_outputs'] for row in off_runs),
            'on_top2_correct_outputs': sum(row['top2_correct_outputs'] for row in on_runs),
            'off_top2_correct_outputs': sum(row['top2_correct_outputs'] for row in off_runs),
            'total_query_outputs_per_policy': 98,
            'on_official_top1_points': sum(row['official_top1_points'] for row in on_runs),
            'off_official_top1_points': sum(row['official_top1_points'] for row in off_runs),
            'on_official_top2_points': on_points,
            'off_official_top2_points': off_points,
            'on_top2_outputs_per_charged_hour': on_rate,
            'off_top2_outputs_per_charged_hour': off_rate,
            'pooled_top2_outputs_per_charged_hour_gain': pooled_gain,
            'on_official_points_per_charged_hour': pooled_rate(on_runs, 'official_top2_points'),
            'off_official_points_per_charged_hour': pooled_rate(off_runs, 'official_top2_points'),
            'on_charged_seconds': sum(row['charged_seconds'] for row in on_runs),
            'off_charged_seconds': sum(row['charged_seconds'] for row in off_runs),
            'on_complete_tasks': sum(row['complete_tasks'] for row in on_runs),
            'off_complete_tasks': sum(row['complete_tasks'] for row in off_runs),
            'on_censored_tasks': sum(row['censored_tasks'] for row in on_runs),
            'off_censored_tasks': sum(row['censored_tasks'] for row in off_runs),
            'on_top1_fully_solved_tasks': sum(row['top1_fully_solved_tasks'] for row in on_runs),
            'off_top1_fully_solved_tasks': sum(row['top1_fully_solved_tasks'] for row in off_runs),
            'on_top2_fully_solved_tasks': sum(row['top2_fully_solved_tasks'] for row in on_runs),
            'off_top2_fully_solved_tasks': sum(row['top2_fully_solved_tasks'] for row in off_runs),
            'on_captured_input_tokens': complete_token_sum(on_runs, 'input_tokens'),
            'off_captured_input_tokens': complete_token_sum(off_runs, 'input_tokens'),
            'on_captured_output_tokens': complete_token_sum(on_runs, 'output_tokens'),
            'off_captured_output_tokens': complete_token_sum(off_runs, 'output_tokens'),
            'on_captured_total_tokens': complete_token_sum(on_runs, 'total_tokens'),
            'off_captured_total_tokens': complete_token_sum(off_runs, 'total_tokens'),
            'on_token_usage_incomplete_runs': sum(bool(row.get('token_usage_incomplete')) for row in on_runs),
            'off_token_usage_incomplete_runs': sum(bool(row.get('token_usage_incomplete')) for row in off_runs),
            'paired_top2_output_rate_differences': rate_deltas,
            'paired_official_top2_point_differences': [
                row['delta_on_minus_off']['official_top2_points'] for row in pairs
            ],
            'largest_aggregate_task_contributor': {
                'task_id': largest,
                'on_minus_off_points': task_sums[largest],
            },
            'total_point_delta': total_delta,
            'total_point_delta_without_largest_task': total_delta - task_sums[largest],
            'deadline_audit_all_four_zero_post_cutoff_predictions': deadline_valid,
            'promotion_gate': {
                'minimum_pooled_gain_outputs_per_hour': 1.0,
                'observed_pooled_gain_outputs_per_hour': pooled_gain,
                'both_paired_rate_differences_positive': all(value > 0 for value in rate_deltas),
                'aggregate_official_top2_points_improve': on_points > off_points,
                'passes': gate_passes,
            },
        },
        'decision': ('advance_to_physical_four_l4_comparison' if gate_passes
                     else 'stop_rescue_policy_advancement_from_current_evidence'),
        'decision_limit': ('No target-runtime dispatch or promotion is authorized by this report. '
                           'A passing result selects preparation of the physical four-L4 comparison.'),
        'wire_audit': {'path': str(WIRE.relative_to(ROOT)), 'sha256': sha(WIRE),
                       'status': wire['status'], 'scope': wire['limit']},
        'query_labels_deployed': False,
        'historically_exposed': True,
        'independent_confirmation': False,
        'target_runtime_validated': False,
        'evidence': {
            'preregistration_sha256': sha(PREREG),
            'dispatch_sha256': sha(DISPATCH),
        },
        'limits': [
            'Two paired seeds on a task-disjoint but historically exposed public30 panel.',
            'Whole-run pairs estimate package effects under concurrent serving, not task counterfactuals.',
            'Physical four-L4 validation and independent confirmation remain absent.',
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    a = result['aggregate']
    OUT_MD.write_text(
        '# Rescue ON versus OFF: exposed transfer30 two-seed result\n\n'
        f"- Correct top-2 outputs: ON **{a['on_top2_correct_outputs']}/98**, "
        f"OFF **{a['off_top2_correct_outputs']}/98**.\n"
        f"- Official-equivalent top-2 points: ON **{a['on_official_top2_points']:.2f}/60**, "
        f"OFF **{a['off_official_top2_points']:.2f}/60**.\n"
        f"- Correct outputs per charged hour: ON **{a['on_top2_outputs_per_charged_hour']:.2f}**, "
        f"OFF **{a['off_top2_outputs_per_charged_hour']:.2f}**; "
        f"delta **{a['pooled_top2_outputs_per_charged_hour_gain']:+.2f}/h**.\n"
        f"- Paired output-rate deltas: **{rate_deltas}**.\n"
        f"- Returned tasks: ON **{a['on_complete_tasks']}/60**, OFF "
        f"**{a['off_complete_tasks']}/60**; unfinished tasks remain zero.\n"
        f"- Strict cutoff audit across all four arms: **{deadline_valid}**.\n"
        f"- Preregistered transfer gate: **{'PASS' if gate_passes else 'FAIL'}**.\n\n"
        'This is exposed task-transfer evidence. Query labels stayed host-only. A passing gate '
        'selects a physical four-L4 comparison; it does not establish independent confirmation '
        'or competition performance.\n'
    )
    print(OUT)


if __name__ == '__main__':
    main()
