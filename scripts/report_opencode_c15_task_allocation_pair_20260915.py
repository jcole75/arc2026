#!/usr/bin/env python3
"""Seal the two-seed challenge-order versus random-order allocation result."""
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
    from report_opencode_c15_rescue_transfer30_pair_20260915 import deadline_audit
except ModuleNotFoundError:
    from scripts.report_opencode_rescue_pair_20260915 import summarize
    from scripts.report_opencode_c15_rescue_transfer30_pair_20260915 import deadline_audit


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'
DISPATCH = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_dispatch_20260915.json'
PRO = ROOT / 'docs/experiments/pro_reviews/20260915_task_allocation_adjudication/decision.json'
WIRE = ROOT / 'docs/experiments/opencode_c15_task_allocation_wire_audit_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_result_20260915.md'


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
    return sum(float(run[key]) for run in runs) * 3600 / sum(
        float(run['charged_seconds']) for run in runs
    )


def complete_token_sum(runs: list[dict], key: str) -> int | None:
    values = [run.get(key) for run in runs]
    return sum(values) if all(type(value) is int for value in values) else None


def pair_row(seed: int, treatment: dict, control: dict,
             treatment_role: str) -> dict:
    if treatment['panel_sha256'] != control['panel_sha256']:
        raise RuntimeError(f'seed {seed}: paired panel mismatch')
    contributions = {}
    for task_id in sorted(control['task_rows']):
        left = treatment['task_rows'][task_id]
        right = control['task_rows'][task_id]
        count = int(right['query_count'])
        if count != int(left['query_count']):
            raise RuntimeError(f'seed {seed}/{task_id}: query denominator mismatch')
        contributions[task_id] = (
            int(left.get('top2_hits') or 0) - int(right.get('top2_hits') or 0)
        ) / count
    return {
        'seed': seed,
        'treatment_role': treatment_role,
        'treatment': treatment,
        'control_challenge': control,
        'delta_treatment_minus_challenge': {
            'top1_correct_outputs': (treatment['top1_correct_outputs']
                                     - control['top1_correct_outputs']),
            'top2_correct_outputs': (treatment['top2_correct_outputs']
                                     - control['top2_correct_outputs']),
            'official_top1_points': (treatment['official_top1_points']
                                     - control['official_top1_points']),
            'official_top2_points': (treatment['official_top2_points']
                                     - control['official_top2_points']),
            'complete_tasks': treatment['complete_tasks'] - control['complete_tasks'],
            'charged_seconds': treatment['charged_seconds'] - control['charged_seconds'],
            'top2_correct_outputs_per_charged_hour': (
                rate(treatment, 'top2_correct_outputs')
                - rate(control, 'top2_correct_outputs')
            ),
            'official_top2_points_per_charged_hour': (
                rate(treatment, 'official_top2_points')
                - rate(control, 'official_top2_points')
            ),
        },
        'task_official_point_contributions': contributions,
        'matched_elapsed_observations': {
            'treatment': summarize_curve(ROOT, treatment['run_id']),
            'control_challenge': summarize_curve(ROOT, control['run_id']),
        },
        'deadline_audit': {
            'treatment': deadline_audit(treatment['run_id']),
            'control_challenge': deadline_audit(control['run_id']),
        },
    }


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError('allocation pair result already exists')
    prep, dispatch, pro, wire = map(read, (PREP, DISPATCH, PRO, WIRE))
    prep_rows = prep.get('runs') or []
    dispatch_rows = dispatch.get('runs') or []
    expected_ids = [str(row['run_id']) for row in prep_rows]
    decision = pro.get('decision') or {}
    if (prep.get('schema') != 'opencode-c15-task-allocation-pair-preparation-v2'
            or prep.get('status') != 'conditional_prepared_waiting_for_transfer_gate'
            or dispatch.get('status') != 'four_preregistered_allocation_arms_queued_not_scored'
            or dispatch.get('preparation_sha256') != sha(PREP)
            or [str(row.get('run_id')) for row in dispatch_rows] != expected_ids
            or len(expected_ids) != 4
            or pro.get('status') != 'gpt6_pro_task_allocation_adjudication_complete'
            or decision.get('next_post_freeze_experiment') !=
            'two_seed_counterbalanced_challenge_vs_seeded_random_admission'
            or wire.get('status') != 'both_pair_shared_task_payloads_match'):
        raise RuntimeError('preparation, dispatch, Pro decision, or wire gate failed')

    runs = {row['run_id']: summarize(row['run_id'], expected_query_count=43)
            for row in prep_rows}
    grouped: dict[int, dict[str, dict]] = {}
    for row in prep_rows:
        grouped.setdefault(int(row['seed']), {})[str(row['role'])] = runs[row['run_id']]
    if (set(grouped) != {20260917, 20260918}
            or set(grouped[20260917]) != {'challenge', 'random'}
            or set(grouped[20260918]) != {'challenge', 'reverse_random'}):
        raise RuntimeError('two complete counterbalanced seed pairs are not present')

    pairs = [
        pair_row(20260917, grouped[20260917]['random'],
                 grouped[20260917]['challenge'], 'random'),
        pair_row(20260918, grouped[20260918]['reverse_random'],
                 grouped[20260918]['challenge'], 'reverse_random'),
    ]
    treatments = [pair['treatment'] for pair in pairs]
    controls = [pair['control_challenge'] for pair in pairs]
    rate_deltas = [pair['delta_treatment_minus_challenge']
                   ['top2_correct_outputs_per_charged_hour'] for pair in pairs]
    treatment_rate = pooled_rate(treatments, 'top2_correct_outputs')
    control_rate = pooled_rate(controls, 'top2_correct_outputs')
    pooled_gain = treatment_rate - control_rate
    treatment_points = sum(run['official_top2_points'] for run in treatments)
    control_points = sum(run['official_top2_points'] for run in controls)
    gate = decision.get('development_gate') or {}
    minimum_gain = float(gate.get('minimum_pooled_gain_outputs_per_hour', 1.0))
    gate_passes = pooled_gain >= minimum_gain and all(value > 0 for value in rate_deltas)

    task_sums = {
        task_id: sum(pair['task_official_point_contributions'][task_id] for pair in pairs)
        for task_id in pairs[0]['task_official_point_contributions']
    }
    largest = max(task_sums, key=lambda task_id: abs(task_sums[task_id]))
    point_delta = treatment_points - control_points
    deadline_valid = all(
        audit['post_cutoff_count_proven'] is True
        and audit['post_cutoff_scored_prediction_count'] == 0
        for pair in pairs for audit in pair['deadline_audit'].values()
    )
    aggregate = {
        'denominator_outputs_per_policy': 86,
        'denominator_tasks_per_policy': 60,
        'treatment_top1_correct_outputs': sum(run['top1_correct_outputs'] for run in treatments),
        'challenge_top1_correct_outputs': sum(run['top1_correct_outputs'] for run in controls),
        'treatment_top2_correct_outputs': sum(run['top2_correct_outputs'] for run in treatments),
        'challenge_top2_correct_outputs': sum(run['top2_correct_outputs'] for run in controls),
        'treatment_official_top1_points': sum(run['official_top1_points'] for run in treatments),
        'challenge_official_top1_points': sum(run['official_top1_points'] for run in controls),
        'treatment_official_top2_points': treatment_points,
        'challenge_official_top2_points': control_points,
        'treatment_top2_outputs_per_charged_hour': treatment_rate,
        'challenge_top2_outputs_per_charged_hour': control_rate,
        'pooled_top2_outputs_per_charged_hour_gain': pooled_gain,
        'treatment_charged_seconds': sum(run['charged_seconds'] for run in treatments),
        'challenge_charged_seconds': sum(run['charged_seconds'] for run in controls),
        'treatment_complete_tasks': sum(run['complete_tasks'] for run in treatments),
        'challenge_complete_tasks': sum(run['complete_tasks'] for run in controls),
        'treatment_censored_tasks': sum(run['censored_tasks'] for run in treatments),
        'challenge_censored_tasks': sum(run['censored_tasks'] for run in controls),
        'treatment_top2_fully_solved_tasks': sum(run['top2_fully_solved_tasks'] for run in treatments),
        'challenge_top2_fully_solved_tasks': sum(run['top2_fully_solved_tasks'] for run in controls),
        'treatment_captured_input_tokens': complete_token_sum(treatments, 'input_tokens'),
        'challenge_captured_input_tokens': complete_token_sum(controls, 'input_tokens'),
        'treatment_captured_output_tokens': complete_token_sum(treatments, 'output_tokens'),
        'challenge_captured_output_tokens': complete_token_sum(controls, 'output_tokens'),
        'treatment_captured_total_tokens': complete_token_sum(treatments, 'total_tokens'),
        'challenge_captured_total_tokens': complete_token_sum(controls, 'total_tokens'),
        'treatment_token_usage_incomplete_runs': sum(bool(run.get('token_usage_incomplete'))
                                                       for run in treatments),
        'challenge_token_usage_incomplete_runs': sum(bool(run.get('token_usage_incomplete'))
                                                     for run in controls),
        'paired_top2_output_rate_differences': rate_deltas,
        'paired_official_top2_point_differences': [
            pair['delta_treatment_minus_challenge']['official_top2_points'] for pair in pairs
        ],
        'largest_aggregate_task_contributor': {
            'task_id': largest,
            'treatment_minus_challenge_points': task_sums[largest],
        },
        'total_point_delta': point_delta,
        'total_point_delta_without_largest_task': point_delta - task_sums[largest],
        'deadline_audit_all_four_zero_post_cutoff_predictions': deadline_valid,
        'promotion_gate': {
            'minimum_pooled_gain_outputs_per_hour': minimum_gain,
            'observed_pooled_gain_outputs_per_hour': pooled_gain,
            'both_paired_rate_differences_positive': all(value > 0 for value in rate_deltas),
            'passes': gate_passes,
        },
    }
    result = {
        'schema': 'opencode-c15-task-allocation-pair-result-v1',
        'status': 'terminal_host_scored_exposed_task_allocation',
        'generated_unix': time.time(),
        'comparison': 'seeded random admission order minus challenge order',
        'pairs': pairs,
        'aggregate': aggregate,
        'decision': ('advance_random_admission_to_replication_or_unexposed_confirmation'
                     if gate_passes else 'retain_challenge_order_reference'),
        'decision_limit': ('This two-seed exposed development screen does not itself authorize '
                           'deployment or establish independent confirmation.'),
        'wire_audit': {'path': str(WIRE.relative_to(ROOT)), 'sha256': sha(WIRE),
                       'status': wire['status']},
        'query_labels_deployed': False,
        'historically_exposed': True,
        'independent_confirmation': False,
        'target_runtime_validated': False,
        'evidence': {
            'preparation_sha256': sha(PREP), 'dispatch_sha256': sha(DISPATCH),
            'pro_decision_sha256': sha(PRO),
        },
        'limits': [
            'Two paired seeds on a historically exposed public-evaluation development panel.',
            'Different admission orders intentionally produce different completed and censored task sets.',
            'Unstarted and censored tasks remain zero in the full 86-output denominator per policy.',
            'Physical four-L4 validation and independent confirmation remain absent.',
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    OUT_MD.write_text(
        '# Challenge order versus random admission: exposed two-seed result\n\n'
        f"- Correct top-2 outputs: random treatments **{aggregate['treatment_top2_correct_outputs']}/86**, "
        f"challenge controls **{aggregate['challenge_top2_correct_outputs']}/86**.\n"
        f"- Official-equivalent top-2 points: random treatments "
        f"**{treatment_points:.2f}/60**, challenge controls **{control_points:.2f}/60**.\n"
        f"- Correct outputs per charged hour: random treatments **{treatment_rate:.2f}**, "
        f"challenge controls **{control_rate:.2f}**; delta **{pooled_gain:+.2f}/h**.\n"
        f"- Paired output-rate deltas: **{rate_deltas}**.\n"
        f"- Returned tasks: random treatments **{aggregate['treatment_complete_tasks']}/60**, "
        f"challenge controls **{aggregate['challenge_complete_tasks']}/60**.\n"
        f"- Strict cutoff audit across all four arms: **{deadline_valid}**.\n"
        f"- Preregistered development gate: **{'PASS' if gate_passes else 'FAIL'}**.\n\n"
        'This is exposed development evidence. Query labels stayed host-only; incomplete and '
        'unstarted outputs remain zero in the denominator.\n'
    )
    print(OUT)


if __name__ == '__main__':
    main()
