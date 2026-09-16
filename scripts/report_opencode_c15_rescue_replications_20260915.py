#!/usr/bin/env python3
"""Report the three-seed rescue comparison after every fresh arm is terminal."""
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
PAIR = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json'
ISOLATION = ROOT / 'docs/experiments/opencode_c15_rescue_only_result_20260915.json'
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'
DISPATCH = ROOT / 'docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json'
WIRE = ROOT / 'docs/experiments/opencode_c15_rescue_replication_wire_audit_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_rescue_three_seed_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_rescue_three_seed_result_20260915.md'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def delta(treatment: dict, control: dict) -> dict:
    return {
        'top2_correct_outputs': treatment['top2_correct_outputs'] - control['top2_correct_outputs'],
        'official_top2_points': treatment['official_top2_points'] - control['official_top2_points'],
        'complete_tasks': treatment['complete_tasks'] - control['complete_tasks'],
        'charged_seconds': treatment['charged_seconds'] - control['charged_seconds'],
        'top2_correct_outputs_per_charged_hour': (
            treatment['top2_correct_outputs'] * 3600 / treatment['charged_seconds']
            - control['top2_correct_outputs'] * 3600 / control['charged_seconds']
        ),
        'official_top2_points_per_charged_hour': (
            treatment['official_top2_points'] * 3600 / treatment['charged_seconds']
            - control['official_top2_points'] * 3600 / control['charged_seconds']
        ),
    }


def pair_row(seed: int, treatment_name: str, treatment: dict,
             control_name: str, control: dict) -> dict:
    if treatment['panel_sha256'] != control['panel_sha256']:
        raise RuntimeError(f'seed {seed}: panel mismatch')
    contributions = {}
    for task_id in sorted(control['task_rows']):
        left, right = treatment['task_rows'][task_id], control['task_rows'][task_id]
        if int(left['query_count']) != int(right['query_count']):
            raise RuntimeError(f'seed {seed}/{task_id}: query denominator mismatch')
        count = int(left['query_count'])
        contributions[task_id] = (
            int(left.get('top2_hits') or 0) - int(right.get('top2_hits') or 0)
        ) / count
    return {
        'seed': seed,
        'treatment_name': treatment_name,
        'control_name': control_name,
        'treatment': treatment,
        'control': control,
        'delta_treatment_minus_control': delta(treatment, control),
        'task_official_point_contributions': contributions,
    }


def combined_rate(runs: list[dict], key: str) -> float:
    seconds = sum(float(run['charged_seconds']) for run in runs)
    return sum(float(run[key]) for run in runs) * 3600 / seconds


def complete_sum(runs: list[dict], key: str) -> int | None:
    values = [run.get(key) for run in runs]
    return sum(values) if all(type(value) is int for value in values) else None


def combine_mechanism_breakdowns(runs: list[dict]) -> dict:
    combined = {'returned_tasks': 0, 'censored_or_missing_tasks': 0,
                'returned_task_categories': {}}
    for run in runs:
        breakdown = run.get('mechanism_task_breakdown') or {}
        combined['returned_tasks'] += int(breakdown.get('returned_tasks') or 0)
        combined['censored_or_missing_tasks'] += int(
            breakdown.get('censored_or_missing_tasks') or 0
        )
        for name, row in (breakdown.get('returned_task_categories') or {}).items():
            target = combined['returned_task_categories'].setdefault(name, {})
            for key, value in row.items():
                if type(value) is int:
                    target[key] = int(target.get(key) or 0) + value
    combined['interpretation_limit'] = (
        'Post-hoc sums of realized returned paths; not task counterfactuals or causal effects.'
    )
    return combined


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError('three-seed rescue result already exists')
    base = read(PAIR)
    isolation = read(ISOLATION)
    prereg = read(PREREG)
    dispatch = read(DISPATCH)
    branch = dispatch.get('branch')
    if (dispatch.get('status') != 'selected_branch_queued_not_scored'
            or branch not in {'rescue_only_vs_on', 'on_vs_off'}
            or isolation.get('replication_decision', {}).get('branch') != branch
            or isolation.get('mechanical_isolation', {}).get('valid') is not True
            or prereg.get('same_seed_terminal_score_read_by_this_script') is not False):
        raise RuntimeError('dispatch, isolation, or preregistration gate failed')
    dispatched = dispatch.get('runs') or []
    if len(dispatched) != 4 or len({int(row['seed']) for row in dispatched}) != 2:
        raise RuntimeError('fresh replication receipt must contain two full pairs')
    wire = read(WIRE)
    if (wire.get('status') != 'all_four_first_waves_match'
            or {r['current_run_id'] for r in wire.get('arms', [])}
            != {r['run_id'] for r in dispatched}):
        raise RuntimeError('forwarded-request audit missing or does not match dispatched arms')
    fresh = {row['run_id']: summarize(row['run_id']) for row in dispatched}
    try:
        base_off = summarize(str(base['off']['run_id']))
        base_on = summarize(str(base['on']['run_id']))
        isolation_run = summarize(str(isolation['run']['run_id']))
    except (KeyError, TypeError) as exc:
        raise RuntimeError('prior pair/isolation run identity missing') from exc
    grouped: dict[int, dict[str, dict]] = {}
    for row in dispatched:
        grouped.setdefault(int(row['seed']), {})[str(row['arm'])] = fresh[row['run_id']]

    pairs = []
    if branch == 'rescue_only_vs_on':
        treatment_name, control_name = 'rescue_only', 'on'
        pairs.append(pair_row(20260910, treatment_name, isolation_run,
                              control_name, base_on))
    else:
        treatment_name, control_name = 'on', 'off'
        pairs.append(pair_row(20260910, treatment_name, base_on,
                              control_name, base_off))
    for seed in sorted(grouped):
        arms = grouped[seed]
        if set(arms) != {treatment_name, control_name}:
            raise RuntimeError(f'seed {seed}: wrong arm set {sorted(arms)}')
        pairs.append(pair_row(seed, treatment_name, arms[treatment_name],
                              control_name, arms[control_name]))
    if [row['seed'] for row in pairs] != [20260910, 20260915, 20260916]:
        raise RuntimeError('three fixed seeds not present')

    for row in pairs:
        row['matched_elapsed_observations'] = {
            name: summarize_curve(ROOT, row[name]['run_id'])
            for name in ('treatment', 'control')
        }

    task_sums = {
        task_id: sum(row['task_official_point_contributions'][task_id] for row in pairs)
        for task_id in pairs[0]['task_official_point_contributions']
    }
    largest_task = max(task_sums, key=lambda task_id: abs(task_sums[task_id]))
    total_point_delta = sum(row['delta_treatment_minus_control']['official_top2_points'] for row in pairs)
    without_largest = total_point_delta - task_sums[largest_task]
    treatment_runs = [row['treatment'] for row in pairs]
    control_runs = [row['control'] for row in pairs]
    deltas = [row['delta_treatment_minus_control']['official_top2_points'] for row in pairs]
    rate_deltas = [
        row['delta_treatment_minus_control']['top2_correct_outputs_per_charged_hour']
        for row in pairs
    ]
    treatment_output_rate = combined_rate(treatment_runs, 'top2_correct_outputs')
    control_output_rate = combined_rate(control_runs, 'top2_correct_outputs')
    pooled_rate_gain = treatment_output_rate - control_output_rate
    result = {
        'schema': 'opencode-c15-rescue-three-seed-result-v1',
        'status': 'terminal_host_scored_exposed_development_replication',
        'generated_unix': time.time(),
        'branch': branch,
        'treatment_name': treatment_name,
        'control_name': control_name,
        'seeds': [row['seed'] for row in pairs],
        'pairs': pairs,
        'forwarded_request_audit': {
            'path': str(WIRE), 'sha256': sha(WIRE), 'status': wire['status'],
            'scope': wire['limit'],
        },
        'aggregate': {
            'treatment_top2_correct_outputs': sum(run['top2_correct_outputs'] for run in treatment_runs),
            'control_top2_correct_outputs': sum(run['top2_correct_outputs'] for run in control_runs),
            'total_query_outputs_per_policy': sum(run['query_count'] for run in treatment_runs),
            'treatment_official_top2_points': sum(run['official_top2_points'] for run in treatment_runs),
            'control_official_top2_points': sum(run['official_top2_points'] for run in control_runs),
            'treatment_top2_outputs_per_charged_hour': treatment_output_rate,
            'control_top2_outputs_per_charged_hour': control_output_rate,
            'pooled_top2_outputs_per_charged_hour_gain': pooled_rate_gain,
            'treatment_official_points_per_charged_hour': combined_rate(treatment_runs, 'official_top2_points'),
            'control_official_points_per_charged_hour': combined_rate(control_runs, 'official_top2_points'),
            'treatment_complete_tasks': sum(run['complete_tasks'] for run in treatment_runs),
            'control_complete_tasks': sum(run['complete_tasks'] for run in control_runs),
            'treatment_censored_tasks': sum(run['censored_tasks'] for run in treatment_runs),
            'control_censored_tasks': sum(run['censored_tasks'] for run in control_runs),
            'treatment_top1_fully_solved_tasks': sum(run['top1_fully_solved_tasks'] for run in treatment_runs),
            'control_top1_fully_solved_tasks': sum(run['top1_fully_solved_tasks'] for run in control_runs),
            'treatment_top2_fully_solved_tasks': sum(run['top2_fully_solved_tasks'] for run in treatment_runs),
            'control_top2_fully_solved_tasks': sum(run['top2_fully_solved_tasks'] for run in control_runs),
            'treatment_rescue_task_executions': sum(run['rescue_task_count'] for run in treatment_runs),
            'control_rescue_task_executions': sum(run['rescue_task_count'] for run in control_runs),
            'treatment_mechanism_task_breakdown': combine_mechanism_breakdowns(treatment_runs),
            'control_mechanism_task_breakdown': combine_mechanism_breakdowns(control_runs),
            'treatment_total_tokens': complete_sum(treatment_runs, 'total_tokens'),
            'control_total_tokens': complete_sum(control_runs, 'total_tokens'),
            'treatment_token_usage_incomplete_runs': sum(bool(run.get('token_usage_incomplete')) for run in treatment_runs),
            'control_token_usage_incomplete_runs': sum(bool(run.get('token_usage_incomplete')) for run in control_runs),
            'official_point_deltas_by_seed': deltas,
            'top2_output_rate_differences_by_seed': rate_deltas,
            'positive_output_rate_seed_count': sum(value > 0 for value in rate_deltas),
            'positive_seed_count': sum(value > 0 for value in deltas),
            'tie_seed_count': sum(value == 0 for value in deltas),
            'negative_seed_count': sum(value < 0 for value in deltas),
            'total_official_point_delta': total_point_delta,
            'largest_aggregate_task_contributor': {
                'task_id': largest_task,
                'treatment_minus_control_points': task_sums[largest_task],
            },
            'total_point_delta_without_largest_task': without_largest,
            'development_rate_gate': {
                'minimum_pooled_gain_outputs_per_hour': 1.0,
                'observed_pooled_gain_outputs_per_hour': pooled_rate_gain,
                'both_fresh_paired_rate_differences_positive': all(value > 0 for value in rate_deltas[1:]),
                'passes': pooled_rate_gain >= 1.0 and all(value > 0 for value in rate_deltas[1:]),
                'scope': 'exposed development evidence only; not promotion',
            },
        },
        'decision': 'pending GPT-6 Pro results adjudication; no automatic promotion',
        'pro_review_required': True,
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'evidence': {
            'pair_sha256': sha(PAIR),
            'isolation_sha256': sha(ISOLATION),
            'preregistration_sha256': sha(PREREG),
            'dispatch_sha256': sha(DISPATCH),
        },
        'limits': [
            'Three paired sampling seeds on one exposed public30 development panel.',
            'Concurrent-serving seed variation is represented by whole-run pairs, not task counterfactual labels.',
            'An unexposed confirmation30 and physical four-L4 validation remain required before promotion.',
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    aggregate = result['aggregate']
    OUT_MD.write_text(
        '# Rescue policy: three-seed exposed development replication\n\n'
        f"- Contrast: **{treatment_name} minus {control_name}**.\n"
        f"- Official top-2 point deltas by seed: **{deltas}**.\n"
        f"- Aggregate points: treatment **{aggregate['treatment_official_top2_points']:.2f}**, "
        f"control **{aggregate['control_official_top2_points']:.2f}**.\n"
        f"- Correct outputs per charged hour: treatment "
        f"**{aggregate['treatment_top2_outputs_per_charged_hour']:.2f}**, control "
        f"**{aggregate['control_top2_outputs_per_charged_hour']:.2f}**.\n"
        f"- Total point delta after removing largest aggregate task contributor: "
        f"**{without_largest:+.2f}**.\n\n"
        'This is exposed-panel evidence. GPT-6 Pro adjudication, an unexposed confirmation30, and '
        'physical four-L4 validation remain required before promotion. Query labels remained host-only.\n'
    )
    print(OUT)


if __name__ == '__main__':
    main()
