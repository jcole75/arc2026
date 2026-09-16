#!/usr/bin/env python3
"""Seal the two-seed all-multi versus mixed-panel validation summary."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from report_opencode_rescue_pair_20260915 import summarize

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
PLAN = ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_analysis_plan_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_result_20260915.md'

PAIRS = [
    {
        'seed': 20260918,
        'status_at_plan_freeze': 'retrospective_already_observed',
        'treatment': 'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1',
        'control': 'opencode_rlm27_ctx65k_n30_c15_allocation_reverse_random_seed20260918_20260915_v1',
    },
    {
        'seed': 20260919,
        'status_at_plan_freeze': 'prospective_neither_arm_started',
        'treatment': 'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1',
        'control': 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1',
    },
]


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def bundle(run_id: str) -> Path:
    return RUNS / f'{run_id}_prepared' / 'bundle'


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError('two-seed result already exists')
    analysis_plan = read(PLAN)
    if analysis_plan.get('status') != 'frozen_before_seed19_execution':
        raise RuntimeError('analysis plan is not frozen')
    if analysis_plan.get('pairs') != PAIRS:
        raise RuntimeError('pair identities changed after freeze')
    for evidence in analysis_plan.get('evidence', {}).values():
        path = ROOT / evidence['path']
        if sha(path) != evidence['sha256']:
            raise RuntimeError(f'frozen evidence changed: {path}')

    script_files = (
        'scripts/run_rlm_vision_pair.py',
        'scripts/eval_opencode_precommit_reconcile_arc2.py',
        'scripts/run_nvarc_opencode_fallback.py',
        'scripts/opencode_shared_dispatch.py',
    )
    script_hashes: dict[str, dict[str, str]] = {}
    rows = []
    for pair in PAIRS:
        treatment = summarize(pair['treatment'], expected_query_count=63)
        control = summarize(pair['control'], expected_query_count=43)
        treatment_plan = read(bundle(pair['treatment']) / 'PLAN.json')
        control_plan = read(bundle(pair['control']) / 'PLAN.json')
        invariants = (
            'seed', 'concurrency', 'task_count', 'external_budget_seconds',
            'root_context_size', 'root_output_limit', 'model', 'model_id',
            'compaction_policy', 'repeated_observation_guard',
            'repeated_observation_guard_policy', 'no_write_rescue_timeout',
            'no_write_rescue_variant', 'no_write_rescue_max_steps',
            'no_write_rescue_disable_thinking', 'solver_tool_first',
            'max_unmodified_solver_steps', 'query_labels_deployed',
            'query_outputs_on_remote',
        )
        mismatches = {
            key: [treatment_plan.get(key), control_plan.get(key)]
            for key in invariants if treatment_plan.get(key) != control_plan.get(key)
        }
        if mismatches:
            raise RuntimeError(f"seed {pair['seed']} invariant mismatch: {mismatches}")
        if treatment_plan.get('seed') != pair['seed']:
            raise RuntimeError(f"seed identity mismatch: {pair['seed']}")
        hashes = {}
        for name in script_files:
            left = sha(bundle(pair['treatment']) / name)
            right = sha(bundle(pair['control']) / name)
            if left != right:
                raise RuntimeError(f"seed {pair['seed']} code differs: {name}")
            hashes[name] = left
        script_hashes[str(pair['seed'])] = hashes
        treatment_rate = treatment['top2_correct_outputs_per_charged_hour']
        control_rate = control['top2_correct_outputs_per_charged_hour']
        rows.append({
            **pair,
            'treatment_summary': treatment,
            'control_summary': control,
            'top2_output_delta': treatment['top2_correct_outputs'] - control['top2_correct_outputs'],
            'top2_output_rate_delta': treatment_rate - control_rate,
            'top2_output_rate_ratio': treatment_rate / control_rate if control_rate else None,
        })

    treatment_hits = sum(row['treatment_summary']['top2_correct_outputs'] for row in rows)
    control_hits = sum(row['control_summary']['top2_correct_outputs'] for row in rows)
    treatment_hours = sum(row['treatment_summary']['charged_seconds'] for row in rows) / 3600.0
    control_hours = sum(row['control_summary']['charged_seconds'] for row in rows) / 3600.0
    treatment_rate = treatment_hits / treatment_hours
    control_rate = control_hits / control_hours
    aggregate_ratio = treatment_rate / control_rate if control_rate else None
    deltas = [row['top2_output_delta'] for row in rows]
    aggregate_task_contributions: dict[str, dict[str, int]] = {}
    for row in rows:
        treatment_rows = row['treatment_summary']['task_rows']
        control_rows = row['control_summary']['task_rows']
        for task_id in set(treatment_rows) | set(control_rows):
            contribution = aggregate_task_contributions.setdefault(
                task_id,
                {
                    'treatment_top2_correct_outputs': 0,
                    'control_top2_correct_outputs': 0,
                    'net_delta_contribution': 0,
                },
            )
            treatment_task_hits = int(treatment_rows.get(task_id, {}).get('top2_hits') or 0)
            control_task_hits = int(control_rows.get(task_id, {}).get('top2_hits') or 0)
            contribution['treatment_top2_correct_outputs'] += treatment_task_hits
            contribution['control_top2_correct_outputs'] += control_task_hits
            contribution['net_delta_contribution'] += treatment_task_hits - control_task_hits
    contribution_rows = [
        {'task_id': task_id, **values}
        for task_id, values in aggregate_task_contributions.items()
    ]
    contribution_rows.sort(
        key=lambda row: (row['net_delta_contribution'], row['task_id']), reverse=True
    )
    largest_contributor = contribution_rows[0]
    aggregate_delta_without_largest = (
        treatment_hits - control_hits - largest_contributor['net_delta_contribution']
    )
    if all(delta > 0 for delta in deltas) and aggregate_ratio is not None and aggregate_ratio >= 1.10:
        decision = ('goal_scale_consistent_two_seed_signal_requires_third_pair'
                    if aggregate_ratio >= 1.25 else
                    'promising_consistent_two_seed_signal_requires_third_pair')
    elif all(delta <= 0 for delta in deltas) and aggregate_ratio is not None and aggregate_ratio <= 1.0:
        decision = 'reject_all_multi_test_priority_after_two_nonpositive_pairs'
    else:
        decision = 'inconclusive_mixed_two_seed_result_requires_decision_specific_third_pair'

    result = {
        'schema': 'opencode-c15-multi-only-two-seed-result-v1',
        'status': 'terminal_host_scored_exposed_two_seed_validation',
        'generated_unix': time.time(),
        'comparison': 'all-multi-test admission versus same-seed mixed-panel admission',
        'pairs': rows,
        'aggregate': {
            'treatment_top2_correct_outputs': treatment_hits,
            'control_top2_correct_outputs': control_hits,
            'treatment_charged_hours': treatment_hours,
            'control_charged_hours': control_hours,
            'treatment_top2_correct_outputs_per_hour': treatment_rate,
            'control_top2_correct_outputs_per_hour': control_rate,
            'top2_output_delta': treatment_hits - control_hits,
            'top2_output_rate_ratio': aggregate_ratio,
            'pair_deltas': deltas,
            'task_delta_contributions': contribution_rows,
            'largest_net_delta_contributor': largest_contributor,
            'top2_output_delta_without_largest_net_contributor': aggregate_delta_without_largest,
        },
        'decision': decision,
        'promotion_authorized': False,
        'query_labels_deployed': False,
        'historically_exposed': True,
        'independent_confirmation': False,
        'target_runtime_validated': False,
        'analysis_plan_sha256': sha(PLAN),
        'matched_bundle_script_hashes': script_hashes,
        'limits': [
            'The seed-18 pair was already observed when the two-seed analysis was frozen.',
            'The policy changes panel membership, so task difficulty is part of the observed policy effect.',
            'Two exposed seeds do not establish population seed uncertainty or independent confirmation.',
            'All unreturned outputs remain zero in each full panel denominator.',
        ],
    }
    ratio_text = 'undefined' if aggregate_ratio is None else f'{aggregate_ratio:.3f}x'
    pair_lines = '\n'.join(
        f"- Seed {row['seed']}: all-multi {row['treatment_summary']['top2_correct_outputs']}/63; "
        f"mixed {row['control_summary']['top2_correct_outputs']}/43; delta {row['top2_output_delta']:+d}."
        for row in rows
    )
    md = f'''# Two-seed multi-test admission validation

{pair_lines}

- Aggregate: all-multi **{treatment_hits}** outputs in {treatment_hours:.3f} charged hours; mixed **{control_hits}** in {control_hours:.3f} hours.
- Correct-output rate ratio: **{ratio_text}**.
- Without largest aggregate net-delta contributor `{largest_contributor['task_id']}` ({largest_contributor['net_delta_contribution']:+d} net outputs): **{aggregate_delta_without_largest:+d} outputs**.
- Decision: **{decision}**.
'''
    atomic(OUT, json.dumps(result, indent=2, sort_keys=True) + '\n')
    atomic(OUT_MD, md)
    print(OUT)


if __name__ == '__main__':
    main()
