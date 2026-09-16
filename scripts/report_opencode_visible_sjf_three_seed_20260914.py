#!/usr/bin/env python3
"""Fail-closed three-pair admission-order report on the exposed public30 panel."""
from __future__ import annotations

import json
from pathlib import Path

from report_opencode_visible_sjf_two_seed_20260914 import (
    BUDGET, PANEL_SHA256, PAIRS, cluster_bootstrap, compare_pair, sealed_run,
)


ROOT = Path(__file__).resolve().parents[1]
THIRD_PAIR = (
    'seed20260912',
    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
)
OUTPUT = ROOT / 'docs/experiments/opencode_visible_sjf_three_seed_terminal_20260914.json'


def main() -> None:
    compared = []
    sealed_pairs = []
    for seed, control_id, treatment_id in (*PAIRS, THIRD_PAIR):
        control, treatment = sealed_run(control_id), sealed_run(treatment_id)
        compared.append(compare_pair(seed, control, treatment))
        sealed_pairs.append((control, treatment))
    control_hits = sum(control['top2_hits'] for control, _ in sealed_pairs)
    treatment_hits = sum(treatment['top2_hits'] for _, treatment in sealed_pairs)
    control_top1_hits = sum(control['top1_hits'] for control, _ in sealed_pairs)
    treatment_top1_hits = sum(treatment['top1_hits'] for _, treatment in sealed_pairs)
    result = {
        'schema': 'opencode-visible-sjf-three-seed-terminal-v1',
        'status': 'three_exposed_diagnostic_pairs_not_independent_confirmation',
        'budget_seconds_per_arm': BUDGET,
        'panel_sha256': PANEL_SHA256,
        'pairs': compared,
        'aggregate': {
            'control_top1_hits_across_three_run_hours': control_top1_hits,
            'treatment_top1_hits_across_three_run_hours': treatment_top1_hits,
            'control_top2_hits_across_three_run_hours': control_hits,
            'treatment_top2_hits_across_three_run_hours': treatment_hits,
            'top2_delta': treatment_hits - control_hits,
            'control_top1_fully_solved_tasks_across_three_runs': sum(
                control['top1_fully_solved_tasks'] for control, _ in sealed_pairs),
            'treatment_top1_fully_solved_tasks_across_three_runs': sum(
                treatment['top1_fully_solved_tasks'] for _, treatment in sealed_pairs),
            'control_top2_fully_solved_tasks_across_three_runs': sum(
                control['top2_fully_solved_tasks'] for control, _ in sealed_pairs),
            'treatment_top2_fully_solved_tasks_across_three_runs': sum(
                treatment['top2_fully_solved_tasks'] for _, treatment in sealed_pairs),
            'control_hits_per_startup_inclusive_hour': control_hits / len(sealed_pairs),
            'treatment_hits_per_startup_inclusive_hour': treatment_hits / len(sealed_pairs),
            'positive_seeds': sum(row['top2_hit_delta'] > 0 for row in compared),
            'negative_seeds': sum(row['top2_hit_delta'] < 0 for row in compared),
            'tied_seeds': sum(row['top2_hit_delta'] == 0 for row in compared),
        },
        'task_clustered_uncertainty': cluster_bootstrap(sealed_pairs),
        'decision_limit': (
            'Three seeds on the same exposed panel are replication evidence only. '
            'Audit complete traces, score-time curves and an unexposed confirmation panel '
            'before promotion; task-bootstrap bounds condition on these seeds.'
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
