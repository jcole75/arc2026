#!/usr/bin/env python3
"""Compare the sealed c15 tool-visibility pair after both own-run cutoffs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from report_opencode_visible_sjf_two_seed_20260914 import (
    ROOT, RUNS, sealed_run, threshold_time,
)


CONTROL = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1'
PAYLOAD = ROOT / 'docs/experiments/opencode_c15_tool_visibility_forwarded_payload_20260914.json'
COMBINED_PAYLOAD = ROOT / 'docs/experiments/opencode_tool_pruning_payload_confounds_20260914.json'
OUTPUT = ROOT / 'docs/experiments/opencode_c15_tool_visibility_terminal_20260914.json'
METADATA_KEYS = {
    'container', 'experiment', 'predecessor', 'remote_bundle', 'remote_output',
    'run_id',
}


def frozen_plan(run_id: str) -> dict:
    return json.loads((RUNS / f'{run_id}_prepared/bundle/PLAN.json').read_text())


def compare() -> dict:
    plans = {name: frozen_plan(name) for name in (CONTROL, TREATMENT)}
    control_plan, treatment_plan = plans[CONTROL], plans[TREATMENT]
    differing = {key for key in control_plan.keys() | treatment_plan.keys()
                 if control_plan.get(key) != treatment_plan.get(key)}
    if differing - METADATA_KEYS != {'prune_unused_opencode_tools'}:
        raise ValueError(f'not an isolated tool-visibility pair: {sorted(differing)}')
    if (control_plan.get('prune_unused_opencode_tools') is not False
            or treatment_plan.get('prune_unused_opencode_tools') is not True):
        raise ValueError('tool visibility direction changed')
    payload_path = COMBINED_PAYLOAD if COMBINED_PAYLOAD.exists() else PAYLOAD
    payload = json.loads(payload_path.read_text())
    combined = payload_path == COMBINED_PAYLOAD
    expected_status = ('combined_intervention_verified_not_isolated_schema_pruning' if combined
                       else 'forwarded_payload_mechanism_verified_not_score_result')
    if (payload.get('status') != expected_status
            or payload.get('control_run_id') != CONTROL
            or payload.get('treatment_run_id') != TREATMENT):
        raise ValueError('forwarded payload gate is missing or mismatched')
    if combined:
        if payload.get('original_schema_only_gate_passed') is not False or not payload.get('pairs'):
            raise ValueError('combined payload evidence does not preserve the failed original gate')
        for pair in payload['pairs']:
            if (pair['control']['without_tools_and_catalog_sha256']
                    != pair['treatment']['without_tools_and_catalog_sha256']):
                raise ValueError('other payload changes beyond tools and skill catalog')
    else:
        rows = payload['rows']
        if (rows[CONTROL]['payload_without_tools_sha256']
                != rows[TREATMENT]['payload_without_tools_sha256']):
            raise ValueError('matched initial task payload differs beyond tool visibility')
    control, treatment = sealed_run(CONTROL), sealed_run(TREATMENT)
    if set(control['task_hits']) != set(treatment['task_hits']):
        raise ValueError('task panel differs')
    target = control['top2_hits']
    c_time = threshold_time(control['curve'], target) if target else None
    t_time = threshold_time(treatment['curve'], target) if target else None
    faster = bool(c_time and t_time
                  and t_time['by_seconds'] <= 0.8 * c_time['after_seconds'])
    return {
        'schema': 'opencode-c15-tool-visibility-terminal-v1',
        'status': 'single_exposed_diagnostic_pair_not_promotion',
        'observed_intervention': (payload['observed_intervention'] if combined else 'tool schemas only'),
        'original_schema_only_gate_passed': not combined,
        'preexisting_control_io_overlap': 'Archive I/O overlapped startup; overlap duration is not measured slowdown.',
        'control_run_id': CONTROL, 'treatment_run_id': TREATMENT,
        'frozen_plan_differences': sorted(differing),
        'forwarded_payload_evidence_path': str(payload_path),
        'forwarded_payload_gate_sha256': hashlib.sha256(payload_path.read_bytes()).hexdigest(),
        'control': {k: v for k, v in control.items()
                    if k not in ('task_hits', 'task_complete', 'curve')},
        'treatment': {k: v for k, v in treatment.items()
                      if k not in ('task_hits', 'task_complete', 'curve')},
        'top2_delta': treatment['top2_hits'] - control['top2_hits'],
        'correct_outputs_per_actual_hour': {
            'control': control['top2_hits'] * 3600 / control['actual_elapsed_seconds'],
            'treatment': treatment['top2_hits'] * 3600 / treatment['actual_elapsed_seconds'],
        },
        'at_least_25_percent_more_hits': (
            treatment['top2_hits'] >= math.ceil(1.25 * target) if target else None),
        'control_score_threshold': target,
        'control_threshold_time_bound': c_time,
        'treatment_threshold_time_bound': t_time,
        'at_least_20_percent_faster_to_control_score_proven_by_bounds': faster,
        'task_deltas': [
            {'task_id': task, 'control_hits': control['task_hits'][task],
             'treatment_hits': treatment['task_hits'][task],
             'control_complete': control['task_complete'][task],
             'treatment_complete': treatment['task_complete'][task]}
            for task in sorted(control['task_hits'])
            if (control['task_hits'][task] != treatment['task_hits'][task]
                or control['task_complete'][task] != treatment['task_complete'][task])
        ],
        'decision_limit': ('One exposed-panel seed and matched initial requests do not establish a reliable gain. '
                           'The observed catalog omission prevents schema-only attribution, and control startup '
                           'overlapped archive I/O. The bounded Pro review is complete; any promising treatment '
                           'still needs clean paired replication and independent confirmation before promotion.'),
    }


def main() -> None:
    OUTPUT.write_text(json.dumps(compare(), indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
