#!/usr/bin/env python3
"""Sealed, host-scored optional-DSL comparison against the c15 control."""
from __future__ import annotations

import json
from pathlib import Path

from report_opencode_visible_sjf_two_seed_20260914 import sealed_run, sha, threshold_time


ROOT = Path(__file__).resolve().parents[1]
CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
TREATMENT_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
USAGE = ROOT / 'docs/experiments/opencode_generic_dsl_terminal_use_20260914.json'
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_terminal_comparison_20260914.json'


def main() -> None:
    control, treatment = sealed_run(CONTROL_ID), sealed_run(TREATMENT_ID)
    if (control['frozen_policy_sha256'] != treatment['frozen_policy_sha256']
            or control['job_order'] is not None or treatment['job_order'] is not None):
        raise ValueError('optional DSL comparison changes a frozen policy field or task order')
    if set(control['task_hits']) != set(treatment['task_hits']):
        raise ValueError('optional DSL comparison task set differs')
    usage = json.loads(USAGE.read_text())
    if (usage.get('run_id') != TREATMENT_ID or usage.get('run_status') != 'budget_censored'
            or usage.get('charged_seconds', 0) < 3600
            or usage.get('details_inspected') != treatment['complete_tasks']
            or usage.get('official_top2_hits') != treatment['top2_hits']):
        raise ValueError('terminal DSL-use audit missing, stale or score-inconsistent')
    details = usage.get('rows') or []
    if (len({row['task_id'] for row in details}) != len(details)
            or sum(bool(row['actual_dsl_use_observed']) for row in details)
            != usage['tasks_with_actual_dsl_use']):
        raise ValueError('DSL-use audit rows do not reconcile')
    threshold = control['top2_hits']
    result = {
        'schema': 'opencode-optional-generic-dsl-terminal-v1',
        'status': 'single_exposed_seed_diagnostic_not_approval',
        'control': {k: v for k, v in control.items() if k not in ('curve', 'task_hits', 'task_complete')},
        'treatment': {k: v for k, v in treatment.items() if k not in ('curve', 'task_hits', 'task_complete')},
        'top2_hit_delta': treatment['top2_hits'] - control['top2_hits'],
        'completed_task_delta': treatment['complete_tasks'] - control['complete_tasks'],
        'control_score_threshold': threshold,
        'control_threshold_time_bound': threshold_time(control['curve'], threshold),
        'treatment_threshold_time_bound': threshold_time(treatment['curve'], threshold),
        'tasks_with_actual_dsl_use': usage['tasks_with_actual_dsl_use'],
        'quickstart_reads': sum(row['quickstart_argument_calls'] for row in details),
        'dsl_source_reads': sum(row['dsl_source_argument_calls'] for row in details),
        'dsl_import_calls': sum(row['dsl_import_argument_calls'] for row in details),
        'terminal_usage_audit_sha256': sha(USAGE),
        'task_deltas': [
            {'task_id': task, 'control_hits': control['task_hits'][task],
             'treatment_hits': treatment['task_hits'][task],
             'control_complete': control['task_complete'][task],
             'treatment_complete': treatment['task_complete'][task]}
            for task in sorted(control['task_hits'])
            if (control['task_hits'][task] != treatment['task_hits'][task]
                or control['task_complete'][task] != treatment['task_complete'][task])
        ],
        'interpretation_limit': (
            'One stochastic exposed-panel comparison cannot isolate a causal quality gain. '
            'A score change on tasks that never imported the library is not evidence of '
            'a primitive-use benefit. Audit all root/helper traces and replicate before promotion.'
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
