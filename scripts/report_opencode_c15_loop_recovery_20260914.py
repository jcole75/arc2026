#!/usr/bin/env python3
"""Fail-closed host-score comparison for the queued loop-recovery arm."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from report_opencode_visible_sjf_two_seed_20260914 import sealed_run, threshold_time
from summarize_opencode_repetition_recovery import summarize as summarize_recoveries


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'
OUTPUT = ROOT / 'docs/experiments/opencode_c15_loop_recovery_terminal_20260914.json'
MODULE = 'src/modules/opencode_arc_efficiency.py'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path: Path) -> dict[str, str]:
    rows = {}
    for line in path.read_text().splitlines():
        digest, name = line.split('  ', 1)
        if name in rows:
            raise ValueError(f'duplicate manifest path: {name}')
        rows[name] = digest
    return rows


def main() -> None:
    control = sealed_run(CONTROL)
    treatment = sealed_run(TREATMENT)
    recovery = summarize_recoveries(ROOT / 'eval_out' / TREATMENT)
    if control['frozen_policy_sha256'] != treatment['frozen_policy_sha256']:
        raise ValueError('compared arms differ in model, serving, panel, order, seed or charged policy')
    control_bundle = RUNS / f'{CONTROL}_prepared/bundle'
    treatment_bundle = RUNS / f'{TREATMENT}_prepared/bundle'
    for bundle in (control_bundle, treatment_bundle):
        import subprocess
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    a, b = manifest(control_bundle / 'SHA256SUMS'), manifest(treatment_bundle / 'SHA256SUMS')
    if set(a) != set(b) or {name for name in a if a[name] != b[name]} != {'PLAN.json', MODULE}:
        raise ValueError('frozen bundle differs beyond plan metadata and recovery module')
    if set(control['task_hits']) != set(treatment['task_hits']):
        raise ValueError('task panel differs')
    c_hits, t_hits = control['top2_hits'], treatment['top2_hits']
    c_bound = threshold_time(control['curve'], c_hits) if c_hits else None
    t_bound = threshold_time(treatment['curve'], c_hits) if c_hits else None
    result = {
        'schema': 'opencode-c15-loop-recovery-terminal-v1',
        'scope': 'one historical seed-matched public30 diagnostic, not independent confirmation',
        'control_run_id': CONTROL,
        'treatment_run_id': TREATMENT,
        'control': {k: control[k] for k in ('top1_hits', 'top2_hits', 'complete_tasks',
                                           'actual_elapsed_seconds', 'sources')},
        'treatment': {k: treatment[k] for k in ('top1_hits', 'top2_hits', 'complete_tasks',
                                               'actual_elapsed_seconds', 'sources')},
        'top2_delta': t_hits - c_hits,
        'top1_delta': treatment['top1_hits'] - control['top1_hits'],
        'complete_task_delta': treatment['complete_tasks'] - control['complete_tasks'],
        'at_least_25_percent_more_top2_at_same_budget': t_hits >= 1.25 * c_hits if c_hits else None,
        'control_threshold_time_bound': c_bound,
        'treatment_threshold_time_bound': t_bound,
        'conservative_20_percent_faster_to_control_score': (
            t_bound['by_seconds'] <= .8 * c_bound['after_seconds']
            if c_bound and t_bound else None
        ),
        'task_deltas': [
            {'task_id': task, 'control_hits': control['task_hits'][task],
             'treatment_hits': treatment['task_hits'][task],
             'control_complete': control['task_complete'][task],
             'treatment_complete': treatment['task_complete'][task]}
            for task in sorted(control['task_hits'])
            if (control['task_hits'][task] != treatment['task_hits'][task]
                or control['task_complete'][task] != treatment['task_complete'][task])
        ],
        'completed_task_recoveries': {
            'tasks_with_trigger': sum(row['recovery_count'] > 0 for row in recovery['task_rows']),
            'trigger_receipts': sum(row['recovery_count'] for row in recovery['task_rows']),
            'task_rows': [row for row in recovery['task_rows'] if row['recovery_count'] > 0],
            'records_sha256': recovery['records_sha256'],
            'limit': 'Completed task records only; censored scratch must be audited separately.',
        },
        'bundle_evidence': {
            'control_manifest_sha256': sha(control_bundle / 'SHA256SUMS'),
            'treatment_manifest_sha256': sha(treatment_bundle / 'SHA256SUMS'),
            'control_module_sha256': a[MODULE], 'treatment_module_sha256': b[MODULE],
            'changed_manifest_paths': ['PLAN.json', MODULE],
        },
        'causal_limit': (
            'The detector threshold and fingerprint are unchanged, but the recovery message both '
            'adds call identification and drops the old schema/REPL reminders. One stochastic run '
            'cannot isolate call identification or establish a replicated score-time gain.'
        ),
        'curves': {'control': control['curve'], 'treatment': treatment['curve']},
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
