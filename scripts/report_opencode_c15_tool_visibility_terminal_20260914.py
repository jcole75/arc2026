#!/usr/bin/env python3
"""Fail-closed host-score comparison for the queued tool-visibility pair."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess

from report_opencode_visible_sjf_two_seed_20260914 import sealed_run, threshold_time
from verify_opencode_c15_tool_visibility_payload_20260914 import (
    CONTROL, TREATMENT, OUTPUT as FORWARDED,
)


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
PREPARED = ROOT / 'docs/experiments/opencode_c15_tool_visibility_pair_preparation_20260914.json'
OUTPUT = ROOT / 'docs/experiments/opencode_c15_tool_visibility_terminal_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(bundle: Path) -> dict[str, str]:
    rows = {}
    for line in (bundle / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if name in rows:
            raise ValueError(f'duplicate bundle file: {name}')
        rows[name] = digest
    return rows


def main() -> None:
    prepared = json.loads(PREPARED.read_text())
    if (prepared['status'] != 'prepared_not_dispatched_or_scored'
            or prepared['control_run_id'] != CONTROL
            or prepared['treatment_run_id'] != TREATMENT
            or prepared['code_identical_between_pair'] is not True):
        raise ValueError('preparation identity changed')
    payload = json.loads(FORWARDED.read_text())
    if (payload.get('status') != 'forwarded_payload_mechanism_verified_not_score_result'
            or payload.get('control_run_id') != CONTROL
            or payload.get('treatment_run_id') != TREATMENT):
        raise ValueError('forwarded GH200 payload not verified')
    control_bundle = RUNS / f'{CONTROL}_prepared/bundle'
    treatment_bundle = RUNS / f'{TREATMENT}_prepared/bundle'
    for bundle in (control_bundle, treatment_bundle):
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    a, b = manifest(control_bundle), manifest(treatment_bundle)
    if set(a) != set(b) or {name for name in a if a[name] != b[name]} != {'PLAN.json'}:
        raise ValueError('paired bundles differ beyond plan metadata/flag')
    control, treatment = sealed_run(CONTROL), sealed_run(TREATMENT)
    if (control['frozen_policy_sha256'] != treatment['frozen_policy_sha256']
            or set(control['task_hits']) != set(treatment['task_hits'])):
        raise ValueError('paired runs differ in protected policy or task panel')
    c_hits, t_hits = control['top2_hits'], treatment['top2_hits']
    c_time = threshold_time(control['curve'], c_hits) if c_hits else None
    t_time = threshold_time(treatment['curve'], c_hits) if c_hits else None
    result = {
        'schema': 'opencode-c15-tool-visibility-terminal-v1',
        'status': 'single_exposed_panel_pair_not_independent_confirmation',
        'control_run_id': CONTROL, 'treatment_run_id': TREATMENT,
        'control': {key: control[key] for key in ('top1_hits', 'top2_hits', 'complete_tasks',
                                                'actual_elapsed_seconds', 'sources')},
        'treatment': {key: treatment[key] for key in ('top1_hits', 'top2_hits', 'complete_tasks',
                                                    'actual_elapsed_seconds', 'sources')},
        'top1_delta': treatment['top1_hits'] - control['top1_hits'],
        'top2_delta': t_hits - c_hits,
        'complete_task_delta': treatment['complete_tasks'] - control['complete_tasks'],
        'at_least_25_percent_more_top2_at_same_budget': t_hits >= math.ceil(1.25*c_hits) if c_hits else None,
        'control_threshold_time_bound': c_time, 'treatment_threshold_time_bound': t_time,
        'conservative_20_percent_faster_to_control_score': (
            t_time['by_seconds'] <= .8*c_time['after_seconds'] if c_time and t_time else None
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
        'curves': {'control': control['curve'], 'treatment': treatment['curve']},
        'bundle_manifests': {'control_sha256': sha(control_bundle / 'SHA256SUMS'),
                             'treatment_sha256': sha(treatment_bundle / 'SHA256SUMS')},
        'forwarded_payload_receipt_sha256': sha(FORWARDED),
        'causal_limit': ('Identical-code bundles isolate this permission flag within one stochastic '
                         'exposed-panel pair. Replicate and audit traces before promotion.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
