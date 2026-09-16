#!/usr/bin/env python3
"""Measure visible-cell-count/runtime association on six sealed public30 runs.

Only returned tasks have observed task seconds; this is descriptive and
cannot infer the duration or solvability of censored tasks.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modules'))
from nvarc_opencode_ensemble import visible_task_cost
from report_opencode_visible_sjf_three_seed_20260914 import PAIRS, THIRD_PAIR
from report_opencode_visible_sjf_two_seed_20260914 import ROOT, RUNS, sealed_run


OUTPUT = ROOT / 'docs/experiments/opencode_visible_size_returned_runtime_20260914.json'


def main() -> None:
    rows = []
    for seed, control_id, treatment_id in (*PAIRS, THIRD_PAIR):
        for policy, run_id in (('challenge', control_id), ('visible-sjf', treatment_id)):
            seal = sealed_run(run_id)
            challenges = json.loads((RUNS / f'{run_id}_prepared/bundle/challenges.json').read_text())
            records = json.loads((ROOT / f'eval_out/{run_id}/text/pilot/records.json').read_text())['records']
            by_task = {}
            for record in records:
                task_id = record['task_id']
                seconds = record['seconds']
                if task_id in by_task and by_task[task_id] != seconds:
                    raise ValueError(f'{run_id}: duplicate query records disagree on task seconds')
                by_task[task_id] = seconds
            if len(by_task) != seal['complete_tasks'] or not set(by_task) <= set(challenges):
                raise ValueError(f'{run_id}: returned task set does not reconcile')
            costs = [visible_task_cost(challenges[task_id])[0] for task_id in by_task]
            seconds = list(by_task.values())
            rho = spearmanr(costs, seconds)
            rows.append({
                'seed': seed, 'policy': policy, 'run_id': run_id,
                'returned_tasks': len(by_task),
                'spearman_rho_visible_cells_vs_returned_task_seconds': float(rho.statistic),
                'two_sided_p_descriptive': float(rho.pvalue),
                'observed_only': True,
            })
    result = {
        'schema': 'opencode-visible-size-returned-runtime-v1',
        'panel': 'exposed public30 / 43 query outputs',
        'rows': rows,
        'caveat': ('Only returned tasks have observed seconds. Correlations are selected by '
                   'the admission and one-hour cutoff policies; six runs repeat task IDs. '
                   'These are not independent samples, causal effects, or estimates for '
                   'censored task durations.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
