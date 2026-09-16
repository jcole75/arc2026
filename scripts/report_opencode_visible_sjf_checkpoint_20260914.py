#!/usr/bin/env python3
"""Save a hash-stable host-score checkpoint comparison for the live SJF arm."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from compare_opencode_score_time import compare


ROOT = Path(__file__).resolve().parents[1]
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'
OUTPUT = ROOT / 'docs/experiments/opencode_visible_sjf_vs_c15_checkpoint_20260914.json'


def load_snapshot(run_id: str) -> tuple[list[dict], dict]:
    path = ROOT / 'eval_out' / run_id / 'score_curve.jsonl'
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or any(row['run_id'] != run_id for row in rows):
        raise ValueError(f'invalid score curve: {path}')
    first = {(row['task_id'], row['query_count']) for row in rows[0]['task_rows']}
    if len(first) != 30 or sum(q for _, q in first) != 43:
        raise ValueError(f'wrong panel: {path}')
    prev_time = -1.0
    prev_hits = -1
    for row in rows:
        panel = {(item['task_id'], item['query_count']) for item in row['task_rows']}
        if panel != first or row.get('labels_used_only_in_local_host_scorer') is not True:
            raise ValueError(f'panel or scoring provenance changed: {path}')
        elapsed = row['elapsed_seconds_approx']
        hits = row['top2_hits']
        if elapsed <= prev_time or hits < prev_hits or hits > 43:
            raise ValueError(f'nonmonotonic score curve: {path}')
        prev_time, prev_hits = elapsed, hits
    return rows, {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
                  'bytes': len(raw), 'checkpoints': len(rows)}


def main() -> None:
    control, control_source = load_snapshot(CONTROL)
    treatment, treatment_source = load_snapshot(TREATMENT)
    result = compare(control, treatment, 3600.0, [1800.0, 2400.0, 2700.0, 3600.0])
    treatment_run = ROOT / 'eval_out' / TREATMENT
    budget_path = treatment_run / 'BUDGET_RESULT.json'
    final_score_path = treatment_run / 'HOST_SCORE.json'
    sealed_terminal = None
    if (treatment_run / 'TERMINAL').is_file() and budget_path.is_file() and final_score_path.is_file():
        budget = json.loads(budget_path.read_text())
        score = json.loads(final_score_path.read_text())
        before = budget.get('pre_stop_snapshot', {}).get('files', {})
        after = budget.get('post_stop_snapshot', {}).get('files', {})
        if budget.get('status') != 'budget_censored':
            raise ValueError('terminal status is not a sealed budget cutoff')
        source_files = {}
        for name in ('records.json', 'submission.json'):
            digest = before.get(name, {}).get('sha256')
            if not digest or digest != after.get(name, {}).get('sha256'):
                raise ValueError(f'unsealed cutoff artifact: {name}')
            local_path = treatment_run / 'text/pilot' / name
            if hashlib.sha256(local_path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'local mirror differs from sealed cutoff: {name}')
            source_files[name] = {'path': str(local_path), 'sha256': digest}
        if (score.get('labels_used_only_in_local_host_scorer') is not True
                or score.get('query_count') != 43 or score.get('task_count') != 30):
            raise ValueError('invalid host final score provenance or denominator')
        sealed_terminal = {'status': budget['status'],
                           'actual_elapsed_seconds': budget['actual_elapsed_seconds'],
                           'top1_hits': score['top1_hits'], 'top2_hits': score['top2_hits'],
                           'complete_tasks': score['complete_tasks'],
                           'files': source_files}
    control_2400 = max((row for row in control if row['elapsed_seconds_approx'] <= 2400),
                       key=lambda row: row['elapsed_seconds_approx'])
    treatment_2400 = max((row for row in treatment if row['elapsed_seconds_approx'] <= 2400),
                         key=lambda row: row['elapsed_seconds_approx'])
    control_tasks = {row['task_id']: row for row in control_2400['task_rows']}
    treatment_tasks = {row['task_id']: row for row in treatment_2400['task_rows']}
    task_deltas = []
    for task_id in sorted(control_tasks):
        old, new = control_tasks[task_id], treatment_tasks[task_id]
        if old['complete'] != new['complete'] or old['top2_hits'] != new['top2_hits']:
            task_deltas.append({'task_id': task_id,
                                'control_complete': old['complete'],
                                'treatment_complete': new['complete'],
                                'control_top2_hits': old['top2_hits'],
                                'treatment_top2_hits': new['top2_hits']})
    result.update({
        'status': ('terminal_first_pair_not_replicated' if sealed_terminal else
                   'interim_treatment_running_not_terminal_or_replicated'),
        'sealed_treatment_terminal': sealed_terminal,
        'sources': {'control': control_source, 'treatment': treatment_source},
        'query_labels_deployed_to_solver': False,
        'selection_policy': 'visible-sjf from visible grid features only',
        'task_decomposition_at_observed_checkpoints_below_2400': {
            'control_seconds': control_2400['elapsed_seconds_approx'],
            'treatment_seconds': treatment_2400['elapsed_seconds_approx'],
            'control_complete_tasks': sum(row['complete'] for row in control_tasks.values()),
            'treatment_complete_tasks': sum(row['complete'] for row in treatment_tasks.values()),
            'changed_task_rows': task_deltas,
            'caveat': 'Outcomes combine changed admission with stochastic trajectories; not a causal attribution.',
        },
    })
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
