#!/usr/bin/env python3
"""Compare two sealed c15 admission-order pairs after both seeds terminate.

Uses host-only score receipts, not query labels. No incomplete run is silently
treated as a zero or as a final score.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random

from compare_opencode_score_time import load_curve


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
PANEL_SHA256 = 'c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2'
BUDGET = 3600.0
POLICY_KEYS = (
    'arms', 'autonomous_artifact_contract', 'compaction_policy', 'concurrency',
    'external_budget_seconds', 'expected_source_command', 'expected_source_image',
    'expected_source_mounts', 'kv_cache_bytes', 'max_unmodified_solver_steps',
    'model_id', 'no_write_rescue_disable_thinking', 'no_write_rescue_max_steps',
    'no_write_rescue_timeout', 'no_write_rescue_variant', 'query_count',
    'query_labels_deployed', 'root_context_size', 'root_output_limit',
    'seed', 'server_context_limit', 'solver_tool_first', 'task_count',
    'task_ids', 'task_order_seed',
)
PLAN_METADATA_KEYS = frozenset({
    'comparison_scope', 'container', 'experiment', 'job_order',
    'job_order_expected_task_ids', 'job_order_receipt_sha256',
    'predecessor', 'purpose', 'remote_bundle', 'remote_output',
    'run_id', 'source_bundle', 'source_run_id',
})
PAIRS = (
    ('seed20260910',
     'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1',
     'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'),
    ('seed20260911',
     'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
     'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1'),
)
OUTPUT = ROOT / 'docs/experiments/opencode_visible_sjf_two_seed_terminal_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(path: Path) -> str:
    """Match the observer's JSON-content digest, distinct from file-byte SHA."""
    payload = json.loads(path.read_text())
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def sealed_run(run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    bundle = RUNS / f'{run_id}_prepared/bundle'
    if not (run / 'TERMINAL').is_file():
        raise RuntimeError(f'{run_id} is not terminal; do not score a queued or running arm')
    if sha(bundle / 'challenges.json') != PANEL_SHA256:
        raise ValueError(f'{run_id}: panel changed')
    plan = json.loads((bundle / 'PLAN.json').read_text())
    if plan.get('run_id') != run_id:
        raise ValueError(f'{run_id}: plan identity changed')
    policy = {key: plan.get(key) for key in POLICY_KEYS}
    policy_sha = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    strict_plan = {key: value for key, value in plan.items() if key not in PLAN_METADATA_KEYS}
    strict_plan_sha = hashlib.sha256(json.dumps(strict_plan, sort_keys=True).encode()).hexdigest()
    budget_path, score_path = run / 'BUDGET_RESULT.json', run / 'HOST_SCORE.json'
    budget, score = json.loads(budget_path.read_text()), json.loads(score_path.read_text())
    if budget.get('status') != 'budget_censored' or score.get('run_id') != run_id:
        raise ValueError(f'{run_id}: invalid cutoff or score identity')
    if (budget.get('run_id') != run_id
            or abs((budget.get('cutoff_unix') or 0) - (budget.get('started_unix') or 0) - BUDGET) > 1
            or (budget.get('actual_elapsed_seconds') or 0) < BUDGET):
        raise ValueError(f'{run_id}: own-run startup-inclusive cutoff is not {BUDGET}s')
    if (score.get('labels_used_only_in_local_host_scorer') is not True
            or score.get('task_count') != 30 or score.get('query_count') != 43):
        raise ValueError(f'{run_id}: invalid host-scoring provenance or denominator')
    before, after = (budget.get(key, {}).get('files', {})
                     for key in ('pre_stop_snapshot', 'post_stop_snapshot'))
    sealed = {}
    for name in ('records.json', 'submission.json'):
        digest = before.get(name, {}).get('sha256')
        mirrored = run / 'text/pilot' / name
        if not digest or digest != after.get(name, {}).get('sha256') or digest != sha(mirrored):
            raise ValueError(f'{run_id}: unsealed {name}')
        sealed[name] = digest
    submission_path = run / 'text/pilot/submission.json'
    canonical = canonical_sha(submission_path)
    records = json.loads((run / 'text/pilot/records.json').read_text())
    if (score.get('submission_sha256') != canonical
            or records.get('metadata', {}).get('last_checkpoint_submission_sha256') != canonical):
        raise ValueError(f'{run_id}: score/records do not use sealed submission content')
    task_rows = score.get('task_rows') or []
    tasks = {row['task_id']: row for row in task_rows}
    if (len(task_rows) != 30 or len(tasks) != 30
            or sum(row['query_count'] for row in task_rows) != 43
            or sum(bool(row['complete']) for row in task_rows) != score['complete_tasks']
            or sum(row['top2_hits'] for row in task_rows) != score['top2_hits']
            or sum(row['top1_hits'] for row in task_rows) != score['top1_hits']):
        raise ValueError(f'{run_id}: task rows do not reconcile with score')
    planned_order = plan.get('job_order_expected_task_ids') or plan.get('task_ids')
    if (not isinstance(planned_order, list) or len(planned_order) != 30
            or len(set(planned_order)) != 30 or set(planned_order) != set(tasks)):
        raise ValueError(f'{run_id}: planned admission order does not match score panel')
    first_wave = planned_order[:plan['concurrency']]
    curve_path = run / 'score_curve.jsonl'
    curve = load_curve(curve_path)
    within = [row for row in curve if row['elapsed_seconds_approx'] <= BUDGET]
    if within and within[-1]['top2_hits'] > score['top2_hits']:
        raise ValueError(f'{run_id}: checkpoint exceeds sealed terminal score')
    if not within or within[-1]['top2_hits'] != score['top2_hits']:
        within.append({'elapsed_seconds_approx': BUDGET, 'top2_hits': score['top2_hits'],
                       'top1_hits': score['top1_hits'], 'complete_tasks': score['complete_tasks'],
                       'terminal_bound': True})
    return {
        'run_id': run_id, 'top1_hits': score['top1_hits'], 'top2_hits': score['top2_hits'],
        'top1_fully_solved_tasks': sum(row['top1_hits'] == row['query_count']
                                       for row in task_rows),
        'top2_fully_solved_tasks': sum(row['top2_hits'] == row['query_count']
                                       for row in task_rows),
        'complete_tasks': score['complete_tasks'], 'actual_elapsed_seconds': budget['actual_elapsed_seconds'],
        'frozen_policy_sha256': policy_sha, 'strict_plan_sha256': strict_plan_sha,
        'job_order': plan.get('job_order'),
        'first_wave': {
            'task_ids': first_wave,
            'returned_tasks': sum(bool(tasks[task]['complete']) for task in first_wave),
            'top2_hits': sum(tasks[task]['top2_hits'] for task in first_wave),
            'total_queries': sum(tasks[task]['query_count'] for task in first_wave),
            'note': ('Post-run descriptive outcome of planned first admissions; '
                     'censored and never-started later tasks are not unsolvable.'),
        },
        'task_hits': {task: row['top2_hits'] for task, row in tasks.items()},
        'task_complete': {task: row['complete'] for task, row in tasks.items()},
        'curve': within,
        'sources': {'plan_sha256': sha(bundle / 'PLAN.json'),
                    'budget_sha256': sha(budget_path), 'score_sha256': sha(score_path),
                    'curve_sha256': sha(curve_path), 'sealed_files': sealed,
                    'canonical_submission_sha256': canonical},
    }


def threshold_time(curve: list[dict], hits: int) -> dict | None:
    """Bound the first score that remains available through the cutoff."""
    for index, row in enumerate(curve):
        if row['top2_hits'] >= hits and all(later['top2_hits'] >= hits for later in curve[index:]):
            return {'after_seconds': curve[index - 1]['elapsed_seconds_approx'] if index else 0.0,
                    'by_seconds': row['elapsed_seconds_approx']}
    return None


def compare_pair(name: str, control: dict, treatment: dict) -> dict:
    if set(control['task_hits']) != set(treatment['task_hits']):
        raise ValueError(f'{name}: task panels differ')
    if (control['strict_plan_sha256'] != treatment['strict_plan_sha256']
            or control['job_order'] is not None or treatment['job_order'] != 'visible-sjf'):
        raise ValueError(f'{name}: treatment changes more than admission order')
    control_hits = control['top2_hits']
    threshold = math.ceil(1.25 * control_hits) if control_hits else None
    control_time = threshold_time(control['curve'], control_hits) if control_hits else None
    treatment_time = threshold_time(treatment['curve'], control_hits) if control_hits else None
    conservative_time_gain = (control_time is not None and treatment_time is not None
                              and treatment_time['by_seconds'] <= .8 * control_time['after_seconds'])
    coverage_groups = {}
    for label, c_done, t_done in (
        ('both_complete', True, True),
        ('control_only_complete', True, False),
        ('treatment_only_complete', False, True),
        ('neither_complete', False, False),
    ):
        tasks = [task for task in control['task_hits']
                 if bool(control['task_complete'][task]) is c_done
                 and bool(treatment['task_complete'][task]) is t_done]
        coverage_groups[label] = {
            'tasks': len(tasks),
            'control_top2_hits': sum(control['task_hits'][task] for task in tasks),
            'treatment_top2_hits': sum(treatment['task_hits'][task] for task in tasks),
        }
    return {
        'seed': name, 'control': {k: v for k, v in control.items() if k not in ('curve', 'task_hits', 'task_complete')},
        'treatment': {k: v for k, v in treatment.items() if k not in ('curve', 'task_hits', 'task_complete')},
        'top2_hit_delta': treatment['top2_hits'] - control['top2_hits'],
        'completed_task_delta': treatment['complete_tasks'] - control['complete_tasks'],
        'at_least_25_percent_more_hits': treatment['top2_hits'] >= threshold if threshold else None,
        'control_score_threshold': control_hits,
        'control_threshold_time_bound': control_time,
        'treatment_threshold_time_bound': treatment_time,
        'at_least_20_percent_faster_to_control_score_proven_by_bounds': conservative_time_gain,
        'coverage_groups': coverage_groups,
        'task_deltas': [
            {'task_id': task,
             'control_top2_hits': control['task_hits'][task],
             'treatment_top2_hits': treatment['task_hits'][task],
             'delta': treatment['task_hits'][task] - control['task_hits'][task],
             'control_complete': control['task_complete'][task],
             'treatment_complete': treatment['task_complete'][task]}
            for task in sorted(control['task_hits'])
            if (control['task_hits'][task] != treatment['task_hits'][task]
                or control['task_complete'][task] != treatment['task_complete'][task])
        ],
    }


def cluster_bootstrap(pairs: list[tuple[dict, dict]], samples: int = 10000) -> dict:
    tasks = sorted(pairs[0][0]['task_hits'])
    if any(sorted(c['task_hits']) != tasks or sorted(t['task_hits']) != tasks for c, t in pairs):
        raise ValueError('paired panels differ')
    per_task = [sum(t['task_hits'][task] - c['task_hits'][task] for c, t in pairs) / len(pairs)
                for task in tasks]
    rng = random.Random(20260914)
    estimates = sorted(sum(per_task[rng.randrange(len(tasks))] for _ in tasks) for _ in range(samples))
    return {
        'mean_30_task_panel_delta': sum(per_task),
        'conditional_task_cluster_bootstrap_95_percent_interval': [
            estimates[int(.025 * samples)], estimates[int(.975 * samples) - 1]],
        'resamples': samples, 'task_clusters': len(tasks), 'paired_seeds': len(pairs),
        'seed': 20260914,
        'caveat': ('Resamples tasks while holding the observed seeds fixed. It does not '
                   'estimate across-seed uncertainty or establish an independent confirmation.'),
    }


def main() -> None:
    pairs = []
    details = []
    for seed, control_id, treatment_id in PAIRS:
        control, treatment = sealed_run(control_id), sealed_run(treatment_id)
        pairs.append((control, treatment))
        details.append(compare_pair(seed, control, treatment))
    result = {
        'schema': 'opencode-visible-sjf-two-seed-terminal-v1',
        'status': 'two_exposed_diagnostic_pairs_not_independent_confirmation',
        'budget_seconds': BUDGET, 'panel_sha256': PANEL_SHA256,
        'pairs': details, 'task_clustered_uncertainty': cluster_bootstrap(pairs),
        'decision_limit': ('Do not promote from two stochastic exposed-panel pairs. '
                           'Inspect complete traces and add a third seed if effect remains plausible.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
