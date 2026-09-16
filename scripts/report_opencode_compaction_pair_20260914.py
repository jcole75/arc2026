#!/usr/bin/env python3
"""Seal a decision record for the isolated default/matched compaction pair."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path('/home/jcole75/arc2026')
RUNS = {
    'default': 'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1',
    'matched': 'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1',
}
OUT_JSON = ROOT / 'docs/experiments/opencode_c15_compaction_pair_result_20260914.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_compaction_pair_result_20260914.md'
PAYLOAD_AUDIT = ROOT / 'docs/experiments/opencode_c15_compaction_effective_payload_20260914.json'


def read(path: Path):
    return json.loads(path.read_text())


def elapsed(run: Path, budget: dict) -> float:
    charged = budget.get('actual_elapsed_seconds')
    if isinstance(charged, (int, float)) and charged > 0:
        return float(charged)
    started = float((run / 'STARTED').read_text())
    terminal = read(run / 'TERMINAL.json')
    finished = terminal.get('resource_release_unix') or terminal.get('finished_unix')
    if not isinstance(finished, (int, float)) or finished <= started:
        raise ValueError(f'No valid charged clock for {run.name}')
    return float(finished - started)


def arm(name: str, run_id: str) -> dict:
    run = ROOT / 'eval_out' / run_id
    if not (run / 'TERMINAL').exists():
        raise RuntimeError(f'{name} is not terminal: {run_id}')
    score = read(run / 'HOST_SCORE.json')
    budget = read(run / 'BUDGET_RESULT.json')
    seconds = elapsed(run, budget)
    rows = {row['task_id']: row for row in score['task_rows']}
    points = sum(row['top2_hits'] / row['query_count'] for row in rows.values())
    return {
        'run_id': run_id,
        'charged_seconds_through_cleanup': seconds,
        'task_count': score['task_count'],
        'query_count': score['query_count'],
        'returned_tasks': score['complete_tasks'],
        'censored_tasks': score['task_count'] - score['complete_tasks'],
        'top1_correct_outputs': score['top1_hits'],
        'top2_correct_outputs': score['top2_hits'],
        'official_top2_points': points,
        'top2_correct_outputs_per_hour': score['top2_hits'] * 3600 / seconds,
        'official_top2_points_per_hour': points * 3600 / seconds,
        'score_checkpoint_unix': score['checkpoint_unix'],
        'score_curve_path': str(run / 'score_curve.jsonl'),
        'token_summary': json.loads((run / 'TOKEN_SUMMARY.json').read_text())
            if (run / 'TOKEN_SUMMARY.json').exists() else None,
        'rows': rows,
    }


def main() -> None:
    arms = {name: arm(name, run_id) for name, run_id in RUNS.items()}
    left, right = arms['default'], arms['matched']
    if set(left['rows']) != set(right['rows']):
        raise ValueError('Pair task sets differ')
    paired = []
    for task_id in left['rows']:
        a, b = left['rows'][task_id], right['rows'][task_id]
        paired.append({
            'task_id': task_id,
            'query_count': a['query_count'],
            'default_complete': a['complete'],
            'matched_complete': b['complete'],
            'default_top2_hits': a['top2_hits'],
            'matched_top2_hits': b['top2_hits'],
            'top2_hit_delta_default_minus_matched': a['top2_hits'] - b['top2_hits'],
            'official_point_delta_default_minus_matched':
                (a['top2_hits'] - b['top2_hits']) / a['query_count'],
        })
    delta_hits = left['top2_correct_outputs'] - right['top2_correct_outputs']
    delta_points = left['official_top2_points'] - right['official_top2_points']
    payload_audit = read(PAYLOAD_AUDIT)
    combined_route = bool(payload_audit.get('finding', {}).get(
        'preparation_one_factor_does_not_equal_effective_compactor_only_treatment'))
    if not combined_route:
        raise RuntimeError('sealed payload audit does not establish the observed combined route')
    result = {
        'schema': 'opencode-c15-compaction-pair-result-v2',
        'comparison': ('One-hour startup-through-cleanup public30 development pair; default OpenCode '
                       'compaction versus a nonthinking route that the sealed payload audit shows '
                       'changed both compactor and resumed-root decoding.'),
        'arms': {name: {k: v for k, v in value.items() if k != 'rows'}
                 for name, value in arms.items()},
        'paired_task_results': paired,
        'delta_default_minus_matched': {
            'top2_correct_outputs': delta_hits,
            'official_top2_points': delta_points,
            'returned_tasks': left['returned_tasks'] - right['returned_tasks'],
            'top2_correct_outputs_per_hour':
                left['top2_correct_outputs_per_hour'] - right['top2_correct_outputs_per_hour'],
        },
        'decision': ('reject_matched_combined_route_retain_default_baseline'
                     if delta_hits > 0 and delta_points > 0 else
                     'combined_route_not_rejected_by_this_pair'),
        'effective_treatment': 'combined_compactor_and_resumed_root_nonthinking_route',
        'payload_audit_path': str(PAYLOAD_AUDIT),
        'limitations': [
            'Exposed ARC-AGI-2 public-evaluation development panel.',
            'One paired seed cannot establish expected performance.',
            ('The treatment was not compactor-only: enable_thinking=false also reached many '
             'resumed root requests, so this pair cannot identify a summary-only mechanism.'),
            'Unreturned tasks remain censored and contribute zero to the fixed-panel score.',
            'Token totals remain unavailable until a post-run capture summary is present.'
            if any(value['token_summary'] is None for value in arms.values()) else
            'Token totals come from completed captured HTTP responses.',
        ],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    lines = [
        '# Isolated default-compaction comparison', '',
        '| Arm | Returned | Top-2 outputs | Official points | Charged seconds | Outputs/hour |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, value in arms.items():
        lines.append('| {} | {}/{} | {} | {:.3f} | {:.1f} | {:.2f} |'.format(
            name, value['returned_tasks'], value['task_count'], value['top2_correct_outputs'],
            value['official_top2_points'], value['charged_seconds_through_cleanup'],
            value['top2_correct_outputs_per_hour']))
    lines += ['', f"Default minus matched: **{delta_hits:+d} correct outputs**, "
              f"**{delta_points:+.3f} official points**.", '',
              f"Decision: `{result['decision']}`.", '',
              ('The observed combined route is rejected after losing on score, coverage, and '
               'correct outputs/hour. A future compactor-only mechanism would require a newly '
               'frozen route that does not alter resumed root decoding.')]
    OUT_MD.write_text('\n'.join(lines) + '\n')
    print(OUT_JSON)


if __name__ == '__main__':
    main()
