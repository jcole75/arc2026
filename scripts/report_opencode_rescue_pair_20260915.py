#!/usr/bin/env python3
"""Seal the matched rescue-OFF versus rescue-ON public30 result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
OFF_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1'
ON_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
OUT_JSON = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.md'


def read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'unreadable required evidence: {path}') from exc
    if not isinstance(value, dict):
        raise RuntimeError(f'required evidence is not an object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_complete_ids(records: list[dict], challenges: dict) -> set[str]:
    seen = {task_id: set() for task_id in challenges}
    invalid = set()
    for row in records:
        task_id = row.get('task_id')
        if task_id not in challenges:
            continue
        count = len(challenges[task_id].get('test', []))
        index = row.get('test_index', 0 if count == 1 else None)
        if type(index) is not int or not 0 <= index < count:
            invalid.add(task_id)
        else:
            seen[task_id].add(index)
    return {task_id for task_id, indices in seen.items()
            if task_id not in invalid and indices == set(range(len(challenges[task_id].get('test', []))))}


def validate_budget_result(budget: dict, *, external_budget: float,
                           completed_tasks: int, task_count: int,
                           allowed_nonstandard_statuses: tuple[str, ...] = ()) -> None:
    """Accept either a sealed cutoff or a sealed natural full-panel completion."""
    elapsed = float(budget['actual_elapsed_seconds'])
    status = budget.get('status')
    if budget.get('terminal_marker_observed') is not True:
        raise RuntimeError('terminal marker was not observed')
    if status == 'budget_censored':
        if budget.get('natural_completion') is not False or elapsed < external_budget:
            raise RuntimeError('budget-censored accounting is inconsistent')
        return
    if status == 'natural_complete':
        if (budget.get('natural_completion') is not True
                or budget.get('completed_marker_observed') is not True
                or completed_tasks != task_count
                or elapsed > external_budget):
            raise RuntimeError('natural-completion accounting is inconsistent')
        return
    # Some explicitly preregistered mechanism pilots terminate the generation
    # child as soon as their rejection boundary is met.  Their generic budget
    # controller records that intentional early stop as infrastructure_failure.
    # Keep the default strict; a caller must opt in and separately preserve the
    # raw status/reason rather than silently treating it as a normal completion.
    if status in allowed_nonstandard_statuses:
        if budget.get('natural_completion') is not False or elapsed > external_budget:
            raise RuntimeError('nonstandard terminal accounting is inconsistent')
        return
    raise RuntimeError(f'unrecognized terminal budget status: {status!r}')


def mechanism_task_breakdown(records: list[dict], task_rows: dict[str, dict]) -> dict:
    """Describe where returned outputs arose without treating it as causality."""
    grouped: dict[str, list[dict]] = {}
    for row in records:
        task_id = str(row.get('task_id') or '')
        if task_id in task_rows:
            grouped.setdefault(task_id, []).append(row)
    categories = {
        name: {'tasks': 0, 'query_outputs': 0, 'top2_correct_outputs': 0,
               'top2_fully_solved_tasks': 0,
               'source_changed_after_first_candidate': 0}
        for name in (
            'primary_without_rescue',
            'rescue_first_candidate_training_pass',
            'rescue_then_thinking_repair_final_pass',
            'rescue_other_final_training_pass',
            'rescue_final_training_fail',
        )
    }
    for task_id, rows in grouped.items():
        base = rows[0]
        signatures = {
            (
                row.get('no_write_rescue_ran'),
                row.get('training_ok_final'),
                tuple(stage.get('name') for stage in (row.get('stages') or [])),
                json.dumps(next((stage.get('model_result', {}).get('first_candidate_stop')
                                 for stage in (row.get('stages') or [])
                                 if stage.get('name') == 'no_write_rescue'), None), sort_keys=True),
                hashlib.sha256(str(row.get('solver_source_final') or '').encode()).hexdigest(),
            )
            for row in rows
        }
        if len(signatures) != 1:
            raise RuntimeError(f'{task_id}: mechanism trace differs across query rows')
        rescue = base.get('no_write_rescue_ran') is True
        final_pass = base.get('training_ok_final') is True
        signature = signatures.pop()
        stage_names = signature[2]
        first_candidate = json.loads(signature[3]) if signature[3] != 'null' else None
        final_source_sha = signature[4]
        first_captured = bool(first_candidate and first_candidate.get('captured') is True)
        first_pass = bool(first_candidate and first_candidate.get('training_passed') is True)
        first_source_sha = first_candidate.get('source_sha256') if first_candidate else None
        if not rescue:
            category = 'primary_without_rescue'
        elif first_captured and first_pass:
            category = 'rescue_first_candidate_training_pass'
        elif final_pass and 'first_candidate_thinking_repair' in stage_names:
            category = 'rescue_then_thinking_repair_final_pass'
        elif final_pass:
            category = 'rescue_other_final_training_pass'
        else:
            category = 'rescue_final_training_fail'
        score = task_rows[task_id]
        query_count = int(score.get('query_count') or 0)
        hits = int(score.get('top2_hits') or 0)
        if len(rows) != query_count:
            raise RuntimeError(f'{task_id}: records/query denominator mismatch')
        bucket = categories[category]
        bucket['tasks'] += 1
        bucket['query_outputs'] += query_count
        bucket['top2_correct_outputs'] += hits
        bucket['top2_fully_solved_tasks'] += hits == query_count and query_count > 0
        bucket['source_changed_after_first_candidate'] += bool(
            first_source_sha and first_source_sha != final_source_sha
        )
    return {
        'returned_task_categories': categories,
        'returned_tasks': len(grouped),
        'censored_or_missing_tasks': len(task_rows) - len(grouped),
        'interpretation_limit': (
            'Post-hoc accounting of realized returned trajectories. Categories are not '
            'counterfactual treatment effects and host scores were never model-facing.'
        ),
    }


def summarize(run_id: str, *, expected_query_count: int = 43,
              allowed_nonstandard_statuses: tuple[str, ...] = ()) -> dict:
    run = ROOT / 'eval_out' / run_id
    bundle = Path('/media/jcole75/8T/arc2026-runs') / f'{run_id}_prepared/bundle'
    if not (run / 'TERMINAL').is_file() or not (run / 'OBSERVER_TERMINAL.json').is_file():
        raise RuntimeError(f'{run_id} is not terminal and fully observed')
    plan = read(bundle / 'PLAN.json')
    score = read(run / 'HOST_SCORE.json')
    budget = read(run / 'BUDGET_RESULT.json')
    records_payload = read(run / 'text/pilot/records.json')
    token_path = (run / 'TOKEN_SUMMARY_PER_TASK.json'
                  if (run / 'TOKEN_SUMMARY_PER_TASK.json').is_file()
                  else run / 'TOKEN_SUMMARY.json')
    token_summary = read(token_path)
    challenges = read(bundle / 'challenges.json')
    if plan.get('query_labels_deployed') is not False:
        raise RuntimeError('query-label isolation is not proven')
    if sha(bundle / 'challenges.json') != plan.get('challenge_sha256'):
        raise RuntimeError('panel hash mismatch')
    rows = score.get('task_rows') or []
    if (len(rows) != 30
            or sum(int(row.get('query_count') or 0) for row in rows) != expected_query_count):
        raise RuntimeError('score denominator mismatch')
    records = records_payload.get('records') or []
    completed = task_complete_ids(records, challenges)
    elapsed = float(budget['actual_elapsed_seconds'])
    validate_budget_result(
        budget,
        external_budget=float(plan['external_budget_seconds']),
        completed_tasks=len(completed),
        task_count=len(challenges),
        allowed_nonstandard_statuses=allowed_nonstandard_statuses,
    )
    task_rows = {str(row['task_id']): row for row in rows}
    top1_hits = sum(int(row.get('top1_hits') or 0) for row in rows)
    top2_hits = sum(int(row.get('top2_hits') or 0) for row in rows)
    top1_points = sum(int(row.get('top1_hits') or 0) / int(row['query_count']) for row in rows)
    top2_points = sum(int(row.get('top2_hits') or 0) / int(row['query_count']) for row in rows)
    top1_solved_tasks = sum(int(row.get('top1_hits') or 0) == int(row['query_count']) for row in rows)
    top2_solved_tasks = sum(int(row.get('top2_hits') or 0) == int(row['query_count']) for row in rows)
    rescue_tasks = {
        str(row.get('task_id')) for row in records
        if row.get('no_write_rescue_ran') is True and row.get('task_id') in challenges
    }
    return {
        'run_id': run_id,
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'panel_sha256': sha(bundle / 'challenges.json'),
        'status': budget['status'],
        'charged_seconds': elapsed,
        'task_count': 30,
        'query_count': expected_query_count,
        'complete_tasks': len(completed),
        'censored_tasks': 30 - len(completed),
        'top1_correct_outputs': top1_hits,
        'top2_correct_outputs': top2_hits,
        'official_top1_points': top1_points,
        'official_top2_points': top2_points,
        'top1_fully_solved_tasks': top1_solved_tasks,
        'top2_fully_solved_tasks': top2_solved_tasks,
        'top2_correct_outputs_per_charged_hour': top2_hits * 3600 / elapsed,
        'official_top2_points_per_charged_hour': top2_points * 3600 / elapsed,
        'rescue_task_count': len(rescue_tasks),
        'rescue_task_ids': sorted(rescue_tasks),
        'mechanism_task_breakdown': mechanism_task_breakdown(records, task_rows),
        'input_tokens': token_summary.get('input_tokens'),
        'output_tokens': token_summary.get('output_tokens'),
        'total_tokens': token_summary.get('total_tokens'),
        'token_usage_incomplete': token_summary.get('token_usage_incomplete'),
        'token_summary_sha256': sha(token_path),
        'per_task_token_usage': token_summary.get('per_task_usage'),
        'per_task_attribution_available': token_summary.get('per_task_attribution_available', False),
        'unassigned_token_usage': token_summary.get('unassigned_usage'),
        'task_rows': task_rows,
        'score_curve_path': str(run / 'score_curve.jsonl'),
        'query_labels_deployed': False,
    }


def main() -> None:
    preparation = read(ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_preparation_20260915.json')
    dispatch = read(ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_dispatch_20260915.json')
    if (preparation.get('code_and_fixtures_identical_between_pair') is not True
            or dispatch.get('status') != 'queued_not_scored'):
        raise RuntimeError('pair identity or dispatch receipt is invalid')
    off = summarize(OFF_ID)
    on = summarize(ON_ID)
    if off['panel_sha256'] != on['panel_sha256']:
        raise RuntimeError('paired panels differ')
    contributions = []
    for task_id in sorted(off['task_rows']):
        off_row, on_row = off['task_rows'][task_id], on['task_rows'][task_id]
        count = int(off_row['query_count'])
        if count != int(on_row['query_count']):
            raise RuntimeError('task query denominator differs')
        delta = (int(off_row.get('top2_hits') or 0) - int(on_row.get('top2_hits') or 0)) / count
        if delta:
            contributions.append({'task_id': task_id, 'off_minus_on_official_top2_points': delta})
    result = {
        'schema': 'opencode-c15-rescue-on-off-pair-result-v1',
        'status': 'terminal_host_scored_development_result',
        'generated_unix': time.time(),
        'comparison': 'no-write rescue OFF minus ON',
        'off': off,
        'on': on,
        'delta': {
            'top2_correct_outputs': off['top2_correct_outputs'] - on['top2_correct_outputs'],
            'official_top2_points': off['official_top2_points'] - on['official_top2_points'],
            'complete_tasks': off['complete_tasks'] - on['complete_tasks'],
            'charged_seconds': off['charged_seconds'] - on['charged_seconds'],
            'top2_correct_outputs_per_charged_hour': (off['top2_correct_outputs_per_charged_hour']
                                                       - on['top2_correct_outputs_per_charged_hour']),
        },
        'task_contributions': contributions,
        'largest_absolute_task_contribution': max((abs(row['off_minus_on_official_top2_points'])
                                                   for row in contributions), default=0),
        'decision': 'pending GPT-6 Pro adjudication and replication decision',
        'limits': [
            'Single paired sampling seed on an exposed public30 development panel.',
            'Host scoring is retrospective and was unavailable to generation.',
            'No causal claim or promotion is made before Pro review and any warranted replication.',
        ],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    OUT_MD.write_text(
        '# No-write rescue OFF versus ON: terminal public30 result\n\n'
        f"- Rescue OFF: **{off['top2_correct_outputs']}/43 top-2 outputs**, "
        f"{off['official_top2_points']:.2f}/30 official-equivalent points, "
        f"{off['complete_tasks']}/30 tasks complete in {off['charged_seconds']:.1f}s.\n"
        f"- Rescue ON: **{on['top2_correct_outputs']}/43 top-2 outputs**, "
        f"{on['official_top2_points']:.2f}/30 official-equivalent points, "
        f"{on['complete_tasks']}/30 tasks complete in {on['charged_seconds']:.1f}s.\n"
        f"- OFF minus ON: **{result['delta']['top2_correct_outputs']:+d} outputs**, "
        f"{result['delta']['official_top2_points']:+.2f} official-equivalent points, "
        f"{result['delta']['complete_tasks']:+d} completed tasks.\n\n"
        'This is a single-seed exposed development comparison. The decision remains pending GPT-6 Pro '
        'adjudication and a replication decision. Query labels stayed in the host scorer.\n'
    )
    print(OUT_JSON)


if __name__ == '__main__':
    main()
