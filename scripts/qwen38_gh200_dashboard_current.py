"""Read-only, host-scored dashboard adapter for GH200 model and prompt runs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUN_PREFIX = 'qwen38_{}_gh200_opencode_n30_c16_hour_20260913_v1'
PREPARED = Path('/media/jcole75/8T/arc2026-runs')
REPLICATION_RUNS = {
    'r0on_on_seed15': 'opencode_rlm27_ctx65k_n30_c15_r0on_on_seed20260915_replication_20260915_v1',
    'r0on_rescue_only_seed15': 'opencode_rlm27_ctx65k_n30_c15_r0on_rescue_only_seed20260915_replication_20260915_v1',
    'r0on_rescue_only_seed16': 'opencode_rlm27_ctx65k_n30_c15_r0on_rescue_only_seed20260916_replication_20260915_v1',
    'r0on_on_seed16': 'opencode_rlm27_ctx65k_n30_c15_r0on_on_seed20260916_replication_20260915_v1',
    'onoff_off_seed15': 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260915_replication_20260915_v1',
    'onoff_on_seed15': 'opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260915_replication_20260915_v1',
    'onoff_on_seed16': 'opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260916_replication_20260915_v1',
    'onoff_off_seed16': 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1',
}
REPLICATION_TITLES = {
    key: ('NVFP4/vLLM · c15 fresh replication · '
          + ('full rescue ON' if '_on_' in key else
             'rescue only, repair disabled' if 'rescue_only' in key else
             'rescue OFF')
          + ' · seed ' + ('20260915' if key.endswith('seed15') else '20260916'))
    for key in REPLICATION_RUNS
}
TRANSFER_RUNS = {
    'transfer_on_seed17': 'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260917_pair_20260915_v1',
    'transfer_off_seed17': 'opencode_rlm27_ctx65k_n30_c15_transfer_off_seed20260917_pair_20260915_v1',
    'transfer_off_seed18': 'opencode_rlm27_ctx65k_n30_c15_transfer_off_seed20260918_pair_20260915_v1',
    'transfer_on_seed18': 'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1',
}
TRANSFER_TITLES = {
    key: ('NVFP4/vLLM · c15 exposed transfer30 · rescue '
          + ('ON' if '_on_' in key else 'OFF')
          + ' · seed ' + ('20260917' if key.endswith('seed17') else
                          '20260919' if key.endswith('seed19') else '20260918'))
    for key in TRANSFER_RUNS
}
ALLOCATION_RUNS = {
    'allocation_challenge_seed17': 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1',
    'allocation_random_seed17': 'opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1',
    'allocation_reverse_random_seed18': 'opencode_rlm27_ctx65k_n30_c15_allocation_reverse_random_seed20260918_20260915_v1',
    'allocation_challenge_seed18': 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1',
    'allocation_challenge_seed19': 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1',
}
ALLOCATION_TITLES = {
    key: ('NVFP4/vLLM · c15 task allocation · '
          + ('reverse random' if 'reverse_random' in key else
             'seeded random' if '_random_' in key else 'challenge order')
          + ' · seed ' + ('20260917' if key.endswith('seed17') else
                          '20260919' if key.endswith('seed19') else '20260918'))
    for key in ALLOCATION_RUNS
}
MULTI_ONLY_RUNS = {
    'allocation_mtf_second_candidate_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_mtf_second_candidate_seed20260918_20260916_v1',
    'allocation_mtf_unmod6_rescue600_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_mtf_unmod6_rescue600_seed20260918_20260916_v1',
    'allocation_mtf_unmod2_rescue600_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_mtf_unmod2_rescue600_seed20260918_20260916_v1',
    'allocation_mtf_unmod2_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_mtf_unmod2_seed20260918_20260916_v1',
    'allocation_multi_test_first_seed23':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260923_20260916_v1',
    'allocation_multi_test_first_seed22':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260922_20260916_v1',
    'allocation_multi_test_first_seed21':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260921_20260916_v1',
    'original_n30_s2700_r261_repeat':
        'opencode_original_n30_s2700_r261_repeat_20260916',
    'allocation_multi_only_preserve12_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1',
    'multi_only_compact_skill_seed18':
        'opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1',
    'allocation_multi_only_preserve12_seed19':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1',
    'second_guess_diff_30min_seed20':
        'opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v5',
    'first_candidate_receipt_control_seed19_v6':
        'opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_control_seed20260919_20260915_v6',
    'first_candidate_receipt_treatment_seed19_v6':
        'opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_seed20260919_20260915_v6',
    'first_candidate_receipt_treatment_replication_seed20':
        'opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_replication_seed20260920_20260915_v1',
    'first_candidate_receipt_control_replication_seed20':
        'opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_control_replication_seed20260920_20260915_v1',
    'allocation_multi_test_first_seed18':
        'opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1',
}
MULTI_ONLY_TITLES = {
    'allocation_mtf_second_candidate_seed18':
        'NVFP4/vLLM · c15 multi-test-first · post-code second candidate · seed 18',
    'allocation_mtf_unmod6_rescue600_seed18':
        'NVFP4/vLLM · c15 multi-test-first · unmod=6 + rescue 600s/8 · seed 18 A/B',
    'allocation_mtf_unmod2_rescue600_seed18':
        'NVFP4/vLLM · c15 multi-test-first · unmod=2 + rescue 600s/8 · seed 18 A/B',
    'allocation_mtf_unmod2_seed18':
        'NVFP4/vLLM · c15 multi-test-first · unmod=2 unbounded rescue · seed 18 A/B',
    'allocation_multi_test_first_seed23':
        'NVFP4/vLLM · c15 multi-test-first admission · seed 20260923',
    'allocation_multi_test_first_seed22':
        'NVFP4/vLLM · c15 multi-test-first admission · seed 20260922',
    'allocation_multi_test_first_seed21':
        'NVFP4/vLLM · c15 multi-test-first admission · seed 20260921',
    'original_n30_s2700_r261_repeat':
        'Original OpenCode · n30 · 45 min stage + 4.4 min rescue repeat',
    'allocation_multi_only_preserve12_seed18':
        'NVFP4/vLLM · c15 all-multi-test allocation · retains current 12 · all three-test tasks',
    'multi_only_compact_skill_seed18':
        'NVFP4/vLLM · c15 all-multi-test · compact ARC guidance treatment',
    'allocation_multi_only_preserve12_seed19':
        'NVFP4/vLLM · c15 all-multi-test clean replication · seed 20260919',
    'second_guess_diff_30min_seed20':
        'NVFP4/vLLM · c15 all-multi-test · audited 30-minute solver-diff attempt-2 feasibility',
    'first_candidate_receipt_control_seed19_v6':
        'NVFP4/vLLM · c15 earlier training-test feedback · control · seed 20260919',
    'first_candidate_receipt_treatment_seed19_v6':
        'NVFP4/vLLM · c15 earlier training-test feedback · treatment · seed 20260919',
    'first_candidate_receipt_treatment_replication_seed20':
        'NVFP4/vLLM · c15 verifier-receipt treatment replication · seed 20260920',
    'first_candidate_receipt_control_replication_seed20':
        'NVFP4/vLLM · c15 verifier-receipt control replication · seed 20260920',
    'allocation_multi_test_first_seed18':
        'NVFP4/vLLM · c15 multi-test-first admission · seed 20260918',
}
PROMPT_RUNS = {
    'prompt_short': 'opencode_rlm27_prompt_short_n30_c16_20260913_v1',
    'prompt_legacy_repeat': 'opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1',
    'prompt_short_stripped': 'opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1',
    'control_c15_repeat': 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1',
    'prompt_stripped_repeat': 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1',
    'user_system_prompt_c15': 'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1',
    'swift_nvfp4_vllm': 'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1',
    'repetition_guard_c15': 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1',
    'repetition_guard24_c15': 'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1',
    'visible_sjf_c15': 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1',
    'generic_dsl_c15': 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1',
    'visible_sjf_seed2_c15': 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
    'challenge_seed2_c15': 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
    'identified_loop_recovery_c15': 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1',
    'challenge_seed3_c15': 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
    'visible_sjf_seed3_c15': 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
    'tool_visibility_control_c15': 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1',
    'tool_visibility_pruned_c15': 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1',
    'clean_control_repeat_c15': 'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1',
    'passive_prompt_control_c15_v1_failed': 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v1',
    'passive_prompt_control_c15': 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4',
    'passive_capture_treatment_c15': 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5',
    'inline_feedback_control_c15': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1',
    'inline_feedback_treatment_c15': 'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1',
    'native_continue_control_c15': 'opencode_rlm27_ctx65k_n30_c15_native_continue_control_20260914_v1',
    'native_continue_treatment_c15': 'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1',
    'dsl_index_six_pilot': 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1',
    'default_compaction_c15': 'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1',
    'matched_compaction_c15': 'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1',
    'rescue_off_c15': 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
    'rescue_on_c15': 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
    'rescue_only_c15': 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1',
    **REPLICATION_RUNS,
    **TRANSFER_RUNS,
    **ALLOCATION_RUNS,
    **MULTI_ONLY_RUNS,
}
SHARED_MICRO12_RUN_ID = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
SHARED_MICRO12_ARMS = {
    'shared3_text_reference': 'text_reference',
    'shared3_text_default_compaction': 'text_default_compaction',
    'shared3_vision_reference': 'vision_reference',
}
ARCGENTICA_CURRENT_RUN_ID = 'arcgentica_qwen38_nvfp4_80a900e0_nonthinking_r12_20260915_v8'
ARCGENTICA_CURRENT_RECEIPT = ROOT / 'docs/experiments/arcgentica_qwen38_nonthinking_r12_v8_dispatch_20260915.json'


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def paths(arm):
    if arm in SHARED_MICRO12_ARMS:
        return (ROOT / 'eval_out' / SHARED_MICRO12_RUN_ID / SHARED_MICRO12_ARMS[arm],
                PREPARED / (SHARED_MICRO12_RUN_ID + '_prepared') / 'bundle')
    if arm not in ('swift', 'base', 'swift_clean', *PROMPT_RUNS):
        raise ValueError('Unknown GH200 model arm')
    name = PROMPT_RUNS.get(arm) or RUN_PREFIX.format(arm)
    return ROOT / 'eval_out' / name, PREPARED / (name + '_prepared') / 'bundle'


def started_unix(run):
    old = read(run / 'STARTED.json') or {}
    if isinstance(old.get('unix'), (int, float)):
        return old['unix']
    try:
        return float((run / 'STARTED').read_text())
    except (OSError, ValueError):
        return None


def ready_unix(run, prompt_run):
    marker = run / ('text/READY' if prompt_run else 'READY')
    try:
        return float(marker.read_text())
    except (OSError, ValueError):
        return None


def score_curve(run, query_count):
    """Return only time and aggregate host scores from recorded checkpoints."""
    path = run / 'score_curve.jsonl'
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    points = []
    for line in lines:
        try:
            row = json.loads(line)
            seconds = float(row['elapsed_seconds_approx'])
            top1, top2 = int(row['top1_hits']), int(row['top2_hits'])
            complete = int(row['complete_tasks'])
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
        if not math.isfinite(seconds) or seconds < 0 or not (0 <= top1 <= top2 <= query_count) or complete < 0:
            continue
        point = {'seconds': seconds, 'top1_hits': top1,
                 'top2_hits': top2, 'complete_tasks': complete}
        if points and seconds < points[-1]['seconds']:
            continue
        if points and seconds == points[-1]['seconds']:
            points[-1] = point
        else:
            points.append(point)
    return points


def score_health(score, records, status, now, stale_after_seconds=120):
    """Distinguish a current host score from an old mirrored checkpoint."""
    checkpoint = score.get('checkpoint_unix')
    age = max(0.0, now - checkpoint) if isinstance(checkpoint, (int, float)) else None
    consistent = bool(score.get('submission_sha256')) and (
        score.get('submission_sha256') == records.get('metadata', {}).get('last_checkpoint_submission_sha256')
    )
    fresh = consistent and (status != 'running' or (age is not None and age <= stale_after_seconds))
    return {'score_consistent': consistent, 'score_fresh': fresh,
            'score_stale_seconds': round(age, 1) if age is not None else None}


def budget_bounded_score_curve(points, score, budget_result, status, budget_seconds, consistent):
    """Place a sealed terminal score at the cutoff, never at host scoring time."""
    if status != 'budget_censored' or not isinstance(budget_seconds, (int, float)):
        return points
    budget = float(budget_seconds)
    within = [point for point in points if point['seconds'] <= budget]
    snapshots = (budget_result.get('pre_stop_snapshot', {}).get('files', {}),
                 budget_result.get('post_stop_snapshot', {}).get('files', {}))
    sealed = (consistent and all(snapshots[0].get(name, {}).get('sha256') and
                                 snapshots[0][name]['sha256'] == snapshots[1].get(name, {}).get('sha256')
                                 for name in ('records.json', 'submission.json')))
    if sealed and (not within or any(within[-1].get(key) != score.get(key)
                                      for key in ('top1_hits', 'top2_hits', 'complete_tasks'))):
        within.append({'seconds': budget, 'top1_hits': score['top1_hits'],
                       'top2_hits': score['top2_hits'], 'complete_tasks': score['complete_tasks'],
                       'terminal_bound': True})
    return within


def sealed_host_score(budget_result, status, consistent):
    """Require the frozen pre/post output hashes before ranking a final score."""
    if not consistent:
        return False
    if status == 'complete':
        return (
            budget_result.get('schema') == 'opencode-fixed-run-budget-result-v1'
            and budget_result.get('status') == 'natural_complete'
            and budget_result.get('natural_completion') is True
            and budget_result.get('completed_marker_observed') is True
            and budget_result.get('terminal_marker_observed') is True
            and budget_result.get('controller_returncode') == 0
            and isinstance(budget_result.get('actual_elapsed_seconds'), (int, float))
            and math.isfinite(float(budget_result['actual_elapsed_seconds']))
            and float(budget_result['actual_elapsed_seconds']) >= 0
        )
    if status != 'budget_censored':
        return False
    before = budget_result.get('pre_stop_snapshot', {}).get('files', {})
    after = budget_result.get('post_stop_snapshot', {}).get('files', {})
    return all(before.get(name, {}).get('sha256') and
               before[name]['sha256'] == after.get(name, {}).get('sha256')
               for name in ('records.json', 'submission.json'))


def prompt_run_status(run, budget_result, started, archive=None):
    archive = Path(archive) if archive else run
    if (run / 'TERMINAL').exists() or (archive / 'TERMINAL').exists():
        return ('complete' if budget_result.get('status') == 'natural_complete'
                and budget_result.get('natural_completion') is True else 'budget_censored')
    if started or (archive / 'STARTED').exists() or (run / 'STARTED').exists():
        return 'running'
    return 'queued' if ((run / 'QUEUED').exists() or (archive / 'QUEUED').exists()) else 'prepared'


def completed_task_ids(records, challenges):
    """Require every expected query record before labeling a task complete."""
    seen = {task_id: set() for task_id in challenges}
    invalid = set()
    for row in records:
        task_id = row.get('task_id')
        if task_id not in challenges:
            continue
        query_count = len(challenges[task_id].get('test', []))
        test_index = row.get('test_index', 0 if query_count == 1 else None)
        if type(test_index) is not int or not 0 <= test_index < query_count:
            invalid.add(task_id)
        else:
            seen[task_id].add(test_index)
    return {
        task_id for task_id, indices in seen.items()
        if task_id not in invalid and indices == set(range(len(challenges[task_id].get('test', []))))
    }


def fresh_placeholder_baseline(bundle, challenges):
    """Require the run to start without predictions from an earlier pass."""
    baseline = read(bundle / 'empty_baseline.json')
    if not isinstance(baseline, dict) or set(baseline) != set(challenges):
        return False
    for task_id, task in challenges.items():
        attempts = baseline.get(task_id)
        if not isinstance(attempts, list) or len(attempts) != len(task.get('test', [])):
            return False
        for attempt in attempts:
            if not isinstance(attempt, dict):
                return False
            if attempt.get('attempt_1') != [[0]] or attempt.get('attempt_2') != [[0]]:
                return False
    return True


def unique_record_values(records, key):
    """Deduplicate task-group fields copied onto each per-query score row."""
    values = []
    seen = set()
    for record in records:
        value = record.get(key)
        if value in (None, '', [], {}):
            continue
        canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
        if canonical in seen:
            continue
        seen.add(canonical)
        values.append(value)
    return values


def run_chain_status(arms, run_ids):
    """Summarize a dispatch chain from live run evidence, not its old receipt."""
    by_id = {row.get('run_id'): row for row in arms}
    states = []
    counts = {}
    for run_id in run_ids:
        row = by_id.get(run_id)
        if row is None:
            states.append({'run_id': run_id, 'state': 'not_observed',
                           'top2_hits': None, 'complete_tasks': None,
                           'elapsed_seconds': None})
            continue
        elif row.get('score_sealed'):
            state = 'sealed'
        elif row.get('status') in ('complete', 'budget_censored'):
            state = 'finished_unsealed'
        elif row.get('status') in ('running', 'queued', 'prepared'):
            state = row['status']
        else:
            state = row.get('status') or 'unknown'
        counts[state] = counts.get(state, 0) + 1
        states.append({
            'run_id': run_id,
            'state': state,
            'top2_hits': row.get('top2_hits') if row else None,
            'complete_tasks': row.get('complete_tasks') if row else None,
            'elapsed_seconds': row.get('elapsed_seconds') if row else None,
        })
    order = ('sealed', 'finished_unsealed', 'running', 'queued', 'prepared',
             'infrastructure_failure', 'failed', 'unknown')
    display = ' · '.join(
        f'{counts[state]} {state.replace("_", " ")}' for state in order if counts.get(state)
    )
    return {'status': display or None, 'counts': counts, 'runs': states}


def snapshot():
    arms = []
    for arm in ('swift', 'base', 'swift_clean', 'prompt_short', 'prompt_legacy_repeat', 'prompt_short_stripped', 'control_c15_repeat', 'prompt_stripped_repeat', 'user_system_prompt_c15', 'swift_nvfp4_vllm', 'repetition_guard_c15', 'repetition_guard24_c15', 'visible_sjf_c15', 'generic_dsl_c15', 'visible_sjf_seed2_c15', 'challenge_seed2_c15', 'identified_loop_recovery_c15', 'challenge_seed3_c15', 'visible_sjf_seed3_c15', 'tool_visibility_control_c15', 'tool_visibility_pruned_c15', 'clean_control_repeat_c15', 'passive_prompt_control_c15', 'passive_capture_treatment_c15', 'inline_feedback_control_c15', 'inline_feedback_treatment_c15', 'native_continue_control_c15', 'native_continue_treatment_c15', 'dsl_index_six_pilot', 'default_compaction_c15', 'matched_compaction_c15', 'rescue_off_c15', 'rescue_on_c15', 'rescue_only_c15', *REPLICATION_RUNS, *TRANSFER_RUNS, *ALLOCATION_RUNS, *MULTI_ONLY_RUNS, *SHARED_MICRO12_ARMS):
        run, bundle = paths(arm)
        shared_micro = arm in SHARED_MICRO12_ARMS
        run_root = run.parent if shared_micro else run
        if shared_micro and not any((run_root / name).exists() for name in ('QUEUED', 'STARTED', 'TERMINAL')):
            continue
        if arm in ('visible_sjf_seed2_c15', 'challenge_seed2_c15', 'identified_loop_recovery_c15', 'challenge_seed3_c15', 'visible_sjf_seed3_c15', 'tool_visibility_control_c15', 'tool_visibility_pruned_c15', 'clean_control_repeat_c15', 'passive_prompt_control_c15', 'passive_capture_treatment_c15', 'inline_feedback_control_c15', 'inline_feedback_treatment_c15', 'native_continue_control_c15', 'native_continue_treatment_c15', 'dsl_index_six_pilot', 'default_compaction_c15', 'matched_compaction_c15', 'rescue_off_c15', 'rescue_on_c15', 'rescue_only_c15', *REPLICATION_RUNS, *TRANSFER_RUNS, *ALLOCATION_RUNS, *MULTI_ONLY_RUNS) and not (
                (run / 'QUEUED').exists() or (run / 'STARTED').exists() or (run / 'TERMINAL').exists()
                or (PREPARED / run.name / 'STARTED').exists() or (PREPARED / run.name / 'TERMINAL').exists()
                or (run / 'live_score' / 'LIVE_SCORE.json').exists()):
            continue
        plan = read(run / 'PLAN.json') or read(bundle / 'PLAN.json') or read(bundle.parent / 'PLAN.json') or {}
        if not plan:
            continue
        archive = PREPARED / run.name
        live = read(run / 'live_score' / 'LIVE_SCORE.json') or {}
        live_arm = {}
        if isinstance(live.get('arms'), dict):
            live_arm = (live['arms'].get('text') or live['arms'].get('original')
                        or next((value for value in live['arms'].values() if isinstance(value, dict)), {}))
        score = read(run / 'HOST_SCORE.json') or {}
        if not score and isinstance(live_arm, dict) and live_arm:
            score = {
                'task_rows': [
                    {
                        'task_id': row.get('task_id'),
                        'complete': bool(row.get('ready') or row.get('complete')),
                        'top1_hits': None,
                        'top2_hits': None,
                        'official_top1_points': row.get('top1_points'),
                        'official_top2_points': row.get('top2_points'),
                        'error': row.get('error'),
                    }
                    for row in (live_arm.get('task_rows') or []) if isinstance(row, dict)
                ],
                'official_top1_points': live_arm.get('official_top1_points'),
                'official_top2_points': live_arm.get('official_top2_points'),
                'complete_tasks': live_arm.get('complete_tasks'),
                'checkpoint_unix': live_arm.get('checkpoint_unix'),
            }
        state = read(run / 'STATUS.json') or {}
        terminal = read(run / 'TERMINAL.json') or {}
        remote_terminal_deferred = read(run / 'REMOTE_TERMINAL_DEFERRED.json') or {}
        budget_result = read(run / 'BUDGET_RESULT.json') or read(archive / 'BUDGET_RESULT.json') or {}
        started = started_unix(run_root) or started_unix(archive)
        prompt_run = arm in PROMPT_RUNS
        ready = ready_unix(run, False if shared_micro else prompt_run)
        pilot = run / ('text/pilot' if prompt_run else 'pilot')
        system_prompt = read(run / 'SYSTEM_PROMPT.json') or {}
        scored_rows = {r['task_id']: r for r in score.get('task_rows', [])}
        challenges = read(bundle / 'challenges.json') or {}
        pilot_ids = plan.get('pilot_allowed_task_ids') if arm == 'dsl_index_six_pilot' else None
        if pilot_ids is not None:
            if not isinstance(pilot_ids, list) or len(pilot_ids) != 6 or any(task_id not in challenges for task_id in pilot_ids):
                continue
            challenges = {task_id: task for task_id, task in challenges.items() if task_id in pilot_ids}
        records = read(pilot / 'records.json') or {}
        by_id = {}
        for record in records.get('records', []):
            by_id.setdefault(record.get('task_id'), []).append(record)
        second_guess_by_task = {}
        for record in records.get('records', []):
            value = record.get('second_guess_solver_diff')
            if isinstance(value, dict) and value.get('requested'):
                second_guess_by_task[record.get('task_id')] = value
        second_guess_requested = len(second_guess_by_task)
        second_guess_finished = sum(
            value.get('optional_finished_unix') is not None
            for value in second_guess_by_task.values()
        )
        second_guess_accepted = sum(
            value.get('accepted') is True for value in second_guess_by_task.values()
        )
        second_guess_outcomes = {}
        for value in second_guess_by_task.values():
            outcome = 'accepted' if value.get('accepted') else str(
                value.get('skip_reason') or 'running'
            )
            second_guess_outcomes[outcome] = second_guess_outcomes.get(outcome, 0) + 1
        complete_ids = completed_task_ids(records.get('records', []), challenges)
        rows = []
        for task_id, task in challenges.items():
            row = scored_rows.get(task_id, {})
            complete = bool(row.get('complete')) and task_id in complete_ids
            query_count_for_task = len(task.get('test', []))
            top1_hits = row.get('top1_hits') if complete else None
            top2_hits = row.get('top2_hits') if complete else None
            rows.append({
                'task_id': task_id, 'query_count': query_count_for_task,
                'status': ('PASS' if row.get('top2_hits') == query_count_for_task
                           else 'PARTIAL' if row.get('top2_hits', 0) > 0 else 'FAIL')
                          if complete else 'UNRETURNED',
                'complete': complete, 'top1_hits': top1_hits,
                'top2_hits': top2_hits,
                'official_top1_points': (top1_hits / query_count_for_task
                                         if top1_hits is not None and query_count_for_task else None),
                'official_top2_points': (top2_hits / query_count_for_task
                                         if top2_hits is not None and query_count_for_task else None),
                'error': row.get('error') if complete else None,
                'seconds': max((r.get('seconds') or 0 for r in by_id.get(task_id, [])), default=None),
                'training_ok': any(r.get('training_ok_final') is True
                                   for r in by_id.get(task_id, [])) if complete else None,
            })
        status = terminal.get('status') or state.get('status') or 'prepared'
        if status == 'prepared':
            if ((archive / 'TERMINAL').exists() or (run / 'TERMINAL').exists()
                    or live_arm.get('frozen') is True):
                status = 'budget_censored' if (
                    (archive / 'BUDGET_RESULT.json').exists()
                    or (run / 'BUDGET_RESULT.json').exists()
                ) else 'complete'
            elif ((archive / 'STARTED').exists() or (run / 'STARTED').exists()
                  or str(live_arm.get('status') or '').lower() == 'running'):
                status = 'running'
        if shared_micro:
            status = ('budget_censored' if (run_root / 'BUDGET_CUTOFF.json').exists() else
                      'complete') if (run_root / 'TERMINAL').exists() else (
                      'running' if started else 'queued')
            if (run_root / 'FAILED').exists():
                status = 'infrastructure_failure'
        elif prompt_run:
            status = prompt_run_status(run, budget_result, started, archive=archive)
            if budget_result.get('status') in ('failed', 'infrastructure_failure'):
                status = budget_result['status']
        if arm == 'second_guess_diff_30min_seed20':
            sealed_mechanism = read(
                ROOT / 'docs/experiments/opencode_second_guess_diff_30min_v5_result_20260915.json'
            ) or {}
            if sealed_mechanism.get('decision') == 'reject_mechanism_no_accepted_alternatives':
                # The preregistered rejection boundary intentionally terminated
                # the generic controller.  Preserve its raw budget receipt in
                # the result artifact, but do not present the mechanism decision
                # as an infrastructure failure in the dashboard.
                status = 'mechanism_rejected'
        if (not (run / 'TERMINAL').exists()
                and remote_terminal_deferred.get('status') == 'budget_censored_remote_terminal'):
            status = 'postrun_evidence_deferred'
        health = score_health(score, records, status, time.time())
        score_sealed = sealed_host_score(budget_result, status, health['score_consistent'])
        budget_seconds = (plan.get('shared_budget_seconds') if shared_micro else
                          plan.get('startup_inclusive_budget_seconds',
                                   plan.get('external_budget_seconds', 3600)))
        query_count = sum(len(t.get('test', [])) for t in challenges.values())
        starts_without_prior_predictions = fresh_placeholder_baseline(bundle, challenges)
        postrun_extension = any(plan.get(key) is True for key in (
            'postrun_extension', 'loads_finished_run', 'loads_finished_predictions',
            'second_pass_over_finished_run',
        ))
        leaderboard_eligible = (
            starts_without_prior_predictions
            and not postrun_extension
            and isinstance(plan.get('external_budget_seconds'), (int, float))
            and not isinstance(plan.get('external_budget_seconds'), bool)
        )
        score_rows = score.get('task_rows') or []
        fallback_top1_points = sum(
            float(row.get('top1_hits', 0)) / int(row['query_count'])
            for row in score_rows if isinstance(row.get('query_count'), int)
            and not isinstance(row.get('query_count'), bool) and row['query_count'] > 0)
        fallback_top2_points = sum(
            float(row.get('top2_hits', 0)) / int(row['query_count'])
            for row in score_rows if isinstance(row.get('query_count'), int)
            and not isinstance(row.get('query_count'), bool) and row['query_count'] > 0)
        curve = (score_curve(run, query_count) if shared_micro else
                 budget_bounded_score_curve(score_curve(run, query_count), score,
                                            budget_result, status, budget_seconds,
                                            health['score_consistent']))
        phase = (
            'Queued behind previous run' if status == 'queued' else
            'Inference ended; archive collection deferred until the active successor releases' if status == 'postrun_evidence_deferred' else
            'Loading model' if status == 'running' and not ready else
            'Host score stale; checking observer' if status == 'running' and score and not health['score_fresh'] else
            'Model ready; awaiting first completed task' if status == 'running' and not any(r['complete'] for r in rows) else
            'Model ready; scoring completed tasks' if status == 'running' else
            'Run finished' if status in ('budget_censored', 'complete') else
            'Pilot sealed; attempt 2 rejected (0 accepted alternatives)' if status == 'mechanism_rejected' else
            'Run failed before budget cutoff' if status == 'infrastructure_failure' else status
        )
        if arm == 'second_guess_diff_30min_seed20' and status == 'running':
            phase = (
                f'Model ready; attempt 2: {second_guess_accepted} accepted, '
                f'{second_guess_finished - second_guess_accepted} rejected, '
                f'{second_guess_requested - second_guess_finished} running'
            )
        # Prefer session-attributed HTTP usage when post-run recovery produced it.
        # The aggregate remains a lower bound whenever response tails are missing.
        token_summary = (read(run / 'TOKEN_SUMMARY_PER_TASK.json')
                         or read(run / 'TOKEN_SUMMARY.json') or {})
        per_task_usage = token_summary.get('per_task_usage') or {}
        for row in rows:
            usage = per_task_usage.get(row['task_id'])
            if isinstance(usage, dict):
                row['token_usage'] = usage
        arms.append({
        'arm': arm, 'title': plan.get('title') or REPLICATION_TITLES.get(arm) or TRANSFER_TITLES.get(arm) or ALLOCATION_TITLES.get(arm) or MULTI_ONLY_TITLES.get(arm) or (
                'NVFP4/vLLM · short ARC system prompt' if arm == 'prompt_short' else
                'NVFP4/vLLM · legacy prompt repeat' if arm == 'prompt_legacy_repeat' else
                'NVFP4/vLLM · short prompt without OpenCode boilerplate' if arm == 'prompt_short_stripped' else
                'NVFP4/vLLM · historical c15 control repeat' if arm == 'control_c15_repeat' else
                'NVFP4/vLLM · stripped prompt full-budget repeat' if arm == 'prompt_stripped_repeat' else
                'NVFP4/vLLM · c15 user system-prompt treatment' if arm == 'user_system_prompt_c15' else
                'Swift NVFP4/vLLM · matched c15 public30' if arm == 'swift_nvfp4_vllm' else
                'NVFP4/vLLM · c15 repetition guard, window 12' if arm == 'repetition_guard_c15' else
                'NVFP4/vLLM · c15 repetition guard, window 24' if arm == 'repetition_guard24_c15' else
                'NVFP4/vLLM · c15 visible-size admission order' if arm == 'visible_sjf_c15' else
                'NVFP4/vLLM · c15 optional generic ARC DSL' if arm == 'generic_dsl_c15' else
                'NVFP4/vLLM · c15 visible-size admission · seed 2' if arm == 'visible_sjf_seed2_c15' else
                'NVFP4/vLLM · c15 challenge admission · seed 2' if arm == 'challenge_seed2_c15' else
                'NVFP4/vLLM · c15 call-specific loop recovery' if arm == 'identified_loop_recovery_c15' else
                'NVFP4/vLLM · c15 challenge admission · seed 3' if arm == 'challenge_seed3_c15' else
                'NVFP4/vLLM · c15 visible-size admission · seed 3' if arm == 'visible_sjf_seed3_c15' else
                'NVFP4/vLLM · c15 tool visibility control' if arm == 'tool_visibility_control_c15' else
                'NVFP4/vLLM · c15 tools + built-in skill catalog pruned' if arm == 'tool_visibility_pruned_c15' else
                'NVFP4/vLLM · c15 clean guard-12 reference repeat' if arm == 'clean_control_repeat_c15' else
                'NVFP4/vLLM · c15 passive-capture prompt control' if arm == 'passive_prompt_control_c15' else
                'NVFP4/vLLM · c15 completed-boundary capture treatment' if arm == 'passive_capture_treatment_c15' else
                'NVFP4/vLLM · c15 inline feedback control' if arm == 'inline_feedback_control_c15' else
                'NVFP4/vLLM · c15 inline training feedback' if arm == 'inline_feedback_treatment_c15' else
                'NVFP4/vLLM · c15 native continuation control' if arm == 'native_continue_control_c15' else
                'NVFP4/vLLM · c15 native compaction continuation' if arm == 'native_continue_treatment_c15' else
                'NVFP4/vLLM · six-task DSL index discovery pilot' if arm == 'dsl_index_six_pilot' else
                'NVFP4/vLLM · c15 default compaction · isolated full30' if arm == 'default_compaction_c15' else
                'NVFP4/vLLM · c15 matched nonthinking compaction · isolated full30' if arm == 'matched_compaction_c15' else
                'NVFP4/vLLM · c15 no-write rescue OFF · public30' if arm == 'rescue_off_c15' else
                'NVFP4/vLLM · c15 no-write rescue ON · public30' if arm == 'rescue_on_c15' else
                'NVFP4/vLLM · c15 rescue enabled, repair disabled · public30' if arm == 'rescue_only_c15' else
                'NVFP4/vLLM · shared3 micro12 text reference' if arm == 'shared3_text_reference' else
                'NVFP4/vLLM · shared3 micro12 default compaction' if arm == 'shared3_text_default_compaction' else
                'NVFP4/vLLM · shared3 micro12 root vision' if arm == 'shared3_vision_reference' else
                ('Swift' if arm.startswith('swift') else 'Base') + ' Qwen3.8-27B'),
            'run_id': SHARED_MICRO12_RUN_ID + '/' + run.name if shared_micro else run.name,
            'status': status, 'phase': phase,
            'started_unix': started,
            'ready_unix': ready,
            'elapsed_seconds': (read(run_root / 'SHARED_RESOURCE_RELEASE.json') or {}).get('charged_seconds_through_cleanup') if shared_micro and (run_root / 'TERMINAL').exists() else budget_result.get('actual_elapsed_seconds') or
                remote_terminal_deferred.get('actual_elapsed_seconds') or
                terminal.get('startup_inclusive_seconds') or
                (time.time() - started if started else None),
            'budget_seconds': budget_seconds,
            'task_count': len(challenges),
            'query_count': query_count,
            'complete_tasks': sum(r['complete'] for r in rows) or live_arm.get('complete_tasks') or 0,
            'top1_hits': score.get('top1_hits'), 'top2_hits': score.get('top2_hits'),
            'kaggle_top1_correct_outputs': score.get('top1_hits'),
            'kaggle_top2_correct_outputs': score.get('top2_hits'),
            'tokens': {
                'available': bool(token_summary.get('completed_responses_with_usage')),
                'input': token_summary.get('input_tokens'),
                'completion': token_summary.get('output_tokens'),
                'total': token_summary.get('total_tokens'),
                'counted_tasks': score.get('complete_tasks'),
                'incomplete': token_summary.get('token_usage_incomplete'),
                'per_task_attribution_available': token_summary.get(
                    'per_task_attribution_available'),
            },
            'total_tokens': token_summary.get('total_tokens'),
            'tokens_per_completed_task': token_summary.get(
                'aggregate_total_tokens_per_returned_task'),
            'official_top1_points': score.get('official_top1_points', fallback_top1_points),
            'official_top2_points': score.get('official_top2_points', fallback_top2_points),
            'task_macro_top1_points': score.get('official_top1_points', fallback_top1_points),
            'task_macro_top2_points': score.get('official_top2_points', fallback_top2_points),
            'score_curve': curve,
            'rows': rows,
            'score_checkpoint_unix': score.get('checkpoint_unix'),
            'score_sealed': score_sealed,
            'leaderboard_eligible': leaderboard_eligible,
            'starts_without_prior_predictions': starts_without_prior_predictions,
            'postrun_extension': postrun_extension,
            'leaderboard_exclusion_reason': (None if leaderboard_eligible else
                'post-run extension' if postrun_extension else
                'starting submission contains or cannot exclude prior predictions'),
            'panel_sha256': plan.get('challenge_sha256'),
            'seed': plan.get('seed'),
            **health,
            'source': ('ARC-AGI-2 public evaluation · exposed shared-server 12-task/18-output microbatch; '
                       'not a full30 leaderboard score' if shared_micro else
                       'ARC-AGI-2 public evaluation · exposed six-task DSL discovery pilot; '
                       'not a full30 leaderboard score' if arm == 'dsl_index_six_pilot' else
                       'ARC-AGI-2 public evaluation · exposed fixed 30-task diagnostic'),
            'concurrency': plan.get('concurrency', 16),
            'system_prompt': system_prompt.get('text'),
            'system_prompt_sha256': system_prompt.get('sha256'),
            'system_prompt_source': system_prompt.get('source'),
            'second_guess_diff': {
                'requested_tasks': second_guess_requested,
                'finished_tasks': second_guess_finished,
                'accepted_tasks': second_guess_accepted,
                'outcomes': second_guess_outcomes,
            } if arm == 'second_guess_diff_30min_seed20' else None,
        })
    arcgentica_receipt = read(ARCGENTICA_CURRENT_RECEIPT) or {}
    arcgentica_bundle = PREPARED / f'{ARCGENTICA_CURRENT_RUN_ID}_prepared/bundle'
    arcgentica_plan = read(arcgentica_bundle / 'PLAN.json') or {}
    if arcgentica_receipt.get('status') == 'running' and arcgentica_plan:
        arcgentica_tasks = read(arcgentica_bundle / 'challenges.json') or {}
        arcgentica_run = ROOT / 'eval_out' / arcgentica_plan['run_id']
        arcgentica_status = read(arcgentica_run / 'DASHBOARD_STATUS.json') or {}
        arcgentica_score = read(arcgentica_run / 'HOST_SCORE.json') or {}
        arcgentica_rows = []
        for row in arcgentica_score.get('task_rows', []):
            query_count_for_task = row.get('query_count') or 0
            complete = bool(row.get('complete'))
            top1_hits = row.get('top1_hits') if complete else None
            top2_hits = row.get('top2_hits') if complete else None
            arcgentica_rows.append({
                'task_id': row.get('task_id'),
                'query_count': query_count_for_task,
                'status': ('PASS' if top2_hits == query_count_for_task else
                           'PARTIAL' if (top2_hits or 0) > 0 else 'FAIL') if complete else 'UNRETURNED',
                'complete': complete,
                'top1_hits': top1_hits,
                'top2_hits': top2_hits,
                'official_top1_points': top1_hits / query_count_for_task if complete and query_count_for_task else None,
                'official_top2_points': top2_hits / query_count_for_task if complete and query_count_for_task else None,
                'error': row.get('error'),
                'seconds': row.get('seconds'),
                'training_ok': row.get('training_all_pass') if complete else None,
                'tokens_available': row.get('total_tokens') is not None,
                'tokens': row.get('total_tokens'),
                'input_tokens': row.get('input_tokens'),
                'output_tokens': row.get('output_tokens'),
            })
        observed_ids = {row.get('task_id') for row in arcgentica_rows}
        arcgentica_rows.extend({
            'task_id': task_id, 'query_count': len(task.get('test', [])), 'status': 'UNRETURNED',
            'complete': False, 'top1_hits': None, 'top2_hits': None,
            'official_top1_points': None, 'official_top2_points': None,
            'error': None, 'seconds': None, 'training_ok': None,
        } for task_id, task in arcgentica_tasks.items() if task_id not in observed_ids)
        current_status = arcgentica_status.get('status') or 'queued'
        curve = score_curve(arcgentica_run, sum(len(task.get('test', [])) for task in arcgentica_tasks.values()))
        arms.append({
            'arm': 'arcgentica_qwen38_pilot',
            'title': 'Arcgentica typed REPL · Qwen3.8-27B NVFP4 · nonthinking 12-round diagnostic',
            'run_id': arcgentica_plan['run_id'],
            'status': current_status,
            'phase': arcgentica_status.get('phase') or 'Queued after both isolated compaction arms',
            'started_unix': ((read(arcgentica_run / 'progress.json') or {}).get('started_unix')
                             or (arcgentica_status.get('remote_status') or {}).get('charged_started_unix')),
            'ready_unix': None,
            'elapsed_seconds': (arcgentica_score.get('elapsed_seconds_approx')
                                or (time.time() - (arcgentica_status.get('remote_status') or {}).get('charged_started_unix')
                                    if (arcgentica_status.get('remote_status') or {}).get('charged_started_unix') else None)),
            'budget_seconds': arcgentica_plan['external_budget_seconds'],
            'task_count': len(arcgentica_tasks),
            'query_count': sum(len(task.get('test', [])) for task in arcgentica_tasks.values()),
            'complete_tasks': arcgentica_score.get('complete_tasks', 0),
            'top1_hits': arcgentica_score.get('top1_hits'),
            'top2_hits': arcgentica_score.get('top2_hits'),
            'tokens': {
                'available': bool(arcgentica_score.get('token_counted_tasks')),
                'input': arcgentica_score.get('input_tokens'),
                'completion': arcgentica_score.get('output_tokens'),
                'total': arcgentica_score.get('total_tokens'),
                'counted_tasks': arcgentica_score.get('token_counted_tasks', 0),
            },
            'total_tokens': arcgentica_score.get('total_tokens'),
            'tokens_per_completed_task': (
                arcgentica_score.get('total_tokens') / arcgentica_score.get('token_counted_tasks')
                if arcgentica_score.get('token_counted_tasks') else None),
            'official_top1_points': arcgentica_score.get('official_top1_points', 0.0),
            'official_top2_points': arcgentica_score.get('official_top2_points', 0.0),
            'score_curve': curve,
            'rows': arcgentica_rows,
            'score_checkpoint_unix': arcgentica_score.get('checkpoint_unix'),
            'score_sealed': current_status == 'complete',
            'score_consistent': False,
            'score_fresh': False,
            'score_stale_seconds': None,
            'panel_sha256': arcgentica_plan['panel_sha256'],
            'seed': None,
            'source': ('ARC-AGI-2 public evaluation · exposed post-hoc one-task protocol diagnostic; '
                       'excluded from efficacy inference, query labels host-only'),
            'concurrency': arcgentica_plan['concurrency'],
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Pinned upstream Arcgentica prompt; capture pending execution',
        })
    review = read(ROOT / 'docs/experiments/gpt6_pro_compaction_arcgentica_review_pending_20260914.json') or {}
    results_review = read(ROOT / 'docs/experiments/gpt6_pro_compaction_arcgentica_results_response_20260915.json') or {}
    if results_review.get('status') == 'complete':
        review = {
            **review,
            'status': 'results_adjudication_complete',
            'displayed_work_time': results_review.get('displayed_work_time'),
            'response_path': results_review.get('response_path'),
            'response_sha256': results_review.get('response_sha256'),
            'primary_reconciliation_path': 'docs/experiments/gpt6_pro_compaction_arcgentica_results_reconciliation_20260915.md',
            'next_review_phase': 'arcgentica_rejected; validate deterministic native-compaction continuation before another GPU pair',
        }
    correction = ROOT / 'docs/experiments/gpt6_pro_compaction_stage_correction_20260915.md'
    if correction.is_file():
        review = {
            **review,
            'status': 'corrected_results_adjudication_complete',
            'primary_reconciliation_path': 'docs/experiments/gpt6_pro_compaction_stage_correction_20260915.md',
            'next_review_phase': ('Previous compactor-leakage claim retracted; default compaction retained. '
                                  'Matched no-write rescue OFF then ON public30 comparison is running.'),
        }
    rescue_audit = ROOT / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'
    if rescue_audit.is_file():
        review = {
            **review,
            'status': 'rescue_repair_source_first_complete_results_withheld',
            'displayed_work_time': '9m 4s',
            'response_path': str(rescue_audit.relative_to(ROOT)),
            'response_sha256': hashlib.sha256(rescue_audit.read_bytes()).hexdigest(),
            'primary_reconciliation_path': str(rescue_audit.relative_to(ROOT)),
            'next_review_phase': (
                'Finish rescue ON unchanged, extract the preregistered bounded trace sample, '
                'then return sealed package results to Pro for adjudication. A rescue-only '
                'repair isolation is prepared but not dispatched.'
            ),
        }
    rescue_results_receipt = read(
        ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/receipt.json'
    ) or {}
    rescue_results_decision = read(
        ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/decision.json'
    ) or {}
    if (rescue_results_receipt.get('status') == 'complete'
            and rescue_results_decision.get('status') == 'gpt6_pro_results_adjudication_complete'):
        review = {
            **review,
            'status': 'rescue_repair_results_adjudication_complete',
            'requested_model': rescue_results_receipt.get('requested_model'),
            'displayed_model_evidence': (
                f"ChatGPT displayed {rescue_results_receipt.get('displayed_model')}; "
                f"completed after {rescue_results_receipt.get('worked_for')}"
            ),
            'displayed_work_time': rescue_results_receipt.get('worked_for'),
            'conversation_url': rescue_results_receipt.get('conversation_url'),
            'response_path': rescue_results_receipt.get('response_path'),
            'response_sha256': rescue_results_receipt.get('response_sha256'),
            'primary_reconciliation_path': (
                'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/decision.json'
            ),
            'next_review_phase': (
                'Pro selected rescue enabled with conditional thinking repair disabled. '
                'The same-seed rescue-only isolation is running; two fresh matched-pair '
                'branches are prepared and terminal results select which branch dispatches.'
            ),
        }
    rescue_three_seed_review = read(
        ROOT / 'docs/experiments/pro_reviews/20260915_rescue_three_seed_adjudication/receipt.json'
    ) or {}
    if rescue_three_seed_review.get('status') == 'complete':
        review = {
            **review,
            'status': 'rescue_three_seed_adjudication_complete',
            'requested_model': rescue_three_seed_review.get('requested_model'),
            'displayed_model_evidence': (
                f"ChatGPT displayed {rescue_three_seed_review.get('displayed_model')}; "
                f"completed after {rescue_three_seed_review.get('displayed_work_time')}"
            ),
            'displayed_work_time': rescue_three_seed_review.get('displayed_work_time'),
            'conversation_url': rescue_three_seed_review.get('continue_conversation_url'),
            'response_path': rescue_three_seed_review.get('response_path'),
            'response_sha256': rescue_three_seed_review.get('response_sha256'),
            'primary_reconciliation_path': rescue_three_seed_review.get('response_path'),
            'next_review_phase': (
                'Pro accepted full rescue ON as the replicated exposed-panel development winner. '
                'A two-seed exposed transfer30 block alternates run order: rescue ON runs first '
                'for one seed and rescue OFF runs first for the other. Physical '
                'four-L4 comparison follows only if the frozen transfer gate passes.'
            ),
        }
    postprocess = read(ROOT / 'eval_out/opencode_c15_rescue_only_postprocess_status.json') or {}
    replication_prereg = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'
    ) or {}
    replication_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json'
    ) or {}
    replication_analysis = read(
        ROOT / 'eval_out/opencode_c15_rescue_replication_postprocess_status.json'
    ) or {}
    replication_wire = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_replication_wire_audit_20260915.json'
    ) or {}
    allocation_review = read(
        ROOT / 'docs/experiments/pro_reviews/20260915_task_allocation_adjudication/receipt.json'
    ) or {}
    allocation_preparation = read(
        ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'
    ) or {}
    allocation_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_dispatch_20260915.json'
    ) or {}
    allocation_dispatch_status = read(
        ROOT / 'eval_out/opencode_c15_task_allocation_dispatch_status.json'
    ) or {}
    allocation_wire = read(
        ROOT / 'docs/experiments/opencode_c15_task_allocation_wire_audit_20260915.json'
    ) or {}
    allocation_postprocess = read(
        ROOT / 'eval_out/opencode_c15_task_allocation_postprocess_status.json'
    ) or {}
    allocation_result = read(
        ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_result_20260915.json'
    ) or read(
        ROOT / 'docs/experiments/opencode_c15_task_allocation_three_run_interpretation_20260915.json'
    ) or {}
    allocation_reprioritization = read(
        ROOT / 'docs/experiments/opencode_c15_allocation_user_reprioritization_20260915.json'
    ) or {}
    multi_test_preparation = read(
        ROOT / 'docs/experiments/opencode_c15_multi_test_first_preparation_20260915.json'
    ) or {}
    multi_test_opportunity = read(
        ROOT / 'docs/experiments/opencode_c15_multi_test_first_opportunity_20260915.json'
    ) or {}
    multi_test_supersession = read(
        ROOT / 'docs/experiments/opencode_c15_multi_test_first_superseded_20260915.json'
    ) or {}
    multi_only_preparation = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json'
    ) or {}
    multi_only_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_preserve_current_dispatch_20260915.json'
    ) or {}
    multi_only_opportunity = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_preserve_current_opportunity_20260915.json'
    ) or {}
    multi_only_prereg = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_preserve_current_preregistration_20260915.json'
    ) or {}
    compact_skill_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_compact_skill_dispatch_20260915.json'
    ) or {}
    compact_skill_postprocess = read(
        ROOT / 'eval_out/opencode_c15_multi_only_compact_skill_postprocess_status.json'
    ) or {}
    compact_skill_result = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_compact_skill_result_20260915.json'
    ) or {}
    compact_skill_interim_audit = read(
        ROOT / 'docs/experiments/opencode_c15_compact_skill_interim_trace_audit_20260915.json'
    ) or {}
    compact_skill_pro_review = read(
        ROOT / 'docs/experiments/pro_reviews/20260915_compact_skill_interim_source_review/receipt.json'
    ) or {}
    multi_only_replication_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_replication_seed19_dispatch_20260915.json'
    ) or {}
    multi_only_validation_control_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_validation_control_seed19_dispatch_20260915.json'
    ) or {}
    second_guess_diff_dispatch = read(
        ROOT / 'docs/experiments/opencode_second_guess_diff_30min_v5_dispatch_20260915.json'
    ) or {}
    second_guess_diff_postprocess = read(
        ROOT / 'eval_out/opencode_second_guess_diff_30min_v5_postprocess_status.json'
    ) or {}
    second_guess_diff_result = read(
        ROOT / 'docs/experiments/opencode_second_guess_diff_30min_v5_result_20260915.json'
    ) or {}
    second_guess_diff_arm = next(
        (row for row in arms
         if row.get('run_id') == second_guess_diff_dispatch.get('run_id')),
        None,
    )
    second_guess_diff_status = (
        second_guess_diff_postprocess.get('status')
        or (second_guess_diff_arm or {}).get('status')
        or second_guess_diff_dispatch.get('status')
    )
    multi_only_two_seed_plan = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_analysis_plan_20260915.json'
    ) or {}
    multi_only_two_seed_result = read(
        ROOT / 'docs/experiments/opencode_c15_multi_only_two_seed_result_20260915.json'
    ) or {}
    receipt_pair_preparation = read(
        ROOT / 'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.json'
    ) or read(
        ROOT / 'docs/experiments/opencode_c15_first_candidate_receipt_pair_preparation_20260915.json'
    ) or {}
    receipt_pair_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_dispatch_20260915.json'
    ) or {}
    receipt_pair_dispatch_status = read(
        ROOT / 'eval_out/opencode_c15_first_candidate_receipt_pair_v6_dispatch_status.json'
    ) or {}
    receipt_pair_preregistration = read(
        ROOT / 'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preregistration_20260915.json'
    ) or {}
    receipt_pair_opportunity = read(
        ROOT / 'docs/experiments/opencode_c15_first_candidate_receipt_opportunity_20260915.json'
    ) or {}
    transfer_prereg = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
    ) or {}
    transfer_dispatch = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_dispatch_20260915.json'
    ) or {}
    transfer_wire = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_wire_audit_20260915.json'
    ) or {}
    transfer_postprocess = read(
        ROOT / 'eval_out/opencode_c15_rescue_transfer30_pair_postprocess_status.json'
    ) or {}
    transfer_result = read(
        ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json'
    ) or {}
    successor = None
    compact_skill_run_id = compact_skill_dispatch.get('run_id')
    compact_skill_arm = next(
        (row for row in arms if row.get('run_id') == compact_skill_run_id), None
    )
    if compact_skill_dispatch:
        successor = {
            'status': ((compact_skill_arm or {}).get('status')
                       or compact_skill_dispatch.get('status')),
            'selected_branch': 'all_multi_test_compact_arc_guidance',
            'run_ids': [compact_skill_run_id] if compact_skill_run_id else [],
            'prepared_branches': [run_id for run_id in (
                multi_only_replication_dispatch.get('run_id'),
                multi_only_validation_control_dispatch.get('run_id'),
                second_guess_diff_dispatch.get('run_id'),
            ) if run_id],
            'following_mechanism_status': second_guess_diff_status,
            'analysis_status': (compact_skill_result.get('status')
                                or compact_skill_postprocess.get('status')
                                or ('host_scored' if (compact_skill_arm or {}).get('score_sealed')
                                    else 'live_host_scoring' if (compact_skill_arm or {}).get('status') == 'running'
                                    else 'queued_behind_live_all_multi_test_reference')),
            'source_run_id': compact_skill_dispatch.get('predecessor_run_id'),
            'decision': compact_skill_result.get('decision'),
            'independent_confirmation': False,
        }
    elif transfer_dispatch:
        transfer_runs = transfer_dispatch.get('runs') or []
        successor = {
            'status': (transfer_result.get('status')
                       or transfer_postprocess.get('status')
                       or transfer_dispatch.get('status')),
            'selected_branch': 'two_seed_matched_rescue_on_vs_off_exposed_transfer30',
            'run_ids': [row.get('run_id') for row in transfer_runs if row.get('run_id')],
            'prepared_branches': [],
            'analysis_status': transfer_postprocess.get('status'),
            'wire_audit_status': transfer_wire.get('status'),
            'decision': transfer_result.get('decision'),
            'promotion_gate': transfer_prereg.get('promotion_gate'),
            'independent_confirmation': False,
        }
    elif replication_dispatch:
        dispatched_runs = replication_dispatch.get('runs') or []
        successor = {
            'status': postprocess.get('status') or 'replication_branch_dispatched',
            'selected_branch': replication_dispatch.get('branch'),
            'run_ids': (
                replication_dispatch.get('run_ids')
                or [row.get('run_id') for row in dispatched_runs if row.get('run_id')]
            ),
            'prepared_branches': [],
            'analysis_status': replication_analysis.get('status'),
            'wire_audit_status': replication_wire.get('status'),
        }
    elif replication_prereg:
        successor = {
            'status': 'conditional_prepared_not_queued',
            'selected_branch': None,
            'run_ids': [],
            'prepared_branches': [
                branch.get('branch') for branch in replication_prereg.get('branches', [])
                if branch.get('branch')
            ],
            'selection_waits_for_run_id': postprocess.get('run_id'),
            'supervisor_status': postprocess.get('status'),
            'analysis_status': replication_analysis.get('status'),
            'wire_audit_status': replication_wire.get('status'),
        }
    original_allocation_run_ids = [
        row.get('run_id') for row in allocation_preparation.get('runs', [])
        if row.get('run_id')
    ]
    retired_allocation_ids = set(allocation_reprioritization.get('retired_unstarted') or [])
    allocation_run_ids = [run_id for run_id in original_allocation_run_ids
                          if run_id not in retired_allocation_ids]
    allocation_runtime = run_chain_status(arms, allocation_run_ids)
    running = [row for row in arms if row.get('status') in ('running', 'starting_server')]
    active_arm = max(
        running,
        key=lambda row: float(row.get('started_unix') or 0),
        default=None,
    )
    return {'generated_unix': time.time(), 'arms': arms,
            # Keep a direct machine-readable pointer as well as the arms list.  The
            # HTML derives the same selection from ``arms``; this field prevents
            # API clients from reporting "nothing running" while a live arm is
            # displayed under the historical successor label.
            'running_now': ({key: active_arm.get(key) for key in (
                'arm', 'title', 'run_id', 'status', 'phase', 'complete_tasks',
                'task_count', 'query_count', 'top1_hits', 'top2_hits',
                'elapsed_seconds', 'budget_seconds', 'concurrency',
            )} if active_arm else None),
            'review': {
                'status': review.get('status'),
                'model': review.get('requested_model'),
                'displayed_model_evidence': review.get('displayed_model_evidence'),
                'displayed_work_time': review.get('displayed_work_time'),
                'conversation_url': review.get('conversation_url'),
                'source_response_sha256': review.get('response_sha256'),
                'primary_reconciliation_path': review.get('primary_reconciliation_path'),
                'next_phase': review.get('next_review_phase'),
            },
            'successor': successor,
            'allocation_review': {
                'status': allocation_review.get('status'),
                'model': allocation_review.get('displayed_model'),
                'conversation_url': allocation_review.get('conversation_url'),
                'response_path': allocation_review.get('response_path'),
                'worked_for': allocation_review.get('worked_for'),
            },
            'compact_skill_review': {
                'interim_audit_status': compact_skill_interim_audit.get('status'),
                'pro_review_status': compact_skill_pro_review.get('status'),
                'model_substitution_used': compact_skill_pro_review.get('model_substitution_used'),
                'evidence_packet': compact_skill_pro_review.get('evidence_packet'),
            },
            'multi_test_validation': {
                'status': (read(ROOT / 'eval_out/opencode_c15_multi_only_validation_seed19_postprocess_status.json') or {}).get('status'),
                'treatment_run_id': multi_only_replication_dispatch.get('run_id'),
                'control_run_id': multi_only_validation_control_dispatch.get('run_id'),
                'two_seed_analysis_status': (multi_only_two_seed_result.get('status')
                                             or multi_only_two_seed_plan.get('status')),
                'two_seed_decision': multi_only_two_seed_result.get('decision'),
                'seed18_known_at_freeze': multi_only_two_seed_plan.get('known_at_freeze'),
                'analysis_disclosure': multi_only_two_seed_plan.get('disclosure'),
            },
            'second_guess_diff': {
                'status': second_guess_diff_status,
                'phase': (second_guess_diff_arm or {}).get('phase'),
                'run_id': second_guess_diff_dispatch.get('run_id'),
                'decision': second_guess_diff_result.get('decision'),
                'requested_tasks': (second_guess_diff_result.get('mechanism') or {}).get('requested_tasks'),
                'accepted_tasks': (second_guess_diff_result.get('mechanism') or {}).get('accepted_tasks'),
                'incremental_top2_correct_outputs': (second_guess_diff_result.get('value') or {}).get(
                    'incremental_top2_correct_outputs'),
            },
            'allocation_experiment': {
                'status': (allocation_runtime.get('status')
                           or allocation_dispatch.get('status')
                           or allocation_dispatch_status.get('status')
                           or allocation_preparation.get('status')),
                'purpose': (
                    'The original second paired comparison was retired after its queued '
                    'challenge arm remained unstarted; accumulated challenge-order evidence '
                    'was judged sufficient. Preserve the three observed arms and proceed to '
                    'the separate 63-output panel.'
                    if allocation_reprioritization else
                    'Two paired seeds compare challenge admission with randomized admission '
                    'on the same 30-task, 43-output panel. Seed 18 runs reverse-random before '
                    'challenge to alternate which policy executes first.'
                ),
                **({'runtime_counts': allocation_runtime.get('counts'),
                    'run_states': allocation_runtime.get('runs'),
                    'dispatch_receipt_status': (allocation_dispatch.get('status')
                                                or allocation_dispatch_status.get('status'))}
                   if allocation_runtime.get('status') else {}),
                'preparation_status': allocation_preparation.get('status'),
                'dispatch_gate_status': allocation_dispatch_status.get('status'),
                'wire_audit_status': allocation_wire.get('status'),
                'postprocess_status': allocation_postprocess.get('status'),
                'result_status': allocation_result.get('status'),
                'result_decision': allocation_result.get('decision'),
                'source_run_id': allocation_preparation.get('source_run_id'),
                'run_ids': allocation_run_ids,
                **({'original_run_ids': original_allocation_run_ids,
                    'retired_unstarted_run_ids': sorted(retired_allocation_ids),
                    'reprioritization_status': allocation_reprioritization.get('status')}
                   if allocation_reprioritization else {}),
                'execution_order': allocation_preparation.get('execution_order'),
                'selection_condition': allocation_preparation.get('source_selected_condition'),
                'initial_predecessor': allocation_preparation.get('initial_predecessor'),
                'prerequisite_result': allocation_preparation.get('prerequisite_result'),
                **({'prepared_successors': [
                    {
                        'name': 'multi-test-first allocation',
                        'status': (multi_test_supersession.get('status')
                                   or multi_test_preparation.get('status')),
                        'run_ids': [multi_test_preparation.get('treatment_run_id')],
                        'dispatch_gate': multi_test_preparation.get('dispatch_gate'),
                        'initial_wave_query_opportunities_control': (
                            multi_test_opportunity.get('control_initial_wave', {})
                            .get('test_output_opportunities')
                        ),
                        'initial_wave_query_opportunities_treatment': (
                            multi_test_opportunity.get('treatment_initial_wave', {})
                            .get('test_output_opportunities')
                        ),
                        'initial_wave_serialized_char_ratio': (
                            multi_test_opportunity.get('initial_serialized_challenge_char_ratio')
                        ),
                    },
                    {
                        'name': 'first-candidate verifier receipt pair',
                        'status': (receipt_pair_dispatch_status.get('status')
                                   or receipt_pair_dispatch.get('status')
                                   or receipt_pair_preparation.get('status')),
                        'run_ids': [row.get('run_id') for row in
                                    receipt_pair_preparation.get('arms', []) if row.get('run_id')],
                        'dispatch_gate': receipt_pair_preparation.get('dispatch_gate'),
                        **({
                            'warm_run_budget_seconds_each': receipt_pair_preparation.get(
                                'warm_run_budget_seconds_each'),
                            'deployment_equivalent_budget_seconds_each': (
                                receipt_pair_preparation.get(
                                    'deployment_equivalent_budget_seconds_each')
                            ),
                            'preregistration_status': receipt_pair_preregistration.get('status'),
                        } if receipt_pair_preparation.get('warm_run_budget_seconds_each')
                             is not None else {}),
                        'measured_trigger_records': (
                            receipt_pair_opportunity.get('failed_first_candidate_records')
                        ),
                        'measured_returned_records': (
                            receipt_pair_opportunity.get('returned_task_records')
                        ),
                        'duplicate_verifier_reruns': (
                            receipt_pair_opportunity.get('detailed_repair_audit', {})
                            .get('first_action_reran_tests')
                        ),
                        'audited_repair_entries': (
                            receipt_pair_opportunity.get('detailed_repair_audit', {})
                            .get('repair_entries')
                        ),
                        'duplicate_verifier_model_tokens': (
                            receipt_pair_opportunity.get('detailed_repair_audit', {})
                            .get('test_rerun_model_total_tokens')
                        ),
                    },
                    {
                        'name': '30-task all-multi-test panel',
                        'purpose': ('Separate output-opportunity experiment: retain all 12 '
                                    'multi-test tasks from the current panel, add every '
                                    'three-test public-eval task, and fill with two-test tasks.'),
                        'status': (multi_only_dispatch.get('status')
                                   or multi_only_preparation.get('status')),
                        'run_ids': [multi_only_preparation.get('treatment_run_id')],
                        'dispatch_gate': (multi_only_dispatch.get('limit')
                                          or multi_only_preparation.get('dispatch_gate')),
                        'task_count': multi_only_preparation.get('task_count'),
                        'query_count': multi_only_preparation.get('query_count'),
                        'visible_test_count_distribution': (
                            multi_only_preparation.get('visible_test_count_distribution')
                        ),
                        'retained_source_task_count': len(
                            multi_only_preparation.get('retained_source_multi_test_task_ids') or []
                        ),
                        'initial_wave_query_opportunities_control': (
                            multi_only_opportunity.get('source_initial_wave', {})
                            .get('test_output_opportunities')
                        ),
                        'initial_wave_query_opportunities_treatment': (
                            multi_only_opportunity.get('treatment_initial_wave', {})
                            .get('test_output_opportunities')
                        ),
                        'initial_wave_serialized_char_ratio': (
                            multi_only_opportunity.get('initial_serialized_challenge_char_ratio')
                        ),
                        'break_even_correct_outputs': (
                            multi_only_prereg.get('break_even_total_correct_outputs')
                        ),
                        'strictly_exceeds_correct_outputs': (
                            multi_only_prereg.get('strictly_exceeds_record_total_correct_outputs')
                        ),
                        'goal_scale_correct_outputs': (
                            multi_only_prereg.get('goal_scale_25_percent_threshold_correct_outputs')
                        ),
                    },
                ]} if (multi_test_preparation or receipt_pair_preparation
                        or multi_only_preparation) else {}),
            },
            'note': 'Kaggle-style output-weighted top-1/top-2 counts and the separate task-macro diagnostic are host-scored; unfinished outputs remain zero in the stated denominator.'}


def detail(arm, task_id):
    if arm == 'arcgentica_qwen38_pilot':
        bundle = PREPARED / f'{ARCGENTICA_CURRENT_RUN_ID}_prepared/bundle'
        plan = read(bundle / 'PLAN.json') or {}
        run = ROOT / 'eval_out' / str(plan.get('run_id') or ARCGENTICA_CURRENT_RUN_ID)
        tasks = read(bundle / 'challenges.json') or {}
        if task_id not in tasks:
            raise ValueError('Unknown Arcgentica pilot task')
        attempt_path = run / 'results' / task_id / 'attempt_0.json'
        attempt = read(attempt_path) or {}
        train_results = attempt.get('train_results') or []
        test_results = attempt.get('test_results') or []
        scored = next((row for candidate in snapshot()['arms']
                       if candidate['arm'] == arm
                       for row in candidate['rows'] if row['task_id'] == task_id), {})
        log_root = run / 'logs' / task_id / '0' / '0'
        logs = []
        if log_root.exists():
            for path in sorted(log_root.glob('agent-*.log')):
                try:
                    logs.append({'agent': path.stem, 'content': path.read_text(errors='replace')})
                except OSError:
                    continue
        initial_prompt_path = bundle / 'arcgentica/arc_agent/prompts.py'
        initial_prompt_source = None
        try:
            initial_prompt_source = initial_prompt_path.read_text()
        except OSError:
            pass
        candidates = []
        for result in test_results:
            try:
                candidates.append(json.loads(result.get('output', '')))
            except (TypeError, ValueError, json.JSONDecodeError):
                candidates.append(result.get('output'))
        return {
            'task_id': task_id, 'arm': arm, 'task': tasks[task_id],
            'gold': (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id, []),
            'status': scored.get('status', 'UNRETURNED'),
            'score_status': 'host-scored' if scored.get('complete') else 'pending',
            'provenance': ('ARC-AGI-2 public evaluation · outcome-independent six-task Arcgentica '
                           'mechanism pilot · query labels retained by host scorer'),
            'rlm_attempts': [{'attempt_1': candidate} for candidate in candidates],
            'candidates': candidates,
            'prompts': [initial_prompt_source] if initial_prompt_source else [],
            'system_prompt': initial_prompt_source,
            'system_prompt_sha256': hashlib.sha256(initial_prompt_source.encode()).hexdigest()
                if initial_prompt_source else None,
            'system_prompt_source': 'Pinned upstream Arcgentica arc_agent/prompts.py',
            'reasoning': [entry['content'] for entry in logs],
            'output': [result.get('output') for result in test_results],
            'source': next((result.get('code') for result in train_results + test_results
                            if result.get('code')), None),
            'tool_trace': logs,
            'rlm': [{
                'num_agents_used': attempt.get('num_agents_used'),
                'agent_usage': attempt.get('agent_usage') or [],
                'time_taken': attempt.get('time_taken'),
                'training_results': train_results,
            }] if attempt else [],
            'error': [attempt.get('error')] if attempt.get('error') else [],
            'archive_root': str(run),
            'records_path': str(attempt_path),
            'submission_path': str(attempt_path),
            'source_path': str(log_root) if log_root.exists() else None,
        }
    run, bundle = paths(arm)
    shared_micro = arm in SHARED_MICRO12_ARMS
    tasks = read(bundle / 'challenges.json') or {}
    if arm == 'dsl_index_six_pilot':
        pilot_ids = (read(bundle / 'PLAN.json') or {}).get('pilot_allowed_task_ids') or []
        if task_id not in pilot_ids:
            raise ValueError('Task not admitted to six-task DSL pilot')
    if task_id not in tasks:
        raise ValueError('Unknown GH200 task')
    pilot = run / ('text/pilot' if arm in PROMPT_RUNS else 'pilot')
    records = (read(pilot / 'records.json') or {}).get('records', [])
    selected = sorted((r for r in records if r.get('task_id') == task_id),
                      key=lambda r: r.get('test_index', 0))
    attempts = (read(pilot / 'submission.json') or {}).get(task_id, [])
    gold = (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id, [])
    scored = next((r for a in snapshot()['arms'] if a['arm'] == arm
                   for r in a['rows'] if r['task_id'] == task_id), {})
    first = selected[0] if selected else {}
    shared_task_group = bool(selected) and all(
        row.get('audit', {}).get('task_grouped') is True
        and row.get('audit', {}).get('shared_solver_across_test_inputs') is True
        and row.get('workspace') == first.get('workspace')
        for row in selected
    )
    stage_sessions = sorted({
        stage.get('session_id')
        for stage in first.get('stages', [])
        if isinstance(stage, dict) and stage.get('session_id')
    })
    system_prompt = read(run / 'SYSTEM_PROMPT.json') or {}
    return {
        'task_id': task_id, 'arm': arm, 'task': tasks[task_id], 'gold': gold,
        'status': scored.get('status', 'UNRETURNED'),
        'score_status': 'host-scored' if scored.get('complete') else 'pending',
        'provenance': ('ARC-AGI-2 public evaluation · exposed shared-server 12-task microbatch'
                       if shared_micro else
                       'ARC-AGI-2 public evaluation · exposed six-task DSL discovery pilot'
                       if arm == 'dsl_index_six_pilot' else
                       'ARC-AGI-2 public evaluation · frozen 30-task Swift/base panel'),
        'rlm_attempts': attempts,
        'candidates': [a.get('attempt_1') for a in attempts],
        'task_execution': {
            'task_grouped': shared_task_group,
            'test_input_count': len(tasks[task_id].get('test', [])),
            'model_rollout_count': 1 if shared_task_group else len(unique_record_values(selected, 'prompt')),
            'workspace_count': len({r.get('workspace') for r in selected if r.get('workspace')}),
            'session_ids': stage_sessions,
            'host_applies_shared_solver_to_each_test_input': shared_task_group,
            'per_query_records_copy_shared_trace': shared_task_group and len(selected) > 1,
        },
        'prompts': unique_record_values(selected, 'prompt'),
        'system_prompt': system_prompt.get('text'),
        'system_prompt_sha256': system_prompt.get('sha256'),
        'system_prompt_source': system_prompt.get('source'),
        'reasoning': unique_record_values(selected, 'reasoning'),
        'output': unique_record_values(selected, 'content'),
        'source': first.get('solver_source_final'),
        'tool_trace': unique_record_values(selected, 'tool_trace'),
        'rlm': unique_record_values(selected, 'rlm'),
        'error': [r.get('error') for r in selected if r.get('error')],
        'archive_root': str(run),
        'records_path': str(pilot / 'records.json'),
        'submission_path': str(pilot / 'submission.json'),
        'source_path': first.get('workspace'),
    }
