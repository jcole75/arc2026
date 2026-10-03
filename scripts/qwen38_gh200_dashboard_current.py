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
    'quickconclusion_control': 'opencode_rlm27_quickconclusion_control_n30_c15_1200_seed18_20260919_v1',
    'quickconclusion_treatment': 'opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1',
    'quickconclusion_disjointconfirm': 'opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1',
    'quickconclusion_disjointcontrol': 'opencode_rlm27_quickconclusion_disjointcontrol_n30_c15_1200_seed31_20260919_v1',
    'quickconclusion_unmod2_diagnostic': 'opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2',
    'yesno8_admission_treatment': 'opencode_rlm27_quickconclusion_yesno8_admission_n30_c15_1200_seed32_20260919_v1',
    'yesno8_admission_control': 'opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1',
    'quickconclusion_finalcontrol': 'opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2',
    'quickconclusion_outpututility_final30': 'opencode_rlm27_quickconclusion_outpututility_final30_n30_c15_1200_seed18_20260919_v1',
    'quickconclusion_full120': 'opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3',
    'quickconclusion_full120_taskcap1200_failed_v3': 'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v3',
    'quickconclusion_full120_taskcap1200': 'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4',
    'quickconclusion_full120_taskcap1000': 'opencode_rlm27_quickconclusion_full120_taskcap1000_c15_3600_seed18_20260919_v1',
    'quickconclusion_full120_taskcap1200_rep2': 'opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1',
    'loo_priority_full120_taskcap1200': 'opencode_rlm27_loo_priority_full120_taskcap1200_c15_3600_seed18_20260919_v1',
    'loo_priority_full120_uncapped': 'opencode_rlm27_loo_priority_full120_uncapped_c15_3600_seed18_20260919_v1',
    'quickconclusion_inline_train_control': 'opencode_rlm27_quickconclusion_inline_train_control_n30_c15_1200_seed18_20260919_v1',
    'quickconclusion_inline_train_treatment': 'opencode_rlm27_quickconclusion_inline_train_treatment_n30_c15_1200_seed18_20260919_v1',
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
        try:
            return float((run / 'STARTED_UNIX').read_text())
        except (OSError, ValueError):
            return None


def ready_unix(run, prompt_run):
    marker = run / ('text/READY' if prompt_run else 'READY')
    try:
        return float(marker.read_text())
    except (OSError, ValueError):
        return None


def marker_unix(path):
    try:
        return float(Path(path).read_text())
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
    if (run / 'CANCELLED.json').exists() or (archive / 'CANCELLED.json').exists():
        return 'cancelled'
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
    order = ('sealed', 'finished_unsealed', 'running', 'queued', 'prepared', 'cancelled',
             'infrastructure_failure', 'failed', 'unknown')
    display = ' · '.join(
        f'{counts[state]} {state.replace("_", " ")}' for state in order if counts.get(state)
    )
    return {'status': display or None, 'counts': counts, 'runs': states}


def snapshot():
    arms = []
    for arm in ('swift', 'base', 'swift_clean', 'prompt_short', 'prompt_legacy_repeat', 'prompt_short_stripped', 'control_c15_repeat', 'prompt_stripped_repeat', 'user_system_prompt_c15', 'swift_nvfp4_vllm', 'repetition_guard_c15', 'repetition_guard24_c15', 'visible_sjf_c15', 'generic_dsl_c15', 'visible_sjf_seed2_c15', 'challenge_seed2_c15', 'identified_loop_recovery_c15', 'challenge_seed3_c15', 'visible_sjf_seed3_c15', 'tool_visibility_control_c15', 'tool_visibility_pruned_c15', 'clean_control_repeat_c15', 'passive_prompt_control_c15', 'passive_capture_treatment_c15', 'inline_feedback_control_c15', 'inline_feedback_treatment_c15', 'native_continue_control_c15', 'native_continue_treatment_c15', 'dsl_index_six_pilot', 'default_compaction_c15', 'matched_compaction_c15', 'rescue_off_c15', 'rescue_on_c15', 'rescue_only_c15', 'quickconclusion_control', 'quickconclusion_treatment', 'quickconclusion_disjointconfirm', 'quickconclusion_disjointcontrol', 'quickconclusion_unmod2_diagnostic', 'yesno8_admission_treatment', 'yesno8_admission_control', 'quickconclusion_finalcontrol', 'quickconclusion_outpututility_final30', 'quickconclusion_full120', 'quickconclusion_full120_taskcap1200_failed_v3', 'quickconclusion_full120_taskcap1200', 'quickconclusion_full120_taskcap1000', 'quickconclusion_full120_taskcap1200_rep2', 'loo_priority_full120_taskcap1200', 'loo_priority_full120_uncapped', 'quickconclusion_inline_train_control', 'quickconclusion_inline_train_treatment', *REPLICATION_RUNS, *TRANSFER_RUNS, *ALLOCATION_RUNS, *MULTI_ONLY_RUNS, *SHARED_MICRO12_ARMS):
        run, bundle = paths(arm)
        shared_micro = arm in SHARED_MICRO12_ARMS
        run_root = run.parent if shared_micro else run
        if shared_micro and not any((run_root / name).exists() for name in ('QUEUED', 'STARTED', 'TERMINAL')):
            continue
        if arm in ('visible_sjf_seed2_c15', 'challenge_seed2_c15', 'identified_loop_recovery_c15', 'challenge_seed3_c15', 'visible_sjf_seed3_c15', 'tool_visibility_control_c15', 'tool_visibility_pruned_c15', 'clean_control_repeat_c15', 'passive_prompt_control_c15', 'passive_capture_treatment_c15', 'inline_feedback_control_c15', 'inline_feedback_treatment_c15', 'native_continue_control_c15', 'native_continue_treatment_c15', 'dsl_index_six_pilot', 'default_compaction_c15', 'matched_compaction_c15', 'rescue_off_c15', 'rescue_on_c15', 'rescue_only_c15', 'quickconclusion_control', 'quickconclusion_treatment', 'quickconclusion_disjointconfirm', 'quickconclusion_disjointcontrol', 'quickconclusion_unmod2_diagnostic', 'yesno8_admission_treatment', 'yesno8_admission_control', 'quickconclusion_finalcontrol', 'quickconclusion_outpututility_final30', 'quickconclusion_full120', 'quickconclusion_full120_taskcap1200_failed_v3', 'quickconclusion_full120_taskcap1200', 'quickconclusion_full120_taskcap1000', 'quickconclusion_full120_taskcap1200_rep2', 'loo_priority_full120_taskcap1200', 'loo_priority_full120_uncapped', 'quickconclusion_inline_train_control', 'quickconclusion_inline_train_treatment', *REPLICATION_RUNS, *TRANSFER_RUNS, *ALLOCATION_RUNS, *MULTI_ONLY_RUNS) and not (
                (run / 'QUEUED').exists() or (run / 'STARTED').exists() or (run / 'TERMINAL').exists()
                or (PREPARED / run.name / 'STARTED').exists() or (PREPARED / run.name / 'TERMINAL').exists()
                or (run / 'live_score' / 'LIVE_SCORE.json').exists()
                or (arm == 'loo_priority_full120_taskcap1200' and (bundle / 'PLAN.json').exists())
                or (arm == 'loo_priority_full120_uncapped' and any(
                    (run / name).exists() for name in ('QUEUED', 'STARTED', 'TERMINAL')))):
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
        loo_screen = run / 'text/loo_priority_screen'
        loo_screen_samples_complete = sum(
            (loo_screen / f'sample{index}/COMPLETE').is_file() for index in (1, 2)
        )
        loo_screen_receipt = read(loo_screen / 'SCREEN_RECEIPT.json') or {}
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
            and plan.get('fresh_leaderboard_eligible') is not False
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
            'Cancelled before useful inference' if status == 'cancelled' else
            'Pilot sealed; attempt 2 rejected (0 accepted alternatives)' if status == 'mechanism_rejected' else
            'Run failed before budget cutoff' if status == 'infrastructure_failure' else status
        )
        if (arm in {'loo_priority_full120_taskcap1200', 'loo_priority_full120_uncapped'}
                and status == 'running' and not (run / 'text/command.json').is_file()):
            phase = (
                'Loading model before charged LOO screen' if not ready else
                f'Model ready; charged LOO screen {loo_screen_samples_complete}/2 samples complete'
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
                'NVFP4/vLLM · matched 20-minute baseline · public30/43 · seed 18' if arm == 'quickconclusion_control' else
                'NVFP4/vLLM · matched 20-minute quick-conclusion prompt · public30/43 · seed 18' if arm == 'quickconclusion_treatment' else
                'NVFP4/vLLM · quick-conclusion prompt · task-disjoint confirmation30/43 · seed 31' if arm == 'quickconclusion_disjointconfirm' else
                'NVFP4/vLLM · default prompt control · same task-disjoint confirmation30/43 · seed 31' if arm == 'quickconclusion_disjointcontrol' else
                'NVFP4/vLLM · quick-conclusion prompt + early rescue step 2 · scored-panel diagnostic' if arm == 'quickconclusion_unmod2_diagnostic' else
                'NVFP4/vLLM · quick-conclusion step 6 · YES/NO-8 admission treatment · fresh panel' if arm == 'yesno8_admission_treatment' else
                'NVFP4/vLLM · quick-conclusion step 6 · multi-test-first matched control · fresh panel' if arm == 'yesno8_admission_control' else
                'NVFP4/vLLM · quick-conclusion step 6 · exact final public30 control' if arm == 'quickconclusion_finalcontrol' else
                'NVFP4/vLLM · quick-conclusion step 6 · output-utility admission · exact final public30' if arm == 'quickconclusion_outpututility_final30' else
                'NVFP4/vLLM · quick-conclusion step 6 · full public120 · one-hour continuous admission' if arm == 'quickconclusion_full120' else
                'NVFP4/vLLM · quick-conclusion step 6 · 1,200-second task cap · failed frozen parser v3' if arm == 'quickconclusion_full120_taskcap1200_failed_v3' else
                'NVFP4/vLLM · quick-conclusion step 6 · full public120 · 1,200-second task cap' if arm == 'quickconclusion_full120_taskcap1200' else
                'NVFP4/vLLM · quick-conclusion step 6 · full public120 · 1,000-second task cap' if arm == 'quickconclusion_full120_taskcap1000' else
                'NVFP4/vLLM · quick-conclusion step 6 · full public120 · 1,200-second task cap · replication 2' if arm == 'quickconclusion_full120_taskcap1200_rep2' else
                'NVFP4/vLLM · full public120 · fresh two-sample LOO priority · conditional 1,200-second task cap' if arm == 'loo_priority_full120_taskcap1200' else
                'NVFP4/vLLM · full public120 · fresh two-sample LOO priority · uncapped tasks' if arm == 'loo_priority_full120_uncapped' else
                'NVFP4/vLLM · quick-conclusion step 6 · inline-training matched control' if arm == 'quickconclusion_inline_train_control' else
                'NVFP4/vLLM · quick-conclusion step 6 · compact training pairs in initial prompt' if arm == 'quickconclusion_inline_train_treatment' else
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
            'queued_unix': marker_unix(run / 'QUEUED'),
            'predecessor_run_id': Path(str(plan.get('predecessor') or '')).name or None,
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
                'OpenCode subrun of a fresh composite routing pipeline; evaluate with the charged screen clock'
                if arm in {'yesno8_admission_treatment', 'quickconclusion_outpututility_final30'} else
                'Matched ordering control for the fresh composite routing pipeline'
                if arm == 'yesno8_admission_control' else
                'reuses previously scored panel for a diagnostic comparison'
                if plan.get('fresh_leaderboard_eligible') is False else
                'post-run extension' if postrun_extension else
                'starting submission contains or cannot exclude prior predictions'),
            'panel_sha256': plan.get('challenge_sha256'),
            'seed': plan.get('seed'),
            **health,
            'source': ('ARC-AGI-2 public evaluation · exposed shared-server 12-task/18-output microbatch; '
                       'not a full30 leaderboard score' if shared_micro else
                       'ARC-AGI-2 public evaluation · exposed six-task DSL discovery pilot; '
                       'not a full30 leaderboard score' if arm == 'dsl_index_six_pilot' else
                       'ARC-AGI-2 public evaluation · task-disjoint stratified 30-task/43-output confirmation; '
                       'query labels host-side only' if arm in {
                           'quickconclusion_disjointconfirm', 'quickconclusion_disjointcontrol',
                           'quickconclusion_unmod2_diagnostic',
                           'yesno8_admission_treatment', 'yesno8_admission_control',
                           'quickconclusion_finalcontrol', 'quickconclusion_outpututility_final30',
                       } else
                       'ARC-AGI-2 public evaluation · full 120-task development throughput run; query labels host-side only'
                       if arm in {'quickconclusion_full120', 'quickconclusion_full120_taskcap1200_failed_v3', 'quickconclusion_full120_taskcap1200', 'quickconclusion_full120_taskcap1000', 'quickconclusion_full120_taskcap1200_rep2', 'loo_priority_full120_taskcap1200', 'loo_priority_full120_uncapped'} else
                       'ARC-AGI-2 public evaluation · exposed fixed 30-task diagnostic'),
            'concurrency': plan.get('concurrency', 16),
            'screen_samples_complete': loo_screen_samples_complete,
            'screen_wall_seconds': loo_screen_receipt.get('wall_seconds'),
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
    rlvr_pair_dispatch = read(
        ROOT / 'docs/experiments/arc2_rlvr_update2_dev8_pair_dispatch_20260919.json'
    ) or {}
    if rlvr_pair_dispatch:
        rlvr_pair_result = read(
            ROOT / 'eval_out/arc2_rlvr_update2_dev8_pair_20260919/RESULT.json'
        ) or {}
        rlvr_pair_live = read(
            ROOT / 'eval_out/arc2_rlvr_update2_dev8_pair_20260919/LIVE_STATUS.json'
        ) or {}
        pair_status = rlvr_pair_result.get('status') or rlvr_pair_dispatch.get('status') or 'prepared'
        pair_panel = rlvr_pair_dispatch.get('panel') or {}
        pair_started = rlvr_pair_dispatch.get('launched_unix')
        pair_elapsed = rlvr_pair_result.get('elapsed_seconds')
        if pair_elapsed is None and pair_status in ('running', 'starting') and pair_started:
            pair_elapsed = max(0.0, time.time() - float(pair_started))
        policy_score = rlvr_pair_result.get('update2') or {}
        base_score = rlvr_pair_result.get('base') or {}
        live_base = rlvr_pair_live.get('base') or {}
        live_policy = rlvr_pair_live.get('update2') or {}
        if pair_status == 'running' and (live_base or live_policy):
            pair_phase = (
                'Matched arms generating on GH200 · '
                f"base {live_base.get('record_count', 0)}/{pair_panel.get('task_count', 8)} "
                f"({live_base.get('training_verified', 0)} verified) · "
                f"update-2 {live_policy.get('record_count', 0)}/{pair_panel.get('task_count', 8)} "
                f"({live_policy.get('training_verified', 0)} verified)"
            )
        else:
            pair_phase = ('Both matched arms generating on GH200' if pair_status == 'running'
                          else (f"Terminal · base {base_score.get('query_top2', 0)}/"
                                f"{pair_panel.get('query_count', 8)} vs update-2 "
                                f"{policy_score.get('query_top2', 0)}/"
                                f"{pair_panel.get('query_count', 8)} · adapter rejected")
                          if pair_status == 'complete'
                          else pair_status)
        arms.append({
            'arm': 'arc2_rlvr_update2_dev8_pair',
            'title': 'RLVR update-2 vs frozen base · task-disjoint dev8 · matched shared server',
            'run_id': rlvr_pair_dispatch.get('run_id'),
            'status': pair_status,
            'phase': pair_phase,
            'started_unix': pair_started,
            'ready_unix': None,
            'elapsed_seconds': pair_elapsed,
            'budget_seconds': 3600,
            'task_count': pair_panel.get('task_count'),
            'query_count': pair_panel.get('query_count'),
            'complete_tasks': (policy_score.get('task_count')
                               if policy_score else live_policy.get('record_count', 0)),
            'top1_hits': policy_score.get('query_top1'),
            'top2_hits': policy_score.get('query_top2'),
            'tokens': {'available': False, 'input': None, 'completion': None,
                       'total': None, 'counted_tasks': 0},
            'total_tokens': None,
            'tokens_per_completed_task': None,
            'official_top1_points': policy_score.get('official_top1_points'),
            'official_top2_points': policy_score.get('official_top2_points'),
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': rlvr_pair_result.get('finished_unix'),
            'score_sealed': pair_status == 'complete',
            'score_consistent': pair_status == 'complete',
            'score_fresh': pair_status == 'complete',
            'score_stale_seconds': None,
            'panel_sha256': pair_panel.get('challenges_sha256'),
            'seed': 20260919,
            'source': ('ARC-AGI-2 manifest development split · task-disjoint from RLVR train; '
                       'query labels host-only after both arms terminate'),
            'concurrency': 4,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Frozen native RLVR OpenCode harness',
        })
    dense_rl_candidates = sorted(
        (ROOT / 'docs/experiments').glob(
            'arc2_rlvr_harness_dense_r*_dispatch_*.json'
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    dense_rl_dispatch_path = dense_rl_candidates[0] if dense_rl_candidates else None
    dense_rl_dispatch = read(dense_rl_dispatch_path) if dense_rl_dispatch_path else {}
    if dense_rl_dispatch:
        dense_run_id = (
            dense_rl_dispatch.get('run_id')
            or Path(str(dense_rl_dispatch.get('run_root') or '')).name
        )
        dense_live = read(
            ROOT / 'eval_out' / dense_run_id / 'LIVE_STATUS.json'
        ) or {}
        orchestrator = dense_live.get('orchestrator') or {}
        smoke = dense_live.get('smoke') or {}
        campaign = dense_live.get('campaign') or {}
        orchestrator_phase = orchestrator.get('phase') or 'smoke_queued'
        if orchestrator_phase in {'campaign_completed'}:
            dense_status = 'complete'
        elif orchestrator_phase in {'smoke_failed', 'smoke_failed_verification', 'campaign_failed'}:
            dense_status = 'failed'
        elif orchestrator_phase in {'smoke_update_from_verified_group', 'campaign_starting'}:
            dense_status = 'running'
        elif campaign and campaign.get('phase') == 'failed':
            dense_status = 'failed'
        elif campaign and campaign.get('phase') in {'completed', 'stopped_at_group_budget', 'paused_at_group_boundary'}:
            dense_status = 'complete'
        elif campaign:
            dense_status = 'running'
        elif smoke and smoke.get('phase') != 'waiting_for_predecessor_and_empty_gpu':
            dense_status = 'running'
        else:
            dense_status = 'queued'
        active_rl = campaign or smoke
        active_group_summary = dense_live.get('active_group_summary') or {}
        active_update_result = dense_live.get('active_update_result') or {}
        active_backend_audit = dense_live.get('active_backend_audit') or {}
        active_started = (
            (dense_live.get('campaign_started') or {}).get('started_unix')
            or (dense_live.get('smoke_started') or {}).get('started_unix')
        )
        active_elapsed = active_rl.get('elapsed_seconds')
        if dense_status == 'running' and active_started:
            active_elapsed = max(
                float(active_elapsed or 0),
                max(0.0, time.time() - float(active_started)),
            )
        completed_updates = int(active_rl.get('completed_updates') or 0)
        reward_values = active_rl.get('rewards') or active_group_summary.get('rewards') or []
        reward_values = [float(value) for value in reward_values if value is not None]
        generated_token_values = [
            int(value) for value in (active_group_summary.get('generated_tokens') or [])
            if value is not None
        ]
        target_updates = int(
            dense_rl_dispatch.get('target_total_updates')
            or (12 if campaign else 1)
        )
        phase_labels = {
            'smoke_queued': 'Queued behind current full120 run · one-update smoke first',
            'smoke_update_from_verified_group': 'Smoke · updating from immutable policy-bound group',
            'campaign_starting': 'Smoke passed · starting fresh 12-update campaign',
            'campaign_completed': '12-update campaign terminal · evaluation pending',
            'smoke_failed': 'One-update smoke failed · campaign blocked',
            'smoke_failed_verification': 'Smoke update verification failed · campaign blocked',
            'campaign_failed': 'Campaign terminated with failure',
        }
        dense_phase = phase_labels.get(orchestrator_phase)
        if active_rl and active_rl.get('phase'):
            active_location = ''
            if active_rl.get('group') is not None:
                active_location += f" · group {active_rl.get('group')}"
            active_task_id = (
                active_rl.get('task_id') or active_group_summary.get('task_id')
            )
            if active_task_id:
                active_location += f" · task {active_task_id}"
            dense_phase = (
                ('Campaign' if campaign else 'Smoke') + ' · '
                + str(active_rl.get('phase')).replace('_', ' ')
                + f' · updates {completed_updates}/{target_updates}'
                + active_location
            )
        arms.append({
            'arm': dense_run_id,
            'title': (
                'Qwen-27B harness-adaptation RL · dense verifier reward · '
                f'target update {target_updates}'
            ),
            'run_id': dense_run_id,
            'predecessor_run_id': Path(str(dense_rl_dispatch.get('predecessor') or '')).name,
            'status': dense_status,
            'phase': dense_phase,
            'queued_unix': dense_rl_dispatch.get('dispatched_unix'),
            'started_unix': active_started,
            'ready_unix': None,
            'elapsed_seconds': active_elapsed,
            'budget_seconds': None,
            'task_count': target_updates,
            'query_count': None,
            'complete_tasks': completed_updates,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': False, 'input': None, 'completion': None,
                       'total': None, 'counted_tasks': 0},
            'total_tokens': None,
            'tokens_per_completed_task': None,
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': False,
            'score_consistent': False,
            'score_fresh': False,
            'score_stale_seconds': None,
            'panel_sha256': None,
            'seed': 20260920 if campaign else 20260919,
            'source': ('Official ARC-AGI-2 training and allowed public-evaluation tasks; holdout30 and development32 excluded; '
                       'query and verifier labels remain host-side'),
            'concurrency': 4,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Frozen current quick-conclusion OpenCode harness',
            'current_group': active_rl.get('group'),
            'current_task_id': (
                active_rl.get('task_id') or active_group_summary.get('task_id')
            ),
            'reward_values': reward_values,
            'reward_contrast': (
                max(reward_values) - min(reward_values)
                if len(reward_values) >= 2 else None
            ),
            'active_group_valid_siblings': active_group_summary.get('valid_siblings'),
            'active_group_generated_tokens': generated_token_values,
            'active_group_total_generated_tokens': sum(generated_token_values) if generated_token_values else None,
            'active_update_result': active_update_result or None,
            'active_backend_audit': active_backend_audit or None,
            'training_history': dense_live.get('training_history') or [],
            'campaign_group_stats': dense_live.get('campaign_group_stats') or {},
            'training_diagnostics': dense_live.get('training_diagnostics') or {},
            'training_plan': dense_live.get('training_plan') or {},
            'active_update_progress': dense_live.get('active_update_progress'),
            'failed_setup_runs': [
                'arc2_rlvr_harness_dense_r10_20260919',
                'arc2_rlvr_harness_dense_r11_20260919',
                'arc2_rlvr_harness_dense_r12_20260919',
                'arc2_rlvr_harness_dense_r13_20260919',
                'arc2_rlvr_harness_dense_r14_20260919',
                'arc2_rlvr_harness_dense_r15_20260919',
            ],
            'prepared_successor': dense_rl_dispatch.get('prepared_successor'),
        })
    repair_dispatch = read(
        ROOT / 'docs/experiments/opencode_first_candidate_repair_dev16_pair_dispatch_20260919.json'
    ) or {}
    if repair_dispatch:
        repair_result = read(
            ROOT / 'docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.json'
        ) or {}
        repair_live = read(
            ROOT / 'eval_out/opencode_first_candidate_repair_dev16_pair_20260919/LIVE_STATUS.json'
        ) or {}
        repair_arms = repair_live.get('arms') or {}
        repair_on = repair_arms.get('repair_on') or {}
        repair_off = repair_arms.get('repair_off') or {}
        if repair_result.get('status'):
            repair_status = 'complete'
            result_on = repair_result.get('repair_on') or {}
            result_off = repair_result.get('repair_off') or {}
            repair_phase = (
                f"Terminal host score · repair ON {result_on.get('top2_correct_outputs', 0)}/17 "
                f"({result_on.get('top2_correct_outputs_per_charged_hour', 0):.2f}/h) · "
                f"OFF {result_off.get('top2_correct_outputs', 0)}/17 "
                f"({result_off.get('top2_correct_outputs_per_charged_hour', 0):.2f}/h) · "
                f"gate {'PASS' if (repair_result.get('promotion_gate') or {}).get('passes') else 'FAIL'}"
            )
            active = repair_on
        elif repair_off.get('terminal'):
            repair_status = 'complete_pending_host_score'
            repair_phase = 'Both arms terminal · host score pending'
            active = repair_off
        elif repair_off.get('started'):
            repair_status = 'running_repair_off'
            repair_phase = (
                'Repair OFF control running · '
                f"{repair_off.get('task_count', 0)}/16 tasks returned · "
                f"{repair_off.get('training_verified', 0)} verified"
            )
            active = repair_off
        elif repair_on.get('terminal'):
            repair_status = 'transition_to_repair_off'
            repair_phase = 'Repair ON terminal · starting matched repair OFF control'
            active = repair_on
        elif repair_on.get('started'):
            repair_status = 'running_repair_on'
            repair_phase = (
                'Repair ON treatment running · '
                f"{repair_on.get('task_count', 0)}/16 tasks returned · "
                f"{repair_on.get('training_verified', 0)} verified"
            )
            active = repair_on
        else:
            repair_status = repair_dispatch.get('status') or 'prepared'
            repair_phase = 'Prepared and waiting for admission'
            active = {}
        repair_started = active.get('started_unix')
        if repair_result:
            repair_elapsed = sum(
                float((repair_result.get(key) or {}).get('charged_seconds') or 0)
                for key in ('repair_on', 'repair_off')
            )
        else:
            repair_elapsed = max(0.0, time.time() - float(repair_started)) if repair_started else None
        result_on = repair_result.get('repair_on') or {}
        arms.append({
            'arm': 'opencode_first_candidate_repair_dev16_pair',
            'title': 'First-candidate thinking repair ON/OFF · untouched dev16 · NVFP4/vLLM c15',
            'run_id': 'opencode_first_candidate_repair_dev16_pair_20260919',
            'status': repair_status,
            'phase': repair_phase,
            'started_unix': repair_started,
            'ready_unix': None,
            'elapsed_seconds': repair_elapsed,
            'budget_seconds': 7200 if repair_result else 3600,
            'task_count': 16,
            'query_count': 17,
            'complete_tasks': result_on.get('returned_tasks', active.get('task_count', 0)),
            'top1_hits': result_on.get('top1_correct_outputs'),
            'top2_hits': result_on.get('top2_correct_outputs'),
            'tokens': {'available': result_on.get('total_tokens') is not None,
                       'input': result_on.get('input_tokens'),
                       'completion': result_on.get('output_tokens'),
                       'total': result_on.get('total_tokens'),
                       'counted_tasks': result_on.get('returned_tasks', 0)},
            'total_tokens': result_on.get('total_tokens'),
            'tokens_per_completed_task': (
                result_on.get('total_tokens') / result_on.get('returned_tasks')
                if result_on.get('total_tokens') is not None and result_on.get('returned_tasks') else None),
            'official_top1_points': result_on.get('top1_correct_outputs'),
            'official_top2_points': result_on.get('top2_correct_outputs'),
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': repair_result.get('generated_unix'),
            'score_sealed': bool(repair_result),
            'score_consistent': bool(repair_result),
            'score_fresh': bool(repair_result),
            'score_stale_seconds': None,
            'panel_sha256': (repair_dispatch.get('treatment') or {}).get('challenge_sha256'),
            'seed': 20260921,
            'source': ('ARC-AGI-2 official manifest development split · all 16 tasks untouched '
                       'by both RLVR dev8 panels · 17 outputs · query labels host-only'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Frozen current OpenCode full-rescue policy',
        })
    loo_root = ROOT / 'eval_out/qwen27_loo_code_screen_public30_20260919_v1'
    if loo_root.exists():
        loo_summary = read(loo_root / 'screen/summary.json') or {}
        loo_result = read(loo_root / 'RESULT.json') or {}
        loo_post = read(loo_root / 'POSTPROCESS_STATUS.json') or {}
        loo_plan = read(loo_root / 'screen/generation_plan.json') or {}
        loo_complete = (loo_root / 'COMPLETE').exists() or bool(loo_result)
        loo_failed = (loo_root / 'FAILED').exists()
        loo_status = 'failed' if loo_failed else 'complete' if loo_complete else 'running'
        generation = loo_summary.get('generation') or {}
        loo_phase = (
            f"Complete · held-out training proxy analyzed on {loo_result.get('task_count', 0)}/30 tasks"
            if loo_complete else
            f"{loo_post.get('status', 'waiting_for_GH200_model_server')} · one no-thinking code sample/task · c15"
        )
        loo_started = loo_plan.get('started_unix')
        loo_elapsed = generation.get('wall_seconds')
        if loo_elapsed is None and loo_started:
            loo_elapsed = max(0.0, time.time() - float(loo_started))
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_screen_public30',
            'title': 'Qwen-27B no-thinking direct-code LOO screen · public30 development calibration',
            'run_id': 'qwen27_loo_code_screen_public30_20260919_v1',
            'status': loo_status,
            'phase': loo_phase,
            'started_unix': loo_started,
            'ready_unix': None,
            'elapsed_seconds': loo_elapsed,
            'budget_seconds': None,
            'task_count': 30,
            'query_count': 30,
            'complete_tasks': loo_result.get('task_count', 0),
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': loo_result.get('task_count', 0)},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / loo_result.get('task_count')
                if completion_tokens is not None and loo_result.get('task_count') else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': loo_complete,
            'score_consistent': loo_complete,
            'score_fresh': loo_complete,
            'score_stale_seconds': None,
            'panel_sha256': loo_plan.get('challenge_sha256'),
            'seed': 20260919,
            'source': ('ARC-AGI-2 public evaluation development tasks · one training pair held out '
                       'from generation and scored host-side; real query outputs unused'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'One compact user prompt; thinking disabled; no OpenCode tools',
        })
    loo_dev16_root = ROOT / 'eval_out/qwen27_loo_code_screen_dev16_confirmation_20260919_v1'
    if loo_dev16_root.exists():
        loo_summary = read(loo_dev16_root / 'screen/summary.json') or {}
        loo_result = read(loo_dev16_root / 'RESULT.json') or {}
        loo_plan = read(loo_dev16_root / 'screen/generation_plan.json') or {}
        loo_complete = (loo_dev16_root / 'COMPLETE').exists() or bool(loo_result)
        loo_failed = (loo_dev16_root / 'FAILED').exists()
        loo_status = 'failed' if loo_failed else 'complete' if loo_complete else 'running'
        generation = loo_summary.get('generation') or {}
        loo_phase = (
            f"Complete · frozen nonzero-pixel gate {'PASS' if loo_result.get('promotion_gate_passes') else 'FAIL'}"
            if loo_complete else
            'waiting_for_GH200_model_server · frozen task-disjoint confirmation · c15'
        )
        loo_started = loo_plan.get('started_unix')
        loo_elapsed = generation.get('wall_seconds')
        if loo_elapsed is None and loo_started:
            loo_elapsed = max(0.0, time.time() - float(loo_started))
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_screen_dev16_confirmation',
            'title': 'Qwen-27B no-thinking direct-code LOO screen · task-disjoint dev16 confirmation',
            'run_id': 'qwen27_loo_code_screen_dev16_confirmation_20260919_v1',
            'status': loo_status,
            'phase': loo_phase,
            'started_unix': loo_started,
            'ready_unix': None,
            'elapsed_seconds': loo_elapsed,
            'budget_seconds': None,
            'task_count': 16,
            'query_count': 16,
            'complete_tasks': loo_result.get('task_count', 0),
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': loo_result.get('task_count', 0)},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / loo_result.get('task_count')
                if completion_tokens is not None and loo_result.get('task_count') else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': loo_complete,
            'score_consistent': loo_complete,
            'score_fresh': loo_complete,
            'score_stale_seconds': None,
            'panel_sha256': loo_plan.get('challenge_sha256'),
            'seed': 20260919,
            'source': ('Task-disjoint dev16 development panel · frozen held-out training pixel '
                       'accuracy > 0 cutoff · query labels retained by host'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Identical compact public30 prompt; thinking disabled; no OpenCode tools',
        })
    loo_repair_root = ROOT / 'eval_out/qwen27_loo_code_repair_dev16_20260919_v1'
    if loo_repair_root.exists():
        repair_summary = read(loo_repair_root / 'repair/summary.json') or {}
        repair_plan = read(loo_repair_root / 'repair/generation_plan.json') or {}
        repair_complete = (loo_repair_root / 'COMPLETE').exists() or bool(repair_summary)
        repair_failed = (loo_repair_root / 'FAILED').exists()
        repair_status = 'failed' if repair_failed else 'complete' if repair_complete else 'running'
        generation = repair_summary.get('generation') or {}
        repair_started = repair_plan.get('started_unix')
        repair_elapsed = generation.get('wall_seconds')
        if repair_elapsed is None and repair_started:
            repair_elapsed = max(0.0, time.time() - float(repair_started))
        normalized = repair_summary.get('normalized') or {}
        normalized_rates = normalized.get('rates') or {}
        repair_tasks = len(repair_summary.get('task_ids') or [])
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_repair_dev16',
            'title': 'Qwen-27B no-thinking LOO replacement-code pass · dev16',
            'run_id': 'qwen27_loo_code_repair_dev16_20260919_v1',
            'status': repair_status,
            'phase': (
                f"Complete · {normalized_rates.get('demo_exact', 0) * repair_tasks:.0f}/{repair_tasks} repaired candidates pass all visible pairs"
                if repair_complete else
                'GH200 startup/generation · one complete replacement-code response · c15'
            ),
            'started_unix': repair_started,
            'ready_unix': None,
            'elapsed_seconds': repair_elapsed,
            'budget_seconds': None,
            'task_count': 15,
            'query_count': 15,
            'complete_tasks': repair_tasks if repair_complete else 0,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': repair_tasks},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / repair_tasks
                if completion_tokens is not None and repair_tasks else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': repair_complete,
            'score_consistent': repair_complete,
            'score_fresh': repair_complete,
            'score_stale_seconds': None,
            'panel_sha256': repair_plan.get('challenge_sha256'),
            'seed': 20260920,
            'source': ('Same task-disjoint dev16 LOO panel · prior candidate and visible-training '
                       'receipt only · held-out training labels retained by host'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Compact repair user prompt; thinking disabled; complete replacement code only',
        })
    loo_repair_outputs_root = ROOT / 'eval_out/qwen27_loo_code_repair_outputs_dev16_20260919_v1'
    if loo_repair_outputs_root.exists():
        repair_summary = read(loo_repair_outputs_root / 'repair/summary.json') or {}
        repair_plan = read(loo_repair_outputs_root / 'repair/generation_plan.json') or {}
        repair_complete = (loo_repair_outputs_root / 'COMPLETE').exists() or bool(repair_summary)
        repair_failed = (loo_repair_outputs_root / 'FAILED').exists()
        repair_status = 'failed' if repair_failed else 'complete' if repair_complete else 'running'
        generation = repair_summary.get('generation') or {}
        repair_started = repair_plan.get('started_unix')
        repair_elapsed = generation.get('wall_seconds')
        if repair_elapsed is None and repair_started:
            repair_elapsed = max(0.0, time.time() - float(repair_started))
        normalized = repair_summary.get('normalized') or {}
        normalized_rates = normalized.get('rates') or {}
        repair_tasks = len(repair_summary.get('task_ids') or [])
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_repair_outputs_dev16',
            'title': 'Qwen-27B no-thinking LOO repair with visible outputs · dev16',
            'run_id': 'qwen27_loo_code_repair_outputs_dev16_20260919_v1',
            'status': repair_status,
            'phase': (
                f"Complete · {normalized_rates.get('demo_exact', 0) * repair_tasks:.0f}/{repair_tasks} repaired candidates pass all visible pairs"
                if repair_complete else
                'GH200 startup/generation · one complete replacement-code response · c15'
            ),
            'started_unix': repair_started,
            'ready_unix': None,
            'elapsed_seconds': repair_elapsed,
            'budget_seconds': None,
            'task_count': 15,
            'query_count': 15,
            'complete_tasks': repair_tasks if repair_complete else 0,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': repair_tasks},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / repair_tasks
                if completion_tokens is not None and repair_tasks else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': repair_complete,
            'score_consistent': repair_complete,
            'score_fresh': repair_complete,
            'score_stale_seconds': None,
            'panel_sha256': repair_plan.get('challenge_sha256'),
            'seed': 20260920,
            'source': ('Same task-disjoint dev16 LOO panel · prior candidate and visible-training '
                       'receipt only · held-out training labels retained by host'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Compact repair prompt with visible execution outputs; thinking disabled; replacement code only',
        })
    loo_repair_all_outputs_root = ROOT / 'eval_out/qwen27_loo_code_repair_all_outputs_dev16_20260919_v2'
    if loo_repair_all_outputs_root.exists():
        repair_summary = read(loo_repair_all_outputs_root / 'repair/summary.json') or {}
        repair_plan = read(loo_repair_all_outputs_root / 'repair/generation_plan.json') or {}
        repair_complete = (loo_repair_all_outputs_root / 'COMPLETE').exists() or bool(repair_summary)
        repair_failed = (loo_repair_all_outputs_root / 'FAILED').exists()
        generation = repair_summary.get('generation') or {}
        repair_started = repair_plan.get('started_unix')
        repair_elapsed = generation.get('wall_seconds')
        if repair_elapsed is None and repair_started:
            repair_elapsed = max(0.0, time.time() - float(repair_started))
        normalized = repair_summary.get('normalized') or {}
        normalized_rates = normalized.get('rates') or {}
        repair_tasks = len(repair_summary.get('task_ids') or [])
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_repair_all_outputs_dev16',
            'title': 'Qwen-27B fast code repair with every visible pair run independently · dev16',
            'run_id': 'qwen27_loo_code_repair_all_outputs_dev16_20260919_v2',
            'status': 'failed' if repair_failed else 'complete' if repair_complete else 'running',
            'phase': (
                f"Complete · {normalized_rates.get('demo_exact', 0) * repair_tasks:.0f}/{repair_tasks} repaired candidates pass all visible pairs"
                if repair_complete else
                'GH200 startup/generation · all-pair raw-output diagnostics · one fixed solver/task · c15'
            ),
            'started_unix': repair_started,
            'ready_unix': None,
            'elapsed_seconds': repair_elapsed,
            'budget_seconds': None,
            'task_count': 15,
            'query_count': 15,
            'complete_tasks': repair_tasks if repair_complete else 0,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': repair_tasks},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / repair_tasks
                if completion_tokens is not None and repair_tasks else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': repair_complete,
            'score_consistent': repair_complete,
            'score_fresh': repair_complete,
            'score_stale_seconds': None,
            'panel_sha256': repair_plan.get('challenge_sha256'),
            'seed': 20260920,
            'source': ('Task-disjoint dev16 LOO panel · every visible training input executed in a '
                       'fresh child with raw output/error feedback · held-out labels retained by host'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Compact fixed-code prompt; thinking disabled; all visible per-pair diagnostics included',
        })
    for greenblatt_root in [
        ROOT / 'eval_out/qwen27_greenblatt_fulltrain_multiseq4_dev16_20260919_v1',
        ROOT / 'eval_out/qwen27_greenblatt_fulltrain_multiseq4_contract_dev16_20260919_v2',
        ROOT / 'eval_out/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3',
        ROOT / 'eval_out/qwen27_greenblatt_public_dev15_k4_repair_20260919_v1',
        ROOT / 'eval_out/qwen27_greenblatt_public_dev15_direct_repair_20260919_v1',
        ROOT / 'eval_out/qwen27_execonly_public_dev15_k4_2048_20260919_v1',
        ROOT / 'eval_out/qwen27_lowreason_public_dev15_k4_tb1024_20260919_v1',
        ROOT / 'eval_out/qwen27_shortreason_public_dev15_k4_cap4096_20260919_v1',
        ROOT / 'eval_out/qwen27_execonly_public_dev15_diagnostic_repair_20260919_v1',
        ROOT / 'eval_out/qwen27_ledger_code_disjoint_dev8_20260919_v1',
        ROOT / 'eval_out/qwen27_ledger_code_disjoint_confirm8_20260919_v1',
        ROOT / 'eval_out/qwen27_ledger_testregime_disjoint_dev8_20260919_v1',
    ]:
        if greenblatt_root.exists():
            panel_manifest = read(greenblatt_root / 'manifest.json') or {}
            task_count = int(panel_manifest.get('task_count', 16))
            query_count = int(panel_manifest.get('query_count', 17))
            reused_search = (greenblatt_root / 'REUSED_SEARCH_SOURCE').exists()
            public_panel = 'public_dev15' in greenblatt_root.name
            executable_only = 'execonly' in greenblatt_root.name
            low_reasoning = 'lowreason' in greenblatt_root.name
            ledger_code = 'ledger_code' in greenblatt_root.name or 'ledger_testregime' in greenblatt_root.name
            ledger_confirmation = ledger_code and 'confirm8' in greenblatt_root.name
            ledger_test_regime = ledger_code and 'testregime' in greenblatt_root.name
            search_only = 'multiseq16' in greenblatt_root.name or executable_only or low_reasoning or ledger_code
            samples = 16 if 'multiseq16' in greenblatt_root.name else 4
            policy_result = (
                read(greenblatt_root / 'POLICY_RESULT.json')
                or read(greenblatt_root / 'REUSED_SEARCH_POLICY_RESULT.json')
                or {}
            )
            search_summary = read(greenblatt_root / 'search/summary.json') or {}
            search_plan = read(greenblatt_root / 'search/generation_plan.json') or {}
            if search_only:
                sample_policy = read(greenblatt_root / 'SAMPLE_BUDGET_POLICY.json') or {}
                budget_score = (sample_policy.get('budgets') or {}).get(str(samples)) or {}
                policy_result = {'top1_hits': budget_score.get('top1_hits'), 'top2_hits': budget_score.get('top2_hits')}
            selection = read(greenblatt_root / 'selection.json') or {}
            repair_summary = read(greenblatt_root / 'reasoning_repair/summary.json') or {}
            repair_plan = read(greenblatt_root / 'reasoning_repair/generation_plan.json') or {}
            failed = (greenblatt_root / 'FAILED').exists() or (greenblatt_root / 'REPAIR_FAILED').exists()
            complete = (greenblatt_root / 'COMPLETE').exists()
            if complete:
                phase = (
                    f"Complete · {samples * task_count} sampled programs; {repair_summary.get('attempts', 0)} reasoning repairs"
                )
            elif (greenblatt_root / 'reasoning_repair/GENERATION_COMPLETE').exists():
                phase = 'Repair generation complete · host-side scoring in progress'
            elif repair_plan:
                phase = (
                    f"Full-reasoning repair · {len(repair_plan.get('task_ids') or [])} selected near-misses · c15"
                )
            elif selection:
                phase = 'Augmented verifier selection complete · starting full-reasoning repairs'
            elif (greenblatt_root / 'search/GENERATION_COMPLETE').exists() and not search_summary:
                progress_path = greenblatt_root / 'search/scored_progress.jsonl'
                try:
                    with progress_path.open('rb') as progress_file:
                        scored_count = sum(line.endswith(b'\n') for line in progress_file)
                except OSError:
                    scored_count = 0
                phase = f'Search generation complete · verifying programs {scored_count}/{samples * task_count}'
            elif search_summary:
                phase = ('Search complete · training-only top-two selection and cleanup' if search_only else f'{samples * task_count}-program search complete · original + D4 augmented verifier ranking')
            else:
                phase = ('GH200 bounded-ledger generation, then independent code generation · 4 candidates/task'
                         if ledger_code else f'GH200 startup/search · {samples} sampled programs/task')
            if reused_search:
                phase = ('Complete' if complete else 'Direct-code repair generating' if repair_plan else 'GH200 server startup') + ' · reused search; repair-only comparison'
            started = search_plan.get('started_unix')
            elapsed = None
            try:
                raw_started = (greenblatt_root / 'STARTED_UNIX').read_text().strip()
                started = float(raw_started)
                finished = time.time()
                if complete:
                    clock_path = greenblatt_root / "CLEANUP_CONFIRMED_UNIX"
                    if not clock_path.exists():
                        clock_path = greenblatt_root / "FINISHED_UNIX"
                    finished = float(clock_path.read_text().strip())
                elapsed = max(0.0, finished - started)
            except (OSError, ValueError):
                if started:
                    elapsed = max(0.0, time.time() - float(started))
            search_generation = search_summary.get('generation') or {}
            repair_generation = repair_summary.get('generation') or {}
            completion_tokens = (
                int(search_generation.get('completion_tokens') or 0)
                + int(repair_generation.get('completion_tokens') or 0)
            )
            if reused_search and policy_result.get('composite_completion_tokens') is not None:
                completion_tokens = int(policy_result['composite_completion_tokens'])
            arms.append({
                'arm': greenblatt_root.name,
                'title': ('Qwen-27B direct-code repair · reused search' if reused_search else 'Qwen-27B bounded ledger + visible-test regime check → code k4 · disjoint dev8' if ledger_test_regime else 'Qwen-27B bounded ledger → executable code k4 · frozen confirmation8' if ledger_confirmation else 'Qwen-27B bounded ledger → executable code k4 · disjoint public dev8' if ledger_code else 'Qwen-27B low-reasoning executable k4 · public dev15' if low_reasoning else 'Qwen-27B executable-only k4 · public dev15' if executable_only else 'Qwen-27B public-eval dev15 search + finalized repair' if public_panel else 'Qwen-27B k16 search · dev16' if search_only else 'Qwen-27B full-training search + reasoning repair · dev16') + (' · explicit I/O contract' if 'contract' in greenblatt_root.name else ''),
                'run_id': greenblatt_root.name,
                'leaderboard_eligible': False if reused_search else complete,
                'leaderboard_exclusion_reason': 'Reused search; repair-stage ablation, not a fresh single-clock run' if reused_search else None,
                'status': 'failed' if failed else 'complete' if complete else 'running',
                'phase': phase,
                'started_unix': started,
                'ready_unix': None,
                'elapsed_seconds': elapsed,
                'budget_seconds': None,
                'task_count': task_count,
                'query_count': query_count,
                'complete_tasks': task_count if complete else 0,
                'top1_hits': policy_result.get('top1_hits'),
                'top2_hits': policy_result.get('top2_hits'),
                'tokens': {'available': completion_tokens > 0, 'input': None,
                           'completion': completion_tokens, 'total': completion_tokens,
                           'counted_tasks': task_count if complete else 0},
                'total_tokens': completion_tokens or None,
                'tokens_per_completed_task': completion_tokens / task_count if complete else None,
                'official_top1_points': (policy_result.get('official_top1_points')
                    if policy_result.get('official_top1_points') is not None else
                    sum(t['top1_hits'] / t['outputs'] for t in policy_result.get('tasks', []))
                    if policy_result.get('tasks') else None),
                'official_top2_points': (policy_result.get('official_top2_points')
                    if policy_result.get('official_top2_points') is not None else
                    sum(t['top2_hits'] / t['outputs'] for t in policy_result.get('tasks', []))
                    if policy_result.get('tasks') else None),
                'score_curve': (sample_policy.get('score_curve') or []) if search_only else [],
                'rows': [],
                'score_checkpoint_unix': None,
                'score_sealed': complete,
                'score_consistent': complete,
                'score_fresh': complete,
                'score_stale_seconds': None,
                'panel_sha256': search_plan.get('challenge_sha256'),
                'seed': 20260929 if ledger_code else 20260925,
                'source': ('ARC2 public evaluation: new disjoint development 8 tasks / 9 outputs; all earlier public development and ledger tasks excluded; labels host-side only' if ledger_test_regime else 'ARC2 public evaluation: frozen confirmation 8 tasks / 9 outputs, reserved before development scoring; all training pairs shown; labels host-side only' if ledger_confirmation else 'ARC2 public evaluation: disjoint development 8 tasks / 10 outputs; prior public30 and dev15 excluded; all training pairs shown; labels host-side only' if ledger_code else 'ARC2 public evaluation: 15 tasks / 25 outputs; all training pairs shown; labels host-side only' if public_panel else 'Mixed dev16: 10 training tasks / 6 public-eval tasks · all training pairs shown; '
                           'sampled programs; query labels host-side only'),
                'concurrency': 32 if ledger_code else 4 if 'multiseq16' in greenblatt_root.name else 15,
                'system_prompt': None,
                'system_prompt_sha256': None,
                'system_prompt_source': ('Two-stage no-thinking prompt: compact 384-token ledger with visible-test structural ambiguity check, then executable-only 2,048-token code'
                                         if ledger_test_regime else
                                         'Two-stage no-thinking prompt: compact 384-token hypothesis ledger, then executable-only 2,048-token code'
                                         if ledger_code else
                                         'Short-reasoning direct-code prompt; thinking enabled; 4,096-token total cap; concise final code'
                                         if low_reasoning else
                                         'Executable-only direct-code prompt; no comments or prose; 2,048-token cap'
                                         if executable_only else
                                         'Direct-code search at temperature 0.8, followed by full-reasoning '
                                         'repair of verifier-selected near-misses'),
            })
    loo_reasoning_root = ROOT / 'eval_out/qwen27_loo_code_reasoning_dev16_20260919_v1'
    if loo_reasoning_root.exists():
        repair_summary = read(loo_reasoning_root / 'screen/summary.json') or {}
        repair_plan = read(loo_reasoning_root / 'screen/generation_plan.json') or {}
        repair_result = read(loo_reasoning_root / 'RESULT.json') or {}
        repair_complete = (loo_reasoning_root / 'COMPLETE').exists() or bool(repair_summary)
        repair_failed = (loo_reasoning_root / 'FAILED').exists()
        repair_status = 'failed' if repair_failed else 'complete' if repair_complete else 'running'
        generation = repair_summary.get('generation') or {}
        repair_started = repair_plan.get('started_unix')
        repair_elapsed = generation.get('wall_seconds')
        if repair_elapsed is None and repair_started:
            repair_elapsed = max(0.0, time.time() - float(repair_started))
        normalized = repair_summary.get('normalized') or {}
        repair_tasks = len(repair_summary.get('task_ids') or [])
        completion_tokens = generation.get('completion_tokens')
        arms.append({
            'arm': 'qwen27_loo_code_reasoning_dev16',
            'title': 'Qwen-27B one-shot reasoning direct-code LOO · dev16',
            'run_id': 'qwen27_loo_code_reasoning_dev16_20260919_v1',
            'status': repair_status,
            'phase': (
                f"Complete · strict extraction: {repair_result.get('all_visible_training_pairs_pass', 0)}/{repair_tasks} pass visible pairs; 15/16 hit 8,192-token cap"
                if repair_complete else
                'GH200 startup/generation · one reasoning-enabled direct solver/task · c15'
            ),
            'started_unix': repair_started,
            'ready_unix': None,
            'elapsed_seconds': repair_elapsed,
            'budget_seconds': None,
            'task_count': 16,
            'query_count': 16,
            'complete_tasks': repair_tasks if repair_complete else 0,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': repair_tasks},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / repair_tasks
                if completion_tokens is not None and repair_tasks else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': repair_complete,
            'score_consistent': repair_complete,
            'score_fresh': repair_complete,
            'score_stale_seconds': None,
            'panel_sha256': repair_plan.get('challenge_sha256'),
            'seed': 20260922,
            'source': ('Task-disjoint dev16 LOO panel · one reasoning-enabled direct solver per task; '
                       'held-out training labels retained by host'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Compact direct-code prompt; thinking enabled; no tools',
        })
    for grid_name, grid_title, grid_tasks in (
        ('qwen27_loo_direct_grid_public30_20260919_v1',
         'Qwen-27B direct held-out training grid · public30 calibration', 30),
        ('qwen27_loo_direct_grid_dev16_20260919_v1',
         'Qwen-27B direct held-out training grid · task-disjoint dev16', 16),
        ('qwen27_loo_direct_grid_full120_20260919_v1',
         'Qwen-27B direct held-out training grid · full public evaluation 120', 120),
        ('qwen27_loo_direct_grid_full120_s2_20260919_v1',
         'Qwen-27B direct held-out training grid · full public evaluation 120 · sample 2', 120),
    ):
        grid_root = ROOT / 'eval_out' / grid_name
        if not grid_root.exists():
            continue
        grid_summary = read(grid_root / 'screen/summary.json') or {}
        grid_plan = read(grid_root / 'screen/generation_plan.json') or {}
        grid_complete = (grid_root / 'COMPLETE').exists() or bool(grid_summary)
        grid_failed = (grid_root / 'FAILED').exists()
        grid_started = grid_plan.get('started_unix')
        grid_elapsed = grid_summary.get('generation_seconds')
        if grid_elapsed is None and grid_started:
            grid_elapsed = max(0.0, time.time() - float(grid_started))
        completion_tokens = grid_summary.get('completion_tokens')
        exact = grid_summary.get('exact')
        parsed = grid_summary.get('parsed_grids')
        arms.append({
            'arm': grid_name.replace('_20260919_v1', ''),
            'title': grid_title,
            'run_id': grid_name,
            'status': 'failed' if grid_failed else 'complete' if grid_complete else 'running',
            'phase': (
                f"Complete · held-out exact {exact}/{grid_tasks}; parsed {parsed}/{grid_tasks}"
                if grid_complete else
                'GH200 startup/generation · one no-thinking JSON grid/task · c15'
            ),
            'started_unix': grid_started,
            'ready_unix': None,
            'elapsed_seconds': grid_elapsed,
            'budget_seconds': None,
            'task_count': grid_tasks,
            'query_count': grid_tasks,
            'complete_tasks': grid_tasks if grid_complete else 0,
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': completion_tokens is not None, 'input': None,
                       'completion': completion_tokens, 'total': completion_tokens,
                       'counted_tasks': grid_tasks if grid_complete else 0},
            'total_tokens': completion_tokens,
            'tokens_per_completed_task': (
                completion_tokens / grid_tasks
                if completion_tokens is not None and grid_complete else None),
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [],
            'score_checkpoint_unix': None,
            'score_sealed': grid_complete,
            'score_consistent': grid_complete,
            'score_fresh': grid_complete,
            'score_stale_seconds': None,
            'panel_sha256': grid_plan.get('challenge_sha256'),
            'seed': grid_plan.get('seed'),
            'source': ('LOO held-out training output only · exact/pixel scored host-side; '
                       'real ARC query outputs unused'),
            'concurrency': 15,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Compact direct-grid prompt; thinking disabled; no tools',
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
    selfassess_id = 'qwen27_selfassess_yesno_public30_d4x4_20260919_v1'
    selfassess_root = ROOT / 'eval_out' / selfassess_id
    selfassess_prepared = PREPARED / f'{selfassess_id}_prepared/bundle'
    selfassess_dispatch = read(
        ROOT / 'docs/experiments/qwen27_selfassess_yesno_public30_dispatch_20260919.json'
    ) or {}
    if selfassess_dispatch:
        selfassess_summary = read(selfassess_root / 'screen/SUMMARY.json') or {}
        selfassess_started = started_unix(selfassess_root)
        selfassess_complete = (selfassess_root / 'TERMINAL').exists()
        selfassess_failed = (selfassess_root / 'FAILED').exists()
        selfassess_tasks = selfassess_summary.get('tasks') or []
        selfassess_status = ('failed' if selfassess_failed else 'complete' if selfassess_complete
                             else 'running' if selfassess_started else 'queued')
        selfassess_elapsed = selfassess_summary.get('wall_seconds')
        if selfassess_elapsed is None and selfassess_started:
            selfassess_elapsed = max(0.0, time.time() - float(selfassess_started))
        arms.append({
            'arm': 'qwen27_selfassess_yesno_public30',
            'title': 'Qwen-27B strict YES/NO solvability votes · D4 × 4 · public30',
            'run_id': selfassess_id,
            'leaderboard_eligible': False,
            'leaderboard_exclusion_reason': 'Retrospective routing screen; does not generate query answers',
            'status': selfassess_status,
            'phase': ('Complete · comparing 960 label-safe votes with historical OpenCode outcomes'
                      if selfassess_complete else
                      'GH200 strict YES/NO sampling · 8 reversible views × 4 votes/task'
                      if selfassess_started else
                      'Queued behind matched quick-conclusion treatment'),
            'started_unix': selfassess_started,
            'ready_unix': None,
            'elapsed_seconds': selfassess_elapsed,
            'budget_seconds': None,
            'task_count': 30,
            'query_count': 43,
            'complete_tasks': len(selfassess_tasks),
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': bool(selfassess_summary),
                       'input': selfassess_summary.get('prompt_tokens'),
                       'completion': selfassess_summary.get('completion_tokens'),
                       'total': ((selfassess_summary.get('prompt_tokens') or 0)
                                 + (selfassess_summary.get('completion_tokens') or 0))
                                if selfassess_summary else None,
                       'counted_tasks': len(selfassess_tasks)},
            'total_tokens': (((selfassess_summary.get('prompt_tokens') or 0)
                              + (selfassess_summary.get('completion_tokens') or 0))
                             if selfassess_summary else None),
            'tokens_per_completed_task': None,
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [{'task_id': row.get('task_id'), 'status': 'SCREENED',
                      'complete': True, 'query_count': None,
                      'yes_votes': row.get('yes_votes'),
                      'valid_votes': row.get('valid_votes'),
                      'yes_fraction': row.get('yes_fraction')}
                     for row in selfassess_tasks],
            'score_checkpoint_unix': selfassess_summary.get('finished_unix'),
            'score_sealed': selfassess_complete,
            'score_consistent': selfassess_complete,
            'score_fresh': selfassess_complete,
            'score_stale_seconds': None,
            'panel_sha256': selfassess_dispatch.get('files', {}).get('challenges.json'),
            'seed': 20260930,
            'source': ('ARC2 public evaluation development panel; all training pairs and visible '
                       'test inputs shown; no query outputs or historical outcomes deployed'),
            'concurrency': 30,
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Strict YES/NO self-assessment; thinking disabled; 4-token cap',
        })
    fresh_screen_id = 'qwen27_selfassess_yesno8_fresh30_seed33_20260919_v1'
    fresh_screen_root = ROOT / 'eval_out' / fresh_screen_id
    fresh_screen_receipt = read(
        ROOT / 'docs/experiments/qwen27_yesno8_fresh30_preparation_20260919.json'
    ) or {}
    if fresh_screen_receipt:
        fresh_summary = read(fresh_screen_root / 'screen/SUMMARY.json') or {}
        fresh_started = started_unix(fresh_screen_root)
        fresh_complete = (fresh_screen_root / 'TERMINAL').exists()
        fresh_failed = (fresh_screen_root / 'FAILED').exists()
        fresh_tasks = fresh_summary.get('tasks') or []
        fresh_status = ('failed' if fresh_failed else 'complete' if fresh_complete else
                        'running' if fresh_started else 'queued')
        fresh_elapsed = fresh_summary.get('wall_seconds')
        if fresh_elapsed is None and fresh_started:
            fresh_elapsed = max(0.0, time.time() - float(fresh_started))
        arms.append({
            'arm': 'qwen27_selfassess_yesno8_fresh30',
            'title': 'Qwen-27B eight-vote admission screen · fresh public30',
            'run_id': fresh_screen_id,
            'leaderboard_eligible': False,
            'leaderboard_exclusion_reason': 'Label-safe routing screen; does not generate query answers',
            'status': fresh_status,
            'phase': ('Complete · freezing top-12 plus exploration order' if fresh_complete else
                      'GH200 strict YES/NO sampling · identity + r90 × 4 votes/task'
                      if fresh_started else 'Prepared'),
            'started_unix': fresh_started,
            'elapsed_seconds': fresh_elapsed,
            'budget_seconds': None,
            'task_count': 30,
            'query_count': 43,
            'complete_tasks': len(fresh_tasks),
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': bool(fresh_summary),
                       'input': fresh_summary.get('prompt_tokens'),
                       'completion': fresh_summary.get('completion_tokens'),
                       'total': ((fresh_summary.get('prompt_tokens') or 0)
                                 + (fresh_summary.get('completion_tokens') or 0))
                                if fresh_summary else None,
                       'counted_tasks': len(fresh_tasks)},
            'total_tokens': (((fresh_summary.get('prompt_tokens') or 0)
                              + (fresh_summary.get('completion_tokens') or 0))
                             if fresh_summary else None),
            'tokens_per_completed_task': None,
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [{'task_id': row.get('task_id'), 'status': 'SCREENED', 'complete': True,
                      'query_count': None, 'yes_votes': row.get('yes_votes'),
                      'valid_votes': row.get('valid_votes'),
                      'yes_fraction': row.get('yes_fraction')}
                     for row in fresh_tasks],
            'score_checkpoint_unix': fresh_summary.get('finished_unix'),
            'score_sealed': fresh_complete,
            'score_consistent': fresh_complete,
            'score_fresh': fresh_complete,
            'score_stale_seconds': None,
            'panel_sha256': fresh_screen_receipt.get('bundle_manifest_sha256'),
            'seed': fresh_screen_receipt.get('seed'),
            'source': ('Third task-disjoint ARC2 public-evaluation panel; no query outputs or '
                       'historical outcomes deployed'),
            'concurrency': fresh_screen_receipt.get('concurrency', 30),
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': 'Strict YES/NO self-assessment; thinking disabled; 4-token cap',
        })
    admission_pair_result = read(
        ROOT / 'docs/experiments/qwen27_yesno8_admission_pair_result_20260919.json'
    ) or {}
    if admission_pair_result.get('status') == 'complete':
        treatment_result = admission_pair_result.get('treatment') or {}
        screen_result = admission_pair_result.get('screen') or {}
        treatment_arm = next(
            (row for row in arms
             if row.get('run_id') == PROMPT_RUNS['yesno8_admission_treatment']),
            {},
        )
        screen_tokens = ((screen_result.get('prompt_tokens') or 0)
                         + (screen_result.get('completion_tokens') or 0))
        treatment_tokens = treatment_arm.get('total_tokens')
        composite_tokens = (screen_tokens + treatment_tokens
                            if isinstance(treatment_tokens, (int, float)) else None)
        arms.append({
            'arm': 'yesno8_admission_composite',
            'title': 'Qwen-27B YES/NO-8 admission + quick-conclusion · fully charged composite',
            'run_id': 'qwen27_yesno8_admission_composite_public30_20260919',
            'leaderboard_eligible': False,
            'leaderboard_exclusion_reason': (
                'Fresh composite routing pipeline; reported separately from single-clock runs'
            ),
            'status': 'complete',
            'phase': 'Sealed · screen and OpenCode startup-through-cleanup clocks fully charged',
            'started_unix': fresh_started,
            'elapsed_seconds': treatment_result.get('observed_composite_seconds_with_screen'),
            'budget_seconds': None,
            'task_count': 30,
            'query_count': treatment_result.get('query_count', 43),
            'complete_tasks': treatment_result.get('complete_tasks', 0),
            'top1_hits': treatment_arm.get('top1_hits'),
            'top2_hits': treatment_result.get('top2_hits'),
            'kaggle_top1_correct_outputs': treatment_arm.get('top1_hits'),
            'kaggle_top2_correct_outputs': treatment_result.get('top2_hits'),
            'tokens': {
                'available': composite_tokens is not None,
                'input': None,
                'completion': None,
                'total': composite_tokens,
                'counted_tasks': treatment_result.get('complete_tasks'),
                'incomplete': treatment_tokens is None,
            },
            'total_tokens': composite_tokens,
            'tokens_per_completed_task': (
                composite_tokens / treatment_result['complete_tasks']
                if composite_tokens is not None and treatment_result.get('complete_tasks') else None
            ),
            'official_top1_points': treatment_arm.get('official_top1_points'),
            'official_top2_points': treatment_result.get('official_top2_points'),
            'task_macro_top1_points': treatment_arm.get('official_top1_points'),
            'task_macro_top2_points': treatment_result.get('official_top2_points'),
            'score_curve': [],
            'rows': treatment_arm.get('rows') or [],
            'score_checkpoint_unix': admission_pair_result.get('finished_unix'),
            'score_sealed': True,
            'score_consistent': True,
            'score_fresh': True,
            'score_stale_seconds': None,
            'panel_sha256': treatment_arm.get('panel_sha256'),
            'seed': treatment_arm.get('seed'),
            'source': ('Third task-disjoint ARC2 public-evaluation panel; query labels host-side '
                       'only; complete routing and generation clocks charged'),
            'concurrency': 15,
            'system_prompt': treatment_arm.get('system_prompt'),
            'system_prompt_sha256': treatment_arm.get('system_prompt_sha256'),
            'system_prompt_source': treatment_arm.get('system_prompt_source'),
            'composite_screen_seconds': screen_result.get('startup_through_cleanup_seconds'),
            'composite_generation_seconds': treatment_result.get('startup_through_cleanup_seconds'),
            'outputs_per_hour': treatment_result.get('observed_composite_outputs_per_hour'),
            'decision': admission_pair_result.get('decision'),
        })
    outpututility_screen_id = 'qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1'
    outpututility_screen_root = ROOT / 'eval_out' / outpututility_screen_id
    outpututility_screen_receipt = read(
        ROOT / 'docs/experiments/qwen27_yesno8_outpututility_final30_preparation_20260919.json'
    ) or {}
    outpututility_screen_dispatch = read(
        ROOT / 'docs/experiments/qwen27_yesno8_outpututility_final30_dispatch_20260919.json'
    ) or {}
    if outpututility_screen_receipt:
        utility_summary = read(outpututility_screen_root / 'screen/SUMMARY.json') or {}
        utility_started = started_unix(outpututility_screen_root)
        utility_complete = (outpututility_screen_root / 'TERMINAL').exists()
        utility_failed = (outpututility_screen_root / 'FAILED').exists()
        utility_tasks = utility_summary.get('tasks') or []
        utility_status = ('failed' if utility_failed else 'complete' if utility_complete else
                          'running' if utility_started else
                          'queued' if outpututility_screen_dispatch else 'prepared')
        utility_elapsed = utility_summary.get('wall_seconds')
        if utility_elapsed is None and utility_started:
            utility_elapsed = max(0.0, time.time() - float(utility_started))
        arms.append({
            'arm': 'qwen27_selfassess_yesno8_outpututility_final30',
            'title': 'Qwen-27B eight-vote output-utility screen · exact final public30',
            'run_id': outpututility_screen_id,
            'leaderboard_eligible': False,
            'leaderboard_exclusion_reason': 'Label-safe routing screen; does not generate query answers',
            'status': utility_status,
            'phase': ('Complete · freeze YES fraction × visible test-count order'
                      if utility_complete else
                      'GH200 strict YES/NO sampling · identity + r90 × 4 votes/task'
                      if utility_started else
                      'Queued behind exact final-panel multi-test-first control'
                      if outpututility_screen_dispatch else 'Prepared'),
            'started_unix': utility_started,
            'elapsed_seconds': utility_elapsed,
            'budget_seconds': None,
            'task_count': 30,
            'query_count': 43,
            'complete_tasks': len(utility_tasks),
            'top1_hits': None,
            'top2_hits': None,
            'tokens': {'available': bool(utility_summary),
                       'input': utility_summary.get('prompt_tokens'),
                       'completion': utility_summary.get('completion_tokens'),
                       'total': ((utility_summary.get('prompt_tokens') or 0)
                                 + (utility_summary.get('completion_tokens') or 0))
                                if utility_summary else None,
                       'counted_tasks': len(utility_tasks)},
            'total_tokens': (((utility_summary.get('prompt_tokens') or 0)
                              + (utility_summary.get('completion_tokens') or 0))
                             if utility_summary else None),
            'tokens_per_completed_task': None,
            'official_top1_points': None,
            'official_top2_points': None,
            'score_curve': [],
            'rows': [{'task_id': row.get('task_id'), 'status': 'SCREENED', 'complete': True,
                      'query_count': None, 'yes_votes': row.get('yes_votes'),
                      'valid_votes': row.get('valid_votes'),
                      'yes_fraction': row.get('yes_fraction')}
                     for row in utility_tasks],
            'score_checkpoint_unix': utility_summary.get('finished_unix'),
            'score_sealed': utility_complete,
            'score_consistent': utility_complete,
            'score_fresh': utility_complete,
            'score_stale_seconds': None,
            'panel_sha256': outpututility_screen_receipt.get('challenge_sha256'),
            'seed': outpututility_screen_receipt.get('seed'),
            'source': ('Exact remaining ARC2 public-evaluation 30-task panel; no query outputs '
                       'or historical outcomes deployed'),
            'concurrency': outpututility_screen_receipt.get('concurrency', 30),
            'system_prompt': None,
            'system_prompt_sha256': None,
            'system_prompt_source': ('Strict YES/NO self-assessment; downstream utility is '
                                     'YES fraction × visible test count'),
        })
    outpututility_pair_result = read(
        ROOT / 'docs/experiments/qwen27_outpututility_final30_pair_result_20260919.json'
    ) or {}
    if outpututility_pair_result.get('status') == 'complete':
        treatment_result = outpututility_pair_result.get('treatment') or {}
        screen_result = outpututility_pair_result.get('screen') or {}
        treatment_arm = next(
            (row for row in arms
             if row.get('run_id') == PROMPT_RUNS['quickconclusion_outpututility_final30']),
            {},
        )
        screen_tokens = ((screen_result.get('prompt_tokens') or 0)
                         + (screen_result.get('completion_tokens') or 0))
        treatment_tokens = treatment_arm.get('total_tokens')
        composite_tokens = (screen_tokens + treatment_tokens
                            if isinstance(treatment_tokens, (int, float)) else None)
        arms.append({
            'arm': 'outpututility_final30_composite',
            'title': ('Qwen-27B output-utility admission + quick-conclusion · '
                      'fully charged final-panel composite'),
            'run_id': 'qwen27_outpututility_final30_composite_20260919',
            'leaderboard_eligible': False,
            'leaderboard_exclusion_reason': (
                'Fresh composite routing pipeline; reported separately from single-clock runs'
            ),
            'status': 'complete',
            'phase': 'Sealed · screen and OpenCode startup-through-cleanup clocks fully charged',
            'started_unix': utility_started,
            'elapsed_seconds': treatment_result.get('observed_composite_seconds_with_screen'),
            'budget_seconds': None,
            'task_count': 30,
            'query_count': treatment_result.get('query_count', 43),
            'complete_tasks': treatment_result.get('complete_tasks', 0),
            'top1_hits': treatment_arm.get('top1_hits'),
            'top2_hits': treatment_result.get('top2_hits'),
            'kaggle_top1_correct_outputs': treatment_arm.get('top1_hits'),
            'kaggle_top2_correct_outputs': treatment_result.get('top2_hits'),
            'tokens': {
                'available': composite_tokens is not None,
                'input': None,
                'completion': None,
                'total': composite_tokens,
                'counted_tasks': treatment_result.get('complete_tasks'),
                'incomplete': treatment_tokens is None,
            },
            'total_tokens': composite_tokens,
            'tokens_per_completed_task': (
                composite_tokens / treatment_result['complete_tasks']
                if composite_tokens is not None and treatment_result.get('complete_tasks') else None
            ),
            'official_top1_points': treatment_arm.get('official_top1_points'),
            'official_top2_points': treatment_result.get('official_top2_points'),
            'task_macro_top1_points': treatment_arm.get('official_top1_points'),
            'task_macro_top2_points': treatment_result.get('official_top2_points'),
            'score_curve': [],
            'rows': treatment_arm.get('rows') or [],
            'score_checkpoint_unix': outpututility_pair_result.get('finished_unix'),
            'score_sealed': True,
            'score_consistent': True,
            'score_fresh': True,
            'score_stale_seconds': None,
            'panel_sha256': treatment_arm.get('panel_sha256'),
            'seed': treatment_arm.get('seed'),
            'source': ('Exact final ARC2 public-evaluation 30-task panel; query labels host-side '
                       'only; complete routing and generation clocks charged'),
            'concurrency': 15,
            'system_prompt': treatment_arm.get('system_prompt'),
            'system_prompt_sha256': treatment_arm.get('system_prompt_sha256'),
            'system_prompt_source': treatment_arm.get('system_prompt_source'),
            'composite_screen_seconds': screen_result.get('startup_through_cleanup_seconds'),
            'composite_generation_seconds': treatment_result.get('startup_through_cleanup_seconds'),
            'outputs_per_hour': treatment_result.get('observed_composite_outputs_per_hour'),
            'decision': outpututility_pair_result.get('decision'),
        })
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
    queued = [
        row for row in arms
        if (row.get('status') == 'queued' or (
            row.get('status') == 'prepared'
            and row.get('run_id') == PROMPT_RUNS.get('loo_priority_full120_taskcap1200')
        ))
    ]
    active_run_id = (active_arm or {}).get('run_id')
    direct_successors = [row for row in queued if row.get('predecessor_run_id') == active_run_id]
    queued_arm = min(
        direct_successors or queued,
        key=lambda row: float(row.get('queued_unix') or row.get('started_unix') or float('inf')),
        default=None,
    )
    quick_disjoint_ids = [
        PROMPT_RUNS['quickconclusion_disjointconfirm'],
        PROMPT_RUNS['quickconclusion_disjointcontrol'],
    ]
    quick_disjoint_arms = [row for row in arms if row.get('run_id') in quick_disjoint_ids]
    router_run_id = (
        'qwen27_public30_router_k4_20260919_v2'
        if (ROOT / 'eval_out/qwen27_public30_router_k4_20260919_v2').exists()
        else 'qwen27_public30_router_k4_20260919_v1'
    )
    router_root = ROOT / 'eval_out' / router_run_id
    router_status = (
        'complete' if (router_root / 'TERMINAL').exists() else
        'failed' if (router_root / 'FAILED').exists() else
        'running' if (router_root / 'STARTED_UNIX').exists() else
        'starting_server' if (router_root / 'SERVER_STARTING_UNIX').exists() else
        'queued' if (router_root / 'QUEUED_UNIX').exists() else
        'prepared'
    )
    router_started_path = (
        router_root / 'STARTED_UNIX'
        if (router_root / 'STARTED_UNIX').exists()
        else router_root / 'SERVER_STARTING_UNIX'
    )
    try:
        router_started = float(router_started_path.read_text())
    except (OSError, ValueError):
        router_started = None
    router_summary = read(router_root / 'search/summary.json') or {}
    router_progress_counts = {}
    try:
        for line in (router_root / 'search/scored_progress.jsonl').read_text().splitlines():
            row = json.loads(line)
            task_id = row.get('task_id')
            if task_id:
                router_progress_counts[task_id] = router_progress_counts.get(task_id, 0) + 1
    except (OSError, ValueError):
        pass
    router_completed_tasks = sum(count >= 4 for count in router_progress_counts.values())
    if router_status in {'running', 'starting_server'}:
        active_arm = {
            'arm': 'grounded_router_k4',
            'title': 'Qwen-27B grounded routing probe · 4 executable samples/task',
            'run_id': router_run_id,
            'status': router_status,
            'phase': ('Generating and verifying 120 executable programs'
                      if router_status == 'running' else 'Loading model'),
            'started_unix': router_started,
            'elapsed_seconds': time.time() - router_started if router_started else None,
            'budget_seconds': None,
            'task_count': 30,
            'query_count': 43,
            'complete_tasks': (len(router_summary.get('task_ids') or [])
                               if router_summary else router_completed_tasks),
            'top1_hits': None,
            'top2_hits': None,
            'concurrency': 15,
        }
    quick_pair_result = read(
        ROOT / 'docs/experiments/opencode_quick_conclusion_disjoint_pair_result_20260919.json'
    ) or {}
    early_rescue_preparation = read(
        ROOT / 'docs/experiments/opencode_quickconclusion_unmod2_fresh_pair_preparation_20260919.json'
    ) or {}
    if quick_disjoint_arms and any(
        row.get('status') in ('queued', 'running', 'starting_server') for row in quick_disjoint_arms
    ):
        successor = {
            'status': 'active_chain',
            'selected_branch': 'task_disjoint_quick_conclusion_pair',
            'run_ids': quick_disjoint_ids,
            'prepared_branches': ['qwen27_public30_router_k4_20260919_v1'],
            'following_mechanism_status': router_status,
            'analysis_status': 'automatic_pair_finalizer_waiting',
            'decision': None,
            'independent_confirmation': True,
        }
    elif quick_pair_result:
        successor = {
            'status': router_status,
            'selected_branch': 'grounded_executable_router_probe',
            'run_ids': [router_run_id],
            'prepared_branches': [],
            'following_mechanism_status': router_status,
            'analysis_status': quick_pair_result.get('status'),
            'decision': quick_pair_result.get('decision'),
            'independent_confirmation': bool(
                quick_pair_result.get('task_disjoint_replication_passed')
            ),
        }
    if (active_arm or {}).get('run_id') == PROMPT_RUNS['quickconclusion_unmod2_diagnostic']:
        successor = {
            'status': 'conditional_prepared',
            'selected_branch': 'quick_conclusion_early_rescue_diagnostic',
            'run_ids': [active_arm['run_id']],
            'prepared_branches': [
                row.get('run_id') for row in early_rescue_preparation.get('arms', [])
                if row.get('run_id')
            ],
            'following_mechanism_status': active_arm.get('status'),
            'analysis_status': 'awaiting_fixed_clock_diagnostic',
            'decision': early_rescue_preparation.get('launch_gate'),
            'independent_confirmation': False,
        }
    elif (active_arm or {}).get('run_id') == fresh_screen_id:
        successor = {
            'status': 'active_screen',
            'selected_branch': 'eight_vote_yesno_admission_ordering',
            'run_ids': [fresh_screen_id],
            'prepared_branches': [
                'opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1'
            ],
            'following_mechanism_status': active_arm.get('status'),
            'analysis_status': 'awaiting_fresh_label_safe_votes',
            'decision': 'Freeze top-12 plus three exploration admissions, then run the current step-6 policy.',
            'independent_confirmation': False,
        }
    elif (active_arm or {}).get('run_id') in {
        PROMPT_RUNS['yesno8_admission_treatment'], PROMPT_RUNS['yesno8_admission_control'],
    }:
        successor = {
            'status': 'active_pair',
            'selected_branch': 'eight_vote_yesno_admission_ordering',
            'run_ids': [PROMPT_RUNS['yesno8_admission_treatment'],
                        PROMPT_RUNS['yesno8_admission_control'],
                        PROMPT_RUNS['quickconclusion_finalcontrol'],
                        outpututility_screen_id],
            'prepared_branches': [
                'output_utility_treatment_frozen_after_screen',
            ],
            'following_mechanism_status': active_arm.get('status'),
            'analysis_status': ('treatment_complete_control_running'
                                if (active_arm or {}).get('run_id') == PROMPT_RUNS['yesno8_admission_control']
                                else 'treatment_running_control_queued'),
            'decision': ('Compare composite screen plus treatment outputs/hour with matched step-6 control. '
                         'The exact final-panel control and output-utility screen are queued successors.'),
            'independent_confirmation': True,
        }
    elif (active_arm or {}).get('run_id') in {
        PROMPT_RUNS['quickconclusion_finalcontrol'], outpututility_screen_id,
        PROMPT_RUNS['quickconclusion_outpututility_final30'],
    }:
        current_run_id = active_arm.get('run_id')
        stage = (
            'final_panel_control_running'
            if current_run_id == PROMPT_RUNS['quickconclusion_finalcontrol'] else
            'output_utility_screen_running'
            if current_run_id == outpututility_screen_id else
            'output_utility_treatment_running'
        )
        successor = {
            'status': 'active_confirmation_chain',
            'selected_branch': 'visible_output_utility_admission',
            'run_ids': [PROMPT_RUNS['quickconclusion_finalcontrol'],
                        outpututility_screen_id,
                        PROMPT_RUNS['quickconclusion_outpututility_final30']],
            'prepared_branches': [],
            'following_mechanism_status': active_arm.get('status'),
            'analysis_status': stage,
            'decision': ('Rank by YES fraction times visible query count, then compare the '
                         'charged screen-plus-treatment rate with the matched final-panel control.'),
            'independent_confirmation': True,
        }
    elif outpututility_pair_result:
        successor = {
            'status': outpututility_pair_result.get('status'),
            'selected_branch': 'visible_output_utility_admission',
            'run_ids': [PROMPT_RUNS['quickconclusion_finalcontrol'],
                        outpututility_screen_id,
                        PROMPT_RUNS['quickconclusion_outpututility_final30']],
            'prepared_branches': [],
            'following_mechanism_status': 'terminal',
            'analysis_status': outpututility_pair_result.get('status'),
            'decision': outpututility_pair_result.get('decision'),
            'independent_confirmation': True,
        }
    untimed = read(ROOT / 'eval_out/rlvr_public15_live.json') or {}
    if untimed.get('arms'):
        live_ids = {a['arm'] for a in untimed['arms']}
        has_training = any(a.get('training_history') for a in untimed['arms'])
        arms = untimed['arms'] + [a for a in arms if a['arm'] not in live_ids
                                 and not (has_training and a.get('training_history'))]
        age = time.time() - untimed.get('generated_unix', 0)
        if age > 120:
            for entry in untimed['arms']:
                entry['phase'] = f'Live collector stale ({int(age)}s) · last known: ' + entry['phase']
        active_arm = next((a for a in untimed['arms'] if a['status'] == 'running'), active_arm)
        queued_arm = next((a for a in untimed['arms'] if a['status'] == 'queued'), None)
    return {'generated_unix': time.time(), 'arms': arms,
            'rlvr_current_work': untimed.get('current_work'),
            # Keep a direct machine-readable pointer as well as the arms list.  The
            # HTML derives the same selection from ``arms``; this field prevents
            # API clients from reporting "nothing running" while a live arm is
            # displayed under the historical successor label.
            'running_now': ({key: active_arm.get(key) for key in (
                'arm', 'title', 'run_id', 'status', 'phase', 'complete_tasks',
                'task_count', 'query_count', 'top1_hits', 'top2_hits',
                'elapsed_seconds', 'budget_seconds', 'concurrency',
                'screen_samples_complete', 'screen_wall_seconds',
                'current_group', 'current_task_id', 'failed_setup_runs',
                'tokens', 'total_tokens', 'tokens_per_completed_task',
                'prepared_successor',
                'reward_values', 'reward_contrast', 'active_group_valid_siblings',
                'active_group_generated_tokens', 'active_group_total_generated_tokens',
                'active_update_result',
                'active_backend_audit',
            )} if active_arm else None),
            'queued_next': ({key: queued_arm.get(key) for key in (
                'arm', 'title', 'run_id', 'status', 'phase', 'complete_tasks',
                'task_count', 'query_count', 'top1_hits', 'top2_hits',
                'elapsed_seconds', 'budget_seconds', 'concurrency',
                'screen_samples_complete', 'screen_wall_seconds',
                'current_group', 'current_task_id', 'failed_setup_runs',
                'tokens', 'total_tokens', 'tokens_per_completed_task',
                'prepared_successor',
                'reward_values', 'reward_contrast', 'active_group_valid_siblings',
                'active_group_generated_tokens', 'active_group_total_generated_tokens',
                'active_update_result',
                'active_backend_audit',
            )} if queued_arm else None),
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
            'grounded_router_probe': {
                'run_id': router_run_id,
                'status': router_status,
                'purpose': ('Four executable-only samples per historical public30 task; '
                            'all-training-pair verification and retrospective routing features'),
                'samples_per_task': 4,
                'concurrency': 15,
                'completed_tasks': (len(router_summary.get('task_ids') or [])
                                    if router_summary else router_completed_tasks),
                'verified_candidates': sum(router_progress_counts.values()),
                'query_labels_deployed': False,
            },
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
    if arm.startswith('rlvr_dev32_'):
        data = read(ROOT / 'eval_out/rlvr_public15_live.json') or {}
        item = data.get('details', {}).get(arm + '/' + task_id)
        if item is None:
            raise ValueError('Unknown development32 task')
        return item
    if arm.startswith('untimed_'):
        data = read(ROOT / 'eval_out/rlvr_public15_live.json') or {}
        item = data.get('details', {}).get(arm.removeprefix('untimed_') + '/' + task_id)
        if item is None:
            raise ValueError('Unknown untimed task')
        return item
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
