"""Recent chart must expose only coherent aggregate, host-scored checkpoints."""
from __future__ import annotations

import hashlib
import json
import pytest

from scripts.qwen38_gh200_dashboard_current import (
    budget_bounded_score_curve, completed_task_ids, score_curve, score_health,
    prompt_run_status, sealed_host_score,
)
import scripts.qwen38_gh200_dashboard_current as dashboard


def test_dashboard_completion_requires_all_query_rows():
    challenges = {'one': {'test': [{}]}, 'two': {'test': [{}, {}]}}
    records = [{'task_id': 'one'}, {'task_id': 'two', 'test_index': 0}]
    assert completed_task_ids(records, challenges) == {'one'}
    records.append({'task_id': 'two', 'test_index': 1})
    assert completed_task_ids(records, challenges) == {'one', 'two'}


def test_score_curve_keeps_valid_output_counts_and_omits_task_payloads(tmp_path):
    rows = [
        {'elapsed_seconds_approx': 10, 'top1_hits': 0, 'top2_hits': 1,
         'complete_tasks': 1, 'task_rows': [{'task_id': 'private-to-chart'}]},
        {'elapsed_seconds_approx': 9, 'top1_hits': 1, 'top2_hits': 2,
         'complete_tasks': 2},
        {'elapsed_seconds_approx': 20, 'top1_hits': 1, 'top2_hits': 44,
         'complete_tasks': 2},
        {'elapsed_seconds_approx': 25, 'top1_hits': 2, 'top2_hits': 3,
         'complete_tasks': 3},
    ]
    (tmp_path / 'score_curve.jsonl').write_text(
        '\n'.join(json.dumps(row) for row in rows) + '\n{partial')

    assert score_curve(tmp_path, 43) == [
        {'seconds': 10.0, 'top1_hits': 0, 'top2_hits': 1, 'complete_tasks': 1},
        {'seconds': 25.0, 'top1_hits': 2, 'top2_hits': 3, 'complete_tasks': 3},
    ]


def test_running_score_health_flags_stale_mirror():
    score = {'submission_sha256': 'abc', 'checkpoint_unix': 100}
    records = {'metadata': {'last_checkpoint_submission_sha256': 'abc'}}
    assert score_health(score, records, 'running', 150)['score_fresh'] is True
    stale = score_health(score, records, 'running', 300)
    assert stale['score_consistent'] is True
    assert stale['score_fresh'] is False
    assert stale['score_stale_seconds'] == 200
    assert score_health(score, records, 'budget_censored', 300)['score_fresh'] is True
    records['metadata']['last_checkpoint_submission_sha256'] = 'newer'
    assert score_health(score, records, 'budget_censored', 300)['score_consistent'] is False


def test_terminal_score_is_bounded_by_cutoff_not_late_host_scoring():
    points = [
        {'seconds': 1600, 'top1_hits': 7, 'top2_hits': 7, 'complete_tasks': 7},
        {'seconds': 3700, 'top1_hits': 8, 'top2_hits': 8, 'complete_tasks': 13},
    ]
    score = {'top1_hits': 8, 'top2_hits': 8, 'complete_tasks': 13}
    files = {'records.json': {'sha256': 'r'}, 'submission.json': {'sha256': 's'}}
    receipt = {'pre_stop_snapshot': {'files': files}, 'post_stop_snapshot': {'files': files}}
    curve = budget_bounded_score_curve(points, score, receipt, 'budget_censored', 3600, True)
    assert curve == [points[0], {'seconds': 3600, 'top1_hits': 8, 'top2_hits': 8,
                                  'complete_tasks': 13, 'terminal_bound': True}]
    assert budget_bounded_score_curve(points, score, {}, 'budget_censored', 3600, True) == [points[0]]


def test_leaderboard_requires_matching_sealed_submission_and_records():
    files = {'records.json': {'sha256': 'r'}, 'submission.json': {'sha256': 's'}}
    receipt = {'pre_stop_snapshot': {'files': files}, 'post_stop_snapshot': {'files': files}}
    assert sealed_host_score(receipt, 'budget_censored', True)
    assert not sealed_host_score(receipt, 'running', True)
    assert not sealed_host_score(receipt, 'infrastructure_failure', True)
    assert not sealed_host_score(receipt, 'budget_censored', False)
    receipt['post_stop_snapshot']['files'] = {'records.json': {'sha256': 'other'},
                                              'submission.json': {'sha256': 's'}}
    assert not sealed_host_score(receipt, 'budget_censored', True)


def test_fresh_placeholder_baseline_rejects_prior_predictions(tmp_path):
    challenges = {
        'one': {'test': [{'input': [[1]]}]},
        'two': {'test': [{'input': [[2]]}, {'input': [[3]]}]},
    }
    baseline = {
        'one': [{'attempt_1': [[0]], 'attempt_2': [[0]]}],
        'two': [
            {'attempt_1': [[0]], 'attempt_2': [[0]]},
            {'attempt_1': [[0]], 'attempt_2': [[0]]},
        ],
    }
    (tmp_path / 'empty_baseline.json').write_text(json.dumps(baseline))
    assert dashboard.fresh_placeholder_baseline(tmp_path, challenges)
    baseline['two'][1]['attempt_2'] = [[7]]
    (tmp_path / 'empty_baseline.json').write_text(json.dumps(baseline))
    assert not dashboard.fresh_placeholder_baseline(tmp_path, challenges)


def test_unique_record_values_collapses_shared_query_row_trace_copies():
    records = [
        {'test_index': 0, 'prompt': 'shared', 'tool_trace': [{'name': 'bash'}]},
        {'test_index': 1, 'prompt': 'shared', 'tool_trace': [{'name': 'bash'}]},
        {'test_index': 2, 'prompt': 'different', 'tool_trace': [{'name': 'edit'}]},
    ]
    assert dashboard.unique_record_values(records, 'prompt') == ['shared', 'different']
    assert dashboard.unique_record_values(records, 'tool_trace') == [
        [{'name': 'bash'}], [{'name': 'edit'}],
    ]


def test_natural_completion_is_terminal_and_sealed_without_cutoff_snapshots(tmp_path):
    (tmp_path / 'TERMINAL').write_text('done')
    receipt = {
        'schema': 'opencode-fixed-run-budget-result-v1',
        'status': 'natural_complete',
        'natural_completion': True,
        'completed_marker_observed': True,
        'terminal_marker_observed': True,
        'controller_returncode': 0,
        'actual_elapsed_seconds': 1330.5,
    }
    assert prompt_run_status(tmp_path, receipt, 100.0) == 'complete'
    assert sealed_host_score(receipt, 'complete', True)
    assert not sealed_host_score({**receipt, 'controller_returncode': 1}, 'complete', True)
    assert not sealed_host_score(receipt, 'complete', False)


@pytest.mark.parametrize('arm', ['visible_sjf_seed2_c15', 'identified_loop_recovery_c15',
                                 'challenge_seed3_c15', 'visible_sjf_seed3_c15',
                                 'tool_visibility_control_c15', 'tool_visibility_pruned_c15'])
def test_prepared_run_stays_off_dashboard_until_actually_queued(tmp_path, monkeypatch, arm):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    run_id = dashboard.PROMPT_RUNS[arm]
    bundle = dashboard.PREPARED / (run_id + '_prepared') / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'PLAN.json').write_text(json.dumps({'run_id': run_id,
        'external_budget_seconds': 3600, 'concurrency': 15}))
    (bundle / 'challenges.json').write_text(json.dumps({'task': {'test': [{'input': [[0]]}]}}))
    assert all(row['run_id'] != run_id for row in dashboard.snapshot()['arms'])
    run = tmp_path / 'eval_out' / run_id
    run.mkdir(parents=True)
    (run / 'QUEUED').write_text('queued')
    rows = [row for row in dashboard.snapshot()['arms'] if row['run_id'] == run_id]
    assert len(rows) == 1 and rows[0]['status'] == 'queued'


def test_remote_terminal_marker_prevents_released_run_from_appearing_live(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    arm = 'matched_compaction_c15'
    run_id = dashboard.PROMPT_RUNS[arm]
    bundle = dashboard.PREPARED / (run_id + '_prepared') / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'PLAN.json').write_text(json.dumps({
        'run_id': run_id, 'external_budget_seconds': 3600, 'concurrency': 15,
    }))
    (bundle / 'challenges.json').write_text(json.dumps({
        'task': {'test': [{'input': [[0]]}]},
    }))
    run = tmp_path / 'eval_out' / run_id
    run.mkdir(parents=True)
    (run / 'STARTED').write_text('100')
    (run / 'REMOTE_TERMINAL_DEFERRED.json').write_text(json.dumps({
        'status': 'budget_censored_remote_terminal',
        'actual_elapsed_seconds': 3603.25,
    }))

    row = next(row for row in dashboard.snapshot()['arms'] if row['run_id'] == run_id)
    assert row['status'] == 'postrun_evidence_deferred'
    assert row['phase'] == (
        'Inference ended; archive collection deferred until the active successor releases'
    )
    assert row['elapsed_seconds'] == 3603.25
    assert row['score_sealed'] is False


def test_dashboard_prefers_session_attributed_task_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    arm = 'transfer_on_seed17'
    run_id = dashboard.TRANSFER_RUNS[arm]
    bundle = dashboard.PREPARED / (run_id + '_prepared') / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'PLAN.json').write_text(json.dumps({
        'run_id': run_id, 'external_budget_seconds': 3600, 'concurrency': 15,
    }))
    (bundle / 'challenges.json').write_text(json.dumps({
        'task': {'test': [{'input': [[0]]}]},
    }))
    run = tmp_path / 'eval_out' / run_id
    run.mkdir(parents=True)
    (run / 'QUEUED').write_text('queued')
    (run / 'TOKEN_SUMMARY.json').write_text(json.dumps({
        'schema': 'openai-http-capture-token-summary-v1', 'total_tokens': 99,
        'completed_responses_with_usage': 1,
    }))
    (run / 'TOKEN_SUMMARY_PER_TASK.json').write_text(json.dumps({
        'schema': 'openai-http-capture-token-summary-v2', 'total_tokens': 12,
        'completed_responses_with_usage': 1,
        'per_task_attribution_available': True,
        'per_task_usage': {'task': {
            'total_tokens': 12, 'responses_without_complete_usage': 0,
        }},
    }))

    result = next(row for row in dashboard.snapshot()['arms']
                  if row['run_id'] == run_id)
    assert result['total_tokens'] == 12
    assert result['tokens']['per_task_attribution_available'] is True
    assert result['rows'][0]['token_usage']['total_tokens'] == 12


def test_latest_rescue_source_first_review_replaces_stale_review_status(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    review_path = tmp_path / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'
    review_path.parent.mkdir(parents=True)
    review_path.write_text('# Complete rescue audit\n')

    review = dashboard.snapshot()['review']
    assert review['status'] == 'rescue_repair_source_first_complete_results_withheld'
    assert review['displayed_work_time'] == '9m 4s'
    assert review['source_response_sha256'] == hashlib.sha256(review_path.read_bytes()).hexdigest()
    assert 'rescue-only' in review['next_phase']


def test_rescue_results_adjudication_replaces_source_first_review(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    source_path = tmp_path / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'
    source_path.parent.mkdir(parents=True)
    source_path.write_text('# Complete rescue audit\n')
    review_dir = tmp_path / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication'
    review_dir.mkdir(parents=True)
    (review_dir / 'receipt.json').write_text(json.dumps({
        'status': 'complete',
        'requested_model': 'GPT-6 Pro',
        'displayed_model': '6 Pro',
        'worked_for': '15m 52s',
        'conversation_url': 'https://chatgpt.com/c/example',
        'response_path': 'docs/experiments/pro_reviews/example/gpt6_pro_response.md',
        'response_sha256': 'abc123',
    }))
    (review_dir / 'decision.json').write_text(json.dumps({
        'status': 'gpt6_pro_results_adjudication_complete',
        'decision': 'dispatch_rescue_only',
    }))

    review = dashboard.snapshot()['review']
    assert review['status'] == 'rescue_repair_results_adjudication_complete'
    assert review['model'] == 'GPT-6 Pro'
    assert review['displayed_work_time'] == '15m 52s'
    assert review['conversation_url'] == 'https://chatgpt.com/c/example'
    assert review['source_response_sha256'] == 'abc123'
    assert 'same-seed rescue-only isolation is running' in review['next_phase']


def test_prepared_replication_branches_are_not_reported_as_queued(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    prereg = tmp_path / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'
    prereg.parent.mkdir(parents=True)
    prereg.write_text(json.dumps({'branches': [
        {'branch': 'rescue_only_vs_on'}, {'branch': 'on_vs_off'},
    ]}))
    status = tmp_path / 'eval_out/opencode_c15_rescue_only_postprocess_status.json'
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({
        'status': 'waiting_for_terminal_observer', 'run_id': 'live-rescue-only',
    }))

    successor = dashboard.snapshot()['successor']
    assert successor['status'] == 'conditional_prepared_not_queued'
    assert successor['selected_branch'] is None
    assert successor['run_ids'] == []
    assert successor['prepared_branches'] == ['rescue_only_vs_on', 'on_vs_off']
    assert successor['selection_waits_for_run_id'] == 'live-rescue-only'


def test_dispatched_replication_successor_lists_receipt_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    dispatch = tmp_path / 'docs/experiments/opencode_c15_rescue_replication_dispatch_20260915.json'
    dispatch.parent.mkdir(parents=True)
    dispatch.write_text(json.dumps({
        'branch': 'rescue_only_vs_on',
        'runs': [{'run_id': 'seed15-on'}, {'run_id': 'seed15-rescue'}],
    }))
    status = tmp_path / 'eval_out/opencode_c15_rescue_only_postprocess_status.json'
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({'status': 'replication_branch_queued'}))
    wire = tmp_path / 'docs/experiments/opencode_c15_rescue_replication_wire_audit_20260915.json'
    wire.write_text(json.dumps({'status': 'waiting_for_remaining_arms'}))

    successor = dashboard.snapshot()['successor']
    assert successor['status'] == 'replication_branch_queued'
    assert successor['selected_branch'] == 'rescue_only_vs_on'
    assert successor['run_ids'] == ['seed15-on', 'seed15-rescue']
    assert successor['prepared_branches'] == []
    assert successor['wire_audit_status'] == 'waiting_for_remaining_arms'


def test_task_allocation_pro_review_is_exposed_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    receipt = tmp_path / 'docs/experiments/pro_reviews/20260915_task_allocation_adjudication/receipt.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({
        'status': 'submitted_response_pending',
        'displayed_model': '6 Pro',
        'conversation_url': 'https://chatgpt.com/c/allocation',
    }))

    review = dashboard.snapshot()['allocation_review']
    assert review == {
        'status': 'submitted_response_pending',
        'model': '6 Pro',
        'conversation_url': 'https://chatgpt.com/c/allocation',
        'response_path': None,
        'worked_for': None,
    }


def test_transfer_successor_uses_live_analysis_wire_and_result_state(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    docs = tmp_path / 'docs/experiments'
    docs.mkdir(parents=True)
    (docs / 'opencode_c15_rescue_transfer30_pair_preregistration_20260915.json').write_text(
        json.dumps({'promotion_gate': 'paired positive rate gate'}))
    (docs / 'opencode_c15_rescue_transfer30_pair_dispatch_20260915.json').write_text(
        json.dumps({'status': 'four_preregistered_arms_queued_not_scored',
                    'runs': [{'run_id': 'on17'}, {'run_id': 'off17'}]}))
    (docs / 'opencode_c15_rescue_transfer30_wire_audit_20260915.json').write_text(
        json.dumps({'status': 'both_pair_first_waves_match'}))
    (docs / 'opencode_c15_rescue_transfer30_pair_result_20260915.json').write_text(
        json.dumps({'status': 'terminal_host_scored_exposed_task_transfer',
                    'decision': 'advance_to_physical_four_l4_comparison'}))
    postprocess = tmp_path / 'eval_out/opencode_c15_rescue_transfer30_pair_postprocess_status.json'
    postprocess.parent.mkdir(parents=True)
    postprocess.write_text(json.dumps({'status': 'sealed_transfer_result_ready_for_decision'}))

    successor = dashboard.snapshot()['successor']

    assert successor['status'] == 'terminal_host_scored_exposed_task_transfer'
    assert successor['analysis_status'] == 'sealed_transfer_result_ready_for_decision'
    assert successor['wire_audit_status'] == 'both_pair_first_waves_match'
    assert successor['decision'] == 'advance_to_physical_four_l4_comparison'
    assert successor['run_ids'] == ['on17', 'off17']


def test_conditional_task_allocation_experiment_is_exposed_without_queue_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    receipt = tmp_path / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({
        'status': 'conditional_prepared_not_uploaded_queued_or_scored',
        'source_run_id': 'frozen-rescue-on',
        'source_selected_condition': 'only after replication',
        'execution_order': ['challenge_seed1', 'random_seed1'],
        'runs': [{'run_id': 'challenge'}, {'run_id': 'random'}],
    }))

    experiment = dashboard.snapshot()['allocation_experiment']
    assert experiment == {
        'status': 'conditional_prepared_not_uploaded_queued_or_scored',
        'purpose': ('Two paired seeds compare challenge admission with randomized '
                    'admission on the same 30-task, 43-output panel. Seed 18 runs '
                    'reverse-random before challenge to alternate which policy executes first.'),
        'preparation_status': 'conditional_prepared_not_uploaded_queued_or_scored',
        'dispatch_gate_status': None,
        'wire_audit_status': None,
        'postprocess_status': None,
        'result_status': None,
        'result_decision': None,
        'source_run_id': 'frozen-rescue-on',
        'run_ids': ['challenge', 'random'],
        'execution_order': ['challenge_seed1', 'random_seed1'],
        'selection_condition': 'only after replication',
        'initial_predecessor': None,
        'prerequisite_result': None,
    }


def test_run_chain_status_uses_live_arm_states_instead_of_dispatch_receipt():
    arms = [
        {'run_id': 'sealed-a', 'status': 'budget_censored', 'score_sealed': True,
         'top2_hits': 18, 'complete_tasks': 17, 'elapsed_seconds': 3604.2},
        {'run_id': 'sealed-b', 'status': 'complete', 'score_sealed': True,
         'top2_hits': 10, 'complete_tasks': 15, 'elapsed_seconds': 3604.7},
        {'run_id': 'active', 'status': 'running', 'score_sealed': False,
         'top2_hits': 6, 'complete_tasks': 8, 'elapsed_seconds': 2312.3},
        {'run_id': 'next', 'status': 'queued', 'score_sealed': False,
         'top2_hits': None, 'complete_tasks': 0, 'elapsed_seconds': None},
    ]

    summary = dashboard.run_chain_status(
        arms, ['sealed-a', 'sealed-b', 'active', 'next']
    )

    assert summary['status'] == '2 sealed · 1 running · 1 queued'
    assert summary['counts'] == {'sealed': 2, 'running': 1, 'queued': 1}
    assert summary['runs'][2] == {
        'run_id': 'active', 'state': 'running', 'top2_hits': 6,
        'complete_tasks': 8, 'elapsed_seconds': 2312.3,
    }


def test_allocation_reprioritization_hides_retired_unstarted_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    docs = tmp_path / 'docs/experiments'
    docs.mkdir(parents=True)
    (docs / 'opencode_c15_task_allocation_pair_preparation_20260915.json').write_text(
        json.dumps({'status': 'prepared', 'runs': [
            {'run_id': 'observed'}, {'run_id': 'retired'},
        ]})
    )
    (docs / 'opencode_c15_allocation_user_reprioritization_20260915.json').write_text(
        json.dumps({'status': 'retired_unstarted',
                    'retired_unstarted': ['retired']})
    )

    experiment = dashboard.snapshot()['allocation_experiment']

    assert experiment['run_ids'] == ['observed']
    assert experiment['original_run_ids'] == ['observed', 'retired']
    assert experiment['retired_unstarted_run_ids'] == ['retired']
    assert 'proceed to the separate 63-output panel' in experiment['purpose']


def test_allocation_experiment_lists_prepared_post_block_successors(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    docs = tmp_path / 'docs/experiments'
    docs.mkdir(parents=True)
    (docs / 'opencode_c15_multi_test_first_preparation_20260915.json').write_text(json.dumps({
        'status': 'prepared_locally_not_uploaded_not_queued_not_scored',
        'treatment_run_id': 'multi-treatment',
        'dispatch_gate': 'review allocation first',
    }))
    (docs / 'opencode_c15_multi_test_first_opportunity_20260915.json').write_text(json.dumps({
        'control_initial_wave': {'test_output_opportunities': 24},
        'treatment_initial_wave': {'test_output_opportunities': 28},
        'initial_serialized_challenge_char_ratio': 0.95,
    }))
    (docs / 'opencode_c15_multi_test_first_superseded_20260915.json').write_text(json.dumps({
        'status': 'superseded_not_dispatched',
    }))
    (docs / 'opencode_c15_first_candidate_receipt_pair_preparation_20260915.json').write_text(
        json.dumps({
            'status': 'prepared_locally_not_uploaded_not_queued_not_scored',
            'arms': [{'run_id': 'receipt-control'}, {'run_id': 'receipt-treatment'}],
            'dispatch_gate': 'keep behind allocation',
        })
    )
    (docs / 'opencode_c15_first_candidate_receipt_opportunity_20260915.json').write_text(
        json.dumps({
            'failed_first_candidate_records': 38,
            'returned_task_records': 70,
            'detailed_repair_audit': {
                'first_action_reran_tests': 15,
                'repair_entries': 19,
                'test_rerun_model_total_tokens': 401664,
            },
        })
    )
    (docs / 'opencode_c15_multi_only_preserve_current_preparation_20260915.json').write_text(
        json.dumps({
            'status': 'prepared_locally_not_uploaded_not_queued_not_scored',
            'treatment_run_id': 'all-multi-treatment',
            'dispatch_gate': 'keep behind allocation',
            'task_count': 30,
            'query_count': 63,
            'visible_test_count_distribution': {'2': 27, '3': 3},
            'retained_source_multi_test_task_ids': [f'task-{i}' for i in range(12)],
        })
    )
    (docs / 'opencode_c15_multi_only_preserve_current_dispatch_20260915.json').write_text(
        json.dumps({'status': 'queued_behind_frozen_allocation_block_not_scored'})
    )
    (docs / 'opencode_c15_multi_only_preserve_current_opportunity_20260915.json').write_text(
        json.dumps({
            'source_initial_wave': {'test_output_opportunities': 24},
            'treatment_initial_wave': {'test_output_opportunities': 33},
            'initial_serialized_challenge_char_ratio': 0.946,
        })
    )
    (docs / 'opencode_c15_multi_only_preserve_current_preregistration_20260915.json').write_text(
        json.dumps({
            'break_even_total_correct_outputs': 18,
            'strictly_exceeds_record_total_correct_outputs': 19,
            'goal_scale_25_percent_threshold_correct_outputs': 23,
        })
    )

    successors = dashboard.snapshot()['allocation_experiment']['prepared_successors']
    assert successors == [
        {
            'name': 'multi-test-first allocation',
            'status': 'superseded_not_dispatched',
            'run_ids': ['multi-treatment'],
            'dispatch_gate': 'review allocation first',
            'initial_wave_query_opportunities_control': 24,
            'initial_wave_query_opportunities_treatment': 28,
            'initial_wave_serialized_char_ratio': 0.95,
        },
        {
            'name': 'first-candidate verifier receipt pair',
            'status': 'prepared_locally_not_uploaded_not_queued_not_scored',
            'run_ids': ['receipt-control', 'receipt-treatment'],
            'dispatch_gate': 'keep behind allocation',
            'measured_trigger_records': 38,
            'measured_returned_records': 70,
            'duplicate_verifier_reruns': 15,
            'audited_repair_entries': 19,
            'duplicate_verifier_model_tokens': 401664,
        },
        {
            'name': '30-task all-multi-test panel',
            'purpose': ('Separate output-opportunity experiment: retain all 12 '
                        'multi-test tasks from the current panel, add every '
                        'three-test public-eval task, and fill with two-test tasks.'),
            'status': 'queued_behind_frozen_allocation_block_not_scored',
            'run_ids': ['all-multi-treatment'],
            'dispatch_gate': 'keep behind allocation',
            'task_count': 30,
            'query_count': 63,
            'visible_test_count_distribution': {'2': 27, '3': 3},
            'retained_source_task_count': 12,
            'initial_wave_query_opportunities_control': 24,
            'initial_wave_query_opportunities_treatment': 33,
            'initial_wave_serialized_char_ratio': 0.946,
            'break_even_correct_outputs': 18,
            'strictly_exceeds_correct_outputs': 19,
            'goal_scale_correct_outputs': 23,
        },
    ]


def test_prepared_replication_bundle_without_runtime_marker_stays_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'PREPARED', tmp_path / 'prepared')
    arm = 'r0on_on_seed15'
    run_id = dashboard.REPLICATION_RUNS[arm]
    bundle = tmp_path / 'prepared' / f'{run_id}_prepared' / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'PLAN.json').write_text(json.dumps({'run_id': run_id}))

    assert all(row['arm'] != arm for row in dashboard.snapshot()['arms'])
