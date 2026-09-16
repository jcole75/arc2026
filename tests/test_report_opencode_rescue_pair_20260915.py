import pytest

from scripts.report_opencode_rescue_pair_20260915 import (
    mechanism_task_breakdown,
    validate_budget_result,
)


def test_accepts_natural_full_panel_completion_before_ceiling():
    validate_budget_result(
        {
            'status': 'natural_complete',
            'actual_elapsed_seconds': 1717.8,
            'natural_completion': True,
            'completed_marker_observed': True,
            'terminal_marker_observed': True,
        },
        external_budget=3600,
        completed_tasks=30,
        task_count=30,
    )


def test_rejects_natural_completion_with_missing_tasks():
    with pytest.raises(RuntimeError, match='natural-completion'):
        validate_budget_result(
            {
                'status': 'natural_complete',
                'actual_elapsed_seconds': 1717.8,
                'natural_completion': True,
                'completed_marker_observed': True,
                'terminal_marker_observed': True,
            },
            external_budget=3600,
            completed_tasks=29,
            task_count=30,
        )


def test_accepts_budget_censored_run_at_ceiling():
    validate_budget_result(
        {
            'status': 'budget_censored',
            'actual_elapsed_seconds': 3604.1,
            'natural_completion': False,
            'terminal_marker_observed': True,
        },
        external_budget=3600,
        completed_tasks=16,
        task_count=30,
    )


def test_mechanism_breakdown_separates_rescue_paths_and_outputs():
    rows = {
        'a': {'query_count': 2, 'top2_hits': 2},
        'b': {'query_count': 1, 'top2_hits': 1},
        'c': {'query_count': 1, 'top2_hits': 0},
        'd': {'query_count': 1, 'top2_hits': 0},
        'e': {'query_count': 1, 'top2_hits': 0},
    }
    records = [
        *[{'task_id': 'a', 'no_write_rescue_ran': False, 'stages': []}] * 2,
        {'task_id': 'b', 'no_write_rescue_ran': True,
         'training_ok_final': True, 'solver_source_final': 'pass-source',
         'stages': [{'name': 'no_write_rescue', 'model_result': {
             'first_candidate_stop': {'captured': True, 'training_passed': True,
                                      'source_sha256': 'first-pass'}}}]},
        {'task_id': 'c', 'no_write_rescue_ran': True,
         'training_ok_final': True, 'solver_source_final': 'repaired-source',
         'stages': [{'name': 'no_write_rescue', 'model_result': {
             'first_candidate_stop': {'captured': True, 'training_passed': False,
                                      'source_sha256': 'failed-source'}}},
                    {'name': 'first_candidate_thinking_repair'}]},
        {'task_id': 'd', 'no_write_rescue_ran': True,
         'training_ok_final': True, 'solver_source_final': 'other-source',
         'stages': [{'name': 'no_write_rescue', 'model_result': {
             'first_candidate_stop': {'captured': False, 'training_passed': False,
                                      'source_sha256': None}}}]},
    ]
    result = mechanism_task_breakdown(records, rows)
    categories = result['returned_task_categories']
    assert categories['primary_without_rescue']['top2_correct_outputs'] == 2
    assert categories['rescue_first_candidate_training_pass']['top2_correct_outputs'] == 1
    assert categories['rescue_then_thinking_repair_final_pass']['tasks'] == 1
    assert categories['rescue_then_thinking_repair_final_pass']['source_changed_after_first_candidate'] == 1
    assert categories['rescue_other_final_training_pass']['tasks'] == 1
    assert result['censored_or_missing_tasks'] == 1


def test_mechanism_breakdown_rejects_query_row_trace_mismatch():
    rows = {'a': {'query_count': 2, 'top2_hits': 0}}
    records = [
        {'task_id': 'a', 'no_write_rescue_ran': False, 'stages': []},
        {'task_id': 'a', 'no_write_rescue_ran': True, 'stages': []},
    ]
    with pytest.raises(RuntimeError, match='mechanism trace differs'):
        mechanism_task_breakdown(records, rows)
