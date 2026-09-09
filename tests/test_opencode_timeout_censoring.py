import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_opencode_timeout_censoring import summarize, signals


def timeout_stage():
    return {'name': 'solver', 'model_result': {'timed_out': True}}


def test_query_duplicates_and_recovery_do_not_invalidate_final_prediction():
    row = {'task_id': 'a', 'training_ok_final': True, 'attempt_1': [[1]], 'stages': [timeout_stage()]}
    data = summarize({'records': [dict(row, test_index=0), dict(row, test_index=1)]})
    assert data['tasks'] == data['timed_out_tasks'] == 1
    assert data['timed_out_without_prediction'] == data['timed_out_unverified_tasks'] == 0


def test_airv_failed_attempts_and_zero_final_rows_are_counted():
    data = summarize({'records': [], 'metadata': {
        'planned_task_count': 2, 'task_panel': {'task_ids': ['a', 'b']},
        'outer_airv_attempts': [{'task_id': 'a', 'raw_records': [{'stages': [timeout_stage()]}]}],
        'outer_airv_completion': {'active_workers': 3}}})
    assert data['tasks'] == 0
    assert data['timed_out_tasks'] == data['attempt_timeout_count'] == 1
    assert data['missing_final_task_ids'] == ['a', 'b']
    assert data['active_workers_at_last_checkpoint'] == 3
    assert not data['explicit_scheduler_cutoff']


def test_length_and_step_limits_are_distinct_from_timeouts():
    data = summarize({'records': [{'task_id': 'a', 'training_ok': True, 'candidates': [[[1]]],
        'stages': [{'name': 'code', 'model_result': {'finish_reason': 'length'}},
                   {'name': 'solver', 'model_result': {'stop_reason': 'step_cap'}}]}]})
    assert data['timed_out_tasks'] == 0
    assert data['token_limited_tasks'] == data['step_limited_tasks'] == 1
    assert data['task_details'][0]['has_prediction']
    assert data['task_details'][0]['training_verified']


def test_model_text_is_not_execution_evidence():
    assert signals({'reasoning': {'timed_out': True}, 'content': 'timeout',
                    'tool_trace': [{'error': 'timeout'}], 'source': 'timeout'}) == []
    assert signals({'airv_view_records': {'rot90': [{'error': 'request timed out'}]}})


def test_empty_or_malformed_candidate_containers_are_not_predictions():
    data = summarize({"records": [{"task_id": "a", "candidates": [None, [], [[]], [[1], [1, 2]]]}]})
    assert not data["task_details"][0]["has_prediction"]
