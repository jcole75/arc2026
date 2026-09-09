import pytest

from audit_rlm_helper_delivery import summarize


def test_multi_query_records_do_not_duplicate_partial_helpers():
    row = {'task_id': 'fixture', 'stages': [
        {'name': 'rlm_helper_1', 'started_unix': 1, 'content': '',
         'reasoning': 'partial', 'finish_reason': 'length',
         'usage': {'completion_tokens': 8192}, 'usage_incomplete': False},
        {'name': 'rlm_helper_2', 'started_unix': 2, 'content': '',
         'reasoning': 'unfinished', 'error': 'TimeoutError', 'usage': {}}]}
    result = summarize({'records': [row, row]})
    assert result['helper_calls'] == 2
    assert result['calls_with_final_content'] == 0
    assert result['calls_with_reasoning'] == 2
    assert result['recorded_completion_tokens'] == 8192
    assert result['incomplete_usage_calls'] == 1


def test_inconsistent_duplicate_evidence_is_rejected():
    with pytest.raises(ValueError, match='Conflicting'):
        summarize({'records': [
            {'task_id': 'fixture', 'stages': [{'name': 'rlm_helper_1', 'content': 'one'}]},
            {'task_id': 'fixture', 'stages': [{'name': 'rlm_helper_1', 'content': 'two'}]}]})
