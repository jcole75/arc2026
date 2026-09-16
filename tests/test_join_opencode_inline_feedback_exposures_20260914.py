from scripts.join_opencode_inline_feedback_exposures_20260914 import join


def test_query_rows_do_not_duplicate_one_tool_call():
    call = {'call_id': 'call-1', 'name': 'write', 'status': 'completed'}
    stage = {'name': 'solver', 'session_id': 'ses-1', 'tool_trace': [call]}
    record = {'task_id': 'task-1', 'stages': [stage]}
    wire = {'schema': 'opencode-inline-feedback-wire-audit-v1', 'first_exposures': [
        {'completed_upstream_200': True, 'sequence': 4, 'session_id': 'ses-1',
         'tool_call_id': 'call-1', 'source_sha256': 'a' * 64, 'status': 'pass',
         'tool_name': 'write', 'tool_targets_solver_py': True},
    ]}
    result = join(wire, {'records': [record, record]})
    assert result['record_rows'] == 2
    assert result['record_task_groups'] == 1
    assert result['distinct_persisted_tool_calls'] == 1
    assert result['linked_first_exposures'] == 1
    assert result['exposures'][0]['task_id'] == 'task-1'


def test_unreturned_and_conflicting_provenance_are_not_claimed_linked():
    wire = {'schema': 'opencode-inline-feedback-wire-audit-v1', 'first_exposures': [
        {'completed_upstream_200': True, 'session_id': 'ses-x', 'tool_call_id': 'call-x',
         'status': 'fail', 'tool_name': 'write'},
    ]}
    result = join(wire, {'records': []})
    assert result['unlinked_first_exposures'] == 1
    assert result['exposures'][0]['task_id'] is None


def test_shorter_duplicate_trace_does_not_create_false_conflict():
    call = {'call_id': 'call-1', 'name': 'write', 'status': 'completed'}
    first = {'task_id': 'task-1', 'stages': [
        {'name': 'solver', 'session_id': 'ses-1', 'tool_trace': [call]}]}
    later = {'task_id': 'task-1', 'stages': [
        {'name': 'solver', 'session_id': 'ses-1', 'tool_trace': [call,
            {'call_id': 'call-2', 'name': 'bash', 'status': 'completed'}]}]}
    wire = {'schema': 'opencode-inline-feedback-wire-audit-v1', 'first_exposures': [
        {'completed_upstream_200': True, 'session_id': 'ses-1',
         'tool_call_id': 'call-1', 'status': 'pass', 'tool_name': 'write'},
    ]}
    result = join(wire, {'records': [first, later]})
    assert result['conflicting_persisted_call_ids'] == 0
    assert result['exposures'][0]['later_tool_events_in_stage'] == 1
