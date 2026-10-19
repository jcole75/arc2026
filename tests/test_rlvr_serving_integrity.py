import json
from pathlib import Path
import subprocess

import pytest

from scripts.rlvr_integrity import require_tool_integrity, completed_coverage
from scripts.rlvr_integrity import require_episode_isolation
from scripts.rlvr_serving import IMAGE, OwnedServer, server_command


def stream(*deltas, finish='stop'):
    return '\n\n'.join('data: ' + json.dumps({'choices': [{'delta': delta}]}) for delta in deltas) + '\n\ndata: ' + json.dumps({'choices': [{'delta': {}, 'finish_reason': finish}]}) + '\n\ndata: [DONE]\n\n'


def test_rejects_split_tool_call_hidden_in_reasoning():
    body = stream({'reasoning': 'Now write it. <tool_'},
                  {'reasoning': 'call>\n<function=bash><parameter=command>echo a</parameter></function></tool_call>'})
    with pytest.raises(ValueError, match='parser integrity'):
        require_tool_integrity(body)


def test_parsed_tool_chunks_count_once_and_reasoning_is_allowed():
    body = stream({'reasoning': 'I should write the solver.'},
                  {'tool_calls': [{'index': 0, 'function': {'name': 'bash', 'arguments': '{'}}]},
                  {'tool_calls': [{'index': 0, 'function': {'arguments': '"command":"x"}'}}]},
                  finish='tool_calls')
    assert require_tool_integrity(body)['parsed_tool_calls'] == 1
    assert require_tool_integrity(stream({'reasoning': 'No rule found.'}))['valid']


def test_rejects_tool_xml_returned_as_content():
    with pytest.raises(ValueError, match='parser integrity'):
        require_tool_integrity(stream({'content': '<tool_call>\n{"name":"bash","arguments":{}}</tool_call>'}))


def test_coverage_counts_receipts_not_submission_placeholders():
    panel = {'a': {'test': [{}, {}]}, 'b': {'test': [{}]}}
    assert completed_coverage(panel, [])['returned_outputs'] == 0
    coverage = completed_coverage(panel, [{'task_id': 'a', 'test_index': 1, 'source_written': True}])
    assert coverage['returned_outputs'] == 1 and coverage['pending_outputs'] == 2
    with pytest.raises(ValueError):
        completed_coverage(panel, [{'task_id': 'z', 'test_index': 0}])


def test_administrative_failure_and_expired_dispatch_are_not_model_attempts():
    panel = {'a': {'test': [{}, {}, {}]}}
    rows = [
        {'task_id': 'a', 'test_index': 0, 'error': 'fallback worker failed: ValueError: bad config'},
        {'task_id': 'a', 'test_index': 1, 'execution_status': 'not_started_deadline_exhausted'},
        {'task_id': 'a', 'test_index': 2, 'stages': [
            {'model_result': {'usage': {'output_tokens': 12}}}]}]
    result = completed_coverage(panel, rows)
    assert result['administrative_returned_outputs'] == 3
    assert result['model_attempted_outputs'] == 1
    assert result['execution_error_outputs'] == result['deadline_skipped_outputs'] == 1
    assert result['not_model_attempted_outputs'] == 2


def test_serving_is_pinned_separate_from_training_and_native():
    cmd = server_command(name='owned', model='/base', tokenizer='/tokenizer', adapter='/adapter',
                         base_id='qwen35-9b-base', policy_id='qwen35-9b', concurrency=4)
    assert IMAGE in cmd and 'python' not in cmd
    assert '--rm' in cmd and 'arc2.rlvr.owner=owned' in cmd
    assert cmd[cmd.index('--lora-modules') + 1] == 'qwen35-9b=/models/adapter'
    assert cmd[cmd.index('--reasoning-parser') + 1] == 'qwen3'


def test_stop_container_before_waiting_for_client(monkeypatch):
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps([{'Config': {'Labels': {'arc2.rlvr.owner': 'mine'}}}]))
    monkeypatch.setattr(subprocess, 'run', run)
    class Process:
        def wait(self, timeout):
            assert calls[-1][2] == 'stop'
    OwnedServer(Process(), 'mine').stop_server()


def test_cannot_stop_a_different_owned_container(monkeypatch):
    monkeypatch.setattr(subprocess, 'run', lambda cmd, **kwargs:
                        subprocess.CompletedProcess(cmd, 0, '[{"Config":{"Labels":{}}}]'))
    with pytest.raises(RuntimeError, match='ownership'):
        OwnedServer(None, 'other').stop_server()


def test_training_admission_requires_isolation_receipt():
    good = {'audit': {'protocol_clean': True, 'filesystem_sandboxed': True,
                     'sandbox_network_mode': 'isolated', 'workspace_preflight': {
                         'label_free_test_projection': True, 'test_solution_keys_present': False}}}
    require_episode_isolation([good])
    with pytest.raises(ValueError, match='isolation'):
        require_episode_isolation([{}])
    good['audit']['protocol_clean'] = False
    with pytest.raises(ValueError, match='isolation'):
        require_episode_isolation([good])
