from pathlib import Path
import time
from types import SimpleNamespace

import pytest
from scripts.prepare_opencode_failure_replay import build_cohort
from scripts.run_opencode_failure_replay import checked_task, run_job


def test_cohort_selection_uses_training_fit_and_lowest_sample_only():
    import copy
    import json

    task = {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}

    def attempt(task_id, sample, verified=False):
        return {'task_id': task_id, 'view': 'identity', 'sample_key': str(sample),
                'sample_index': sample, 'attempt_index': sample,
                'training_verified': verified, 'query_correct': False,
                'raw_records': [{'training_ok_final': verified,
                    'solver_source_final': 'def transform(grid): return grid',
                    'error': 'training failure'}]}
    rows = [attempt('a', 2), attempt('a', 0), attempt('b', 0), attempt('b', 1, True)]
    payload = {'metadata': {'outer_airv_attempts': rows}}

    def transform(t, v):
        return copy.deepcopy(t)
    first = build_cohort(json.dumps(payload).encode(), {'a': task, 'b': task}, transform)
    assert len(first['items']) == 1
    assert first['items'][0]['task_id'] == 'a'
    assert first['items'][0]['source_sample_key'] == '0'
    for row in rows:
        row['query_correct'] = True
    second = build_cohort(json.dumps(payload).encode(), {'a': task, 'b': task}, transform)
    assert first['items'] == second['items']


def test_replay_rejects_query_labels():
    with pytest.raises(ValueError, match='query outputs'):
        checked_task({'train': [{'input': [[0]], 'output': [[1]]}],
                      'test': [{'input': [[2]], 'output': [[3]]}]})


@pytest.mark.parametrize('arm,thinking,total_tokens', [
    ('repair_nothink', 0, 8192),
    ('repair_think4k', 4096, 8192),
    ('repair_think4k12k', 4096, 12288),
])
@pytest.mark.parametrize('late', [False, True])
def test_repair_preserves_feedback_and_never_executes_query(
    tmp_path, arm, thinking, total_tokens, late, monkeypatch
):
    source = 'def transform(grid):\n    return [[1]]\n'
    calls = []
    started = time.time()

    def request(**kwargs):
        calls.append(kwargs)
        return {'content': source, 'model_result': {'usage': {'completion_tokens': 10}}}

    def seed(task, scratch, **kwargs):
        assert kwargs['include_test_inputs'] is False
        scratch.mkdir()

    def verify(scratch, **kwargs):
        assert kwargs['test_inputs'] == []
        assert kwargs['sandbox'] is True
        assert kwargs['sandbox_network_mode'] == 'isolated'
        assert (scratch / 'solver.py').read_text() == source
        if late:
            monkeypatch.setattr(time, 'time', lambda: started + 120)
        return {'training_ok': True, 'candidates': [], 'error': None}

    protocol = SimpleNamespace(_direct_chat_stage=request, _extract_seed_python=lambda x: x,
        build_pseudocode_user_prompt=lambda t: repr(t),
        harness=SimpleNamespace(seed_task_code_workspace=seed),
        DETAILED_TRAIN_ONLY_TESTS='# immutable training tests', execute_task_solver=verify)
    item = {'task_id': '12345678', 'source_sample_key': 'identity-0000', 'view': 'identity',
            'seed': 1, 'source': 'wrong draft', 'feedback': 'training pair 0: wrong shape',
            'task': {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}}
    args = SimpleNamespace(root=tmp_path, runtime=Path('/frozen'), base_url='http://local',
                           model_id='base', bwrap_bin='/usr/bin/bwrap')
    report = run_job(item, arm, args, protocol, time.time() + 60)
    assert report['training_ok'] is True
    assert report['training_ok_within_budget'] is (not late)
    assert report['query_inputs_executed'] is False
    assert calls[0]['thinking_budget'] == thinking
    assert calls[0]['max_tokens'] == total_tokens
    assert 'training pair 0: wrong shape' in calls[0]['prompt']
    assert '12345678' not in calls[0]['prompt']


def test_expired_replay_never_sends_model_request(tmp_path):
    def forbidden(**kwargs):
        raise AssertionError('request must not run')
    protocol = SimpleNamespace(_direct_chat_stage=forbidden,
                               build_pseudocode_user_prompt=lambda t: repr(t))
    item = {'task_id': '12345678', 'source_sample_key': 'identity-0000', 'view': 'identity',
            'seed': 1, 'source': 'draft', 'feedback': 'training failure',
            'task': {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}}
    report = run_job(item, 'repair_nothink', SimpleNamespace(root=tmp_path), protocol, time.time() - 1)
    assert report['training_ok'] is False
    assert report['stages'] == []
    assert 'deadline reached' in report['error']
