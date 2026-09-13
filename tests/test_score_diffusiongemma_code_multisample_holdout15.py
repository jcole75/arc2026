import pytest
import subprocess

from scripts import score_diffusiongemma_code_multisample_holdout15 as scorer


score_choices = scorer.score_choices
select_verified = scorer.select_verified


def test_first_two_distinct_training_verified_predictions_are_selected_without_labels():
    rows = [
        {'task_id': 'a', 'sample_index': 0, 'training_ok': False,
         'predictions': [[[9]]], 'source_sha256': 'wrong', 'elapsed_seconds_since_start': 1},
        {'task_id': 'a', 'sample_index': 1, 'training_ok': True,
         'predictions': [[[1]]], 'source_sha256': 'first', 'elapsed_seconds_since_start': 2},
        {'task_id': 'a', 'sample_index': 2, 'training_ok': True,
         'predictions': [[[1]]], 'source_sha256': 'duplicate', 'elapsed_seconds_since_start': 3},
        {'task_id': 'a', 'sample_index': 3, 'training_ok': True,
         'predictions': [[[2]]], 'source_sha256': 'second', 'elapsed_seconds_since_start': 4},
        {'task_id': 'a', 'sample_index': 4, 'training_ok': True,
         'predictions': [[[9]]], 'source_sha256': 'third', 'elapsed_seconds_since_start': 5},
    ]
    selected = select_verified(rows, ['a'])
    assert [entry['sample_index'] for entry in selected['a']] == [1, 3]
    assert score_choices(selected, {'a': [[[2]]]}, ['a']) == (0, 1)


def test_training_fit_with_missing_second_query_is_not_a_scored_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'source_from_raw', lambda raw: 'def transform(grid):\n return grid\n')
    monkeypatch.setattr(scorer.harness, 'seed_task_code_workspace',
                        lambda task, scratch, **kwargs: scratch.mkdir())
    monkeypatch.setattr(scorer.protocol, 'execute_task_solver',
                        lambda scratch, **kwargs: {
                            'training_ok': True, 'candidates': [[[1]]], 'error': None,
                        })
    row = {'task_id': 'a', 'sample_index': 0, 'raw_code': 'ignored',
           'elapsed_seconds_since_start': 1.0}
    challenges = {'a': {'test': [{'input': [[0]]}, {'input': [[0]]}]}}
    outcome = scorer.verify_one(row, challenges, tmp_path, '/unused/bwrap')
    assert outcome['training_ok']
    assert outcome['predictions'] is None
    assert outcome['error'] == 'invalid_or_incomplete_test_predictions'
    assert select_verified([outcome], ['a']) == {'a': []}
    with pytest.raises(ValueError, match='incomplete test predictions'):
        score_choices({'a': [{'predictions': [[[1]]]}]},
                      {'a': [[[1]], [[1]]]}, ['a'])


def test_bubblewrap_failure_cannot_be_counted_as_a_bad_model_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'source_from_raw', lambda raw: 'def transform(grid):\n return grid\n')
    monkeypatch.setattr(scorer.harness, 'seed_task_code_workspace',
                        lambda task, scratch, **kwargs: scratch.mkdir())
    monkeypatch.setattr(scorer.protocol, 'execute_task_solver',
                        lambda scratch, **kwargs: {
                            'training_ok': False,
                            'error': 'bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted',
                        })
    row = {'task_id': 'a', 'sample_index': 0, 'raw_code': 'ignored',
           'elapsed_seconds_since_start': 1.0}
    with pytest.raises(RuntimeError, match='host sandbox infrastructure failed'):
        scorer.verify_one(row, {'a': {'test': [{'input': [[0]]}]}},
                          tmp_path, '/unused/bwrap')


def test_candidate_timeout_is_recorded_without_stopping_incremental_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'source_from_raw', lambda raw: 'def transform(grid):\n return grid\n')
    monkeypatch.setattr(scorer.harness, 'seed_task_code_workspace',
                        lambda task, scratch, **kwargs: scratch.mkdir())

    def timed_out(scratch, **kwargs):
        raise subprocess.TimeoutExpired(cmd=['bwrap', 'tests.py'], timeout=kwargs['timeout_s'])

    monkeypatch.setattr(scorer.protocol, 'execute_task_solver', timed_out)
    row = {'task_id': 'a', 'sample_index': 3, 'raw_code': 'ignored',
           'elapsed_seconds_since_start': 4.0}
    outcome = scorer.verify_one(row, {'a': {'test': [{'input': [[0]]}]}},
                                tmp_path, '/unused/bwrap')
    assert outcome['parseable_code'] and not outcome['training_ok']
    assert outcome['predictions'] is None
    assert outcome['error'] == 'candidate_execution_timeout'
    assert outcome['verification_timeout_seconds'] == 20
    assert select_verified([outcome], ['a']) == {'a': []}
    assert not (tmp_path / 'a-0003').exists()


def test_syntactically_complete_but_returnless_transform_is_rejected():
    raw = 'def transform(grid):\n    while grid:\n        grid = grid[1:]\n'
    assert scorer.source_from_raw(raw) is not None
    assert scorer.source_from_raw('def transform(grid):\n    return grid\n') is not None


def test_returnless_transform_is_invalid_without_starting_sandbox(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('sandbox should not start')

    monkeypatch.setattr(scorer.harness, 'seed_task_code_workspace', unexpected)
    row = {'task_id': 'a', 'sample_index': 5,
           'raw_code': 'def transform(grid):\n    while grid:\n        grid = grid[1:]\n',
           'elapsed_seconds_since_start': 6.0}
    outcome = scorer.verify_one(row, {'a': {'test': [{'input': [[0]]}]}},
                                tmp_path, '/unused/bwrap')
    assert outcome['parseable_code'] and not outcome['training_ok']
    assert outcome['source_sha256']
    assert outcome['error'] == 'missing_return_statement'
    assert not (tmp_path / 'a-0005').exists()


def test_host_verifier_applies_candidate_timeout_to_both_execution_phases(tmp_path, monkeypatch):
    calls = []

    def run_command(*args, **kwargs):
        calls.append(kwargs['timeout_s'])
        output = '' if len(calls) == 1 else (
            'FINAL_SOLVER_OUTPUTS=[[[1]]]\nFINAL_SOLVER_ERRORS=[]\n'
        )
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=output, stderr='')

    monkeypatch.setattr(scorer.protocol, '_run_solver_command', run_command)
    result = scorer.protocol.execute_task_solver(
        tmp_path, bwrap_bin='bwrap', sandbox=False, test_inputs=[[[0]]], timeout_s=20,
    )
    assert result['training_ok']
    assert result['candidates'] == [[[1]]]
    assert calls == [20, 20]
