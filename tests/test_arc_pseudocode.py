import json
from types import SimpleNamespace
import time

import pytest
from scripts import run_arc_pseudocode as runner


def test_grid_schema_rejects_booleans_ragged_and_out_of_palette():
    for value in ([[True]], [[10]], [[1], [1, 2]], []):
        assert not runner.grid(value)
    assert runner.grid([[0, 9]])
    with pytest.raises(ValueError):
        runner.parse_grids('{"outputs":[[[1]]]}', 2)


@pytest.mark.parametrize('view', ['identity', 'rot90', 'rot180', 'rot270', 'flip_h', 'flip_v', 'transpose'])
def test_spatial_view_round_trip(view):
    board = [[0, 1, 2], [3, 4, 5]]
    assert runner.inverse_grid(runner.transform_grid(board, view), view) == board


def test_task_view_transforms_demonstration_outputs_but_has_no_query_labels():
    task = {'train': [{'input': [[1, 2]], 'output': [[3], [4]]}],
            'test': [{'input': [[5, 6]]}]}
    transformed = runner.transform_task(task, 'rot90')
    assert transformed['train'][0] == {'input': [[1], [2]], 'output': [[4, 3]]}
    assert set(transformed['test'][0]) == {'input'}


def test_no_query_labels_accepted():
    with pytest.raises(ValueError):
        runner.visible_prompt({'train': [], 'test': [{'input': [[1]], 'output': [[2]]}]})


@pytest.mark.parametrize('encoding,needle', [
    ('digits', '09'), ('lowercase', 'aj'), ('punctuation', '.%')])
def test_board_encodings_round_trip_visibly(encoding, needle):
    prompt = runner.visible_prompt({'train': [], 'test': [{'input': [[0, 9]]}]}, encoding)
    assert needle in prompt


@pytest.mark.parametrize('retry_second,expected_second', [([[2]], [[2]]), ([[1]], [])])
def test_pseudocode_committed_before_direct_grids_and_diversity_retry(tmp_path, monkeypatch, retry_second, expected_second):
    from io import BytesIO
    responses = [
        {'hypotheses': [{'pseudocode': 'copy the object'}, {'pseudocode': 'recolor the object'}]},
        {'outputs': [[[1]]]}, {'outputs': [[[1]]]}, {'outputs': [retry_second]}]
    calls = []
    def request(req, timeout):
        body = json.loads(req.data)
        assert 'tools' not in body and 'functions' not in body
        assert 'root ::=' in body['structured_outputs']['grammar']
        assert body['chat_template_kwargs']['enable_thinking'] is True
        assert body['thinking_token_budget'] > 0
        assert body['max_tokens'] > body['thinking_token_budget']
        if calls:
            assert (tmp_path / 'pilot/scratch/scratch_abcdef01/PSEUDOCODE_COMMITTED.json').exists()
        calls.append(body)
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(responses.pop(0))}, 'finish_reason': 'stop'}],
                                  'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}).encode())
    monkeypatch.setattr(runner.urllib.request, 'urlopen', request)
    args = SimpleNamespace(root=tmp_path, base_url='http://fake', replicate=0)
    task = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[1]]}]}
    records = runner.solve('abcdef01', task, args, time.time()+60)
    assert len(calls) == 4
    prompt = calls[0]['messages'][1]['content']
    assert 'Figure out the transformation demonstrated by the training pairs' in prompt
    assert 'reason mentally' not in prompt.lower()
    assert 'object-level' not in prompt.lower()
    assert records[0]['attempt_1'] == [[1]] and records[0]['attempt_2'] == expected_second
    assert records[0]['audit']['verification_used'] is False
    assert records[0]['training_ok_final'] is None
    assert len(records[0]['stages']) == 4


def test_bad_pseudocode_does_not_proceed_to_grid_calls(tmp_path, monkeypatch):
    from io import BytesIO
    calls = []
    def request(*a, **k):
        calls.append(1)
        return BytesIO(json.dumps({'choices': [{'message': {'content': 'not JSON'}}]}).encode())
    monkeypatch.setattr(runner.urllib.request, 'urlopen', request)
    task = {'train': [], 'test': [{'input': [[1]]}]}
    rows = runner.solve('abcdef01', task, SimpleNamespace(root=tmp_path, base_url='http://fake', replicate=0), time.time()+60)
    assert len(calls) == 1 and rows[0]['attempt_1'] == [] and rows[0]['parse_errors']

@pytest.mark.parametrize('integrated', [False, True])
def test_single_answer_paths_do_not_generate_second_candidate(tmp_path, monkeypatch, integrated):
    from io import BytesIO
    hypotheses = {'hypotheses': [{'pseudocode': 'Copy every input cell unchanged.'}]}
    responses = [{**hypotheses, 'outputs': [[[1]]]}] if integrated else [hypotheses, {'outputs': [[[1]]]}]
    calls = []
    def request(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        assert body['chat_template_kwargs']['enable_thinking'] is True
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(responses.pop(0)), 'reasoning': 'Apply identity.'}, 'finish_reason': 'stop'}]}).encode())
    monkeypatch.setattr(runner.urllib.request, 'urlopen', request)
    args = SimpleNamespace(root=tmp_path, base_url='http://fake', replicate=0, single_answer=True, integrated=integrated)
    rows = runner.solve('abcdef01', {'train': [], 'test': [{'input': [[1]]}]}, args, time.time()+60)
    assert len(calls) == (1 if integrated else 2)
    assert rows[0]['attempt_1'] == [[1]] and rows[0]['attempt_2'] == []
    assert not rows[0]['parse_errors']
    assert len(json.loads(rows[0]['content'])['hypotheses']) == 1


def test_prompts_do_not_prescribe_a_reasoning_method():
    text = (runner.SYSTEM + '\n' + runner.HYPOTHESES).lower()
    for phrase in ('reason mentally', 'object-level', 'color roles', 'precise coordinates',
                   'visual reasoning', 'no tools', 'verification feedback'):
        assert phrase not in text


def test_review_stage_commits_revised_pseudocode_before_grid(tmp_path, monkeypatch):
    from io import BytesIO
    responses = [
        {'hypotheses': [{'pseudocode': 'initial rule'}]},
        {'hypotheses': [{'pseudocode': 'revised rule'}]},
        {'outputs': [[[1]]]},
    ]
    calls = []
    def request(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(responses.pop(0))},
            'finish_reason': 'stop'}]}).encode())
    monkeypatch.setattr(runner.urllib.request, 'urlopen', request)
    args = SimpleNamespace(root=tmp_path, base_url='http://fake', replicate=0,
        single_answer=True, integrated=False, review_pseudocode=True, board_encoding='digits')
    rows = runner.solve('abcdef01', {'train': [], 'test': [{'input': [[1]]}]}, args, time.time()+60)
    assert len(calls) == 3
    assert 'Check whether this pseudocode explains every training pair' in calls[1]['messages'][1]['content']
    assert json.loads((tmp_path/'pilot/scratch/scratch_abcdef01/PSEUDOCODE_COMMITTED.json').read_text())['hypotheses'][0]['pseudocode'] == 'revised rule'
    assert rows[0]['attempt_1'] == [[1]]


def test_portfolio_selects_one_program_before_grid(tmp_path, monkeypatch):
    from io import BytesIO
    responses = [
        {'hypotheses': [{'pseudocode': 'candidate A'}]},
        {'hypotheses': [{'pseudocode': 'candidate B'}]},
        {'hypotheses': [{'pseudocode': 'selected and repaired'}]},
        {'outputs': [[[1]]]},
    ]
    calls = []
    def request(req, timeout):
        body = json.loads(req.data); calls.append(body)
        return BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(responses.pop(0))},
            'finish_reason': 'stop'}]}).encode())
    monkeypatch.setattr(runner.urllib.request, 'urlopen', request)
    args = SimpleNamespace(root=tmp_path, base_url='http://fake', replicate=0,
        single_answer=True, integrated=False, portfolio=True, board_encoding='digits')
    rows = runner.solve('abcdef01', {'train': [], 'test': [{'input': [[1]]}]}, args, time.time()+60)
    assert len(calls) == 4
    assert 'Candidate A' in calls[2]['messages'][1]['content']
    assert 'candidate B' in calls[2]['messages'][1]['content']
    committed = json.loads((tmp_path/'pilot/scratch/scratch_abcdef01/PSEUDOCODE_COMMITTED.json').read_text())
    assert committed['hypotheses'][0]['pseudocode'] == 'selected and repaired'
    assert rows[0]['attempt_1'] == [[1]]
