import copy
import json
from pathlib import Path
import pytest
from standalone.qwen27_compact_ttt.protocol import TASK_ID, make_rows
from src.modules.qwen38_light_ttt_airv import DEFAULT_VIEWS

ROOT = Path(__file__).resolve().parents[2]

def task():
    value = json.loads((ROOT/'data/arc-agi-2_training_challenges.json').read_text())
    return {TASK_ID:value[TASK_ID]}

def test_exact_four_distinct_training_rows_and_four_query_views():
    train, query = make_rows(task())
    assert [r.view for r in train] == list(DEFAULT_VIEWS)
    assert len({(r.heldout_train_index,r.view) for r in train}) == 4
    assert [r.view for r in query] == list(DEFAULT_VIEWS)
    assert all(not hasattr(r, 'target') for r in query)

def test_solution_bearing_query_rejected():
    data = task()
    data[TASK_ID]['test'][0]['output'] = [[9]]
    with pytest.raises(ValueError, match='input only'):
        make_rows(data)

def test_query_input_does_not_change_training_rows():
    first = task()
    second = copy.deepcopy(first)
    second[TASK_ID]['test'][0]['input'] = [[9,8,7]]
    assert make_rows(first)[0] == make_rows(second)[0]
