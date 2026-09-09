import copy

import pytest

from scripts.arc_triage_visible_features import visible_features


def task():
    return {'train': [{'input': [[0, 0], [0, 1]], 'output': [[1, 0], [0, 1]]}],
            'test': [{'input': [[0, 1], [0, 0]]}]}


def test_visible_structure_and_training_change_are_measured():
    result = visible_features(task())
    assert result['visible_cells'] == 12
    assert result['training_shape_change_fraction'] == 0
    assert result['mean_changed_cell_fraction_same_shape'] == 0.25


def test_palette_renaming_does_not_change_features():
    original = task()
    renamed = copy.deepcopy(original)
    for split in renamed.values():
        for pair in split:
            for key, grid in pair.items():
                pair[key] = [[{0: 8, 1: 3}[v] for v in row] for row in grid]
    assert visible_features(original) == visible_features(renamed)


def test_shape_change_has_no_fabricated_cell_accuracy():
    item = task()
    item['train'][0]['output'] = [[1]]
    result = visible_features(item)
    assert result['training_shape_change_fraction'] == 1
    assert result['mean_changed_cell_fraction_same_shape'] is None
    assert result['mean_training_output_input_area_ratio'] == 0.25


def test_query_answer_is_rejected():
    item = task()
    item['test'][0]['output'] = [[1]]
    with pytest.raises(ValueError):
        visible_features(item)


def test_ragged_grid_is_rejected():
    item = task()
    item['test'][0]['input'] = [[0, 1], [0]]
    with pytest.raises(ValueError):
        visible_features(item)
