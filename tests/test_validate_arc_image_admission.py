import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from validate_arc_image_admission import validate_image_admission


def task():
    return {'train': [{'input': [[0]], 'output': [[1]]} for _ in range(5)],
            'test': [{'input': [[0]]}, {'input': [[1]]}]}


def test_all_demonstrations_and_queries_count_toward_admission():
    with pytest.raises(ValueError, match='rendered 12 images'):
        validate_image_admission({'example': task()}, cell_size=32, max_images=9)
    result = validate_image_admission({'example': task()}, cell_size=32, max_images=12)
    assert result['max_image_count_observed'] == 12


def test_rendered_dimensions_include_labels_and_margins():
    with pytest.raises(ValueError, match='server allows'):
        validate_image_admission({'example': task()}, cell_size=32, max_images=12,
                                 max_width=32, max_height=32)


def test_query_outputs_rejected_before_admission():
    labelled = task()
    labelled['test'][0]['output'] = [[1]]
    with pytest.raises(ValueError):
        validate_image_admission({'example': labelled}, cell_size=32, max_images=12)
