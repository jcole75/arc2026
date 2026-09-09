import io
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageColor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render_arc_visual_task import PALETTE, render_task


def test_all_cell_colors_orientation_and_query_exclusion():
    grid = [list(range(5)), list(range(5, 10))]
    task = {'train': [{'input': grid, 'output': [[3]]}], 'test': [{'input': [[7], [2]]}]}
    panels = render_task(task)
    assert [p['sha256'] for p in panels] == [p['sha256'] for p in render_task(task)]
    for panel in panels:
        image = Image.open(io.BytesIO(panel['png']))
        for board in panel['boards']:
            expected = task[panel['split']][panel['index']][board['role']]
            for row, cells in enumerate(expected):
                for col, color in enumerate(cells):
                    assert image.getpixel((board['x'] + 16*col + 8, board['y'] + 16*row + 8)) == ImageColor.getrgb(PALETTE[color])
    assert [b['role'] for b in panels[-1]['boards']] == ['input']
    separate = render_task(task, cell_size=32, separate_boards=True)
    assert len(separate) == 3
    for panel in separate:
        image = Image.open(io.BytesIO(panel['png']))
        board = panel['boards'][0]
        expected = task[panel['split']][panel['index']][board['role']]
        for row, cells in enumerate(expected):
            for col, color in enumerate(cells):
                assert image.getpixel((board['x'] + 32*col + 16, board['y'] + 32*row + 16)) == ImageColor.getrgb(PALETTE[color])
    task['test'][0]['output'] = [[0]]
    with pytest.raises(ValueError, match='query labels'):
        render_task(task)
