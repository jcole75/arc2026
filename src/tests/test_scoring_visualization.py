from __future__ import annotations

import sys
from pathlib import Path

try:
    from src.modules.scoring import _grid_mismatch_positions
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.scoring import _grid_mismatch_positions  # type: ignore


def test_grid_mismatch_positions_marks_same_shape_value_errors():
    assert _grid_mismatch_positions([[1, 2], [3, 4]], [[1, 9], [3, 4]]) == [(0, 1)]


def test_grid_mismatch_positions_marks_missing_prediction_cells():
    pred = [[1, 2]]
    correct = [[1, 2, 3], [4, 5, 6]]

    assert _grid_mismatch_positions(pred, correct) == [(0, 2), (1, 0), (1, 1), (1, 2)]


def test_grid_mismatch_positions_marks_extra_prediction_cells():
    pred = [[1, 2, 3], [4, 5, 6]]
    correct = [[1, 2]]

    assert _grid_mismatch_positions(pred, correct) == [(0, 2), (1, 0), (1, 1), (1, 2)]
