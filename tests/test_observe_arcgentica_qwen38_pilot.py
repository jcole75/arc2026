from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from observe_arcgentica_qwen38_pilot_20260914 import valid_arc_grid


def test_valid_arc_grid_uses_submission_shape_contract():
    assert valid_arc_grid([[0, 1], [2, 9]])
    assert not valid_arc_grid(None)
    assert not valid_arc_grid([])
    assert not valid_arc_grid([[]])
    assert not valid_arc_grid([[0], [0, 1]])
    assert not valid_arc_grid([[10]])
    assert not valid_arc_grid([[True]])
    assert not valid_arc_grid([[0] * 31])
    assert not valid_arc_grid([[0]] * 31)
