"""CPU comparisons to the existing DRM data codec, without importing the repo.

These tests are build-time checks only; the notebook does not contain or need
the research source. Extracting small pure functions avoids GPU-side imports.
"""
import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import drm_engine as port

SOURCE = Path(__file__).resolve().parents[2] / 'drm/DenoisingRecursionModels'


def reference_function(relative, name):
    tree = ast.parse((SOURCE / relative).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    function.decorator_list = []  # Compare the pure function, without optional JIT.
    namespace = {'np': np, 'Any': Any, 'math': math, 'ARCMaxGridSize': 30}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(relative), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('shape', [(1, 1), (3, 7), (30, 30), (30, 2), (2, 30)])
def test_canvas_eos_matches_native(shape):
    encode = reference_function('dataset/build_arc_dataset.py', 'np_grid_to_seq_translational_augment')
    grid = (np.arange(np.prod(shape)).reshape(shape) % 10).astype(np.uint8)
    expected, _ = encode(grid, grid, False)
    np.testing.assert_array_equal(port._encode_grid(grid.tolist()), expected)


@pytest.mark.parametrize('op', range(8))
def test_dihedral_mapping_matches_native(op):
    native = reference_function('dataset/common.py', 'dihedral_transform')
    grid = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(port._dihedral(grid, op), native(grid, op))


@pytest.mark.parametrize('offset', [(0, 0), (7, 12), (27, 26)])
def test_translated_canvas_matches_native(offset):
    encode = reference_function('dataset/build_arc_dataset.py', 'np_grid_to_seq_translational_augment')
    grid = np.arange(12).reshape(3, 4) % 10

    class FixedOffsets:
        def __init__(self):
            self.values = iter(offset)

        def randint(self, low, high):
            value = next(self.values)
            assert low <= value < high
            return value

    expected, _ = encode(grid, grid, True, FixedOffsets())
    view = port.View(0, tuple(range(10)), *offset, 3, 4)
    actual = port._encode_view_grid(view.apply(grid.tolist()), view)
    np.testing.assert_array_equal(actual, expected)


def test_prediction_crop_matches_native_with_stray_cells_and_mask():
    crop = reference_function('evaluators/arc.py', '_crop')
    rng = np.random.default_rng(24)
    for _ in range(20):
        canvas = rng.integers(0, 13, (30, 30))
        canvas[:3, :7] = rng.integers(2, 12, (3, 7))
        expected = crop(canvas).tolist()
        assert port._decode_tokens(canvas) == expected
    assert port._decode_tokens(np.full((30, 30), 12)) == []
