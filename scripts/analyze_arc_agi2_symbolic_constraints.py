#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from typing import Any, Callable


DEFAULT_DATASETS = {
    "training": {
        "challenges": Path("data/arc-agi-2_training_challenges.json"),
        "solutions": Path("data/arc-agi-2_training_solutions.json"),
    },
    "evaluation": {
        "challenges": Path("data/arc-agi-2_evaluation_challenges.json"),
        "solutions": Path("data/arc-agi-2_evaluation_solutions.json"),
    },
}
SPLIT_ORDER = ("training", "evaluation")


@dataclass(frozen=True)
class TestItem:
    split: str
    task_id: str
    test_index: int
    train_pairs: list[dict[str, Any]]
    test_input: list[list[int]]
    test_output: list[list[int]]


@dataclass(frozen=True)
class RuleResult:
    applies: bool
    passes: bool = True
    expected: str = ""
    observed: str = ""
    detail: str = ""


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    description: str
    fn: Callable[[TestItem], RuleResult]


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _area(grid: list[list[int]]) -> int:
    h, w = _shape(grid)
    return h * w


def _colors(grid: list[list[int]]) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _format_shape(shape: tuple[int, int]) -> str:
    return f"{shape[0]}x{shape[1]}"


def _format_shapes(shapes: set[tuple[int, int]]) -> str:
    return ";".join(_format_shape(shape) for shape in sorted(shapes))


def _format_colors(colors: set[int]) -> str:
    return "".join(str(color) for color in sorted(colors))


def _orientation(shape: tuple[int, int]) -> str:
    height, width = shape
    if height == width:
        return "square"
    if height > width:
        return "tall"
    return "wide"


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _rot90(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid[::-1], strict=False)]


def _rot180(grid: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in reversed(grid)]


def _rot270(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid, strict=False)][::-1]


def _hmirror(grid: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in grid]


def _vmirror(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in reversed(grid)]


def _d4_views(grid: list[list[int]]) -> list[list[list[int]]]:
    candidates = [
        [list(row) for row in grid],
        _rot90(grid),
        _rot180(grid),
        _rot270(grid),
        _hmirror(grid),
        _vmirror(grid),
        _rot90(_hmirror(grid)),
        _rot270(_hmirror(grid)),
    ]
    views: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for candidate in candidates:
        key = _grid_key(candidate)
        if key not in seen:
            seen.add(key)
            views.append(candidate)
    return views


def _contains_subgrid(container: list[list[int]], target: list[list[int]]) -> bool:
    container_h, container_w = _shape(container)
    target_h, target_w = _shape(target)
    if target_h > container_h or target_w > container_w:
        return False
    for row in range(container_h - target_h + 1):
        for col in range(container_w - target_w + 1):
            if all(container[row + rr][col : col + target_w] == target[rr] for rr in range(target_h)):
                return True
    return False


def _contains_up_to_d4(container: list[list[int]], target: list[list[int]]) -> bool:
    return any(_contains_subgrid(container, view) for view in _d4_views(target)) or any(
        _contains_subgrid(view, target) for view in _d4_views(container)
    )


def _train_input_shapes(item: TestItem) -> list[tuple[int, int]]:
    return [_shape(pair["input"]) for pair in item.train_pairs]


def _train_output_shapes(item: TestItem) -> list[tuple[int, int]]:
    return [_shape(pair["output"]) for pair in item.train_pairs]


def _train_input_areas(item: TestItem) -> list[int]:
    return [_area(pair["input"]) for pair in item.train_pairs]


def _train_output_areas(item: TestItem) -> list[int]:
    return [_area(pair["output"]) for pair in item.train_pairs]


def _train_input_colors(item: TestItem) -> set[int]:
    colors: set[int] = set()
    for pair in item.train_pairs:
        colors |= _colors(pair["input"])
    return colors


def _train_output_colors(item: TestItem) -> set[int]:
    colors: set[int] = set()
    for pair in item.train_pairs:
        colors |= _colors(pair["output"])
    return colors


def _train_all_colors(item: TestItem) -> set[int]:
    return _train_input_colors(item) | _train_output_colors(item)


def _all_train_pair_outputs_same_shape(item: TestItem) -> RuleResult:
    shapes = set(_train_output_shapes(item))
    if len(shapes) != 1:
        return RuleResult(False)
    expected = next(iter(shapes))
    observed = _shape(item.test_output)
    return RuleResult(True, observed == expected, _format_shape(expected), _format_shape(observed))


def _all_train_pair_outputs_same_area(item: TestItem) -> RuleResult:
    areas = set(_train_output_areas(item))
    if len(areas) != 1:
        return RuleResult(False)
    expected = next(iter(areas))
    observed = _area(item.test_output)
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _all_train_outputs_same_height(item: TestItem) -> RuleResult:
    heights = {shape[0] for shape in _train_output_shapes(item)}
    if len(heights) != 1:
        return RuleResult(False)
    expected = next(iter(heights))
    observed = _shape(item.test_output)[0]
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _all_train_outputs_same_width(item: TestItem) -> RuleResult:
    widths = {shape[1] for shape in _train_output_shapes(item)}
    if len(widths) != 1:
        return RuleResult(False)
    expected = next(iter(widths))
    observed = _shape(item.test_output)[1]
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _train_io_same_shape_per_pair(item: TestItem) -> RuleResult:
    if not all(_shape(pair["input"]) == _shape(pair["output"]) for pair in item.train_pairs):
        return RuleResult(False)
    expected = _shape(item.test_input)
    observed = _shape(item.test_output)
    return RuleResult(True, observed == expected, _format_shape(expected), _format_shape(observed))


def _train_io_same_area_per_pair(item: TestItem) -> RuleResult:
    if not all(_area(pair["input"]) == _area(pair["output"]) for pair in item.train_pairs):
        return RuleResult(False)
    expected = _area(item.test_input)
    observed = _area(item.test_output)
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _all_train_boards_same_shape_and_test_input_same_shape(item: TestItem) -> RuleResult:
    shapes = set(_train_input_shapes(item)) | set(_train_output_shapes(item))
    if len(shapes) != 1:
        return RuleResult(False)
    expected = next(iter(shapes))
    if _shape(item.test_input) != expected:
        return RuleResult(False)
    observed = _shape(item.test_output)
    return RuleResult(True, observed == expected, _format_shape(expected), _format_shape(observed))


def _constant_train_input_and_output_shapes_test_input_matches_train_input(item: TestItem) -> RuleResult:
    input_shapes = set(_train_input_shapes(item))
    output_shapes = set(_train_output_shapes(item))
    if len(input_shapes) != 1 or len(output_shapes) != 1:
        return RuleResult(False)
    train_input_shape = next(iter(input_shapes))
    expected = next(iter(output_shapes))
    if _shape(item.test_input) != train_input_shape:
        return RuleResult(False)
    observed = _shape(item.test_output)
    return RuleResult(
        True,
        observed == expected,
        _format_shape(expected),
        _format_shape(observed),
        f"train_input_shape={_format_shape(train_input_shape)}",
    )


def _constant_train_output_shape_and_test_input_shape_seen(item: TestItem) -> RuleResult:
    output_shapes = set(_train_output_shapes(item))
    if len(output_shapes) != 1:
        return RuleResult(False)
    test_input_shape = _shape(item.test_input)
    if test_input_shape not in set(_train_input_shapes(item)):
        return RuleResult(False)
    expected = next(iter(output_shapes))
    observed = _shape(item.test_output)
    return RuleResult(
        True,
        observed == expected,
        _format_shape(expected),
        _format_shape(observed),
        f"test_input_shape={_format_shape(test_input_shape)}",
    )


def _fixed_shape_ratio(item: TestItem) -> RuleResult:
    ratios: set[tuple[Fraction, Fraction]] = set()
    for pair in item.train_pairs:
        in_h, in_w = _shape(pair["input"])
        out_h, out_w = _shape(pair["output"])
        if in_h <= 0 or in_w <= 0:
            return RuleResult(False)
        ratios.add((Fraction(out_h, in_h), Fraction(out_w, in_w)))
    if len(ratios) != 1:
        return RuleResult(False)
    ratio_h, ratio_w = next(iter(ratios))
    test_h, test_w = _shape(item.test_input)
    expected_h = ratio_h * test_h
    expected_w = ratio_w * test_w
    if expected_h.denominator != 1 or expected_w.denominator != 1:
        return RuleResult(False, detail="non_integer_expected_shape")
    expected = (int(expected_h), int(expected_w))
    observed = _shape(item.test_output)
    return RuleResult(
        True,
        observed == expected,
        _format_shape(expected),
        _format_shape(observed),
        f"ratio={ratio_h}:{ratio_w}",
    )


def _fixed_height_ratio(item: TestItem) -> RuleResult:
    ratios: set[Fraction] = set()
    for pair in item.train_pairs:
        in_h, _in_w = _shape(pair["input"])
        out_h, _out_w = _shape(pair["output"])
        if in_h <= 0:
            return RuleResult(False)
        ratios.add(Fraction(out_h, in_h))
    if len(ratios) != 1:
        return RuleResult(False)
    ratio = next(iter(ratios))
    test_h, _test_w = _shape(item.test_input)
    expected = ratio * test_h
    if expected.denominator != 1:
        return RuleResult(False, detail="non_integer_expected_height")
    observed = _shape(item.test_output)[0]
    return RuleResult(True, observed == int(expected), str(int(expected)), str(observed), f"ratio={ratio}")


def _fixed_width_ratio(item: TestItem) -> RuleResult:
    ratios: set[Fraction] = set()
    for pair in item.train_pairs:
        _in_h, in_w = _shape(pair["input"])
        _out_h, out_w = _shape(pair["output"])
        if in_w <= 0:
            return RuleResult(False)
        ratios.add(Fraction(out_w, in_w))
    if len(ratios) != 1:
        return RuleResult(False)
    ratio = next(iter(ratios))
    _test_h, test_w = _shape(item.test_input)
    expected = ratio * test_w
    if expected.denominator != 1:
        return RuleResult(False, detail="non_integer_expected_width")
    observed = _shape(item.test_output)[1]
    return RuleResult(True, observed == int(expected), str(int(expected)), str(observed), f"ratio={ratio}")


def _fixed_area_ratio(item: TestItem) -> RuleResult:
    ratios: set[Fraction] = set()
    for pair in item.train_pairs:
        input_area = _area(pair["input"])
        output_area = _area(pair["output"])
        if input_area <= 0:
            return RuleResult(False)
        ratios.add(Fraction(output_area, input_area))
    if len(ratios) != 1:
        return RuleResult(False)
    ratio = next(iter(ratios))
    expected = ratio * _area(item.test_input)
    if expected.denominator != 1:
        return RuleResult(False, detail="non_integer_expected_area")
    observed = _area(item.test_output)
    return RuleResult(True, observed == int(expected), str(int(expected)), str(observed), f"ratio={ratio}")


def _fixed_shape_delta(item: TestItem) -> RuleResult:
    deltas: set[tuple[int, int]] = set()
    for pair in item.train_pairs:
        in_h, in_w = _shape(pair["input"])
        out_h, out_w = _shape(pair["output"])
        deltas.add((out_h - in_h, out_w - in_w))
    if len(deltas) != 1:
        return RuleResult(False)
    delta_h, delta_w = next(iter(deltas))
    test_h, test_w = _shape(item.test_input)
    expected = (test_h + delta_h, test_w + delta_w)
    if expected[0] <= 0 or expected[1] <= 0:
        return RuleResult(False, detail="non_positive_expected_shape")
    observed = _shape(item.test_output)
    return RuleResult(True, observed == expected, _format_shape(expected), _format_shape(observed), f"delta={delta_h},{delta_w}")


def _fixed_height_delta(item: TestItem) -> RuleResult:
    deltas = {_shape(pair["output"])[0] - _shape(pair["input"])[0] for pair in item.train_pairs}
    if len(deltas) != 1:
        return RuleResult(False)
    delta = next(iter(deltas))
    expected = _shape(item.test_input)[0] + delta
    if expected <= 0:
        return RuleResult(False, detail="non_positive_expected_height")
    observed = _shape(item.test_output)[0]
    return RuleResult(True, observed == expected, str(expected), str(observed), f"delta={delta}")


def _fixed_width_delta(item: TestItem) -> RuleResult:
    deltas = {_shape(pair["output"])[1] - _shape(pair["input"])[1] for pair in item.train_pairs}
    if len(deltas) != 1:
        return RuleResult(False)
    delta = next(iter(deltas))
    expected = _shape(item.test_input)[1] + delta
    if expected <= 0:
        return RuleResult(False, detail="non_positive_expected_width")
    observed = _shape(item.test_output)[1]
    return RuleResult(True, observed == expected, str(expected), str(observed), f"delta={delta}")


def _input_shape_mapping_to_output_shape(item: TestItem) -> RuleResult:
    mapping: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for pair in item.train_pairs:
        mapping.setdefault(_shape(pair["input"]), set()).add(_shape(pair["output"]))
    test_input_shape = _shape(item.test_input)
    output_shapes = mapping.get(test_input_shape)
    if not output_shapes or len(output_shapes) != 1:
        return RuleResult(False)
    expected = next(iter(output_shapes))
    observed = _shape(item.test_output)
    return RuleResult(True, observed == expected, _format_shape(expected), _format_shape(observed))


def _input_area_mapping_to_output_area(item: TestItem) -> RuleResult:
    mapping: dict[int, set[int]] = {}
    for pair in item.train_pairs:
        mapping.setdefault(_area(pair["input"]), set()).add(_area(pair["output"]))
    test_input_area = _area(item.test_input)
    output_areas = mapping.get(test_input_area)
    if not output_areas or len(output_areas) != 1:
        return RuleResult(False)
    expected = next(iter(output_areas))
    observed = _area(item.test_output)
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _all_train_outputs_square__test_output_square(item: TestItem) -> RuleResult:
    if not all(_shape(pair["output"])[0] == _shape(pair["output"])[1] for pair in item.train_pairs):
        return RuleResult(False)
    observed_shape = _shape(item.test_output)
    return RuleResult(True, observed_shape[0] == observed_shape[1], "square", _format_shape(observed_shape))


def _all_train_outputs_same_orientation__test_output_same_orientation(item: TestItem) -> RuleResult:
    orientations = {_orientation(_shape(pair["output"])) for pair in item.train_pairs}
    if len(orientations) != 1:
        return RuleResult(False)
    expected = next(iter(orientations))
    observed = _orientation(_shape(item.test_output))
    return RuleResult(True, observed == expected, expected, observed)


def _area_monotonic_non_decreasing(item: TestItem) -> RuleResult:
    if not all(_area(pair["output"]) >= _area(pair["input"]) for pair in item.train_pairs):
        return RuleResult(False)
    observed = _area(item.test_output) - _area(item.test_input)
    return RuleResult(True, observed >= 0, "output_area>=input_area", str(observed), "delta_area")


def _area_monotonic_non_increasing(item: TestItem) -> RuleResult:
    if not all(_area(pair["output"]) <= _area(pair["input"]) for pair in item.train_pairs):
        return RuleResult(False)
    observed = _area(item.test_output) - _area(item.test_input)
    return RuleResult(True, observed <= 0, "output_area<=input_area", str(observed), "delta_area")


def _height_monotonic_non_decreasing(item: TestItem) -> RuleResult:
    if not all(_shape(pair["output"])[0] >= _shape(pair["input"])[0] for pair in item.train_pairs):
        return RuleResult(False)
    observed = _shape(item.test_output)[0] - _shape(item.test_input)[0]
    return RuleResult(True, observed >= 0, "output_height>=input_height", str(observed), "delta_height")


def _height_monotonic_non_increasing(item: TestItem) -> RuleResult:
    if not all(_shape(pair["output"])[0] <= _shape(pair["input"])[0] for pair in item.train_pairs):
        return RuleResult(False)
    observed = _shape(item.test_output)[0] - _shape(item.test_input)[0]
    return RuleResult(True, observed <= 0, "output_height<=input_height", str(observed), "delta_height")


def _width_monotonic_non_decreasing(item: TestItem) -> RuleResult:
    if not all(_shape(pair["output"])[1] >= _shape(pair["input"])[1] for pair in item.train_pairs):
        return RuleResult(False)
    observed = _shape(item.test_output)[1] - _shape(item.test_input)[1]
    return RuleResult(True, observed >= 0, "output_width>=input_width", str(observed), "delta_width")


def _width_monotonic_non_increasing(item: TestItem) -> RuleResult:
    if not all(_shape(pair["output"])[1] <= _shape(pair["input"])[1] for pair in item.train_pairs):
        return RuleResult(False)
    observed = _shape(item.test_output)[1] - _shape(item.test_input)[1]
    return RuleResult(True, observed <= 0, "output_width<=input_width", str(observed), "delta_width")


def _output_shape_seen_in_train_outputs(item: TestItem) -> RuleResult:
    expected_shapes = set(_train_output_shapes(item))
    observed = _shape(item.test_output)
    return RuleResult(True, observed in expected_shapes, _format_shapes(expected_shapes), _format_shape(observed))


def _no_new_color_vs_train_and_test_input(item: TestItem) -> RuleResult:
    allowed = _train_all_colors(item) | _colors(item.test_input)
    observed = _colors(item.test_output)
    extra = observed - allowed
    return RuleResult(True, not extra, _format_colors(allowed), _format_colors(observed), f"extra={_format_colors(extra)}")


def _no_new_color_vs_train_only(item: TestItem) -> RuleResult:
    allowed = _train_all_colors(item)
    observed = _colors(item.test_output)
    extra = observed - allowed
    return RuleResult(True, not extra, _format_colors(allowed), _format_colors(observed), f"extra={_format_colors(extra)}")


def _no_new_color_vs_train_outputs(item: TestItem) -> RuleResult:
    allowed = _train_output_colors(item)
    observed = _colors(item.test_output)
    extra = observed - allowed
    return RuleResult(True, not extra, _format_colors(allowed), _format_colors(observed), f"extra={_format_colors(extra)}")


def _no_new_color_vs_train_outputs_and_test_input(item: TestItem) -> RuleResult:
    allowed = _train_output_colors(item) | _colors(item.test_input)
    observed = _colors(item.test_output)
    extra = observed - allowed
    return RuleResult(True, not extra, _format_colors(allowed), _format_colors(observed), f"extra={_format_colors(extra)}")


def _output_colors_subset_test_input_when_train_outputs_subset_inputs(item: TestItem) -> RuleResult:
    if not all(_colors(pair["output"]).issubset(_colors(pair["input"])) for pair in item.train_pairs):
        return RuleResult(False)
    allowed = _colors(item.test_input)
    observed = _colors(item.test_output)
    extra = observed - allowed
    return RuleResult(True, not extra, _format_colors(allowed), _format_colors(observed), f"extra={_format_colors(extra)}")


def _output_colors_equal_test_input_when_train_output_colors_equal_input_colors(item: TestItem) -> RuleResult:
    if not all(_colors(pair["output"]) == _colors(pair["input"]) for pair in item.train_pairs):
        return RuleResult(False)
    expected = _colors(item.test_input)
    observed = _colors(item.test_output)
    return RuleResult(True, observed == expected, _format_colors(expected), _format_colors(observed))


def _input_colors_subset_output_when_train_inputs_subset_outputs(item: TestItem) -> RuleResult:
    if not all(_colors(pair["input"]).issubset(_colors(pair["output"])) for pair in item.train_pairs):
        return RuleResult(False)
    required = _colors(item.test_input)
    observed = _colors(item.test_output)
    missing = required - observed
    return RuleResult(True, not missing, _format_colors(required), _format_colors(observed), f"missing={_format_colors(missing)}")


def _constant_train_output_color_set(item: TestItem) -> RuleResult:
    sets = {tuple(sorted(_colors(pair["output"]))) for pair in item.train_pairs}
    if len(sets) != 1:
        return RuleResult(False)
    expected = set(next(iter(sets)))
    observed = _colors(item.test_output)
    return RuleResult(True, observed == expected, _format_colors(expected), _format_colors(observed))


def _constant_train_output_color_count(item: TestItem) -> RuleResult:
    counts = {len(_colors(pair["output"])) for pair in item.train_pairs}
    if len(counts) != 1:
        return RuleResult(False)
    expected = next(iter(counts))
    observed = len(_colors(item.test_output))
    return RuleResult(True, observed == expected, str(expected), str(observed))


def _fixed_color_count_delta(item: TestItem) -> RuleResult:
    deltas = {len(_colors(pair["output"])) - len(_colors(pair["input"])) for pair in item.train_pairs}
    if len(deltas) != 1:
        return RuleResult(False)
    delta = next(iter(deltas))
    expected = len(_colors(item.test_input)) + delta
    if expected < 0:
        return RuleResult(False, detail="negative_expected_color_count")
    observed = len(_colors(item.test_output))
    return RuleResult(True, observed == expected, str(expected), str(observed), f"delta={delta}")


def _fixed_color_count_ratio(item: TestItem) -> RuleResult:
    ratios: set[Fraction] = set()
    for pair in item.train_pairs:
        input_count = len(_colors(pair["input"]))
        if input_count <= 0:
            return RuleResult(False)
        ratios.add(Fraction(len(_colors(pair["output"])), input_count))
    if len(ratios) != 1:
        return RuleResult(False)
    ratio = next(iter(ratios))
    expected = ratio * len(_colors(item.test_input))
    if expected.denominator != 1:
        return RuleResult(False, detail="non_integer_expected_color_count")
    observed = len(_colors(item.test_output))
    return RuleResult(True, observed == int(expected), str(int(expected)), str(observed), f"ratio={ratio}")


def _color_count_monotonic_non_decreasing(item: TestItem) -> RuleResult:
    if not all(len(_colors(pair["output"])) >= len(_colors(pair["input"])) for pair in item.train_pairs):
        return RuleResult(False)
    observed = len(_colors(item.test_output)) - len(_colors(item.test_input))
    return RuleResult(True, observed >= 0, "output_color_count>=input_color_count", str(observed), "delta_color_count")


def _color_count_monotonic_non_increasing(item: TestItem) -> RuleResult:
    if not all(len(_colors(pair["output"])) <= len(_colors(pair["input"])) for pair in item.train_pairs):
        return RuleResult(False)
    observed = len(_colors(item.test_output)) - len(_colors(item.test_input))
    return RuleResult(True, observed <= 0, "output_color_count<=input_color_count", str(observed), "delta_color_count")


def _constant_introduced_color_set_vs_input(item: TestItem) -> RuleResult:
    introduced_sets = {tuple(sorted(_colors(pair["output"]) - _colors(pair["input"]))) for pair in item.train_pairs}
    if len(introduced_sets) != 1:
        return RuleResult(False)
    expected = set(next(iter(introduced_sets)))
    observed = _colors(item.test_output) - _colors(item.test_input)
    return RuleResult(True, observed == expected, _format_colors(expected), _format_colors(observed))


def _constant_removed_color_set_vs_input(item: TestItem) -> RuleResult:
    removed_sets = {tuple(sorted(_colors(pair["input"]) - _colors(pair["output"]))) for pair in item.train_pairs}
    if len(removed_sets) != 1:
        return RuleResult(False)
    expected = set(next(iter(removed_sets)))
    observed = _colors(item.test_input) - _colors(item.test_output)
    return RuleResult(True, observed == expected, _format_colors(expected), _format_colors(observed))


def _train_outputs_in_inputs__test_output_in_test_input(item: TestItem) -> RuleResult:
    if not all(_contains_up_to_d4(pair["input"], pair["output"]) for pair in item.train_pairs):
        return RuleResult(False)
    passes = _contains_up_to_d4(item.test_input, item.test_output)
    return RuleResult(True, passes, "test output contained in test input up to D4", str(passes))


def _train_inputs_in_outputs__test_input_in_test_output(item: TestItem) -> RuleResult:
    if not all(_contains_up_to_d4(pair["output"], pair["input"]) for pair in item.train_pairs):
        return RuleResult(False)
    passes = _contains_up_to_d4(item.test_output, item.test_input)
    return RuleResult(True, passes, "test input contained in test output up to D4", str(passes))


RULES: tuple[Rule, ...] = (
    Rule(
        "train_outputs_constant_shape__test_output_same_shape",
        "board_size",
        "If all train outputs have one shape, require test output to use that shape.",
        _all_train_pair_outputs_same_shape,
    ),
    Rule(
        "train_outputs_constant_area__test_output_same_area",
        "board_size",
        "If all train outputs have one area, require test output to use that area.",
        _all_train_pair_outputs_same_area,
    ),
    Rule(
        "train_outputs_constant_height__test_output_same_height",
        "board_size",
        "If all train outputs have one height, require test output to use that height.",
        _all_train_outputs_same_height,
    ),
    Rule(
        "train_outputs_constant_width__test_output_same_width",
        "board_size",
        "If all train outputs have one width, require test output to use that width.",
        _all_train_outputs_same_width,
    ),
    Rule(
        "train_io_same_shape_per_pair__test_output_same_shape_as_test_input",
        "board_size",
        "If every train pair preserves shape, require test output shape to match test input shape.",
        _train_io_same_shape_per_pair,
    ),
    Rule(
        "train_io_same_area_per_pair__test_output_same_area_as_test_input",
        "board_size",
        "If every train pair preserves area, require test output area to match test input area.",
        _train_io_same_area_per_pair,
    ),
    Rule(
        "all_train_boards_same_shape_and_test_input_same__test_output_same_shape",
        "board_size",
        "If all train boards and the test input share one shape, require test output to share it.",
        _all_train_boards_same_shape_and_test_input_same_shape,
    ),
    Rule(
        "constant_train_input_and_output_shapes_test_input_matches_train_input__test_output_matches_train_output",
        "board_size",
        "If train inputs have one shape, train outputs have one shape, and test input matches the train-input shape, require the train-output shape.",
        _constant_train_input_and_output_shapes_test_input_matches_train_input,
    ),
    Rule(
        "constant_train_output_shape_and_test_input_shape_seen__test_output_same_train_output_shape",
        "board_size",
        "If train outputs have one shape and test input shape was seen among train inputs, require the train-output shape.",
        _constant_train_output_shape_and_test_input_shape_seen,
    ),
    Rule(
        "fixed_shape_ratio__test_output_matches_ratio",
        "board_size",
        "If every train pair has the same output/input height and width ratio, apply it to the test input.",
        _fixed_shape_ratio,
    ),
    Rule(
        "fixed_height_ratio__test_output_matches_ratio",
        "board_size",
        "If every train pair has the same output/input height ratio, apply it to the test input height.",
        _fixed_height_ratio,
    ),
    Rule(
        "fixed_width_ratio__test_output_matches_ratio",
        "board_size",
        "If every train pair has the same output/input width ratio, apply it to the test input width.",
        _fixed_width_ratio,
    ),
    Rule(
        "fixed_area_ratio__test_output_matches_ratio",
        "board_size",
        "If every train pair has the same output/input area ratio, apply it to the test input area.",
        _fixed_area_ratio,
    ),
    Rule(
        "fixed_shape_delta__test_output_matches_delta",
        "board_size",
        "If every train pair has the same output-input shape delta, apply it to the test input.",
        _fixed_shape_delta,
    ),
    Rule(
        "fixed_height_delta__test_output_matches_delta",
        "board_size",
        "If every train pair has the same output-input height delta, apply it to the test input height.",
        _fixed_height_delta,
    ),
    Rule(
        "fixed_width_delta__test_output_matches_delta",
        "board_size",
        "If every train pair has the same output-input width delta, apply it to the test input width.",
        _fixed_width_delta,
    ),
    Rule(
        "input_shape_seen_unique_output_shape__test_output_matches_mapping",
        "board_size",
        "If test input shape was seen in train inputs and maps to one output shape, require that output shape.",
        _input_shape_mapping_to_output_shape,
    ),
    Rule(
        "input_area_seen_unique_output_area__test_output_matches_mapping",
        "board_size",
        "If test input area was seen in train inputs and maps to one output area, require that output area.",
        _input_area_mapping_to_output_area,
    ),
    Rule(
        "train_outputs_square__test_output_square",
        "board_size",
        "If all train outputs are square, require test output to be square.",
        _all_train_outputs_square__test_output_square,
    ),
    Rule(
        "train_outputs_same_orientation__test_output_same_orientation",
        "board_size",
        "If all train outputs have the same square/tall/wide orientation, require test output to match it.",
        _all_train_outputs_same_orientation__test_output_same_orientation,
    ),
    Rule(
        "train_area_non_decreasing__test_area_non_decreasing",
        "board_size",
        "If train outputs are always at least as large as inputs, require test output area to be at least test input area.",
        _area_monotonic_non_decreasing,
    ),
    Rule(
        "train_area_non_increasing__test_area_non_increasing",
        "board_size",
        "If train outputs are always no larger than inputs, require test output area to be no larger than test input area.",
        _area_monotonic_non_increasing,
    ),
    Rule(
        "train_height_non_decreasing__test_height_non_decreasing",
        "board_size",
        "If train outputs are always at least as tall as inputs, require test output height to be at least test input height.",
        _height_monotonic_non_decreasing,
    ),
    Rule(
        "train_height_non_increasing__test_height_non_increasing",
        "board_size",
        "If train outputs are always no taller than inputs, require test output height to be no taller than test input height.",
        _height_monotonic_non_increasing,
    ),
    Rule(
        "train_width_non_decreasing__test_width_non_decreasing",
        "board_size",
        "If train outputs are always at least as wide as inputs, require test output width to be at least test input width.",
        _width_monotonic_non_decreasing,
    ),
    Rule(
        "train_width_non_increasing__test_width_non_increasing",
        "board_size",
        "If train outputs are always no wider than inputs, require test output width to be no wider than test input width.",
        _width_monotonic_non_increasing,
    ),
    Rule(
        "test_output_shape_seen_in_train_outputs",
        "board_size",
        "Require the test output shape to be one of the train output shapes.",
        _output_shape_seen_in_train_outputs,
    ),
    Rule(
        "train_outputs_contained_in_inputs__test_output_contained_in_test_input",
        "inclusion",
        "If every train output appears inside its input up to D4, require test output to appear inside test input up to D4.",
        _train_outputs_in_inputs__test_output_in_test_input,
    ),
    Rule(
        "train_inputs_contained_in_outputs__test_input_contained_in_test_output",
        "inclusion",
        "If every train input appears inside its output up to D4, require test input to appear inside test output up to D4.",
        _train_inputs_in_outputs__test_input_in_test_output,
    ),
    Rule(
        "no_new_output_color_vs_train_and_test_input",
        "color",
        "Require test output colors to be present in train boards or the test input. This matches Giotto's color filter.",
        _no_new_color_vs_train_and_test_input,
    ),
    Rule(
        "no_new_output_color_vs_train_only",
        "color",
        "Require test output colors to be present somewhere in the train examples.",
        _no_new_color_vs_train_only,
    ),
    Rule(
        "no_new_output_color_vs_train_outputs",
        "color",
        "Require test output colors to be present in train outputs.",
        _no_new_color_vs_train_outputs,
    ),
    Rule(
        "no_new_output_color_vs_train_outputs_and_test_input",
        "color",
        "Require test output colors to be present in train outputs or the test input.",
        _no_new_color_vs_train_outputs_and_test_input,
    ),
    Rule(
        "train_outputs_subset_inputs__test_output_subset_test_input",
        "color",
        "If train outputs never use colors outside their paired inputs, require test output colors to be in test input.",
        _output_colors_subset_test_input_when_train_outputs_subset_inputs,
    ),
    Rule(
        "train_output_colors_equal_input_colors__test_output_colors_equal_test_input",
        "color",
        "If train output color sets equal paired input color sets, require the same on the test pair.",
        _output_colors_equal_test_input_when_train_output_colors_equal_input_colors,
    ),
    Rule(
        "train_inputs_subset_outputs__test_input_subset_test_output",
        "color",
        "If train inputs never use colors outside their paired outputs, require test input colors to be in test output.",
        _input_colors_subset_output_when_train_inputs_subset_outputs,
    ),
    Rule(
        "train_outputs_constant_color_set__test_output_same_color_set",
        "color",
        "If all train outputs have the same color set, require test output to use that color set.",
        _constant_train_output_color_set,
    ),
    Rule(
        "train_outputs_constant_color_count__test_output_same_color_count",
        "color",
        "If all train outputs have the same number of colors, require test output to have that count.",
        _constant_train_output_color_count,
    ),
    Rule(
        "fixed_color_count_delta__test_output_matches_delta",
        "color",
        "If every train pair has the same output-input color-count delta, apply it to the test input.",
        _fixed_color_count_delta,
    ),
    Rule(
        "fixed_color_count_ratio__test_output_matches_ratio",
        "color",
        "If every train pair has the same output/input color-count ratio, apply it to the test input.",
        _fixed_color_count_ratio,
    ),
    Rule(
        "train_color_count_non_decreasing__test_color_count_non_decreasing",
        "color",
        "If train outputs always use at least as many colors as inputs, require test output color count to be at least test input color count.",
        _color_count_monotonic_non_decreasing,
    ),
    Rule(
        "train_color_count_non_increasing__test_color_count_non_increasing",
        "color",
        "If train outputs always use no more colors than inputs, require test output color count to be no more than test input color count.",
        _color_count_monotonic_non_increasing,
    ),
    Rule(
        "constant_introduced_color_set_vs_input__test_matches",
        "color",
        "If every train pair introduces the same output-only color set relative to its input, require the same for test.",
        _constant_introduced_color_set_vs_input,
    ),
    Rule(
        "constant_removed_color_set_vs_input__test_matches",
        "color",
        "If every train pair removes the same input-only color set relative to its output, require the same for test.",
        _constant_removed_color_set_vs_input,
    ),
)


def _load_items(datasets: dict[str, dict[str, Path]]) -> list[TestItem]:
    items: list[TestItem] = []
    for split in SPLIT_ORDER:
        challenges = _load_json_dict(datasets[split]["challenges"])
        solutions = _load_json_dict(datasets[split]["solutions"])
        for task_id, task in challenges.items():
            if not isinstance(task, dict):
                raise ValueError(f"Expected task object for {split}/{task_id}")
            train_pairs = task.get("train", [])
            test_pairs = task.get("test", [])
            if not isinstance(train_pairs, list) or not isinstance(test_pairs, list):
                raise ValueError(f"Expected train/test lists for {split}/{task_id}")
            outputs = solutions.get(task_id)
            if not isinstance(outputs, list):
                raise ValueError(f"Expected solution output list for {split}/{task_id}")
            if len(outputs) != len(test_pairs):
                raise ValueError(f"Expected {len(test_pairs)} outputs for {split}/{task_id}, got {len(outputs)}")
            for test_index, test_pair in enumerate(test_pairs):
                items.append(
                    TestItem(
                        split=split,
                        task_id=str(task_id),
                        test_index=test_index,
                        train_pairs=train_pairs,
                        test_input=test_pair["input"],
                        test_output=outputs[test_index],
                    )
                )
    return items


def _summarize(
    items: list[TestItem],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    counters: dict[tuple[str, str], dict[str, Any]] = {}

    for rule in RULES:
        for split in (*SPLIT_ORDER, "combined"):
            counters[(rule.name, split)] = {
                "rule": rule.name,
                "category": rule.category,
                "split": split,
                "description": rule.description,
                "total_test_pairs": 0,
                "applies": 0,
                "passes": 0,
                "violations": 0,
                "applied_tasks": set(),
                "violating_tasks": set(),
            }

    for item in items:
        for rule in RULES:
            result = rule.fn(item)
            for split in (item.split, "combined"):
                counter = counters[(rule.name, split)]
                counter["total_test_pairs"] += 1
                if result.applies:
                    counter["applies"] += 1
                    counter["applied_tasks"].add(item.task_id)
                    if result.passes:
                        counter["passes"] += 1
                    else:
                        counter["violations"] += 1
                        counter["violating_tasks"].add(item.task_id)
            if result.applies and not result.passes:
                details.append(
                    {
                        "rule": rule.name,
                        "category": rule.category,
                        "split": item.split,
                        "task_id": item.task_id,
                        "test_index": item.test_index,
                        "expected": result.expected,
                        "observed": result.observed,
                        "detail": result.detail,
                    }
                )

    summary: list[dict[str, Any]] = []
    for rule in RULES:
        for split in (*SPLIT_ORDER, "combined"):
            counter = counters[(rule.name, split)]
            applies = int(counter["applies"])
            violations = int(counter["violations"])
            passes = int(counter["passes"])
            total = int(counter["total_test_pairs"])
            applied_tasks = counter["applied_tasks"]
            violating_tasks = counter["violating_tasks"]
            summary.append(
                {
                    "rule": rule.name,
                    "category": rule.category,
                    "split": split,
                    "description": rule.description,
                    "total_test_pairs": total,
                    "applies": applies,
                    "coverage_fraction": f"{applies / total:.6g}" if total else "0",
                    "passes": passes,
                    "violations": violations,
                    "violation_rate_when_applies": f"{violations / applies:.6g}" if applies else "",
                    "applied_task_count": len(applied_tasks),
                    "violating_task_count": len(violating_tasks),
                }
            )
    return summary, details


def _write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(summary: list[dict[str, Any]], details: list[dict[str, Any]], path: Path) -> None:
    combined = [row for row in summary if row["split"] == "combined"]
    safe = [row for row in combined if int(row["applies"]) > 0 and int(row["violations"]) == 0]
    low_violation = [
        row
        for row in combined
        if int(row["applies"]) >= 20 and int(row["violations"]) > 0 and float(row["violation_rate_when_applies"] or 1) <= 0.05
    ]
    high_coverage_safe = sorted(safe, key=lambda row: (-int(row["applies"]), row["rule"]))
    low_violation = sorted(low_violation, key=lambda row: (float(row["violation_rate_when_applies"]), -int(row["applies"])))

    def table(rows: list[dict[str, Any]], *, limit: int | None = None) -> list[str]:
        selected = rows[:limit] if limit else rows
        out = [
            "| Rule | Category | Applies | Violations | Violation rate | Coverage |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in selected:
            out.append(
                "| {rule} | {category} | {applies} | {violations} | {rate} | {coverage} |".format(
                    rule=row["rule"],
                    category=row["category"],
                    applies=row["applies"],
                    violations=row["violations"],
                    rate=row["violation_rate_when_applies"] or "0",
                    coverage=row["coverage_fraction"],
                )
            )
        return out

    lines: list[str] = [
        "# ARC-AGI-2 Symbolic Constraint Statistics",
        "",
        "This report evaluates candidate symbolic filters against known ARC-AGI-2 training and evaluation outputs.",
        "A rule is safe only if its antecedent applies and the true output satisfies the predicted constraint.",
        "",
        "## Zero-Violation Rules",
        "",
    ]
    lines.extend(table(high_coverage_safe))
    lines.extend(
        [
            "",
            "## Low-Violation Rules",
            "",
            "These are not safe hard filters yet, but may be useful as soft penalties or ranking features.",
            "",
        ]
    )
    lines.extend(table(low_violation, limit=20) if low_violation else ["No low-violation rules found at the current threshold."])
    lines.extend(
        [
            "",
            "## Giotto Overlap",
            "",
            "- `no_new_output_color_vs_train_and_test_input` matches Giotto's `passes_color_filter`.",
            "- `train_outputs_constant_shape__test_output_same_shape` matches the fixed-output-shape part of Giotto's `passes_size_filter`.",
            "- `fixed_shape_ratio__test_output_matches_ratio` matches the ratio part of Giotto's `passes_size_filter`.",
            "- `train_outputs_contained_in_inputs__test_output_contained_in_test_input` and "
            "`train_inputs_contained_in_outputs__test_input_contained_in_test_output` match Giotto's subgrid inclusion filter.",
            "",
            "## Violation Count",
            "",
            f"Total violation rows written: {len(details)}.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def build_report(datasets: dict[str, dict[str, Path]], out_dir: Path) -> list[Path]:
    items = _load_items(datasets)
    summary, details = _summarize(items)

    summary_csv = out_dir / "arc_agi2_symbolic_constraint_summary.csv"
    violations_csv = out_dir / "arc_agi2_symbolic_constraint_violations.csv"
    markdown_path = out_dir / "summary.md"

    _write_csv(
        summary,
        summary_csv,
        [
            "rule",
            "category",
            "split",
            "description",
            "total_test_pairs",
            "applies",
            "coverage_fraction",
            "passes",
            "violations",
            "violation_rate_when_applies",
            "applied_task_count",
            "violating_task_count",
        ],
    )
    _write_csv(
        details,
        violations_csv,
        ["rule", "category", "split", "task_id", "test_index", "expected", "observed", "detail"],
    )
    _write_markdown(summary, details, markdown_path)
    return [summary_csv, violations_csv, markdown_path]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ARC-AGI-2 symbolic constraint candidates.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/arc_agi2_symbolic_constraints"))
    parser.add_argument("--training", type=Path, default=DEFAULT_DATASETS["training"]["challenges"])
    parser.add_argument("--training-solutions", type=Path, default=DEFAULT_DATASETS["training"]["solutions"])
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_DATASETS["evaluation"]["challenges"])
    parser.add_argument("--evaluation-solutions", type=Path, default=DEFAULT_DATASETS["evaluation"]["solutions"])
    args = parser.parse_args()

    written = build_report(
        {
            "training": {"challenges": args.training, "solutions": args.training_solutions},
            "evaluation": {"challenges": args.evaluation, "solutions": args.evaluation_solutions},
        },
        args.out_dir,
    )
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
