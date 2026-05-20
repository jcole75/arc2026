from __future__ import annotations

from typing import Any

try:
    from .grid_utils import is_grid
    from .transformations import GEOM_FUNCTIONS
except Exception:  # pragma: no cover - script mode fallback
    from grid_utils import is_grid  # type: ignore
    from transformations import GEOM_FUNCTIONS  # type: ignore


ZERO_VIOLATION_RULES: tuple[str, ...] = (
    "color_subset",
    "preserve_area",
    "preserve_shape",
    "train_input_output_shape",
    "shared_board_shape",
    "output_in_input",
    "input_in_output",
)

_D4_TRANSFORMS: tuple[str, ...] = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "hmirror",
    "vmirror",
    "dmirror",
    "cmirror",
)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _area(grid: list[list[int]]) -> int:
    h, w = _shape(grid)
    return h * w


def _colors(grid: list[list[int]]) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _test_input(task: dict[str, Any]) -> list[list[int]] | None:
    tests = task.get("test", []) or []
    if not tests or not isinstance(tests[0], dict):
        return None
    grid = tests[0].get("input")
    return grid if is_grid(grid) else None


def _train_pairs(task: dict[str, Any]) -> list[tuple[list[list[int]], list[list[int]]]] | None:
    pairs: list[tuple[list[list[int]], list[list[int]]]] = []
    for example in task.get("train", []) or []:
        if not isinstance(example, dict):
            return None
        inp = example.get("input")
        out = example.get("output")
        if not (is_grid(inp) and is_grid(out)):
            return None
        pairs.append((inp, out))
    return pairs if pairs else None


def _allowed_output_colors(task: dict[str, Any]) -> set[int]:
    colors: set[int] = set()
    for example in task.get("train", []) or []:
        if not isinstance(example, dict):
            continue
        inp = example.get("input")
        out = example.get("output")
        if is_grid(inp):
            colors.update(_colors(inp))
        if is_grid(out):
            colors.update(_colors(out))
    test_input = _test_input(task)
    if is_grid(test_input):
        colors.update(_colors(test_input))
    return colors


def _apply_transform(grid: list[list[int]], name: str) -> list[list[int]]:
    fn = GEOM_FUNCTIONS.get(name)
    copied = [list(row) for row in grid]
    return fn(copied) if fn is not None else copied


def _contains_subgrid(container: list[list[int]], target: list[list[int]]) -> bool:
    if not (is_grid(container) and is_grid(target)):
        return False
    ch, cw = _shape(container)
    th, tw = _shape(target)
    if th > ch or tw > cw:
        return False
    for row in range(ch - th + 1):
        for col in range(cw - tw + 1):
            if all(container[row + rr][col : col + tw] == target[rr] for rr in range(th)):
                return True
    return False


def _contains_up_to_d4(container: list[list[int]], target: list[list[int]]) -> bool:
    for transform in _D4_TRANSFORMS:
        if _contains_subgrid(container, _apply_transform(target, transform)):
            return True
    for transform in _D4_TRANSFORMS:
        if _contains_subgrid(_apply_transform(container, transform), target):
            return True
    return False


def normalize_rules(raw_rules: Any = None) -> tuple[str, ...]:
    if raw_rules is None:
        return ZERO_VIOLATION_RULES
    if isinstance(raw_rules, str):
        rules = [item.strip() for item in raw_rules.replace(";", ",").split(",")]
    elif isinstance(raw_rules, (list, tuple, set)):
        rules = [str(item).strip() for item in raw_rules]
    else:
        return ZERO_VIOLATION_RULES
    normalized = tuple(rule for rule in rules if rule and rule.lower() not in {"zero_violation", "zero-violation"})
    if any(str(rule).strip().lower() in {"zero_violation", "zero-violation"} for rule in rules):
        return ZERO_VIOLATION_RULES
    return normalized or ZERO_VIOLATION_RULES


def symbolic_filter_rejections(
    task: dict[str, Any] | None,
    candidate: list[list[int]],
    *,
    rules: Any = None,
) -> list[str]:
    if not isinstance(task, dict) or not is_grid(candidate):
        return ["invalid_input"]

    active_rules = set(normalize_rules(rules))
    rejections: list[str] = []
    candidate_shape = _shape(candidate)
    candidate_area = _area(candidate)
    test_input = _test_input(task)
    pairs = _train_pairs(task)

    if "color_subset" in active_rules:
        allowed = _allowed_output_colors(task)
        if allowed and not _colors(candidate).issubset(allowed):
            rejections.append("color_subset")

    if pairs and test_input is not None:
        test_shape = _shape(test_input)
        test_area = _area(test_input)

        if "preserve_area" in active_rules and all(_area(inp) == _area(out) for inp, out in pairs):
            if candidate_area != test_area:
                rejections.append("preserve_area")

        if "preserve_shape" in active_rules and all(_shape(inp) == _shape(out) for inp, out in pairs):
            if candidate_shape != test_shape:
                rejections.append("preserve_shape")

        if "train_input_output_shape" in active_rules:
            input_shapes = {_shape(inp) for inp, _out in pairs}
            output_shapes = {_shape(out) for _inp, out in pairs}
            if len(input_shapes) == 1 and len(output_shapes) == 1 and test_shape == next(iter(input_shapes)):
                expected_output_shape = next(iter(output_shapes))
                if candidate_shape != expected_output_shape:
                    rejections.append("train_input_output_shape")

        if "shared_board_shape" in active_rules:
            board_shapes = {_shape(test_input)}
            for inp, out in pairs:
                board_shapes.add(_shape(inp))
                board_shapes.add(_shape(out))
            if len(board_shapes) == 1 and candidate_shape != next(iter(board_shapes)):
                rejections.append("shared_board_shape")

        if "output_in_input" in active_rules:
            outputs_in_inputs = all(_contains_up_to_d4(inp, out) for inp, out in pairs)
            if outputs_in_inputs and not _contains_up_to_d4(test_input, candidate):
                rejections.append("output_in_input")

        if "input_in_output" in active_rules:
            inputs_in_outputs = all(_contains_up_to_d4(out, inp) for inp, out in pairs)
            if inputs_in_outputs and not _contains_up_to_d4(candidate, test_input):
                rejections.append("input_in_output")

    return rejections


def passes_symbolic_filters(
    task: dict[str, Any] | None,
    candidate: list[list[int]],
    *,
    rules: Any = None,
) -> bool:
    return not symbolic_filter_rejections(task, candidate, rules=rules)
