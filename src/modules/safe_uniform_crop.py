from __future__ import annotations

import copy
from typing import Any

try:
    from .grid_utils import is_grid
except ImportError:  # pragma: no cover - script fallback
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import is_grid  # type: ignore


SAFE_UNIFORM_CROP_DECODER_KEY = "safe_uniform_crop_restore"


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _copy_grid(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in grid]


def _uniform_row_color(grid: list[list[int]], row_idx: int) -> int | None:
    try:
        row = grid[row_idx]
    except Exception:
        return None
    if not row:
        return None
    color = int(row[0])
    return color if all(int(cell) == color for cell in row) else None


def _uniform_col_color(grid: list[list[int]], col_idx: int) -> int | None:
    try:
        color = int(grid[0][col_idx])
    except Exception:
        return None
    for row in grid:
        try:
            if int(row[col_idx]) != color:
                return None
        except Exception:
            return None
    return color


def _edge_only(lines: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    by_index = {idx: color for idx, color in lines}
    keep: list[tuple[int, int]] = []
    idx = 0
    while idx in by_index:
        keep.append((idx, by_index[idx]))
        idx += 1
    tail: list[tuple[int, int]] = []
    idx = limit - 1
    while idx in by_index and idx >= 0:
        tail.append((idx, by_index[idx]))
        idx -= 1
    return keep + list(reversed(tail))


def _pair_safe_lines(
    input_grid: Any,
    output_grid: Any,
    *,
    border_only: bool = False,
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]] | None:
    if not (is_grid(input_grid) and is_grid(output_grid)):
        return None
    in_h, in_w = _grid_shape(input_grid)
    out_h, out_w = _grid_shape(output_grid)
    if (in_h, in_w) != (out_h, out_w):
        return None

    rows: list[tuple[int, int]] = []
    for row_idx in range(in_h):
        in_color = _uniform_row_color(input_grid, row_idx)
        out_color = _uniform_row_color(output_grid, row_idx)
        if in_color is not None and in_color == out_color:
            rows.append((row_idx, in_color))

    cols: list[tuple[int, int]] = []
    for col_idx in range(in_w):
        in_color = _uniform_col_color(input_grid, col_idx)
        out_color = _uniform_col_color(output_grid, col_idx)
        if in_color is not None and in_color == out_color:
            cols.append((col_idx, in_color))

    if border_only:
        rows = _edge_only(rows, in_h)
        cols = _edge_only(cols, in_w)

    if len(rows) >= in_h:
        rows = []
    if len(cols) >= in_w:
        cols = []
    return (in_h, in_w), tuple(rows), tuple(cols)


def _line_entries(lines: tuple[tuple[int, int], ...]) -> list[dict[str, int]]:
    return [{"index": int(index), "color": int(color)} for index, color in lines]


def _spec_lines(spec: dict[str, Any], key: str) -> list[tuple[int, int]]:
    lines = spec.get(key) if isinstance(spec, dict) else None
    if not isinstance(lines, list):
        return []
    parsed: list[tuple[int, int]] = []
    for item in lines:
        if not isinstance(item, dict):
            continue
        try:
            parsed.append((int(item["index"]), int(item["color"])))
        except Exception:
            continue
    return sorted(parsed)


def grid_matches_safe_uniform_crop_spec(grid: Any, spec: dict[str, Any] | None) -> bool:
    if not (spec and is_grid(grid)):
        return False
    try:
        expected_shape = tuple(int(v) for v in spec.get("original_shape", []))
    except Exception:
        return False
    if _grid_shape(grid) != expected_shape:
        return False
    h, w = expected_shape
    for row_idx, color in _spec_lines(spec, "rows"):
        if row_idx < 0 or row_idx >= h or _uniform_row_color(grid, row_idx) != color:
            return False
    for col_idx, color in _spec_lines(spec, "cols"):
        if col_idx < 0 or col_idx >= w or _uniform_col_color(grid, col_idx) != color:
            return False
    return True


def derive_safe_uniform_crop_spec(
    task: dict[str, Any],
    *,
    require_test_match: bool = True,
    border_only: bool = False,
) -> dict[str, Any] | None:
    train_examples = [ex for ex in task.get("train", []) or [] if isinstance(ex, dict)]
    if not train_examples:
        return None

    first: tuple[tuple[int, int], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]] | None = None
    for example in train_examples:
        current = _pair_safe_lines(example.get("input"), example.get("output"), border_only=border_only)
        if current is None:
            return None
        if first is None:
            first = current
        elif current != first:
            return None

    if first is None:
        return None
    shape, rows, cols = first
    if not rows and not cols:
        return None

    h, w = shape
    if h - len(rows) <= 0 or w - len(cols) <= 0:
        return None

    spec = {
        "type": SAFE_UNIFORM_CROP_DECODER_KEY,
        "version": 1,
        "original_shape": [int(h), int(w)],
        "rows": _line_entries(rows),
        "cols": _line_entries(cols),
    }

    if require_test_match:
        test_examples = [ex for ex in task.get("test", []) or [] if isinstance(ex, dict)]
        if not test_examples:
            return None
        for example in test_examples:
            if not grid_matches_safe_uniform_crop_spec(example.get("input"), spec):
                return None
            if "output" in example and is_grid(example.get("output")):
                if not grid_matches_safe_uniform_crop_spec(example.get("output"), spec):
                    return None
    return spec


def crop_grid_with_spec(grid: Any, spec: dict[str, Any] | None) -> Any:
    if not grid_matches_safe_uniform_crop_spec(grid, spec):
        return _copy_grid(grid) if is_grid(grid) else grid
    rows_to_remove = {idx for idx, _color in _spec_lines(spec or {}, "rows")}
    cols_to_remove = {idx for idx, _color in _spec_lines(spec or {}, "cols")}
    cropped = [
        [int(cell) for col_idx, cell in enumerate(row) if col_idx not in cols_to_remove]
        for row_idx, row in enumerate(grid)
        if row_idx not in rows_to_remove
    ]
    return cropped if is_grid(cropped) else _copy_grid(grid)


def restore_grid_with_spec(grid: Any, spec: dict[str, Any] | None) -> Any:
    if not (spec and is_grid(grid)):
        return grid
    rows = _spec_lines(spec, "rows")
    cols = _spec_lines(spec, "cols")
    if not rows and not cols:
        return grid
    try:
        original_h, original_w = (int(v) for v in spec.get("original_shape", []))
    except Exception:
        return grid
    expected_shape = (original_h - len(rows), original_w - len(cols))
    if _grid_shape(grid) != expected_shape:
        return _copy_grid(grid)

    restored = _copy_grid(grid)
    for col_idx, color in cols:
        for row in restored:
            row.insert(col_idx, int(color))
    for row_idx, color in rows:
        restored.insert(row_idx, [int(color)] * original_w)
    return restored if is_grid(restored) and _grid_shape(restored) == (original_h, original_w) else _copy_grid(grid)


def crop_task_with_safe_uniform_crop(
    task: dict[str, Any],
    *,
    require_test_match: bool = True,
    border_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    spec = derive_safe_uniform_crop_spec(task, require_test_match=require_test_match, border_only=border_only)
    if not spec:
        return task, None

    cropped = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            if not isinstance(example, dict):
                continue
            dst: dict[str, Any] = {}
            if "input" in example:
                dst["input"] = crop_grid_with_spec(example["input"], spec)
            if "output" in example:
                dst["output"] = crop_grid_with_spec(example["output"], spec)
            cropped[split].append(dst)
    return cropped, spec


def attach_safe_uniform_crop_to_decoder(decoder: Any, spec: dict[str, Any] | None) -> dict[str, Any]:
    if not spec:
        return copy.deepcopy(decoder) if isinstance(decoder, dict) else {}
    out = copy.deepcopy(decoder) if isinstance(decoder, dict) else {}
    out[SAFE_UNIFORM_CROP_DECODER_KEY] = copy.deepcopy(spec)
    return out


def apply_safe_uniform_crop_restore_from_decoder(grid: Any, decoder: Any) -> Any:
    if not isinstance(decoder, dict):
        return grid
    spec = decoder.get(SAFE_UNIFORM_CROP_DECODER_KEY)
    if not isinstance(spec, dict):
        return grid
    return restore_grid_with_spec(grid, spec)
