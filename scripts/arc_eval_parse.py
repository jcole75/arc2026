"""Dependency-light ARC grid parsing for standalone model-evaluation bundles."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
import json
import re
from typing import Any


Grid = list[list[int]]
_SPECIAL_STOPS = ("<|im_end|>", "<|endoftext|>", "</s>", "<|end|>")
_GRID_LINE_RE = re.compile(r"^[\s\[\],;|]*[0-9](?:[\s,\];|]*[0-9])*[\s\[\],;|]*$")
_CODE_RESPONSE_MARKERS = ("<tool_call", "<function=", "<parameter=code>", "```python", "```py")
_FINAL_MARKER_RE = re.compile(r"(?i)(?:final\s+answer|answer|output)\s*:\s*")


def _is_grid(value: Any) -> bool:
    return bool(
        isinstance(value, list)
        and value
        and all(isinstance(row, list) and row for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def _copy_grid(grid: Any) -> Grid:
    return [[int(cell) for cell in row] for row in grid]


def _clean_generation_text(text: Any) -> str:
    clean = "" if text is None else str(text)
    for stop in _SPECIAL_STOPS:
        if stop in clean:
            clean = clean.split(stop, 1)[0]
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    return clean.strip()


def _grid_from_literal(value: Any) -> Grid | None:
    if _is_grid(value):
        return _copy_grid(value)
    if isinstance(value, tuple):
        return _grid_from_literal(list(value))
    if isinstance(value, list) and value and all(isinstance(row, tuple) for row in value):
        return _grid_from_literal([list(row) for row in value])
    return None


def _json_values(text: str) -> Iterable[Any]:
    decoder = json.JSONDecoder()
    cursor = 0
    while cursor < len(text):
        starts = [pos for pos in (text.find("{", cursor), text.find("[", cursor)) if pos >= 0]
        if not starts:
            return
        start = min(starts)
        try:
            value, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        yield value
        cursor = start + consumed


def _attempts(value: Any) -> tuple[Grid | None, Grid | None]:
    if isinstance(value, dict) and ("attempt_1" in value or "attempt_2" in value):
        first = _grid_from_literal(value.get("attempt_1"))
        second = _grid_from_literal(value.get("attempt_2"))
        if first is not None:
            return first, second or first
        if second is not None:
            return second, second
    grid = _grid_from_literal(value)
    return (grid, grid) if grid is not None else (None, None)


def parse_explicit_grid_attempts(text: Any) -> tuple[Grid | None, Grid | None]:
    clean = _clean_generation_text(text)
    if not clean:
        return None, None
    lower = clean.lower()
    last_code = max((lower.rfind(marker) for marker in _CODE_RESPONSE_MARKERS), default=-1)
    final_markers = list(_FINAL_MARKER_RE.finditer(clean))
    final_marker = final_markers[-1] if final_markers else None
    if last_code >= 0 and (final_marker is None or final_marker.end() <= last_code):
        return None, None
    sources = [clean[final_marker.end() :]] if final_marker is not None else []
    sources.extend(match.group(1) for match in re.finditer(r"```json\s*(.*?)```", clean, re.DOTALL | re.IGNORECASE))
    if last_code < 0:
        sources.append(clean)
    for source in sources:
        for value in reversed(list(_json_values(source))):
            first, second = _attempts(value)
            if first is not None:
                return first, second
    return None, None


def _balanced_bracket_chunks(text: str) -> Iterable[str]:
    depth = 0
    start: int | None = None
    for index, char in enumerate(text):
        if char == "[":
            if depth == 0:
                start = index
            depth += 1
        elif char == "]" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start : index + 1]
                start = None


def parse_grid_from_text(text: Any) -> Grid | None:
    clean = _clean_generation_text(text)
    if not clean:
        return None
    for chunk in _balanced_bracket_chunks(clean):
        with suppress(Exception):
            grid = _grid_from_literal(ast.literal_eval(chunk))
            if grid is not None:
                return grid
    blocks: list[Grid] = []
    current: Grid = []
    width: int | None = None
    for raw_line in clean.replace("\\n", "\n").splitlines():
        line = raw_line.strip()
        row = [int(char) for char in re.findall(r"[0-9]", line)] if _GRID_LINE_RE.match(line) else []
        if not row or (width is not None and len(row) != width):
            if _is_grid(current):
                blocks.append(current)
            current, width = [], None
        if row:
            current.append(row)
            width = len(row)
    if _is_grid(current):
        blocks.append(current)
    if blocks:
        return max(blocks, key=lambda grid: len(grid) * len(grid[0]))
    rows = [[int(char) for char in part] for part in re.sub(r"[^0-9 ]", " ", clean).split() if part.isdigit()]
    if rows:
        common_width = Counter(map(len, rows)).most_common(1)[0][0]
        grid = [row for row in rows if len(row) == common_width]
        if _is_grid(grid):
            return grid
    return None
