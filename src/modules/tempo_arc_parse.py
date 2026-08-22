"""Parsing helpers for lightweight ARC TEMPO."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
import json
import re
from typing import Any


try:
    from .arc_multimodal import parse_legacy_answer_grid
    from .grid_utils import is_grid, output_to_grid
except ImportError:  # pragma: no cover - script-style fallback
    from src.modules.arc_multimodal import parse_legacy_answer_grid
    from src.modules.grid_utils import is_grid, output_to_grid


Grid = list[list[int]]

_SPECIAL_STOPS = ("<|im_end|>", "<|endoftext|>", "</s>", "<|end|>")
_GRID_LINE_RE = re.compile(r"^[\s\[\],;|]*[0-9](?:[\s,\];|]*[0-9])*[\s\[\],;|]*$")
_CODE_RESPONSE_MARKERS = (
    "<tool_call",
    "<function=",
    "<parameter=code>",
    "```python",
    "```py",
)
_FINAL_MARKER_RE = re.compile(r"(?i)(?:final\s+answer|answer|output)\s*:\s*")


def _copy_grid(grid: Any) -> Grid:
    return [[int(cell) for cell in row] for row in grid]


def _clean_generation_text(text: Any) -> str:
    clean = "" if text is None else str(text)
    for stop in _SPECIAL_STOPS:
        if stop in clean:
            clean = clean.split(stop, 1)[0]
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    if "toutput1" in clean.lower():
        pos = clean.lower().rfind("toutput1")
        clean = clean[pos + len("toutput1") :]
    return clean.strip()


def _balanced_bracket_chunks(text: str) -> Iterable[str]:
    stack = []
    start = None
    for idx, char in enumerate(text):
        if char == "[":
            if not stack:
                start = idx
            stack.append(char)
        elif char == "]" and stack:
            stack.pop()
            if not stack and start is not None:
                yield text[start : idx + 1]
                start = None


def _grid_from_literal(value: Any) -> Grid | None:
    if is_grid(value):
        return _copy_grid(value)
    if isinstance(value, tuple):
        return _grid_from_literal(list(value))
    if isinstance(value, list) and value and all(isinstance(row, tuple) for row in value):
        return _grid_from_literal([list(row) for row in value])
    return None


def _attempts_from_json_value(value: Any) -> tuple[Grid | None, Grid | None]:
    if isinstance(value, dict) and ("attempt_1" in value or "attempt_2" in value):
        att1 = _grid_from_literal(value.get("attempt_1"))
        att2 = _grid_from_literal(value.get("attempt_2"))
        if att1 is not None:
            return att1, att2 or att1
        if att2 is not None:
            return att2, att2
    grid = _grid_from_literal(value)
    if grid is not None:
        return grid, grid
    return None, None


def _json_values(text: str) -> Iterable[Any]:
    """Yield complete JSON values embedded in text, without interpreting code."""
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


def parse_explicit_grid_attempts(text: Any) -> tuple[Grid | None, Grid | None]:
    """Parse only an explicit final JSON grid or top-2 JSON submission.

    This intentionally rejects tool calls and Python source. The general ARC parser is
    useful for legacy free-form model output, but is too permissive for scoring: digit
    patterns in source code can otherwise be mistaken for a submitted board.
    """
    clean = _clean_generation_text(text)
    if not clean:
        return None, None

    lower = clean.lower()
    last_code_marker = max((lower.rfind(marker) for marker in _CODE_RESPONSE_MARKERS), default=-1)
    final_markers = list(_FINAL_MARKER_RE.finditer(clean))
    last_final_marker = final_markers[-1] if final_markers else None

    if last_code_marker >= 0 and (
        last_final_marker is None or last_final_marker.end() <= last_code_marker
    ):
        return None, None

    sources: list[str] = []
    if last_final_marker is not None:
        sources.append(clean[last_final_marker.end() :])
    for match in re.finditer(r"```json\s*(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE):
        sources.append(match.group(1))
    if last_code_marker < 0:
        sources.append(clean)

    for source in sources:
        candidates = list(_json_values(source))
        for value in reversed(candidates):
            att1, att2 = _attempts_from_json_value(value)
            if att1 is not None:
                return att1, att2
    return None, None


def _parse_digit_row(line: str) -> list[int] | None:
    if not _GRID_LINE_RE.match(line.strip()):
        return None
    digits = [int(ch) for ch in re.findall(r"[0-9]", line)]
    return digits or None


def _candidate_row_blocks(text: str) -> list[Grid]:
    blocks: list[Grid] = []
    current: list[list[int]] = []
    current_width: int | None = None
    for raw_line in text.replace("\\n", "\n").splitlines():
        row = _parse_digit_row(raw_line.strip())
        if row is None:
            if current:
                blocks.append(current)
                current = []
                current_width = None
            continue
        if current_width is None or len(row) == current_width:
            current.append(row)
            current_width = len(row)
            continue
        if current:
            blocks.append(current)
        current = [row]
        current_width = len(row)
    if current:
        blocks.append(current)
    return [block for block in blocks if is_grid(block)]


def parse_grid_from_text(text: Any) -> Grid | None:
    """Robustly parse an ARC grid from model text."""

    clean = _clean_generation_text(text)
    if not clean:
        return None

    for chunk in _balanced_bracket_chunks(clean):
        with suppress(Exception):
            grid = _grid_from_literal(ast.literal_eval(chunk))
            if grid is not None:
                return grid

    legacy = parse_legacy_answer_grid(clean)
    if legacy is not None and is_grid(legacy):
        return _copy_grid(legacy)

    marker_pos = max(clean.lower().rfind("output:"), clean.lower().rfind("answer:"))
    text_to_scan = clean[marker_pos + 7 :] if marker_pos >= 0 else clean
    blocks = _candidate_row_blocks(text_to_scan)
    if blocks:
        return max(blocks, key=lambda g: len(g) * len(g[0]))

    if re.search(r"\d", clean):
        parsed = output_to_grid(clean)
        if parsed is not None and is_grid(parsed):
            return _copy_grid(parsed)

    compact = re.sub(r"[^0-9 ]", " ", clean)
    rows = [[int(ch) for ch in part] for part in compact.split() if part.isdigit()]
    if rows:
        width_counts = Counter(len(row) for row in rows)
        width, _ = width_counts.most_common(1)[0]
        grid = [row for row in rows if len(row) == width]
        if is_grid(grid):
            return grid
    return None
