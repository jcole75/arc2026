from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from PIL import Image, ImageDraw


ARC_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 116, 217),
    (255, 65, 54),
    (46, 204, 64),
    (255, 220, 0),
    (170, 170, 170),
    (240, 18, 190),
    (255, 133, 27),
    (127, 219, 255),
    (135, 12, 37),
)

_LEGACY_LABEL_RE = re.compile(r"^(?P<kind>input|output|tinput|toutput)(?P<idx>\d+)$")


@dataclass(frozen=True)
class ArcImageTask:
    train_inputs: list[list[list[int]]]
    train_outputs: list[list[list[int]]]
    test_inputs: list[list[list[int]]]
    target_output: list[list[int]] | None = None


def _legacy_tokens(text: str) -> list[str]:
    return str(text).replace(".", " . ").split()


def _grid_from_row_tokens(tokens: list[str]) -> list[list[int]] | None:
    rows: list[list[int]] = []
    width: int | None = None
    for raw in tokens:
        token = raw.strip().strip(".")
        if not token:
            continue
        if not token.isdigit():
            return None
        row = [int(ch) for ch in token]
        if width is None:
            width = len(row)
        if len(row) != width:
            return None
        rows.append(row)
    return rows or None


def _grid_from_legacy_output_tokens(tokens: list[str]) -> list[list[int]] | None:
    clean = [token.strip().strip(".") for token in tokens if token.strip() and token != "."]
    if len(clean) < 4:
        return None
    try:
        height = int(clean[1])
        width = int(clean[2])
    except ValueError:
        return None
    row_tokens = clean[4 : 4 + height]
    if len(row_tokens) != height:
        return None
    grid = _grid_from_row_tokens(row_tokens)
    if grid is None or any(len(row) != width for row in grid):
        return None
    return grid


def legacy_nvarc_row_to_image_task(prompt: str, answer: str) -> ArcImageTask | None:
    """Parse a compact NVARC prompt/answer row into grids for visual conditioning."""
    tokens = _legacy_tokens(prompt)
    labels: list[tuple[int, str, str, int]] = []
    for pos, token in enumerate(tokens):
        match = _LEGACY_LABEL_RE.match(token)
        if match:
            labels.append((pos, token, match.group("kind"), int(match.group("idx"))))
    if not labels:
        return None

    segments: dict[str, list[str]] = {}
    for label_idx, (pos, label, _kind, _idx) in enumerate(labels):
        next_pos = labels[label_idx + 1][0] if label_idx + 1 < len(labels) else len(tokens)
        segments[label] = tokens[pos + 1 : next_pos]

    train_indices = sorted(
        idx
        for _pos, _label, kind, idx in labels
        if kind == "input" and f"output{idx}" in segments
    )
    train_inputs: list[list[list[int]]] = []
    train_outputs: list[list[list[int]]] = []
    for idx in train_indices:
        input_grid = _grid_from_row_tokens(segments.get(f"input{idx}", []))
        output_grid = _grid_from_legacy_output_tokens(segments.get(f"output{idx}", []))
        if input_grid is None or output_grid is None:
            return None
        train_inputs.append(input_grid)
        train_outputs.append(output_grid)

    test_grid = _grid_from_row_tokens(segments.get("tinput1", []))
    if not train_inputs or test_grid is None:
        return None
    return ArcImageTask(
        train_inputs=train_inputs,
        train_outputs=train_outputs,
        test_inputs=[test_grid],
        target_output=_grid_from_legacy_output_tokens(_legacy_tokens(answer)),
    )


def parse_legacy_answer_grid(text: str) -> list[list[int]] | None:
    """Parse the compact NVARC answer format into a grid."""
    return _grid_from_legacy_output_tokens(_legacy_tokens(text))


def grid_to_notebook_text(grid: list[list[int]]) -> str:
    """Format a grid like the NVARC Qwen notebook formatter."""
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def _valid_grid(grid: Any) -> bool:
    return (
        isinstance(grid, list)
        and bool(grid)
        and all(isinstance(row, list) and row and all(isinstance(cell, int) for cell in row) for row in grid)
    )


def _draw_text_centered(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    text: str,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = xy
    bbox = draw.textbbox((0, 0), text)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x0 + (x1 - x0 - tw) / 2, y0 + (y1 - y0 - th) / 2), text, fill=fill)


def _draw_grid(
    draw: ImageDraw.ImageDraw,
    grid: list[list[int]],
    box: tuple[int, int, int, int],
    *,
    gridlines: bool,
) -> None:
    x0, y0, x1, y1 = box
    rows = len(grid)
    cols = len(grid[0])
    if rows <= 0 or cols <= 0:
        return
    cell = max(1, int(min((x1 - x0) / cols, (y1 - y0) / rows)))
    grid_w = cell * cols
    grid_h = cell * rows
    gx = x0 + ((x1 - x0) - grid_w) // 2
    gy = y0 + ((y1 - y0) - grid_h) // 2
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            color = ARC_COLORS[int(value) % len(ARC_COLORS)]
            rect = (gx + c * cell, gy + r * cell, gx + (c + 1) * cell, gy + (r + 1) * cell)
            draw.rectangle(rect, fill=color)
            if gridlines and cell >= 4:
                draw.rectangle(rect, outline=(70, 70, 70))
    draw.rectangle((gx, gy, gx + grid_w, gy + grid_h), outline=(35, 35, 35), width=2)


def _draw_missing_slot(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(246, 246, 246), outline=(120, 120, 120), width=2)
    step = 14
    for x in range(x0 - (y1 - y0), x1, step):
        draw.line((x, y1, x + (y1 - y0), y0), fill=(218, 218, 218), width=1)
    _draw_text_centered(draw, box, "missing", (95, 95, 95))


def render_arc_task_two_row_image(
    task: ArcImageTask,
    *,
    width: int = 672,
    height: int = 384,
    max_train_pairs: int | None = 6,
    gridlines: bool = True,
) -> Image.Image:
    """Render train input/output pairs plus test input in a two-row ARC image."""
    train_inputs = [grid for grid in task.train_inputs if _valid_grid(grid)]
    train_outputs = [grid for grid in task.train_outputs if _valid_grid(grid)]
    pair_count = min(len(train_inputs), len(train_outputs))
    train_inputs = train_inputs[:pair_count]
    train_outputs = train_outputs[:pair_count]
    if max_train_pairs is not None:
        train_inputs = train_inputs[:max_train_pairs]
        train_outputs = train_outputs[:max_train_pairs]
    test_inputs = [grid for grid in task.test_inputs if _valid_grid(grid)]
    columns = len(train_inputs) + len(test_inputs)
    if columns <= 0:
        raise ValueError("Cannot render an ARC task image with no grids")

    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    margin = 14
    label_w = 54
    header_h = 22
    row_gap = 12
    col_gap = 10
    usable_w = width - label_w - margin * 2 - col_gap * (columns - 1)
    col_w = max(24, usable_w // columns)
    row_h = max(24, (height - header_h - margin * 2 - row_gap) // 2)
    top_y = margin + header_h
    bottom_y = top_y + row_h + row_gap

    _draw_text_centered(draw, (margin, top_y, margin + label_w - 6, top_y + row_h), "input", (60, 60, 60))
    _draw_text_centered(draw, (margin, bottom_y, margin + label_w - 6, bottom_y + row_h), "output", (60, 60, 60))

    x = margin + label_w
    for idx, (inp, out) in enumerate(zip(train_inputs, train_outputs, strict=True), start=1):
        _draw_text_centered(draw, (x, margin, x + col_w, margin + header_h), f"train {idx}", (65, 65, 65))
        _draw_grid(draw, inp, (x, top_y, x + col_w, top_y + row_h), gridlines=gridlines)
        _draw_grid(draw, out, (x, bottom_y, x + col_w, bottom_y + row_h), gridlines=gridlines)
        x += col_w + col_gap

    for idx, inp in enumerate(test_inputs, start=1):
        _draw_text_centered(draw, (x, margin, x + col_w, margin + header_h), f"test {idx}", (65, 65, 65))
        _draw_grid(draw, inp, (x, top_y, x + col_w, top_y + row_h), gridlines=gridlines)
        _draw_missing_slot(draw, (x, bottom_y, x + col_w, bottom_y + row_h))
        x += col_w + col_gap

    return image
