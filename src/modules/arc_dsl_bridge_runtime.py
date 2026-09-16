"""Grid conversion helpers for optional generic ARC-DSL use."""
from __future__ import annotations


def as_grid(rows):
    """Convert an ARC list grid to the tuple grid expected by arc-dsl."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('grid must have nonempty rows')
    width = None
    converted = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError('grid must have nonempty rows')
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError('grid must be rectangular')
        if any(type(value) is not int or not 0 <= value <= 9 for value in row):
            raise ValueError('grid colors must be integers 0-9')
        converted.append(tuple(row))
    return tuple(converted)


def to_rows(grid):
    """Convert a DSL grid result to the harness's list-of-lists output."""
    return [list(row) for row in as_grid(grid)]
