"""Fixed D4 x color-permutation ARC views with exact inverse transforms."""

from __future__ import annotations

import random


GEOMETRIES = ('identity', 'rot90', 'rot180', 'rot270',
              'hmirror', 'vmirror', 'dmirror', 'cmirror')
INVERSE_GEOMETRY = {'identity': 'identity', 'rot90': 'rot270',
                    'rot180': 'rot180', 'rot270': 'rot90',
                    'hmirror': 'hmirror', 'vmirror': 'vmirror',
                    'dmirror': 'dmirror', 'cmirror': 'cmirror'}
VIEWS = tuple(f'{geometry}:p{palette}' for geometry in GEOMETRIES for palette in range(8))


def palette_map(index: int) -> tuple[int, ...]:
    assert 0 <= index < 8
    colors = list(range(1, 10))
    if index:
        random.Random(20260912 + index).shuffle(colors)
    return (0, *colors)


def geometry_grid(grid: list[list[int]], geometry: str) -> list[list[int]]:
    value = [list(row) for row in grid]
    if geometry == 'identity':
        return value
    if geometry == 'rot90':
        return [list(row) for row in zip(*value[::-1])]
    if geometry == 'rot180':
        return [row[::-1] for row in value[::-1]]
    if geometry == 'rot270':
        return [list(row) for row in zip(*value)][::-1]
    if geometry == 'hmirror':
        return value[::-1]
    if geometry == 'vmirror':
        return [row[::-1] for row in value]
    if geometry == 'dmirror':
        return [list(row) for row in zip(*value)]
    if geometry == 'cmirror':
        return [list(row) for row in zip(*(row[::-1] for row in value[::-1]))]
    raise ValueError(geometry)


def parts(view: str) -> tuple[str, int]:
    geometry, palette = view.split(':p', 1)
    if geometry not in GEOMETRIES:
        raise ValueError(view)
    return geometry, int(palette)


def view_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    geometry, palette = parts(view)
    mapping = palette_map(palette)
    return [[mapping[cell] for cell in row] for row in geometry_grid(grid, geometry)]


def inverse_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    geometry, palette = parts(view)
    mapping = palette_map(palette)
    reverse = [0] * 10
    for original, transformed in enumerate(mapping):
        reverse[transformed] = original
    recolored = [[reverse[cell] for cell in row] for row in grid]
    return geometry_grid(recolored, INVERSE_GEOMETRY[geometry])


def view_task(task: dict, view: str) -> dict:
    return {'train': [{'input': view_grid(row['input'], view),
                       'output': view_grid(row['output'], view)} for row in task['train']],
            'test': [{'input': view_grid(row['input'], view)} for row in task['test']]}
