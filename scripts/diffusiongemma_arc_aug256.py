"""Deterministic D4 x 32-palette ARC views for the scaled AIRV/TTT study.

The first eight palettes intentionally match the earlier 64-view experiment,
so prefixes can be compared without changing their color transformations.
"""

from __future__ import annotations

from diffusiongemma_arc_aug64 import (
    GEOMETRIES,
    INVERSE_GEOMETRY,
    geometry_grid,
)
import random


PALETTES = 32
VIEWS = tuple(
    f'{geometry}:p{palette}'
    for geometry in GEOMETRIES
    for palette in range(PALETTES)
)


def palette_map(index: int) -> tuple[int, ...]:
    if not 0 <= index < PALETTES:
        raise ValueError(index)
    colors = list(range(1, 10))
    if index:
        random.Random(20260912 + index).shuffle(colors)
    return (0, *colors)


def parts(view: str) -> tuple[str, int]:
    geometry, palette_string = view.split(':p', 1)
    palette = int(palette_string)
    if geometry not in GEOMETRIES or not 0 <= palette < PALETTES:
        raise ValueError(view)
    return geometry, palette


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
    return {
        'train': [
            {'input': view_grid(pair['input'], view),
             'output': view_grid(pair['output'], view)}
            for pair in task['train']
        ],
        'test': [
            {'input': view_grid(pair['input'], view)}
            for pair in task['test']
        ],
    }
