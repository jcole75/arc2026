"""Deterministic ARC output-feature extraction.

The same implementation should be used for:
1. targets extracted from known outputs,
2. features extracted from generated candidates, and
3. evaluation diagnostics.

No background color is assumed. All topology is computed per color.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

MAX_GRID_SIZE = 30
NUM_COLORS = 10
TOP_K_COMPONENTS = 4
SYMMETRY_NAMES = (
    "horizontal_reflection",
    "vertical_reflection",
    "rotation_180",
    "main_diagonal",
    "anti_diagonal",
)


@dataclass(frozen=True)
class GridFeatureTargets:
    # Canvas
    output_height: int
    output_width: int

    # Color
    palette_present: np.ndarray  # [10], bool
    color_mass: np.ndarray  # [10], float32
    num_colors: int

    # Input-output edits
    same_size: bool
    change_mask: np.ndarray  # [30, 30], bool
    change_mask_valid: np.ndarray  # [30, 30], bool
    transition_matrix: np.ndarray  # [10, 10], float32
    aligned_edits_available: bool

    # Spatial projections
    row_color_mass: np.ndarray  # [30, 10], float32
    column_color_mass: np.ndarray  # [30, 10], float32
    valid_rows: np.ndarray  # [30], bool
    valid_columns: np.ndarray  # [30], bool

    # Components and topology
    component_count_4: np.ndarray  # [10], int64
    component_count_8: np.ndarray  # [10], int64
    top_component_area_fraction: np.ndarray  # [10, 4], float32
    hole_count: np.ndarray  # [10], int64

    # Regularity
    symmetry_error: np.ndarray  # [5], float32
    symmetry_available: np.ndarray  # [5], bool
    num_unique_rows: int
    num_unique_columns: int
    horizontal_period: int
    vertical_period: int


def _validate_grid(grid: Sequence[Sequence[int]] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D grid, got shape {arr.shape}")
    h, w = arr.shape
    if not (1 <= h <= MAX_GRID_SIZE and 1 <= w <= MAX_GRID_SIZE):
        raise ValueError(
            f"{name} shape must be within 1..{MAX_GRID_SIZE}; got {(h, w)}"
        )
    if np.any((arr < 0) | (arr >= NUM_COLORS)):
        bad = np.unique(arr[(arr < 0) | (arr >= NUM_COLORS)])
        raise ValueError(f"{name} contains colors outside 0..9: {bad.tolist()}")
    return arr


def _neighbor_offsets(connectivity: int) -> tuple[tuple[int, int], ...]:
    if connectivity == 4:
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        return tuple(
            (dr, dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        )
    raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")


def _component_areas_and_boundary(
    mask: np.ndarray, connectivity: int
) -> tuple[list[int], list[bool]]:
    """Return component areas and whether each component touches the boundary."""
    if mask.dtype != np.bool_:
        mask = mask.astype(bool, copy=False)
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    offsets = _neighbor_offsets(connectivity)
    areas: list[int] = []
    touches: list[bool] = []

    for r in range(h):
        for c in range(w):
            if not mask[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            area = 0
            boundary = False
            while stack:
                rr, cc = stack.pop()
                area += 1
                boundary = boundary or rr == 0 or rr == h - 1 or cc == 0 or cc == w - 1
                for dr, dc in offsets:
                    nr, nc = rr + dr, cc + dc
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and mask[nr, nc]
                        and not visited[nr, nc]
                    ):
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            areas.append(area)
            touches.append(boundary)
    return areas, touches


def _count_holes(color_mask: np.ndarray) -> int:
    """Count holes with 4-connected foreground and 8-connected complement.

    A complement component is a hole iff it does not touch the grid boundary.
    """
    complement = ~color_mask.astype(bool, copy=False)
    _, touches = _component_areas_and_boundary(complement, connectivity=8)
    return int(sum(not value for value in touches))


def _smallest_period_rows(grid: np.ndarray) -> int:
    h = grid.shape[0]
    for period in range(1, h + 1):
        if all(np.array_equal(grid[r], grid[r % period]) for r in range(h)):
            return period
    return h  # Defensive; the trivial period always exists.


def _smallest_period_columns(grid: np.ndarray) -> int:
    return _smallest_period_rows(grid.T)


def _symmetry_features(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = grid.shape
    errors = np.zeros(5, dtype=np.float32)
    available = np.array([True, True, True, h == w, h == w], dtype=bool)

    transforms: list[np.ndarray | None] = [
        np.flipud(grid),
        np.fliplr(grid),
        np.rot90(grid, 2),
        grid.T if h == w else None,
        np.rot90(grid, 2).T if h == w else None,
    ]
    for idx, transformed in enumerate(transforms):
        if transformed is not None:
            errors[idx] = np.mean(grid != transformed, dtype=np.float64)
    return errors, available


def extract_features(
    input_grid: Sequence[Sequence[int]] | np.ndarray,
    output_grid: Sequence[Sequence[int]] | np.ndarray,
) -> GridFeatureTargets:
    """Extract all proposed output features for one input-output pair."""
    x = _validate_grid(input_grid, "input_grid")
    y = _validate_grid(output_grid, "output_grid")
    h, w = y.shape
    total = float(h * w)

    # Canvas and color.
    counts = np.bincount(y.ravel(), minlength=NUM_COLORS).astype(np.float32)
    palette_present = counts > 0
    color_mass = counts / total
    num_colors = int(palette_present.sum())

    # Aligned edits.
    same_size = x.shape == y.shape
    change_mask = np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=bool)
    change_mask_valid = np.zeros_like(change_mask)
    transition_matrix = np.zeros((NUM_COLORS, NUM_COLORS), dtype=np.float32)
    if same_size:
        changed = x != y
        change_mask[:h, :w] = changed
        change_mask_valid[:h, :w] = True
        np.add.at(transition_matrix, (x.ravel(), y.ravel()), 1.0)
        transition_matrix /= total

    # Row and column color projections.
    row_color_mass = np.zeros((MAX_GRID_SIZE, NUM_COLORS), dtype=np.float32)
    column_color_mass = np.zeros((MAX_GRID_SIZE, NUM_COLORS), dtype=np.float32)
    valid_rows = np.zeros(MAX_GRID_SIZE, dtype=bool)
    valid_columns = np.zeros(MAX_GRID_SIZE, dtype=bool)
    valid_rows[:h] = True
    valid_columns[:w] = True

    for r in range(h):
        row_color_mass[r] = np.bincount(y[r], minlength=NUM_COLORS) / float(w)
    for c in range(w):
        column_color_mass[c] = np.bincount(y[:, c], minlength=NUM_COLORS) / float(h)

    # Per-color topology.
    component_count_4 = np.zeros(NUM_COLORS, dtype=np.int64)
    component_count_8 = np.zeros(NUM_COLORS, dtype=np.int64)
    top_component_area_fraction = np.zeros(
        (NUM_COLORS, TOP_K_COMPONENTS), dtype=np.float32
    )
    hole_count = np.zeros(NUM_COLORS, dtype=np.int64)

    for color in range(NUM_COLORS):
        mask = y == color
        areas_4, _ = _component_areas_and_boundary(mask, connectivity=4)
        areas_8, _ = _component_areas_and_boundary(mask, connectivity=8)
        component_count_4[color] = len(areas_4)
        component_count_8[color] = len(areas_8)
        largest = sorted(areas_4, reverse=True)[:TOP_K_COMPONENTS]
        if largest:
            top_component_area_fraction[color, : len(largest)] = (
                np.asarray(largest, dtype=np.float32) / total
            )
        hole_count[color] = _count_holes(mask)

    symmetry_error, symmetry_available = _symmetry_features(y)
    num_unique_rows = len({tuple(row.tolist()) for row in y})
    num_unique_columns = len({tuple(col.tolist()) for col in y.T})

    return GridFeatureTargets(
        output_height=h,
        output_width=w,
        palette_present=palette_present,
        color_mass=color_mass.astype(np.float32, copy=False),
        num_colors=num_colors,
        same_size=same_size,
        change_mask=change_mask,
        change_mask_valid=change_mask_valid,
        transition_matrix=transition_matrix,
        aligned_edits_available=same_size,
        row_color_mass=row_color_mass,
        column_color_mass=column_color_mass,
        valid_rows=valid_rows,
        valid_columns=valid_columns,
        component_count_4=component_count_4,
        component_count_8=component_count_8,
        top_component_area_fraction=top_component_area_fraction,
        hole_count=hole_count,
        symmetry_error=symmetry_error,
        symmetry_available=symmetry_available,
        num_unique_rows=num_unique_rows,
        num_unique_columns=num_unique_columns,
        horizontal_period=_smallest_period_rows(y),
        vertical_period=_smallest_period_columns(y),
    )


def stack_targets(targets: Iterable[GridFeatureTargets]) -> dict[str, np.ndarray]:
    """Stack dataclass instances into a NumPy batch dictionary."""
    items = list(targets)
    if not items:
        raise ValueError("targets must be non-empty")
    fields = GridFeatureTargets.__dataclass_fields__.keys()
    batch: dict[str, np.ndarray] = {}
    for name in fields:
        values = [getattr(item, name) for item in items]
        batch[name] = np.asarray(values)
    return batch
