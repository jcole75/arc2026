"""Support-only, color-equivariant spatial component labels for ARC."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import torch


GRID_BINS = 4
NUM_POSITION_ROLES = GRID_BINS * GRID_BINS
SHAPES = ("point", "hline", "vline", "rectangle", "other")
SIZE_RANKS = ("only", "minimum", "maximum", "tie")
SPLIT_SALT = "support-spatial-v1-2"


@dataclass(frozen=True)
class Component:
    color: int
    cells: tuple[tuple[int, int], ...]
    size: int
    height: int
    width: int
    shape: str
    border: bool
    centroid_row: float
    centroid_column: float


@dataclass(frozen=True)
class SpatialEligibility:
    task_id: str
    family: str
    split: str
    demonstrations: int
    records: int
    selected_records: int
    selected_cells: int
    unselected_cells: int


@dataclass
class SpatialRecords:
    features: torch.Tensor
    selected_labels: torch.Tensor
    source_position_roles: torch.Tensor
    target_position_roles: torch.Tensor
    component_sizes: torch.Tensor
    task_ids: list[str]
    families: list[str]
    query_indices: torch.Tensor
    component_indices: torch.Tensor

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def index(self, indices: torch.Tensor) -> "SpatialRecords":
        ids = indices.detach().cpu().tolist()
        return SpatialRecords(
            features=self.features[indices],
            selected_labels=self.selected_labels[indices],
            source_position_roles=self.source_position_roles[indices],
            target_position_roles=self.target_position_roles[indices],
            component_sizes=self.component_sizes[indices],
            task_ids=[self.task_ids[index] for index in ids],
            families=[self.families[index] for index in ids],
            query_indices=self.query_indices[indices],
            component_indices=self.component_indices[indices],
        )


def load_arc_tasks(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ARC source must contain a task mapping")
    return payload


def locked_task_ids(role_manifest: Path) -> set[str]:
    payload = json.loads(role_manifest.read_text(encoding="utf-8"))
    return set(payload["excluded_task_ids"]) | {
        record["task_id"] for record in payload["eligible_tasks"]
    }


def connected_components(grid: Sequence[Sequence[int]]) -> list[Component]:
    height = len(grid)
    width = len(grid[0]) if height else 0
    seen: set[tuple[int, int]] = set()
    components: list[Component] = []
    for row in range(height):
        for column in range(width):
            color = int(grid[row][column])
            if color == 0 or (row, column) in seen:
                continue
            queue = deque([(row, column)])
            seen.add((row, column))
            cells: list[tuple[int, int]] = []
            while queue:
                current_row, current_column = queue.popleft()
                cells.append((current_row, current_column))
                for next_row, next_column in (
                    (current_row - 1, current_column),
                    (current_row + 1, current_column),
                    (current_row, current_column - 1),
                    (current_row, current_column + 1),
                ):
                    if not (0 <= next_row < height and 0 <= next_column < width):
                        continue
                    if (next_row, next_column) in seen:
                        continue
                    if int(grid[next_row][next_column]) != color:
                        continue
                    seen.add((next_row, next_column))
                    queue.append((next_row, next_column))
            cells.sort()
            rows = [cell[0] for cell in cells]
            columns = [cell[1] for cell in cells]
            box_height = max(rows) - min(rows) + 1
            box_width = max(columns) - min(columns) + 1
            size = len(cells)
            if size == 1:
                shape = "point"
            elif box_height == 1:
                shape = "hline"
            elif box_width == 1:
                shape = "vline"
            elif size == box_height * box_width:
                shape = "rectangle"
            else:
                shape = "other"
            components.append(
                Component(
                    color=color,
                    cells=tuple(cells),
                    size=size,
                    height=box_height,
                    width=box_width,
                    shape=shape,
                    border=(
                        min(rows) == 0
                        or min(columns) == 0
                        or max(rows) == height - 1
                        or max(columns) == width - 1
                    ),
                    centroid_row=sum(rows) / size,
                    centroid_column=sum(columns) / size,
                )
            )
    return components


def ordered_colors(demonstrations: Sequence[Mapping], query_index: int) -> list[int]:
    sequence: list[int] = []
    for index, pair in enumerate(demonstrations):
        if index == query_index:
            continue
        sequence.extend(value for row in pair["input"] for value in row)
        sequence.extend(value for row in pair["output"] for value in row)
    sequence.extend(
        value for row in demonstrations[query_index]["input"] for value in row
    )
    result: list[int] = []
    for value in sequence:
        value = int(value)
        if value not in result:
            result.append(value)
    return result


def component_size_rank(component: Component, components: Sequence[Component]) -> str:
    if len(components) == 1:
        return "only"
    sizes = [candidate.size for candidate in components]
    if component.size == min(sizes) and min(sizes) < max(sizes):
        return "minimum"
    if component.size == max(sizes) and max(sizes) > min(sizes):
        return "maximum"
    return "tie"


def component_signature(
    component: Component,
    components: Sequence[Component],
    color_to_role: Mapping[int, int],
) -> tuple[int, str, str]:
    return (
        int(color_to_role[component.color]),
        component.shape,
        component_size_rank(component, components),
    )


def component_selected(
    component: Component,
    input_grid: Sequence[Sequence[int]],
    output_grid: Sequence[Sequence[int]],
) -> bool:
    return any(
        int(input_grid[row][column]) != int(output_grid[row][column])
        for row, column in component.cells
    )


def position_role(component: Component, height: int, width: int) -> int:
    row = min(GRID_BINS - 1, int(GRID_BINS * component.centroid_row / height))
    column = min(
        GRID_BINS - 1, int(GRID_BINS * component.centroid_column / width)
    )
    return row * GRID_BINS + column


def component_features(
    component: Component,
    components: Sequence[Component],
    *,
    height: int,
    width: int,
    color_role: int,
    support_values: Sequence[bool],
) -> list[float]:
    shape = [float(component.shape == value) for value in SHAPES]
    rank_name = component_size_rank(component, components)
    rank = [float(rank_name == value) for value in SIZE_RANKS]
    sizes = [candidate.size for candidate in components]
    support_positive = sum(support_values) / len(support_values)
    return [
        support_positive,
        min(1.0, len(support_values) / 8),
        color_role / 9,
        component.size / max(height * width, 1),
        component.height / max(height, 1),
        component.width / max(width, 1),
        component.size / max(component.height * component.width, 1),
        component.centroid_row / max(height - 1, 1),
        component.centroid_column / max(width - 1, 1),
        float(component.border),
        min(1.0, len(components) / 32),
        component.size / max(sum(sizes) / len(sizes), 1),
        *shape,
        *rank,
    ]


def task_records(task: Mapping, task_id: str, family: str) -> SpatialRecords:
    demonstrations = task["train"]
    feature_rows: list[list[float]] = []
    labels: list[bool] = []
    positions: list[int] = []
    sizes: list[int] = []
    task_ids: list[str] = []
    families: list[str] = []
    query_indices: list[int] = []
    component_indices: list[int] = []
    for query_index, query in enumerate(demonstrations):
        colors = ordered_colors(demonstrations, query_index)
        color_to_role = {color: index for index, color in enumerate(colors)}
        support: dict[tuple[int, str, str], list[bool]] = defaultdict(list)
        for index, pair in enumerate(demonstrations):
            if index == query_index:
                continue
            components = connected_components(pair["input"])
            for component in components:
                signature = component_signature(component, components, color_to_role)
                support[signature].append(
                    component_selected(component, pair["input"], pair["output"])
                )
        query_components = connected_components(query["input"])
        height = len(query["input"])
        width = len(query["input"][0])
        for component_index, component in enumerate(query_components):
            signature = component_signature(
                component, query_components, color_to_role
            )
            support_values = support.get(signature, [])
            if not support_values or not all(
                value == support_values[0] for value in support_values
            ):
                continue
            feature_rows.append(
                component_features(
                    component,
                    query_components,
                    height=height,
                    width=width,
                    color_role=color_to_role[component.color],
                    support_values=support_values,
                )
            )
            labels.append(
                component_selected(component, query["input"], query["output"])
            )
            positions.append(position_role(component, height, width))
            sizes.append(component.size)
            task_ids.append(task_id)
            families.append(family)
            query_indices.append(query_index)
            component_indices.append(component_index)
    feature_size = 21
    return SpatialRecords(
        features=torch.tensor(feature_rows, dtype=torch.float32).reshape(-1, feature_size),
        selected_labels=torch.tensor(labels, dtype=torch.bool),
        source_position_roles=torch.tensor(positions, dtype=torch.long),
        target_position_roles=torch.tensor(positions, dtype=torch.long),
        component_sizes=torch.tensor(sizes, dtype=torch.long),
        task_ids=task_ids,
        families=families,
        query_indices=torch.tensor(query_indices, dtype=torch.long),
        component_indices=torch.tensor(component_indices, dtype=torch.long),
    )


def family_signature(task: Mapping) -> str:
    all_components: list[Component] = []
    selected = 0
    component_counts: list[int] = []
    for pair in task["train"]:
        components = connected_components(pair["input"])
        component_counts.append(len(components))
        all_components.extend(components)
        selected += sum(
            component_selected(component, pair["input"], pair["output"])
            for component in components
        )
    density = selected / max(len(all_components), 1)
    density_name = "rare" if density <= 0.25 else "mixed" if density <= 0.75 else "broad"
    mean_count = sum(component_counts) / max(len(component_counts), 1)
    count_name = "fewcomp" if mean_count <= 4 else "manycomp"
    shape_name = "lowshape" if len({c.shape for c in all_components}) <= 2 else "highshape"
    sizes = [component.size for component in all_components]
    size_name = "uniform" if min(sizes, default=0) == max(sizes, default=0) else "varied"
    return "|".join((density_name, count_name, shape_name, size_name))


def family_split(signature: str) -> str:
    digest = hashlib.sha256(f"{signature}|{SPLIT_SALT}".encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 3 == 1 else "train"


def eligible_tasks(
    tasks: Mapping[str, Mapping], excluded: set[str]
) -> list[SpatialEligibility]:
    result: list[SpatialEligibility] = []
    for task_id in sorted(tasks):
        task = tasks[task_id]
        if task_id in excluded or len(task.get("train", [])) < 2:
            continue
        if not all(
            len(pair["input"]) == len(pair["output"])
            and len(pair["input"][0]) == len(pair["output"][0])
            for pair in task["train"]
        ):
            continue
        family = family_signature(task)
        records = task_records(task, task_id, family)
        selected_records = int(records.selected_labels.sum())
        if (
            len(records) < 6
            or selected_records < 1
            or len(records) - selected_records < 1
        ):
            continue
        selected_cells = int(
            records.component_sizes[records.selected_labels].sum()
        )
        unselected_cells = int(
            records.component_sizes[~records.selected_labels].sum()
        )
        result.append(
            SpatialEligibility(
                task_id=task_id,
                family=family,
                split=family_split(family),
                demonstrations=len(task["train"]),
                records=len(records),
                selected_records=selected_records,
                selected_cells=selected_cells,
                unselected_cells=unselected_cells,
            )
        )
    return result


def build_spatial_records(
    tasks: Mapping[str, Mapping], eligibility: Sequence[SpatialEligibility], split: str
) -> SpatialRecords:
    chunks = [
        task_records(tasks[item.task_id], item.task_id, item.family)
        for item in eligibility
        if item.split == split
    ]
    if not chunks:
        raise ValueError(f"no spatial records for split {split}")
    return SpatialRecords(
        features=torch.cat([chunk.features for chunk in chunks]),
        selected_labels=torch.cat([chunk.selected_labels for chunk in chunks]),
        source_position_roles=torch.cat([chunk.source_position_roles for chunk in chunks]),
        target_position_roles=torch.cat([chunk.target_position_roles for chunk in chunks]),
        component_sizes=torch.cat([chunk.component_sizes for chunk in chunks]),
        task_ids=sum((chunk.task_ids for chunk in chunks), []),
        families=sum((chunk.families for chunk in chunks), []),
        query_indices=torch.cat([chunk.query_indices for chunk in chunks]),
        component_indices=torch.cat([chunk.component_indices for chunk in chunks]),
    )


def permute_tasks(tasks: Mapping[str, Mapping], permutation: Sequence[int]) -> dict[str, dict]:
    if sorted(permutation) != list(range(10)):
        raise ValueError("permutation must contain ARC colors 0 through 9")
    return {
        task_id: {
            **task,
            "train": [
                {
                    **pair,
                    "input": [[permutation[int(v)] for v in row] for row in pair["input"]],
                    "output": [[permutation[int(v)] for v in row] for row in pair["output"]],
                }
                for pair in task["train"]
            ],
        }
        for task_id, task in tasks.items()
    }


def record_keys(records: SpatialRecords) -> list[tuple[str, int, int]]:
    return list(
        zip(
            records.task_ids,
            records.query_indices.tolist(),
            records.component_indices.tolist(),
        )
    )
