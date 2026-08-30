"""Support-only, color-equivariant role labels from ARC demonstrations."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import torch


NUM_ROLES = 8
PERMUTATION = (3, 7, 1, 9, 0, 6, 4, 8, 5, 2)
PRIOR_COHORTS = (
    "arc1_smallest20_aug4",
    "arc1_smallest20b_aug4",
    "arc1_smallest20c_aug4",
    "arc1_easy_disjoint20_aug4",
)


@dataclass(frozen=True)
class TaskEligibility:
    task_id: str
    family: str
    split: str
    demonstrations: int
    active_colors: int
    observed_cells: int
    change_labels: int
    correspondence_labels: int


@dataclass
class RoleRecords:
    candidate_features: torch.Tensor
    change_features: torch.Tensor
    active_roles: torch.Tensor
    change_labels: torch.Tensor
    change_mask: torch.Tensor
    target_roles: torch.Tensor
    target_colors: torch.Tensor
    correspondence_mask: torch.Tensor
    role_colors: torch.Tensor
    task_ids: list[str]
    families: list[str]
    query_indices: torch.Tensor
    cell_indices: torch.Tensor

    def __len__(self) -> int:
        return int(self.candidate_features.shape[0])

    def subset(self, indices: torch.Tensor) -> "RoleRecords":
        selected = indices.tolist()
        return RoleRecords(
            candidate_features=self.candidate_features[indices],
            change_features=self.change_features[indices],
            active_roles=self.active_roles[indices],
            change_labels=self.change_labels[indices],
            change_mask=self.change_mask[indices],
            target_roles=self.target_roles[indices],
            target_colors=self.target_colors[indices],
            correspondence_mask=self.correspondence_mask[indices],
            role_colors=self.role_colors[indices],
            task_ids=[self.task_ids[index] for index in selected],
            families=[self.families[index] for index in selected],
            query_indices=self.query_indices[indices],
            cell_indices=self.cell_indices[indices],
        )


def load_arc_tasks(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ARC challenge file must contain a task dictionary")
    return payload


def excluded_task_ids(model_root: Path) -> set[str]:
    excluded: set[str] = set()
    for cohort in PRIOR_COHORTS:
        path = model_root / "data" / cohort / "identifiers.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing exclusion manifest: {path}")
        for identifier in json.loads(path.read_text(encoding="utf-8")):
            match = re.search(r"::([0-9a-f]{8})(?:\||$)", identifier)
            if match:
                excluded.add(match.group(1))
    return excluded


def _same_dimensions(pair: Mapping[str, Sequence[Sequence[int]]]) -> bool:
    input_grid, output_grid = pair["input"], pair["output"]
    return len(input_grid) == len(output_grid) and all(
        len(input_row) == len(output_row)
        for input_row, output_row in zip(input_grid, output_grid)
    )


def _changed_components(pair: Mapping[str, Sequence[Sequence[int]]]) -> int:
    input_grid, output_grid = pair["input"], pair["output"]
    height = len(input_grid)
    width = len(input_grid[0]) if height else 0
    changed = {
        (row, column)
        for row in range(height)
        for column in range(width)
        if input_grid[row][column] != output_grid[row][column]
    }
    components = 0
    while changed:
        components += 1
        queue = deque((changed.pop(),))
        while queue:
            row, column = queue.popleft()
            for delta_row, delta_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (row + delta_row, column + delta_column)
                if neighbor in changed:
                    changed.remove(neighbor)
                    queue.append(neighbor)
    return components


def family_signature(task: Mapping[str, Sequence[Mapping]]) -> str:
    demonstrations = task["train"]
    changed = 0
    total = 0
    component_total = 0
    colors: set[int] = set()
    for pair in demonstrations:
        component_total += _changed_components(pair)
        for side in ("input", "output"):
            colors.update(value for row in pair[side] for value in row)
        for input_row, output_row in zip(pair["input"], pair["output"]):
            for source, target in zip(input_row, output_row):
                total += 1
                changed += int(source != target)
    density = changed / max(total, 1)
    density_name = "sparse" if density <= 0.10 else "medium" if density <= 0.50 else "dense"
    mean_components = component_total / len(demonstrations)
    component_name = (
        "onecomp"
        if mean_components <= 1
        else "fewcomp"
        if mean_components <= 4
        else "manycomp"
    )
    color_name = "fewcolor" if len(colors) <= 3 else "midcolor" if len(colors) <= 5 else "manycolor"
    return "|".join((density_name, component_name, color_name))


def family_split(signature: str) -> str:
    value = int(hashlib.sha256((signature + "|support-role-v1").encode()).hexdigest(), 16)
    return "validation" if value % 4 == 1 else "train"


def _context_statistics(
    demonstrations: Sequence[Mapping], query_index: int, color_to_role: Mapping[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    transitions = torch.zeros((NUM_ROLES, NUM_ROLES), dtype=torch.float32)
    input_counts = torch.zeros(NUM_ROLES, dtype=torch.float32)
    output_counts = torch.zeros(NUM_ROLES, dtype=torch.float32)
    total = 0
    changed = 0
    for index, pair in enumerate(demonstrations):
        if index == query_index:
            continue
        for input_row, output_row in zip(pair["input"], pair["output"]):
            for source, target in zip(input_row, output_row):
                source_role = color_to_role[source]
                target_role = color_to_role[target]
                transitions[source_role, target_role] += 1
                input_counts[source_role] += 1
                output_counts[target_role] += 1
                total += 1
                changed += int(source != target)
    return transitions, input_counts, output_counts, total, changed


def _ordered_colors(demonstrations: Sequence[Mapping], query_index: int) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    context_indices = [
        index for index in range(len(demonstrations)) if index != query_index
    ]
    sources: list[Iterable[Iterable[int]]] = []
    sources.extend(demonstrations[index]["input"] for index in context_indices)
    sources.extend(demonstrations[index]["output"] for index in context_indices)
    sources.append(demonstrations[query_index]["input"])
    for grid in sources:
        for row in grid:
            for color in row:
                if color not in seen:
                    seen.add(color)
                    ordered.append(color)
    return ordered


def _component_fractions(grid: Sequence[Sequence[int]]) -> dict[tuple[int, int], float]:
    height = len(grid)
    width = len(grid[0])
    unseen = {(row, column) for row in range(height) for column in range(width)}
    result: dict[tuple[int, int], float] = {}
    while unseen:
        start = unseen.pop()
        color = grid[start[0]][start[1]]
        component = [start]
        queue = deque((start,))
        while queue:
            row, column = queue.popleft()
            for delta_row, delta_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (row + delta_row, column + delta_column)
                if (
                    neighbor in unseen
                    and grid[neighbor[0]][neighbor[1]] == color
                ):
                    unseen.remove(neighbor)
                    component.append(neighbor)
                    queue.append(neighbor)
        fraction = len(component) / (height * width)
        result.update({cell: fraction for cell in component})
    return result


def _task_label_counts(task: Mapping[str, Sequence[Mapping]]) -> tuple[int, int, int]:
    observed = 0
    change_labels = 0
    correspondence_labels = 0
    demonstrations = task["train"]
    for query_index, query in enumerate(demonstrations):
        colors = _ordered_colors(demonstrations, query_index)
        if len(colors) > NUM_ROLES:
            continue
        color_to_role = {color: index for index, color in enumerate(colors)}
        transitions, _, _, _, _ = _context_statistics(
            demonstrations, query_index, color_to_role
        )
        for row in query["input"]:
            for source in row:
                source_role = color_to_role[source]
                counts = transitions[source_role]
                nonzero = counts > 0
                if bool(nonzero.any()):
                    observed += 1
                    changed_status = {
                        role != source_role
                        for role in nonzero.nonzero(as_tuple=False).flatten().tolist()
                    }
                    change_labels += int(len(changed_status) == 1)
                    correspondence_labels += int(int(nonzero.sum()) == 1)
    return observed, change_labels, correspondence_labels


def eligible_tasks(
    tasks: Mapping[str, Mapping], excluded: set[str]
) -> list[TaskEligibility]:
    eligible: list[TaskEligibility] = []
    for task_id in sorted(tasks):
        task = tasks[task_id]
        demonstrations = task.get("train", [])
        if task_id in excluded or len(demonstrations) < 2:
            continue
        if not all(_same_dimensions(pair) for pair in demonstrations):
            continue
        colors = {
            value
            for pair in demonstrations
            for side in ("input", "output")
            for row in pair[side]
            for value in row
        }
        if len(colors) > NUM_ROLES:
            continue
        observed, change_labels, correspondence_labels = _task_label_counts(task)
        if observed < 64 or change_labels < 32 or correspondence_labels < 16:
            continue
        family = family_signature(task)
        eligible.append(
            TaskEligibility(
                task_id=task_id,
                family=family,
                split=family_split(family),
                demonstrations=len(demonstrations),
                active_colors=len(colors),
                observed_cells=observed,
                change_labels=change_labels,
                correspondence_labels=correspondence_labels,
            )
        )
    return eligible


def build_role_records(
    tasks: Mapping[str, Mapping], eligibility: Sequence[TaskEligibility], split: str
) -> RoleRecords:
    candidate_features: list[torch.Tensor] = []
    change_features: list[torch.Tensor] = []
    active_roles: list[torch.Tensor] = []
    change_labels: list[bool] = []
    change_mask: list[bool] = []
    target_roles: list[int] = []
    target_colors: list[int] = []
    correspondence_mask: list[bool] = []
    role_colors: list[torch.Tensor] = []
    task_ids: list[str] = []
    families: list[str] = []
    query_indices: list[int] = []
    cell_indices: list[int] = []

    for item in eligibility:
        if item.split != split:
            continue
        demonstrations = tasks[item.task_id]["train"]
        for query_index, query in enumerate(demonstrations):
            colors = _ordered_colors(demonstrations, query_index)
            color_to_role = {color: index for index, color in enumerate(colors)}
            transitions, input_counts, output_counts, context_total, context_changed = (
                _context_statistics(demonstrations, query_index, color_to_role)
            )
            active = torch.zeros(NUM_ROLES, dtype=torch.bool)
            active[: len(colors)] = True
            padded_colors = torch.full((NUM_ROLES,), -1, dtype=torch.long)
            padded_colors[: len(colors)] = torch.tensor(colors, dtype=torch.long)
            component_fraction = _component_fractions(query["input"])
            height = len(query["input"])
            width = len(query["input"][0])
            for row in range(height):
                for column in range(width):
                    source_color = query["input"][row][column]
                    target_color = query["output"][row][column]
                    source_role = color_to_role[source_color]
                    source_transitions = transitions[source_role]
                    source_total = float(source_transitions.sum())
                    if source_total <= 0:
                        continue
                    nonzero_roles = (
                        (source_transitions > 0).nonzero(as_tuple=False).flatten().tolist()
                    )
                    statuses = {role != source_role for role in nonzero_roles}
                    has_change_label = len(statuses) == 1
                    has_correspondence = len(nonzero_roles) == 1
                    if not has_change_label and not has_correspondence:
                        continue

                    source_change_rate = 1.0 - float(
                        source_transitions[source_role] / source_total
                    )
                    candidate = torch.zeros((NUM_ROLES, 10), dtype=torch.float32)
                    log_denom = torch.log1p(torch.tensor(float(max(context_total, 1))))
                    input_total = float(input_counts.sum())
                    output_total = float(output_counts.sum())
                    deterministic_role = nonzero_roles[0] if has_correspondence else -1
                    for role in range(NUM_ROLES):
                        count = source_transitions[role]
                        input_frequency = float(input_counts[role] / max(input_total, 1.0))
                        output_frequency = float(output_counts[role] / max(output_total, 1.0))
                        candidate[role] = torch.tensor(
                            (
                                float(torch.log1p(count) / log_denom),
                                float(count / source_total),
                                float(role == source_role),
                                input_frequency,
                                output_frequency,
                                output_frequency - input_frequency,
                                float(input_counts[source_role] / max(input_total, 1.0)),
                                source_change_rate,
                                float(role == deterministic_role),
                                float(active[role]),
                            )
                        )

                    same_neighbors = 0
                    neighbor_count = 0
                    for delta_row, delta_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        neighbor_row = row + delta_row
                        neighbor_column = column + delta_column
                        if 0 <= neighbor_row < height and 0 <= neighbor_column < width:
                            neighbor_count += 1
                            same_neighbors += int(
                                query["input"][neighbor_row][neighbor_column]
                                == source_color
                            )
                    geometry = torch.tensor(
                        (
                            source_change_rate,
                            float(
                                torch.log1p(torch.tensor(source_total)) / log_denom
                            ),
                            float(input_counts[source_role] / max(input_total, 1.0)),
                            same_neighbors / max(neighbor_count, 1),
                            component_fraction[(row, column)],
                            float(row in (0, height - 1) or column in (0, width - 1)),
                            row / max(height - 1, 1),
                            column / max(width - 1, 1),
                            context_changed / max(context_total, 1),
                        ),
                        dtype=torch.float32,
                    )
                    target_role = color_to_role.get(target_color, -1)
                    candidate_features.append(candidate)
                    change_features.append(geometry)
                    active_roles.append(active)
                    change_labels.append(source_color != target_color)
                    change_mask.append(has_change_label)
                    target_roles.append(target_role)
                    target_colors.append(target_color)
                    correspondence_mask.append(has_correspondence)
                    role_colors.append(padded_colors)
                    task_ids.append(item.task_id)
                    families.append(item.family)
                    query_indices.append(query_index)
                    cell_indices.append(row * width + column)

    if not candidate_features:
        raise ValueError(f"no role records for split {split}")
    return RoleRecords(
        candidate_features=torch.stack(candidate_features),
        change_features=torch.stack(change_features),
        active_roles=torch.stack(active_roles),
        change_labels=torch.tensor(change_labels, dtype=torch.float32),
        change_mask=torch.tensor(change_mask, dtype=torch.bool),
        target_roles=torch.tensor(target_roles, dtype=torch.long),
        target_colors=torch.tensor(target_colors, dtype=torch.long),
        correspondence_mask=torch.tensor(correspondence_mask, dtype=torch.bool),
        role_colors=torch.stack(role_colors),
        task_ids=task_ids,
        families=families,
        query_indices=torch.tensor(query_indices, dtype=torch.long),
        cell_indices=torch.tensor(cell_indices, dtype=torch.long),
    )


def permute_tasks(tasks: Mapping[str, Mapping]) -> dict[str, dict]:
    def grid(values: Sequence[Sequence[int]]) -> list[list[int]]:
        return [[PERMUTATION[value] for value in row] for row in values]

    def pair(values: Mapping[str, Sequence[Sequence[int]]]) -> dict:
        result = {"input": grid(values["input"])}
        if "output" in values:
            result["output"] = grid(values["output"])
        return result

    result: dict[str, dict] = {}
    for task_id, task in tasks.items():
        result[task_id] = {
            key: [pair(values) for values in task.get(key, [])]
            for key in ("train", "test")
        }
    return result


def record_keys(records: RoleRecords) -> list[tuple[str, int, int]]:
    return list(
        zip(
            records.task_ids,
            records.query_indices.tolist(),
            records.cell_indices.tolist(),
        )
    )
