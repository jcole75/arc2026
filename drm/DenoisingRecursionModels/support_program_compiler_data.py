"""Fresh-cohort data for the deterministic support-program compiler."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import torch

from support_spatial_data import (
    SpatialRecords,
    build_spatial_records,
    component_selected,
    component_signature,
    connected_components,
    family_signature,
    load_arc_tasks,
    ordered_colors,
    task_records,
)


SPLIT_SALT = "support-compiler-v1-4"


@dataclass(frozen=True)
class CompilerEligibility:
    task_id: str
    family: str
    split: str
    demonstrations: int
    component_records: int
    selected_records: int
    unselected_records: int
    color_cells: int


@dataclass
class ColorCorrespondenceRecords:
    predicted_roles: torch.Tensor
    actual_roles: torch.Tensor
    task_ids: list[str]
    families: list[str]

    def __len__(self) -> int:
        return int(self.predicted_roles.shape[0])


def locked_task_ids(role_manifest: Path, spatial_manifest: Path) -> set[str]:
    role = json.loads(role_manifest.read_text(encoding="utf-8"))
    spatial = json.loads(spatial_manifest.read_text(encoding="utf-8"))
    result = set(role["excluded_task_ids"])
    result.update(record["task_id"] for record in role["eligible_tasks"])
    result.update(record["task_id"] for record in spatial["eligible_tasks"])
    return result


def family_split(signature: str) -> str:
    digest = hashlib.sha256(f"{signature}|{SPLIT_SALT}".encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 4 == 1 else "train"


def task_color_records(task: Mapping, task_id: str, family: str) -> ColorCorrespondenceRecords:
    predicted: list[int] = []
    actual: list[int] = []
    task_ids: list[str] = []
    families: list[str] = []
    demonstrations = task["train"]
    for query_index, query in enumerate(demonstrations):
        colors = ordered_colors(demonstrations, query_index)
        color_to_role = {int(color): index for index, color in enumerate(colors)}
        support_selection: dict[tuple[int, str, str], list[bool]] = {}
        transitions: dict[int, set[int]] = {}
        for index, pair in enumerate(demonstrations):
            if index == query_index:
                continue
            components = connected_components(pair["input"])
            for component in components:
                signature = component_signature(component, components, color_to_role)
                support_selection.setdefault(signature, []).append(
                    component_selected(component, pair["input"], pair["output"])
                )
            for row in range(len(pair["input"])):
                for column in range(len(pair["input"][0])):
                    transitions.setdefault(int(pair["input"][row][column]), set()).add(
                        int(pair["output"][row][column])
                    )
        query_components = connected_components(query["input"])
        for component in query_components:
            signature = component_signature(
                component, query_components, color_to_role
            )
            selection = support_selection.get(signature, [])
            if (
                not selection
                or not all(value == selection[0] for value in selection)
                or not selection[0]
            ):
                continue
            target_colors = transitions.get(component.color, set())
            if len(target_colors) != 1:
                continue
            target_color = next(iter(target_colors))
            target_role = color_to_role.get(target_color, -1)
            if not 0 <= target_role < 8:
                continue
            for row, column in component.cells:
                output_color = int(query["output"][row][column])
                predicted.append(target_role)
                actual.append(color_to_role.get(output_color, -1))
                task_ids.append(task_id)
                families.append(family)
    return ColorCorrespondenceRecords(
        predicted_roles=torch.tensor(predicted, dtype=torch.long),
        actual_roles=torch.tensor(actual, dtype=torch.long),
        task_ids=task_ids,
        families=families,
    )


def eligible_tasks(
    tasks: Mapping[str, Mapping], excluded: set[str]
) -> list[CompilerEligibility]:
    result: list[CompilerEligibility] = []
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
        components = task_records(task, task_id, family)
        if len(components) < 4:
            continue
        selected = int(components.selected_labels.sum())
        colors = task_color_records(task, task_id, family)
        result.append(
            CompilerEligibility(
                task_id=task_id,
                family=family,
                split=family_split(family),
                demonstrations=len(task["train"]),
                component_records=len(components),
                selected_records=selected,
                unselected_records=len(components) - selected,
                color_cells=len(colors),
            )
        )
    return result


def build_component_records(
    tasks: Mapping[str, Mapping],
    eligibility: Sequence[CompilerEligibility],
    split: str,
) -> SpatialRecords:
    # ``build_spatial_records`` only relies on task_id/family/split attributes.
    return build_spatial_records(tasks, eligibility, split)


def build_color_records(
    tasks: Mapping[str, Mapping],
    eligibility: Sequence[CompilerEligibility],
    split: str,
) -> ColorCorrespondenceRecords:
    chunks = [
        task_color_records(tasks[item.task_id], item.task_id, item.family)
        for item in eligibility
        if item.split == split
    ]
    return ColorCorrespondenceRecords(
        predicted_roles=torch.cat([chunk.predicted_roles for chunk in chunks]),
        actual_roles=torch.cat([chunk.actual_roles for chunk in chunks]),
        task_ids=sum((chunk.task_ids for chunk in chunks), []),
        families=sum((chunk.families for chunk in chunks), []),
    )


def permute_tasks(
    tasks: Mapping[str, Mapping], permutation: Sequence[int]
) -> dict[str, dict]:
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
