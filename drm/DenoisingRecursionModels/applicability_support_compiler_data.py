"""Support-only applicability-first component compiler for fresh ARC tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from support_spatial_data import (
    Component,
    component_selected,
    component_size_rank,
    connected_components,
    family_signature,
)


PARTITION_SALT = "applicability-compiler-v1-1"
PARTITIONS = ("development", "coverage", "scalar_train", "terminal_validation")
COLOR_PERMUTATION = (0, 4, 7, 2, 9, 1, 8, 3, 6, 5)
RULE_LEVELS = (
    "global",
    "color_role",
    "shape_orbit",
    "size_rank",
    "color_role+shape_orbit",
    "color_role+size_rank",
    "shape_orbit+size_rank",
    "color_role+shape_orbit+size_rank",
)


@dataclass(frozen=True)
class ApplicabilityEligibility:
    task_id: str
    family: str
    partition: str
    demonstrations: int
    queries: int
    components: int


@dataclass(frozen=True)
class ComponentDecision:
    component_index: int
    selected: bool | None
    rule_level: str | None
    evidence_components: int
    evidence_demonstrations: int
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class QueryCompilation:
    task_id: str
    family: str
    partition: str
    query_kind: str
    query_index: int
    height: int
    width: int
    decisions: tuple[ComponentDecision, ...]
    mask: tuple[tuple[int, ...], ...]

    def serializable(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "partition": self.partition,
            "query_kind": self.query_kind,
            "query_index": self.query_index,
            "height": self.height,
            "width": self.width,
            "decisions": [asdict(value) for value in self.decisions],
            "mask": self.mask,
        }


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def locked_task_ids(
    role_manifest: Path,
    spatial_manifest: Path,
    compiler_manifest: Path,
) -> set[str]:
    role = _read(role_manifest)
    spatial = _read(spatial_manifest)
    compiler = _read(compiler_manifest)
    result = set(role["excluded_task_ids"])
    result.update(item["task_id"] for item in role["eligible_tasks"])
    result.update(item["task_id"] for item in spatial["eligible_tasks"])
    result.update(item["task_id"] for item in compiler["eligible_tasks"])
    return result


def family_partition(family: str) -> str:
    digest = hashlib.sha256(f"{family}|{PARTITION_SALT}".encode("utf-8")).hexdigest()
    return PARTITIONS[int(digest, 16) % 4]


def eligible_tasks(
    tasks: Mapping[str, Mapping], excluded: set[str]
) -> list[ApplicabilityEligibility]:
    result: list[ApplicabilityEligibility] = []
    for task_id in sorted(tasks):
        task = tasks[task_id]
        demonstrations = task.get("train", [])
        queries = task.get("test", [])
        if task_id in excluded or len(demonstrations) < 3 or not queries:
            continue
        if not all(
            pair.get("input")
            and pair.get("output")
            and len(pair["input"]) == len(pair["output"])
            and len(pair["input"][0]) == len(pair["output"][0])
            for pair in demonstrations
        ):
            continue
        if not all(query.get("input") for query in queries):
            continue
        component_count = sum(
            len(connected_components(pair["input"])) for pair in demonstrations
        )
        if component_count < 2:
            continue
        family = family_signature(task)
        result.append(
            ApplicabilityEligibility(
                task_id=task_id,
                family=family,
                partition=family_partition(family),
                demonstrations=len(demonstrations),
                queries=len(queries),
                components=component_count,
            )
        )
    return result


def _ordered_colors(
    support_pairs: Sequence[Mapping], query_grid: Sequence[Sequence[int]]
) -> list[int]:
    sequence: list[int] = []
    for pair in support_pairs:
        sequence.extend(int(value) for row in pair["input"] for value in row)
        sequence.extend(int(value) for row in pair["output"] for value in row)
    sequence.extend(int(value) for row in query_grid for value in row)
    result: list[int] = []
    for value in sequence:
        if value not in result:
            result.append(value)
    return result


def shape_orbit(component: Component) -> str:
    if component.shape in {"hline", "vline"}:
        return "line"
    return component.shape


def _attributes(
    component: Component,
    components: Sequence[Component],
    color_to_role: Mapping[int, int],
) -> tuple[int, str, str]:
    return (
        int(color_to_role[component.color]),
        shape_orbit(component),
        component_size_rank(component, components),
    )


def _rule_key(level: str, attributes: tuple[int, str, str]) -> tuple[Any, ...]:
    role, shape, rank = attributes
    if level == "global":
        return ()
    if level == "color_role":
        return (role,)
    if level == "shape_orbit":
        return (shape,)
    if level == "size_rank":
        return (rank,)
    if level == "color_role+shape_orbit":
        return (role, shape)
    if level == "color_role+size_rank":
        return (role, rank)
    if level == "shape_orbit+size_rank":
        return (shape, rank)
    if level == "color_role+shape_orbit+size_rank":
        return (role, shape, rank)
    raise ValueError(f"unknown rule level: {level}")


def compile_query(
    *,
    task_id: str,
    family: str,
    partition: str,
    support_pairs: Sequence[Mapping],
    query_grid: Sequence[Sequence[int]],
    query_kind: str,
    query_index: int,
) -> QueryCompilation:
    colors = _ordered_colors(support_pairs, query_grid)
    color_to_role = {color: index for index, color in enumerate(colors)}
    evidence: dict[str, dict[tuple[Any, ...], list[tuple[int, bool]]]] = {
        level: {} for level in RULE_LEVELS
    }
    for support_index, pair in enumerate(support_pairs):
        components = connected_components(pair["input"])
        for component in components:
            attributes = _attributes(component, components, color_to_role)
            label = component_selected(component, pair["input"], pair["output"])
            for level in RULE_LEVELS:
                key = _rule_key(level, attributes)
                evidence[level].setdefault(key, []).append((support_index, label))
    query_components = connected_components(query_grid)
    decisions: list[ComponentDecision] = []
    height = len(query_grid)
    width = len(query_grid[0]) if height else 0
    mask = [[0 for _ in range(width)] for _ in range(height)]
    for component_index, component in enumerate(query_components):
        attributes = _attributes(component, query_components, color_to_role)
        selected: bool | None = None
        chosen_level: str | None = None
        evidence_components = evidence_demonstrations = 0
        for level in RULE_LEVELS:
            values = evidence[level].get(_rule_key(level, attributes), [])
            demonstrations = {item[0] for item in values}
            labels = {item[1] for item in values}
            if len(demonstrations) >= 2 and len(labels) == 1:
                selected = next(iter(labels))
                chosen_level = level
                evidence_components = len(values)
                evidence_demonstrations = len(demonstrations)
                break
        if selected:
            for row, column in component.cells:
                mask[row][column] = 1
        decisions.append(
            ComponentDecision(
                component_index=component_index,
                selected=selected,
                rule_level=chosen_level,
                evidence_components=evidence_components,
                evidence_demonstrations=evidence_demonstrations,
                cells=component.cells,
            )
        )
    return QueryCompilation(
        task_id=task_id,
        family=family,
        partition=partition,
        query_kind=query_kind,
        query_index=query_index,
        height=height,
        width=width,
        decisions=tuple(decisions),
        mask=tuple(tuple(row) for row in mask),
    )


def compile_leave_one_out(
    task: Mapping,
    item: ApplicabilityEligibility,
) -> list[tuple[QueryCompilation, tuple[bool, ...], tuple[int, ...]]]:
    result = []
    demonstrations = task["train"]
    for query_index, query in enumerate(demonstrations):
        support_pairs = [pair for index, pair in enumerate(demonstrations) if index != query_index]
        compilation = compile_query(
            task_id=item.task_id,
            family=item.family,
            partition=item.partition,
            support_pairs=support_pairs,
            query_grid=query["input"],
            query_kind="demonstration",
            query_index=query_index,
        )
        components = connected_components(query["input"])
        actual = tuple(
            component_selected(component, query["input"], query["output"])
            for component in components
        )
        sizes = tuple(component.size for component in components)
        result.append((compilation, actual, sizes))
    return result


def compile_test_queries(
    task: Mapping,
    item: ApplicabilityEligibility,
) -> list[QueryCompilation]:
    return [
        compile_query(
            task_id=item.task_id,
            family=item.family,
            partition=item.partition,
            support_pairs=task["train"],
            query_grid=query["input"],
            query_kind="test",
            query_index=query_index,
        )
        for query_index, query in enumerate(task["test"])
    ]


def component_metrics(
    records: Sequence[tuple[QueryCompilation, tuple[bool, ...], tuple[int, ...]]]
) -> dict[str, float | int | None]:
    predicted: list[bool] = []
    actual: list[bool] = []
    sizes: list[int] = []
    abstained = 0
    for compilation, labels, component_sizes in records:
        for decision, label, size in zip(compilation.decisions, labels, component_sizes, strict=True):
            predicted.append(bool(decision.selected) if decision.selected is not None else False)
            actual.append(bool(label))
            sizes.append(int(size))
            abstained += int(decision.selected is None)
    pred = np.asarray(predicted, dtype=np.bool_)
    truth = np.asarray(actual, dtype=np.bool_)
    weights = np.asarray(sizes, dtype=np.int64)
    tp = int((pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    union = pred | truth
    intersection_cells = int(weights[pred & truth].sum())
    union_cells = int(weights[union].sum())
    return {
        "records": len(predicted),
        "selected_records": int(truth.sum()),
        "unselected_records": int((~truth).sum()),
        "predicted_selected": int(pred.sum()),
        "predicted_unselected": int((~pred).sum()) - abstained,
        "abstained": abstained,
        "balanced_accuracy": (tpr + tnr) / 2,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "cell_mask_iou": intersection_cells / max(union_cells, 1),
    }


def query_coverage(compilations: Sequence[QueryCompilation]) -> dict[str, Any]:
    tasks = {item.task_id for item in compilations}
    positive_tasks = {
        item.task_id for item in compilations if any(decision.selected is True for decision in item.decisions)
    }
    positive_families = {
        item.family for item in compilations if any(decision.selected is True for decision in item.decisions)
    }
    selected_components = sum(
        decision.selected is True for item in compilations for decision in item.decisions
    )
    unselected_components = sum(
        decision.selected is False for item in compilations for decision in item.decisions
    )
    abstained_components = sum(
        decision.selected is None for item in compilations for decision in item.decisions
    )
    selected_cells = sum(sum(row) for item in compilations for row in item.mask)
    color_cells = sum(item.height * item.width for item in compilations)
    return {
        "tasks": len(tasks),
        "positive_tasks": len(positive_tasks),
        "positive_task_fraction": len(positive_tasks) / max(len(tasks), 1),
        "positive_task_ids": sorted(positive_tasks),
        "positive_families": sorted(positive_families),
        "selected_components": selected_components,
        "unselected_components": unselected_components,
        "abstained_components": abstained_components,
        "selected_cells": selected_cells,
        "color_cells": color_cells,
        "selected_cell_density": selected_cells / max(color_cells, 1),
    }


def transform_grid(grid: Sequence[Sequence[int]], transform_id: int) -> list[list[int]]:
    if not 0 <= transform_id < 8:
        raise ValueError("D4 transform id must be in [0, 7]")
    array = np.asarray(grid, dtype=np.int64)
    if transform_id >= 4:
        array = np.fliplr(array)
    array = np.rot90(array, k=transform_id % 4)
    return array.copy().tolist()


def transform_task(task: Mapping, transform_id: int) -> dict:
    return {
        **task,
        "train": [
            {
                **pair,
                "input": transform_grid(pair["input"], transform_id),
                "output": transform_grid(pair["output"], transform_id),
            }
            for pair in task["train"]
        ],
        "test": [
            {**query, "input": transform_grid(query["input"], transform_id)}
            for query in task["test"]
        ],
    }


def permute_task(task: Mapping, permutation: Sequence[int] = COLOR_PERMUTATION) -> dict:
    if sorted(permutation) != list(range(10)) or int(permutation[0]) != 0:
        raise ValueError("color permutation must fix background zero")
    return {
        **task,
        "train": [
            {
                **pair,
                "input": [[int(permutation[value]) for value in row] for row in pair["input"]],
                "output": [[int(permutation[value]) for value in row] for row in pair["output"]],
            }
            for pair in task["train"]
        ],
        "test": [
            {
                **query,
                "input": [[int(permutation[value]) for value in row] for row in query["input"]],
            }
            for query in task["test"]
        ],
    }


def compilation_digest(compilations: Sequence[QueryCompilation]) -> str:
    payload = [item.serializable() for item in compilations]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
