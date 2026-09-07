#!/usr/bin/env python3
"""Audit visible ARC task overlap with the balanced NVARC-v2 sample.

The audit intentionally reads only challenge demonstrations. Test outputs and
solution files are neither accepted nor opened. It reports exact pair reuse and
reuse modulo the eight D4 grid transforms plus a shared first-seen color
renaming. This is a leakage diagnostic, not a proof that two unrelated-looking
tasks come from different generator families.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import pyarrow.parquet as pq


SCHEMA = "llada-nvarc-v2-visible-family-overlap-audit-v1"


Grid = list[list[int]]


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def parse_text_grid(text: str) -> Grid:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines or any(not re.fullmatch(r"[0-9]+", line) for line in lines):
        raise ValueError("message is not a numeric grid")
    width = len(lines[0])
    if width <= 0 or any(len(line) != width for line in lines):
        raise ValueError("message grid is ragged")
    return [[int(value) for value in line] for line in lines]


def validate_grid(value: Any) -> Grid:
    if not isinstance(value, list) or not value or not all(isinstance(row, list) and row for row in value):
        raise ValueError("invalid grid")
    width = len(value[0])
    result: Grid = []
    for row in value:
        if len(row) != width or any(type(cell) is not int or not 0 <= cell <= 9 for cell in row):
            raise ValueError("invalid grid row")
        result.append(list(row))
    return result


def rotate(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1], strict=True)]


def reflect(grid: Grid) -> Grid:
    return [list(reversed(row)) for row in grid]


def d4_views(grid: Grid) -> list[Grid]:
    views: list[Grid] = []
    current = grid
    for _ in range(4):
        views.append(current)
        views.append(reflect(current))
        current = rotate(current)
    return views


def normalize_pair_colors(input_grid: Grid, output_grid: Grid) -> tuple[Grid, Grid]:
    mapping: dict[int, int] = {}

    def normalized(grid: Grid) -> Grid:
        result: Grid = []
        for row in grid:
            normalized_row = []
            for cell in row:
                if cell not in mapping:
                    mapping[cell] = len(mapping)
                normalized_row.append(mapping[cell])
            result.append(normalized_row)
        return result

    return normalized(input_grid), normalized(output_grid)


def pair_hash(input_grid: Grid, output_grid: Grid) -> str:
    return canonical_sha256({"input": input_grid, "output": output_grid})


def canonical_pair_hash(input_grid: Grid, output_grid: Grid) -> str:
    candidates = []
    for transformed_input, transformed_output in zip(d4_views(input_grid), d4_views(output_grid), strict=True):
        normalized_input, normalized_output = normalize_pair_colors(transformed_input, transformed_output)
        candidates.append(
            json.dumps(
                {"input": normalized_input, "output": normalized_output},
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    return hashlib.sha256(min(candidates).encode()).hexdigest()


def source_family(puzzle_name: str) -> str:
    return re.sub(r"-\d+(?:-\d+)?$", "", puzzle_name)


def corpus_pairs(messages: list[dict[str, Any]]) -> list[tuple[Grid, Grid]]:
    result: list[tuple[Grid, Grid]] = []
    index = 0
    while index + 1 < len(messages):
        left = messages[index]
        right = messages[index + 1]
        if left.get("role") == "user" and right.get("role") == "assistant":
            result.append(
                (
                    parse_text_grid(str(left.get("content") or "")),
                    parse_text_grid(str(right.get("content") or "")),
                )
            )
            index += 2
            continue
        raise ValueError(f"unexpected message roles at {index}: {left.get('role')}/{right.get('role')}")
    if index != len(messages) or not result:
        raise ValueError("incomplete or empty message-pair sequence")
    return result


def durable_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-start", type=int, required=True)
    parser.add_argument("--task-end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.task_start < 1 or args.task_end < args.task_start:
        raise ValueError("invalid one-based task range")
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    if not isinstance(challenges, dict):
        raise ValueError("challenges must be an object")
    challenge_items = list(challenges.items())
    selected = challenge_items[args.task_start - 1 : args.task_end]
    if len(selected) != args.task_end - args.task_start + 1:
        raise ValueError("requested challenge range is incomplete")

    for task_id, task in selected:
        for query in task.get("test") or []:
            if set(query) != {"input"}:
                raise RuntimeError(f"test-output field present for {task_id}")

    table = pq.read_table(args.dataset, columns=["puzzle_name", "messages"])
    exact_index: dict[str, set[tuple[str, str]]] = defaultdict(set)
    canonical_index: dict[str, set[tuple[str, str]]] = defaultdict(set)
    corpus_rows = 0
    corpus_pair_count = 0
    for row in table.to_pylist():
        puzzle_name = str(row["puzzle_name"])
        family = source_family(puzzle_name)
        pairs = corpus_pairs(row["messages"])
        corpus_rows += 1
        corpus_pair_count += len(pairs)
        for input_grid, output_grid in pairs:
            identity = (puzzle_name, family)
            exact_index[pair_hash(input_grid, output_grid)].add(identity)
            canonical_index[canonical_pair_hash(input_grid, output_grid)].add(identity)

    task_reports = []
    exact_tasks = 0
    canonical_tasks = 0
    for one_based_index, (task_id, task) in enumerate(selected, start=args.task_start):
        pair_reports = []
        task_exact = False
        task_canonical = False
        for pair_index, pair in enumerate(task.get("train") or []):
            input_grid = validate_grid(pair.get("input"))
            output_grid = validate_grid(pair.get("output"))
            exact_matches = sorted(exact_index.get(pair_hash(input_grid, output_grid), set()))
            canonical_matches = sorted(canonical_index.get(canonical_pair_hash(input_grid, output_grid), set()))
            task_exact = task_exact or bool(exact_matches)
            task_canonical = task_canonical or bool(canonical_matches)
            pair_reports.append(
                {
                    "pair_index": pair_index,
                    "exact_matches": [{"puzzle_name": name, "source_family": family} for name, family in exact_matches],
                    "d4_color_canonical_matches": [
                        {"puzzle_name": name, "source_family": family} for name, family in canonical_matches
                    ],
                }
            )
        exact_tasks += int(task_exact)
        canonical_tasks += int(task_canonical)
        task_reports.append(
            {
                "one_based_index": one_based_index,
                "task_id": task_id,
                "training_pairs": len(pair_reports),
                "has_exact_pair_overlap": task_exact,
                "has_d4_color_canonical_pair_overlap": task_canonical,
                "pairs": pair_reports,
            }
        )

    payload = {
        "schema_version": SCHEMA,
        "status": "PASS",
        "inputs": {
            "dataset": str(args.dataset),
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "challenges": str(args.challenges),
            "challenges_sha256": hashlib.sha256(args.challenges.read_bytes()).hexdigest(),
            "task_start": args.task_start,
            "task_end": args.task_end,
        },
        "label_safety": {
            "solution_file_accepted": False,
            "test_outputs_present": False,
            "only_training_demonstrations_compared": True,
        },
        "corpus": {"rows": corpus_rows, "demonstration_pairs": corpus_pair_count},
        "summary": {
            "tasks": len(task_reports),
            "tasks_with_exact_pair_overlap": exact_tasks,
            "tasks_with_d4_color_canonical_pair_overlap": canonical_tasks,
            "family_absence_proven": False,
            "interpretation": (
                "A positive match proves visible-pair reuse modulo the stated invariances. "
                "No match does not prove generator-family disjointness because challenge family metadata is absent."
            ),
        },
        "tasks": task_reports,
    }
    durable_json(args.output, payload)
    print(json.dumps(payload["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
