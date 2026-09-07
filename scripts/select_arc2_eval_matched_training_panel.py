#!/usr/bin/env python3
"""Freeze a task-disjoint ARC-2 training panel matched to eval visible sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visible_cells(task: dict[str, Any]) -> int:
    total = 0
    for example in task.get("train", []):
        total += sum(len(row) for row in example["input"])
        total += sum(len(row) for row in example["output"])
    for example in task.get("test", []):
        total += sum(len(row) for row in example["input"])
    return total


def collect_task_ids(value: Any, key: str = "") -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key in {"task_id", "taskId"} and isinstance(child, str):
                found.add(child)
            elif child_key.endswith("_ids") and isinstance(child, list):
                found.update(item for item in child if isinstance(item, str))
            found.update(collect_task_ids(child, child_key))
    elif isinstance(value, list):
        if key.endswith("_ids"):
            found.update(item for item in value if isinstance(item, str))
        for child in value:
            found.update(collect_task_ids(child, key))
    return found


def quantile_nearest(sorted_values: list[int], fraction: float) -> int:
    index = round(fraction * (len(sorted_values) - 1))
    return sorted_values[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-challenges", type=Path, required=True)
    parser.add_argument("--evaluation-challenges", type=Path, required=True)
    parser.add_argument("--exclude-json", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", default="20260906-evalmatched-v1")
    args = parser.parse_args()

    training = json.loads(args.training_challenges.read_text())
    evaluation = json.loads(args.evaluation_challenges.read_text())
    excluded: set[str] = set()
    exclusion_receipts = []
    for path in args.exclude_json:
        payload = json.loads(path.read_text())
        ids = collect_task_ids(payload)
        excluded.update(ids)
        exclusion_receipts.append({
            "path": str(path), "sha256": sha256(path), "task_id_count": len(ids)
        })

    eligible = {task_id: task for task_id, task in training.items() if task_id not in excluded}
    eval_sizes = sorted(visible_cells(task) for task in evaluation.values())
    chosen: list[dict[str, Any]] = []
    remaining = set(eligible)
    for index in range(args.count):
        fraction = (index + 0.5) / args.count
        target = quantile_nearest(eval_sizes, fraction)
        task_id = min(
            remaining,
            key=lambda item: (
                abs(visible_cells(eligible[item]) - target),
                hashlib.sha256(f"{args.seed}:{index}:{item}".encode()).hexdigest(),
            ),
        )
        remaining.remove(task_id)
        chosen.append({
            "task_id": task_id,
            "visible_cells": visible_cells(eligible[task_id]),
            "target_eval_visible_cells": target,
            "quantile_fraction": fraction,
        })

    selected_ids = [entry["task_id"] for entry in chosen]
    assert not (set(selected_ids) & excluded)
    assert not (set(selected_ids) & set(evaluation))

    prompt_only = {}
    for task_id in selected_ids:
        task = json.loads(json.dumps(training[task_id]))
        for query in task.get("test", []):
            query.pop("output", None)
        prompt_only[task_id] = task

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "challenges.json").write_text(
        json.dumps(prompt_only, indent=2, sort_keys=True) + "\n"
    )
    manifest = {
        "schema": "arc2-eval-size-matched-training-panel-v1",
        "development_ids": selected_ids,
        "confirmation_ids": [],
        "query_labels_in_bundle": False,
        "training_source_sha256": sha256(args.training_challenges),
        "evaluation_source_sha256": sha256(args.evaluation_challenges),
        "selection_seed": args.seed,
        "selection_metric": "visible cells in all demonstrations plus test inputs",
        "exclusion_task_id_count": len(excluded),
    }
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    receipt = {
        **manifest,
        "selected": chosen,
        "exclusion_inputs": exclusion_receipts,
        "training_task_count": len(training),
        "evaluation_task_count": len(evaluation),
        "eligible_training_task_count": len(eligible),
        "selected_evaluation_id_overlap": sorted(set(selected_ids) & set(evaluation)),
        "selected_exclusion_overlap": sorted(set(selected_ids) & excluded),
    }
    (args.output_dir / "SELECTION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
