#!/usr/bin/env python3
"""Independently audit a completed Qwen3.8 OPSD dev8 screen."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any


LEGACY_STEPS = ("0", "1", "3", "10")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _audit_evaluation(value: Any, *, step: str) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
    if not isinstance(value, dict) or not isinstance(value.get("rows_detail"), list):
        raise ValueError(f"step {step} is missing rows_detail")
    rows = value["rows_detail"]
    keys: list[tuple[str, int, int]] = []
    task_hits: dict[str, list[bool]] = defaultdict(list)
    exact_rows = 0
    parsed_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError(f"step {step} contains a non-object row")
        key = (str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1)))
        if key in keys:
            raise ValueError(f"step {step} has duplicate query key {key}")
        keys.append(key)
        prediction = row.get("prediction")
        target = row.get("target")
        exact = prediction == target
        parsed = isinstance(prediction, list)
        if bool(row.get("exact")) != exact:
            raise ValueError(f"step {step} exact flag disagrees with prediction/target for {key}")
        exact_rows += int(exact)
        parsed_rows += int(parsed)
        task_hits[key[0]].append(exact)
    recomputed = {
        "tasks": len(task_hits),
        "rows": len(rows),
        "exact_rows": exact_rows,
        "parse_rows": parsed_rows,
        "exact_tasks": sum(all(hits) for hits in task_hits.values()),
        "elapsed_seconds": float(value.get("elapsed_seconds", 0.0)),
        "generated_tokens": int(value.get("generated_tokens", 0)),
        "capped_rows": sum(bool(row.get("hit_token_cap")) for row in rows),
    }
    for field in ("tasks", "rows", "exact_rows", "parse_rows", "exact_tasks", "capped_rows"):
        if int(value.get(field, -1)) != recomputed[field]:
            raise ValueError(
                f"step {step} {field} disagrees: stored={value.get(field)} recomputed={recomputed[field]}"
            )
    if recomputed["tasks"] != 8:
        raise ValueError(f"step {step} has {recomputed['tasks']} tasks instead of 8")
    return recomputed, keys


def audit(run: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0912
    if run.get("status") != "complete":
        raise ValueError("run is not complete")
    if run.get("query_labels_used_for_training") is not False:
        raise ValueError("run does not assert label-safe training")
    if protocol.get("query_labels_used_for_training") is not False:
        raise ValueError("protocol does not assert label-safe training")
    train_ids = [str(value) for value in run.get("train_task_ids", [])]
    dev_ids = [str(value) for value in run.get("dev_task_ids", [])]
    if len(dev_ids) != 8 or len(set(dev_ids)) != 8:
        raise ValueError("dev suite is not exactly eight unique tasks")
    if set(train_ids) & set(dev_ids):
        raise ValueError("train/dev task overlap")
    if train_ids != [str(value) for value in protocol.get("train_task_ids", [])]:
        raise ValueError("run/protocol training task lists differ")
    if dev_ids != [str(value) for value in protocol.get("dev_task_ids", [])]:
        raise ValueError("run/protocol dev task lists differ")

    raw_checkpoints = protocol.get("checkpoints")
    if raw_checkpoints is None:
        expected_steps = LEGACY_STEPS
    elif not isinstance(raw_checkpoints, list):
        raise ValueError("protocol checkpoints must be a list")
    else:
        checkpoints = sorted({int(value) for value in raw_checkpoints})
        if not checkpoints or checkpoints[0] <= 0:
            raise ValueError("protocol checkpoints must be positive")
        expected_steps = ("0", *(str(value) for value in checkpoints))

    max_update = max(int(step) for step in expected_steps)
    trace = run.get("trace")
    if not isinstance(trace, list) or [row.get("update") for row in trace] != list(
        range(1, max_update + 1)
    ):
        raise ValueError(f"trace is not exactly cumulative updates 1..{max_update}")
    trace_tasks = [str(row.get("task_id")) for row in trace]
    if not set(trace_tasks) <= set(train_ids):
        raise ValueError("trace contains a task outside the frozen training split")
    if set(trace_tasks) & set(dev_ids):
        raise ValueError("a development task entered an OPSD update")

    evaluations = run.get("evaluations")
    if not isinstance(evaluations, dict) or set(evaluations) != set(expected_steps):
        raise ValueError(f"evaluations must be exactly {expected_steps}")
    summaries: dict[str, Any] = {}
    reference_keys: list[tuple[str, int, int]] | None = None
    for step in expected_steps:
        summary, keys = _audit_evaluation(evaluations[step], step=step)
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError(f"step {step} query keys/order differ from baseline")
        if {task_id for task_id, _, _ in keys} != set(dev_ids):
            raise ValueError(f"step {step} task IDs differ from frozen dev suite")
        summaries[step] = summary

    cumulative_update_seconds: dict[str, float] = {"0": 0.0}
    running_update_seconds = 0.0
    checkpoint_steps = {int(step) for step in expected_steps[1:]}
    for row in trace:
        update = int(row["update"])
        seconds = float(row.get("seconds", 0.0))
        if seconds < 0:
            raise ValueError(f"update {update} has negative elapsed time")
        running_update_seconds += seconds
        if update in checkpoint_steps:
            cumulative_update_seconds[str(update)] = running_update_seconds
    if set(cumulative_update_seconds) != set(expected_steps):
        raise ValueError("could not derive cumulative training time for every checkpoint")

    for step in expected_steps:
        training_seconds = cumulative_update_seconds[step]
        selection_seconds = training_seconds + summaries[step]["elapsed_seconds"]
        summaries[step]["cumulative_training_seconds"] = training_seconds
        summaries[step]["selection_wall_seconds"] = selection_seconds
        summaries[step]["exact_tasks_per_hour"] = (
            summaries[step]["exact_tasks"] * 3600.0 / selection_seconds if selection_seconds > 0 else 0.0
        )
        summaries[step]["exact_rows_per_hour"] = (
            summaries[step]["exact_rows"] * 3600.0 / selection_seconds if selection_seconds > 0 else 0.0
        )

    baseline = summaries["0"]
    for step in expected_steps[1:]:
        summaries[step]["delta_exact_tasks_vs_base"] = summaries[step]["exact_tasks"] - baseline["exact_tasks"]
        summaries[step]["delta_exact_rows_vs_base"] = summaries[step]["exact_rows"] - baseline["exact_rows"]
    best_step = max(
        expected_steps,
        key=lambda step: (
            summaries[step]["exact_tasks"],
            summaries[step]["exact_rows"],
            -int(step),
        ),
    )
    return {
        "status": "passed",
        "objective": run.get("objective"),
        "train_task_count": len(train_ids),
        "dev_task_ids": dev_ids,
        "dev_query_count": len(reference_keys or []),
        "trace_updates": len(trace),
        "trace_task_ids": trace_tasks,
        "query_labels_used_for_training": False,
        "evaluations": summaries,
        "best_step": best_step,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(_load(args.run), _load(args.protocol))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "OPSD dev8 independent audit passed: "
        f"best_step={result['best_step']} "
        f"exact_tasks={result['evaluations'][result['best_step']]['exact_tasks']}/8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
