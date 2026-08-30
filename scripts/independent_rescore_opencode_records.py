#!/usr/bin/env python3
"""Independently rescore grouped OpenCode ARC records from frozen predictions.

This deliberately does not import the dashboard scorer.  It reads only the
saved query records, host-only solutions, and (optionally) terminal
orchestrator state, then validates the task/query manifest before computing
official fractional task-macro top-1/top-2 and the strict no-test-execution
diagnostic.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from typing import Any


def _inspection_flag(record: dict[str, Any]) -> bool:
    audit = record.get("audit") or {}
    return bool(audit.get("solver_output_inspection_attempts"))


def _grid_exact(candidate: Any, target: Any) -> bool:
    return isinstance(candidate, list) and candidate == target


def _orchestrator_wall_seconds(
    records_payload: dict[str, Any],
    orchestrator_state: dict[str, Any] | None,
) -> float:
    """Return a wall clock for both natural and externally stopped runs."""
    if orchestrator_state is None:
        return float(records_payload.get("metadata", {}).get("elapsed_seconds", 0.0))
    elapsed = orchestrator_state.get("elapsed_seconds")
    if elapsed is not None:
        return float(elapsed)
    started = orchestrator_state.get("started_unix")
    stopped = orchestrator_state.get("finished_unix", orchestrator_state.get("updated_unix"))
    if started is not None and stopped is not None:
        return max(0.0, float(stopped) - float(started))
    return float(records_payload.get("metadata", {}).get("elapsed_seconds", 0.0))


def rescore(  # noqa: PLR0912, PLR0915
    records_payload: dict[str, Any],
    solutions: dict[str, list[Any]],
    orchestrator_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    records = records_payload.get("records")
    if not isinstance(records, list):
        raise ValueError("records payload must contain a records list")

    selected_tasks = sorted({str(row["task_id"]) for row in records})
    missing_solutions = sorted(set(selected_tasks) - set(solutions))
    if missing_solutions:
        raise ValueError(f"solutions missing tasks: {missing_solutions}")

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in records:
        key = (str(row["task_id"]), int(row["test_index"]))
        if key in by_key:
            raise ValueError(f"duplicate query record: {key}")
        by_key[key] = row

    expected_keys = {
        (task_id, test_index)
        for task_id in selected_tasks
        for test_index in range(len(solutions[task_id]))
    }
    missing_records = sorted(expected_keys - set(by_key))
    extra_records = sorted(set(by_key) - expected_keys)
    if missing_records or extra_records:
        raise ValueError(
            f"query manifest mismatch: missing={missing_records}, extra={extra_records}"
        )

    inspection_tasks = {
        task_id
        for (task_id, _), row in by_key.items()
        if _inspection_flag(row)
    }
    task_times: dict[str, float | None] = {}
    if orchestrator_state is not None:
        jobs = orchestrator_state.get("jobs") or {}
        for job in jobs.values():
            task_id = str(job.get("task_id") or "")
            if task_id in selected_tasks and job.get("elapsed_seconds") is not None:
                task_times[task_id] = float(job["elapsed_seconds"])
        missing_times = sorted(set(selected_tasks) - set(task_times))
        if missing_times:
            raise ValueError(f"orchestrator state missing task times: {missing_times}")
    else:
        for task_id in selected_tasks:
            values = {
                float(row["seconds"])
                for (row_task, _), row in by_key.items()
                if row_task == task_id and row.get("seconds") is not None
            }
            task_records = [
                row for (row_task, _), row in by_key.items() if row_task == task_id
            ]
            if len(values) == 1:
                task_times[task_id] = values.pop()
            elif not values and task_records and all(row.get("error") for row in task_records):
                # A worker-level infrastructure exception can emit terminal error
                # rows before it has attached the shared task duration.  Preserve
                # that gap explicitly; do not invent a zero or timeout duration.
                task_times[task_id] = None
            else:
                raise ValueError(f"records do not provide one task time for {task_id}")

    task_rows = []
    official_top1_points = 0.0
    official_top2_points = 0.0
    strict_top1_points = 0.0
    strict_top2_points = 0.0
    query_top1 = 0
    query_top2 = 0
    strict_query_top1 = 0
    strict_query_top2 = 0
    fully_solved_top1 = 0
    fully_solved_top2 = 0
    strict_fully_solved_top1 = 0
    strict_fully_solved_top2 = 0
    error_queries = 0
    error_tasks: Counter[str] = Counter()

    for task_id in selected_tasks:
        test_count = len(solutions[task_id])
        hits1 = 0
        hits2 = 0
        errors = 0
        for test_index, target in enumerate(solutions[task_id]):
            row = by_key[task_id, test_index]
            hit1 = _grid_exact(row.get("attempt_1"), target)
            hit2 = hit1 or _grid_exact(row.get("attempt_2"), target)
            hits1 += int(hit1)
            hits2 += int(hit2)
            if row.get("error"):
                errors += 1
        points1 = hits1 / test_count
        points2 = hits2 / test_count
        admitted = task_id not in inspection_tasks
        official_top1_points += points1
        official_top2_points += points2
        query_top1 += hits1
        query_top2 += hits2
        fully_solved_top1 += int(hits1 == test_count)
        fully_solved_top2 += int(hits2 == test_count)
        if admitted:
            strict_top1_points += points1
            strict_top2_points += points2
            strict_query_top1 += hits1
            strict_query_top2 += hits2
            strict_fully_solved_top1 += int(hits1 == test_count)
            strict_fully_solved_top2 += int(hits2 == test_count)
        error_queries += errors
        if errors:
            error_tasks[task_id] = errors
        task_rows.append(
            {
                "task_id": task_id,
                "queries": test_count,
                "seconds": task_times[task_id],
                "top1_hits": hits1,
                "top2_hits": hits2,
                "top1_points": points1,
                "top2_points": points2,
                "strict_admitted": admitted,
                "query_errors": errors,
            }
        )

    task_count = len(selected_tasks)
    query_count = len(expected_keys)
    missing_task_times = sorted(
        task_id for task_id, seconds in task_times.items() if seconds is None
    )
    times = [seconds for seconds in task_times.values() if seconds is not None]
    protocol_clean = sum(
        all(
            bool(by_key[task_id, i].get("audit", {}).get("protocol_clean"))
            for i in range(len(solutions[task_id]))
        )
        for task_id in selected_tasks
    )
    successful_forbidden = sum(
        len((row.get("audit") or {}).get("successful_forbidden_execution") or [])
        for row in records
    )
    return {
        "task_count": task_count,
        "query_count": query_count,
        "query_top1": query_top1,
        "query_top2": query_top2,
        "official_top1_points": official_top1_points,
        "official_top2_points": official_top2_points,
        "official_task_macro_top1": official_top1_points / task_count,
        "official_task_macro_top2": official_top2_points / task_count,
        "fully_solved_tasks_top1": fully_solved_top1,
        "fully_solved_tasks_top2": fully_solved_top2,
        "strict_inspection_tasks": sorted(inspection_tasks),
        "strict_query_top1": strict_query_top1,
        "strict_query_top2": strict_query_top2,
        "strict_top1_points": strict_top1_points,
        "strict_top2_points": strict_top2_points,
        "strict_task_macro_top1": strict_top1_points / task_count,
        "strict_task_macro_top2": strict_top2_points / task_count,
        "strict_fully_solved_tasks_top1": strict_fully_solved_top1,
        "strict_fully_solved_tasks_top2": strict_fully_solved_top2,
        "error_queries": error_queries,
        "error_tasks": dict(sorted(error_tasks.items())),
        "protocol_clean_tasks": protocol_clean,
        "successful_forbidden_executions": successful_forbidden,
        "task_time_complete": not missing_task_times,
        "task_time_known_tasks": len(times),
        "task_time_missing_tasks": missing_task_times,
        "task_time_sum_seconds": sum(times),
        "task_time_median_seconds": median(times) if times else None,
        "task_time_min_seconds": min(times) if times else None,
        "task_time_max_seconds": max(times) if times else None,
        "orchestrator_wall_seconds": _orchestrator_wall_seconds(
            records_payload, orchestrator_state
        ),
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--orchestrator-state", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = rescore(
        json.loads(args.records.read_text()),
        json.loads(args.solutions.read_text()),
        json.loads(args.orchestrator_state.read_text())
        if args.orchestrator_state
        else None,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
