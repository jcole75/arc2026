#!/usr/bin/env python3
"""Score a label-free AIRV consensus gate with task-level xhigh escalation.

The routing decision uses only the recorded AIRV consensus flag.  Gold labels
are read solely to score the already-frozen route.  If every query in a task
passes the candidate gate, the task skips xhigh.  Otherwise xhigh runs once for
the whole task; accepted AIRV candidates stay in slot 1 and the xhigh primary
candidate supplies slot 2, while rejected queries use the two xhigh slots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


Grid = list[list[int]]


def valid_grid(value: Any) -> Grid | None:
    if not isinstance(value, list) or not value or len(value) > 30:
        return None
    width = None
    rows: Grid = []
    for row in value:
        if not isinstance(row, list) or not row or len(row) > 30:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        converted = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                return None
            converted.append(int(cell))
        rows.append(converted)
    return rows


def same(left: Any, right: Any) -> bool:
    return valid_grid(left) is not None and valid_grid(left) == valid_grid(right)


def dashboard_records(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    records: list[dict[str, Any]] = []
    durations: dict[str, float] = {}
    for task in payload.get("tasks") or []:
        task_id = str(task.get("task_id") or "")
        if not task_id or task_id in durations:
            raise ValueError(f"invalid or duplicate dashboard task: {task_id!r}")
        durations[task_id] = float(task.get("seconds") or 0.0)
        for query in task.get("queries") or []:
            records.append(
                {
                    "task_id": task_id,
                    "test_index": int(query.get("test_index", -1)),
                    "attempt_1": query.get("attempt_1"),
                    "attempt_2": query.get("attempt_2"),
                    "gold": query.get("gold"),
                    "audit": query.get("audit") or task.get("audit") or {},
                }
            )
    return records, durations


def keyed(records: list[dict[str, Any]], label: str) -> dict[tuple[str, int], dict[str, Any]]:
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        key = (str(record.get("task_id") or ""), int(record.get("test_index", -1)))
        if not key[0] or key[1] < 0 or key in result:
            raise ValueError(f"{label} has invalid or duplicate query {key}")
        result[key] = record
    return result


def list_schedule_seconds(durations: list[float], concurrency: int) -> float:
    workers = [0.0] * max(1, concurrency)
    for duration in durations:
        index = min(range(len(workers)), key=workers.__getitem__)
        workers[index] += max(0.0, float(duration))
    return max(workers, default=0.0)


def official(records: list[dict[str, Any]], field: str) -> tuple[float, int, int]:
    by_task: dict[str, list[bool]] = {}
    for record in records:
        by_task.setdefault(record["task_id"], []).append(bool(record[field]))
    points = sum(sum(values) / len(values) for values in by_task.values())
    exact = sum(all(values) for values in by_task.values())
    queries = sum(sum(values) for values in by_task.values())
    return points, exact, queries


def analyze(
    airv: dict[str, Any],
    xhigh: dict[str, Any],
    *,
    xhigh_concurrency: int = 8,
) -> dict[str, Any]:
    summary = airv.get("summary") or {}
    if summary.get("mode") != "nested_airv":
        raise ValueError("candidate result is not nested AIRV")
    if summary.get("defer_solutions_until_scoring") is not True:
        raise ValueError("candidate result did not defer solution labels")
    if int(summary.get("consensus_min_votes") or 0) < 1:
        raise ValueError("candidate result has no positive consensus gate")

    airv_by_key = keyed(airv.get("records") or [], "AIRV")
    xhigh_records, durations = dashboard_records(xhigh)
    xhigh_by_key = keyed(xhigh_records, "xhigh")
    if set(airv_by_key) != set(xhigh_by_key):
        raise ValueError("AIRV and xhigh query cohorts differ")

    task_ids = list(dict.fromkeys(key[0] for key in airv_by_key))
    accepted_by_task = {
        task_id: all(
            bool(record.get("consensus_accepted")) and valid_grid(record.get("attempt_1")) is not None
            for key, record in airv_by_key.items()
            if key[0] == task_id
        )
        for task_id in task_ids
    }
    escalated_tasks = [task_id for task_id in task_ids if not accepted_by_task[task_id]]
    candidate_only_tasks = [task_id for task_id in task_ids if accepted_by_task[task_id]]

    routed: list[dict[str, Any]] = []
    accepted_queries = 0
    accepted_correct = 0
    for key in airv_by_key:
        airv_record = airv_by_key[key]
        xhigh_record = xhigh_by_key[key]
        if not same(airv_record.get("gold"), xhigh_record.get("gold")):
            raise ValueError(f"gold mismatch for {key[0]}:{key[1]}")
        accepted = bool(airv_record.get("consensus_accepted")) and valid_grid(
            airv_record.get("attempt_1")
        ) is not None
        accepted_queries += int(accepted)
        accepted_correct += int(accepted and same(airv_record.get("attempt_1"), airv_record.get("gold")))

        if accepted_by_task[key[0]]:
            first = airv_record.get("attempt_1")
            second = airv_record.get("attempt_2")
            source = "airv_consensus_skip_xhigh"
        elif accepted:
            first = airv_record.get("attempt_1")
            second = xhigh_record.get("attempt_1")
            source = "airv_consensus_plus_xhigh"
        else:
            first = xhigh_record.get("attempt_1")
            second = xhigh_record.get("attempt_2")
            source = "xhigh_escalation"
        gold = airv_record.get("gold")
        routed.append(
            {
                "task_id": key[0],
                "test_index": key[1],
                "attempt_1": first,
                "attempt_2": second,
                "gold": gold,
                "top1_correct": same(first, gold),
                "top2_correct": same(first, gold) or same(second, gold),
                "route": source,
                "consensus_votes": int(airv_record.get("consensus_votes") or 0),
            }
        )

    top1_points, exact1, query1 = official(routed, "top1_correct")
    top2_points, exact2, query2 = official(routed, "top2_correct")
    airv_wall = float(summary.get("elapsed_s") or 0.0)
    xhigh_wall = list_schedule_seconds(
        [durations[task_id] for task_id in escalated_tasks], xhigh_concurrency
    )
    wall = airv_wall + xhigh_wall
    return {
        "format_version": 1,
        "protocol": "nothink_airv_consensus_then_task_xhigh_v1",
        "routing_is_label_free": True,
        "task_count": len(task_ids),
        "query_count": len(routed),
        "consensus_min_votes": int(summary["consensus_min_votes"]),
        "candidate_only_tasks": candidate_only_tasks,
        "escalated_tasks": escalated_tasks,
        "accepted_queries": accepted_queries,
        "accepted_query_top1_correct": accepted_correct,
        "accepted_query_precision": accepted_correct / accepted_queries if accepted_queries else None,
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "fully_solved_tasks_top1": exact1,
        "fully_solved_tasks_top2": exact2,
        "query_top1": query1,
        "query_top2": query2,
        "candidate_wall_seconds": airv_wall,
        "projected_xhigh_wall_seconds": xhigh_wall,
        "projected_total_wall_seconds": wall,
        "projected_exact_tasks_top1_per_hour": exact1 * 3600 / wall if wall else 0.0,
        "projected_exact_tasks_top2_per_hour": exact2 * 3600 / wall if wall else 0.0,
        "records": routed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--airv-result", type=Path, required=True)
    parser.add_argument("--xhigh-dashboard", type=Path, required=True)
    parser.add_argument("--xhigh-concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = analyze(
        json.loads(args.airv_result.read_text()),
        json.loads(args.xhigh_dashboard.read_text()),
        xhigh_concurrency=args.xhigh_concurrency,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
