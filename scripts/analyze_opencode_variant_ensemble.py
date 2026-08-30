#!/usr/bin/env python3
"""Compare two frozen OpenCode dashboard runs and their two-slot ensembles.

The dashboard JSON contains host-only labels for evaluation, but this script
never feeds them back into generation.  It reports fixed candidate orderings
and a label-dependent oracle upper bound so a second OpenCode pass can be
judged before changing the Kaggle notebook.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


Grid = list[list[int]]


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("tasks"), list):
        raise ValueError(f"{path}: missing tasks list")
    return payload


def merge_dashboard_shards(
    payloads: list[dict[str, Any]],
    *,
    lineage: str,
) -> dict[str, Any]:
    """Merge disjoint task shards without silently replacing a repeated task."""
    if not payloads:
        raise ValueError(f"{lineage}: no dashboard shards supplied")
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for shard_index, payload in enumerate(payloads):
        shard_tasks = payload.get("tasks")
        if not isinstance(shard_tasks, list):
            raise ValueError(f"{lineage} shard {shard_index}: missing tasks list")
        for row in shard_tasks:
            task_id = str(row.get("task_id") or "")
            if not task_id:
                raise ValueError(f"{lineage} shard {shard_index}: task without task_id")
            if task_id in seen:
                raise ValueError(f"{lineage}: duplicate task_id across shards: {task_id}")
            seen.add(task_id)
            tasks.append(row)
    return {"tasks": tasks}


def _task_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tasks = {str(row["task_id"]): row for row in payload["tasks"]}
    if len(tasks) != len(payload["tasks"]):
        raise ValueError("duplicate task_id in dashboard")
    return tasks


def _inspection_free(task: dict[str, Any]) -> bool:
    return not bool(task.get("solver_output_inspection"))


def _candidate(query: dict[str, Any], key: str) -> Grid | None:
    value = query.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        return None
    return value


def _unique(candidates: list[Grid | None]) -> list[Grid]:
    result: list[Grid] = []
    for candidate in candidates:
        if candidate is not None and candidate not in result:
            result.append(candidate)
    return result


def _points_for_order(
    task_ids: list[str],
    first: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
    order: tuple[str, ...],
    *,
    strict: bool = False,
) -> tuple[float, float, int, int]:
    points1 = 0.0
    points2 = 0.0
    query_hits1 = 0
    query_hits2 = 0
    for task_id in task_ids:
        task_a = first[task_id]
        task_b = second[task_id]
        clean = {"a": _inspection_free(task_a), "b": _inspection_free(task_b)}
        queries_a = {int(row["test_index"]): row for row in task_a.get("queries") or []}
        queries_b = {int(row["test_index"]): row for row in task_b.get("queries") or []}
        expected = int(task_a.get("test_count") or 0)
        if expected <= 0 or len(queries_a) != expected or len(queries_b) != expected:
            raise ValueError(f"incomplete aligned queries for {task_id}")
        hits1 = 0
        hits2 = 0
        for test_index in range(expected):
            qa = queries_a[test_index]
            qb = queries_b[test_index]
            if qa.get("gold") != qb.get("gold"):
                raise ValueError(f"gold mismatch for {task_id}:{test_index}")
            gold = qa.get("gold")
            candidates: list[Grid | None] = []
            for source in order:
                run = source[0]
                if strict and not clean[run]:
                    continue
                query = qa if run == "a" else qb
                candidates.append(_candidate(query, f"attempt_{source[1]}"))
            ranked = _unique(candidates)[:2]
            hit1 = bool(ranked and ranked[0] == gold)
            hit2 = hit1 or bool(len(ranked) > 1 and ranked[1] == gold)
            hits1 += int(hit1)
            hits2 += int(hit2)
        points1 += hits1 / expected
        points2 += hits2 / expected
        query_hits1 += hits1
        query_hits2 += hits2
    return points1, points2, query_hits1, query_hits2


def _oracle_points(
    task_ids: list[str],
    first: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
) -> tuple[float, int]:
    points = 0.0
    query_hits = 0
    for task_id in task_ids:
        task_a = first[task_id]
        task_b = second[task_id]
        queries_a = {int(row["test_index"]): row for row in task_a.get("queries") or []}
        queries_b = {int(row["test_index"]): row for row in task_b.get("queries") or []}
        expected = int(task_a.get("test_count") or 0)
        hits = 0
        for test_index in range(expected):
            qa = queries_a[test_index]
            qb = queries_b[test_index]
            gold = qa.get("gold")
            pool = _unique(
                [
                    _candidate(qa, "attempt_1"),
                    _candidate(qa, "attempt_2"),
                    _candidate(qb, "attempt_1"),
                    _candidate(qb, "attempt_2"),
                ]
            )
            hits += int(any(candidate == gold for candidate in pool))
        points += hits / expected
        query_hits += hits
    return points, query_hits


def _stage_seconds(task: dict[str, Any], name: str) -> float | None:
    matches = [
        stage
        for stage in (task.get("stages") or [])
        if stage.get("name") == name and stage.get("seconds") is not None
    ]
    if not matches:
        return None
    return float(matches[0]["seconds"])


def _precommit_complete(task: dict[str, Any]) -> bool:
    expected = int(task.get("test_count") or 0)
    queries = task.get("queries") or []
    return (
        expected > 0
        and len(queries) == expected
        and all(_candidate(query, "precommit_answer") is not None for query in queries)
    )


def _precommit_router(
    task_ids: list[str],
    first: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Route to B only when its label-free precommit covers every query.

    Operationally B runs through its precommit stage on every task.  A complete
    parsed precommit keeps the rest of B; otherwise B stops and A's native
    code-only path runs.  The policy never consults gold labels.
    """
    accepted: list[str] = []
    points1 = points2 = strict1 = strict2 = 0.0
    query1 = query2 = strict_query1 = strict_query2 = 0
    fully_solved1 = fully_solved2 = 0
    strict_fully_solved1 = strict_fully_solved2 = 0
    task_seconds = 0.0
    cost_evidence_complete = True
    per_task: list[dict[str, Any]] = []
    for task_id in task_ids:
        task_a = first[task_id]
        task_b = second[task_id]
        use_b = _precommit_complete(task_b)
        chosen = task_b if use_b else task_a
        chosen_run = "b" if use_b else "a"
        if use_b:
            accepted.append(task_id)
        expected = int(chosen.get("test_count") or 0)
        queries = sorted(chosen.get("queries") or [], key=lambda row: int(row["test_index"]))
        hits1 = sum(
            _candidate(query, "attempt_1") == query.get("gold") for query in queries
        )
        hits2 = sum(
            query.get("gold")
            in _unique(
                [
                    _candidate(query, "attempt_1"),
                    _candidate(query, "attempt_2"),
                ]
            )[:2]
            for query in queries
        )
        point1 = hits1 / expected
        point2 = hits2 / expected
        clean = _inspection_free(chosen)
        points1 += point1
        points2 += point2
        query1 += hits1
        query2 += hits2
        fully_solved1 += int(hits1 == expected)
        fully_solved2 += int(hits2 == expected)
        if clean:
            strict1 += point1
            strict2 += point2
            strict_query1 += hits1
            strict_query2 += hits2
            strict_fully_solved1 += int(hits1 == expected)
            strict_fully_solved2 += int(hits2 == expected)

        precommit_seconds = _stage_seconds(task_b, "precommit_direct_task")
        chosen_seconds = float(chosen.get("seconds") or 0.0)
        if use_b:
            routed_seconds = chosen_seconds
        elif precommit_seconds is not None:
            routed_seconds = precommit_seconds + chosen_seconds
        else:
            routed_seconds = chosen_seconds
            cost_evidence_complete = False
        task_seconds += routed_seconds
        per_task.append(
            {
                "task_id": task_id,
                "selected_run": chosen_run,
                "precommit_complete": use_b,
                "selected_official_top1_points": point1,
                "selected_official_top2_points": point2,
                "selected_strict_eligible": clean,
                "routed_task_seconds": routed_seconds,
                "b_precommit_seconds": precommit_seconds,
            }
        )
    return {
        "policy": "run_b_precommit_then_keep_b_if_complete_else_run_a_native",
        "label_dependent_routing": False,
        "accepted_b_task_ids": accepted,
        "accepted_b_tasks": len(accepted),
        "fallback_a_tasks": len(task_ids) - len(accepted),
        "official_top1_points": points1,
        "official_top2_points": points2,
        "query_top1": query1,
        "query_top2": query2,
        "fully_solved_tasks_top1": fully_solved1,
        "fully_solved_tasks_top2": fully_solved2,
        "strict_top1_points": strict1,
        "strict_top2_points": strict2,
        "strict_query_top1": strict_query1,
        "strict_query_top2": strict_query2,
        "strict_fully_solved_tasks_top1": strict_fully_solved1,
        "strict_fully_solved_tasks_top2": strict_fully_solved2,
        "task_seconds": task_seconds,
        "cost_evidence_complete": cost_evidence_complete,
        "per_task": per_task,
    }


def analyze(  # noqa: PLR0912, PLR0915
    first_payload: dict[str, Any],
    second_payload: dict[str, Any],
    *,
    target_task_count: int = 120,
    accelerator_hour_budget: float = 48.0,
) -> dict[str, Any]:
    if target_task_count <= 0:
        raise ValueError("target_task_count must be positive")
    if accelerator_hour_budget <= 0:
        raise ValueError("accelerator_hour_budget must be positive")
    first = _task_map(first_payload)
    second = _task_map(second_payload)
    task_ids = sorted(
        task_id
        for task_id in set(first) & set(second)
        if first[task_id].get("phase") in {"complete", "error"}
        and second[task_id].get("phase") in {"complete", "error"}
        and int(first[task_id].get("completed_queries") or 0)
        == int(first[task_id].get("test_count") or 0)
        and int(second[task_id].get("completed_queries") or 0)
        == int(second[task_id].get("test_count") or 0)
    )
    if not task_ids:
        raise ValueError("the runs have no jointly completed tasks")

    orderings = {
        "a_native": ("a1", "a2"),
        "b_native": ("b1", "b2"),
        "a1_then_b1": ("a1", "b1"),
        "b1_then_a1": ("b1", "a1"),
        "a_native_then_b": ("a1", "a2", "b1", "b2"),
        "b_native_then_a": ("b1", "b2", "a1", "a2"),
    }
    rows: dict[str, Any] = {}
    for name, order in orderings.items():
        p1, p2, q1, q2 = _points_for_order(task_ids, first, second, order)
        sp1, sp2, sq1, sq2 = _points_for_order(
            task_ids, first, second, order, strict=True
        )
        fully_solved_top1 = 0
        fully_solved_top2 = 0
        strict_fully_solved_top1 = 0
        strict_fully_solved_top2 = 0
        for task_id in task_ids:
            tp1, tp2, _, _ = _points_for_order(
                [task_id], first, second, order
            )
            tsp1, tsp2, _, _ = _points_for_order(
                [task_id], first, second, order, strict=True
            )
            fully_solved_top1 += int(tp1 == 1.0)
            fully_solved_top2 += int(tp2 == 1.0)
            strict_fully_solved_top1 += int(tsp1 == 1.0)
            strict_fully_solved_top2 += int(tsp2 == 1.0)
        rows[name] = {
            "order": list(order),
            "official_top1_points": p1,
            "official_top2_points": p2,
            "query_top1": q1,
            "query_top2": q2,
            "fully_solved_tasks_top1": fully_solved_top1,
            "fully_solved_tasks_top2": fully_solved_top2,
            "strict_top1_points": sp1,
            "strict_top2_points": sp2,
            "strict_query_top1": sq1,
            "strict_query_top2": sq2,
            "strict_fully_solved_tasks_top1": strict_fully_solved_top1,
            "strict_fully_solved_tasks_top2": strict_fully_solved_top2,
        }

    oracle_points, oracle_queries = _oracle_points(task_ids, first, second)
    seconds_a = sum(float(first[task_id].get("seconds") or 0.0) for task_id in task_ids)
    seconds_b = sum(float(second[task_id].get("seconds") or 0.0) for task_id in task_ids)
    paired_tasks: list[dict[str, Any]] = []
    advantage_counts = {
        "official_top2": {"a_higher": 0, "b_higher": 0, "tied": 0},
        "strict_top2": {"a_higher": 0, "b_higher": 0, "tied": 0},
        "task_seconds": {"a_faster": 0, "b_faster": 0, "tied": 0},
    }
    for task_id in task_ids:
        a1, a2, aq1, aq2 = _points_for_order(
            [task_id], first, second, ("a1", "a2")
        )
        b1, b2, bq1, bq2 = _points_for_order(
            [task_id], first, second, ("b1", "b2")
        )
        sa1, sa2, saq1, saq2 = _points_for_order(
            [task_id], first, second, ("a1", "a2"), strict=True
        )
        sb1, sb2, sbq1, sbq2 = _points_for_order(
            [task_id], first, second, ("b1", "b2"), strict=True
        )
        task_seconds_a = float(first[task_id].get("seconds") or 0.0)
        task_seconds_b = float(second[task_id].get("seconds") or 0.0)
        paired_tasks.append(
            {
                "task_id": task_id,
                "a": {
                    "official_top1_points": a1,
                    "official_top2_points": a2,
                    "query_top1": aq1,
                    "query_top2": aq2,
                    "strict_top1_points": sa1,
                    "strict_top2_points": sa2,
                    "strict_query_top1": saq1,
                    "strict_query_top2": saq2,
                    "task_seconds": task_seconds_a,
                    "solver_output_inspection": not _inspection_free(first[task_id]),
                },
                "b": {
                    "official_top1_points": b1,
                    "official_top2_points": b2,
                    "query_top1": bq1,
                    "query_top2": bq2,
                    "strict_top1_points": sb1,
                    "strict_top2_points": sb2,
                    "strict_query_top1": sbq1,
                    "strict_query_top2": sbq2,
                    "task_seconds": task_seconds_b,
                    "solver_output_inspection": not _inspection_free(second[task_id]),
                },
                "delta_b_minus_a": {
                    "official_top1_points": b1 - a1,
                    "official_top2_points": b2 - a2,
                    "strict_top1_points": sb1 - sa1,
                    "strict_top2_points": sb2 - sa2,
                    "task_seconds": task_seconds_b - task_seconds_a,
                },
            }
        )
        advantage_counts["official_top2"][
            "b_higher" if b2 > a2 else "a_higher" if a2 > b2 else "tied"
        ] += 1
        advantage_counts["strict_top2"][
            "b_higher" if sb2 > sa2 else "a_higher" if sa2 > sb2 else "tied"
        ] += 1
        advantage_counts["task_seconds"][
            "b_faster"
            if task_seconds_b < task_seconds_a
            else "a_faster"
            if task_seconds_a < task_seconds_b
            else "tied"
        ] += 1
    cost_seconds = {
        "a_native": seconds_a,
        "b_native": seconds_b,
        "a1_then_b1": seconds_a + seconds_b,
        "b1_then_a1": seconds_a + seconds_b,
        "a_native_then_b": seconds_a + seconds_b,
        "b_native_then_a": seconds_a + seconds_b,
    }
    for name, row in rows.items():
        accelerator_hours = cost_seconds[name] / 3600.0
        row["task_seconds"] = cost_seconds[name]
        row["accelerator_hours"] = accelerator_hours
        if accelerator_hours > 0:
            row["completed_tasks_per_accelerator_hour"] = len(task_ids) / accelerator_hours
            row["fully_solved_tasks_top1_per_accelerator_hour"] = (
                row["fully_solved_tasks_top1"] / accelerator_hours
            )
            row["fully_solved_tasks_top2_per_accelerator_hour"] = (
                row["fully_solved_tasks_top2"] / accelerator_hours
            )
            row["strict_fully_solved_tasks_top1_per_accelerator_hour"] = (
                row["strict_fully_solved_tasks_top1"] / accelerator_hours
            )
            row["strict_fully_solved_tasks_top2_per_accelerator_hour"] = (
                row["strict_fully_solved_tasks_top2"] / accelerator_hours
            )
            row["official_top1_points_per_accelerator_hour"] = (
                row["official_top1_points"] / accelerator_hours
            )
            row["official_top2_points_per_accelerator_hour"] = (
                row["official_top2_points"] / accelerator_hours
            )
            row["strict_top1_points_per_accelerator_hour"] = (
                row["strict_top1_points"] / accelerator_hours
            )
            row["strict_top2_points_per_accelerator_hour"] = (
                row["strict_top2_points"] / accelerator_hours
            )
            # Kaggle exposes four L4s for twelve hours.  Keep the original
            # uncapped diagnostic and also report a task-count-capped score
            # projection. Neither is a hidden-score prediction: completion
            # order, task difficulty, startup, and the hidden distribution can
            # all change the realized rate.
            row["linear_48_accelerator_hour_projection"] = {
                "completed_tasks": row["completed_tasks_per_accelerator_hour"] * 48.0,
                "official_top1_points": (
                    row["official_top1_points_per_accelerator_hour"] * 48.0
                ),
                "official_top2_points": (
                    row["official_top2_points_per_accelerator_hour"] * 48.0
                ),
                "strict_top1_points": (
                    row["strict_top1_points_per_accelerator_hour"] * 48.0
                ),
                "strict_top2_points": (
                    row["strict_top2_points_per_accelerator_hour"] * 48.0
                ),
            }
            projected_completed_tasks = min(
                float(target_task_count),
                row["completed_tasks_per_accelerator_hour"]
                * accelerator_hour_budget,
            )
            point_scale = projected_completed_tasks / len(task_ids)
            projected = {
                "target_task_count": target_task_count,
                "accelerator_hour_budget": accelerator_hour_budget,
                "source_task_count": len(task_ids),
                "completed_tasks": projected_completed_tasks,
                "coverage_fraction": projected_completed_tasks / target_task_count,
            }
            for key in (
                "official_top1_points",
                "official_top2_points",
                "strict_top1_points",
                "strict_top2_points",
            ):
                points = row[key] * point_scale
                projected[key] = points
                projected[key.removesuffix("_points") + "_score_percent"] = (
                    100.0 * points / target_task_count
                )
            row["capped_target_projection"] = projected
    comparison = {
        "same": [],
        "different_both_wrong": [],
        "a_only_correct": [],
        "b_only_correct": [],
        "both_correct": [],
    }
    for task_id in task_ids:
        queries_a = {int(row["test_index"]): row for row in first[task_id].get("queries") or []}
        queries_b = {int(row["test_index"]): row for row in second[task_id].get("queries") or []}
        for test_index in sorted(queries_a):
            qa = queries_a[test_index]
            qb = queries_b[test_index]
            a1 = _candidate(qa, "attempt_1")
            b1 = _candidate(qb, "attempt_1")
            gold = qa.get("gold")
            key = f"{task_id}:{test_index}"
            a_correct = a1 is not None and a1 == gold
            b_correct = b1 is not None and b1 == gold
            if a1 == b1:
                comparison["same"].append(key)
            if a_correct and b_correct:
                comparison["both_correct"].append(key)
            elif a_correct:
                comparison["a_only_correct"].append(key)
            elif b_correct:
                comparison["b_only_correct"].append(key)
            elif a1 != b1:
                comparison["different_both_wrong"].append(key)

    return {
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(int(first[task_id]["test_count"]) for task_id in task_ids),
        "task_seconds_a": seconds_a,
        "task_seconds_b": seconds_b,
        "task_seconds_both": seconds_a + seconds_b,
        "inspection_tasks_a": [task_id for task_id in task_ids if not _inspection_free(first[task_id])],
        "inspection_tasks_b": [task_id for task_id in task_ids if not _inspection_free(second[task_id])],
        "paired_tasks": paired_tasks,
        "native_task_advantage_counts": advantage_counts,
        "orderings": rows,
        "routers": {
            "b_precommit_complete_else_a_native": _precommit_router(
                task_ids, first, second
            )
        },
        "first_candidate_comparison": {
            key: {"count": len(values), "queries": values}
            for key, values in comparison.items()
        },
        "all_four_candidate_oracle_top2_points": oracle_points,
        "all_four_candidate_oracle_query_top2": oracle_queries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--first",
        type=Path,
        action="append",
        required=True,
        help="First-lineage dashboard JSON; repeat for disjoint task shards.",
    )
    parser.add_argument(
        "--second",
        type=Path,
        action="append",
        required=True,
        help="Second-lineage dashboard JSON; repeat for disjoint task shards.",
    )
    parser.add_argument("--expect-task-count", type=int)
    parser.add_argument("--expect-query-count", type=int)
    parser.add_argument(
        "--target-task-count",
        type=int,
        default=120,
        help="Task count for the capped score projection (default: 120).",
    )
    parser.add_argument(
        "--accelerator-hour-budget",
        type=float,
        default=48.0,
        help="Total accelerator-hours for the capped projection (default: 48).",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    first = merge_dashboard_shards([_load(path) for path in args.first], lineage="first")
    second = merge_dashboard_shards([_load(path) for path in args.second], lineage="second")
    result = analyze(
        first,
        second,
        target_task_count=args.target_task_count,
        accelerator_hour_budget=args.accelerator_hour_budget,
    )
    if args.expect_task_count is not None and result["task_count"] != args.expect_task_count:
        raise ValueError(
            f"task-count contract failed: expected={args.expect_task_count} "
            f"actual={result['task_count']}"
        )
    if args.expect_query_count is not None and result["query_count"] != args.expect_query_count:
        raise ValueError(
            f"query-count contract failed: expected={args.expect_query_count} "
            f"actual={result['query_count']}"
        )
    result["input_shards"] = {
        "first": [str(path) for path in args.first],
        "second": [str(path) for path in args.second],
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
