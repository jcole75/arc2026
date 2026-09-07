#!/usr/bin/env python3
"""Measure matched-task OpenCode repeatability across two frozen runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    output = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + 1 + end) / 2
        for index, _ in ordered[cursor:end]:
            output[index] = rank
        cursor = end
    return output


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    a = ranks(left)
    b = ranks(right)
    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    denominator = math.sqrt(
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    )
    return None if denominator == 0 else numerator / denominator


def candidate(record: dict[str, Any], attempt: str) -> Any:
    value = record.get(attempt)
    if value is not None:
        return value
    return record.get("pred") if attempt == "attempt_1" else None


def task_rows(path: Path, solutions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in load(path)["records"]:
        grouped[str(record["task_id"])].append(record)
    output = {}
    for task_id, records in grouped.items():
        records.sort(key=lambda row: int(row["test_index"]))
        answers = solutions[task_id]
        if len(records) != len(answers):
            raise ValueError(f"{task_id}: query-count mismatch")
        hits = [
            candidate(record, "attempt_1") == answer
            or candidate(record, "attempt_2") == answer
            for record, answer in zip(records, answers, strict=True)
        ]
        candidate_sets = [
            json.dumps(
                [candidate(record, "attempt_1"), candidate(record, "attempt_2")],
                separators=(",", ":"),
                sort_keys=True,
            )
            for record in records
        ]
        output[task_id] = {
            "task_id": task_id,
            "seconds": float(records[0]["seconds"]),
            "official_top2_points": sum(hits) / len(hits),
            "exact_top2": all(hits),
            "query_hits_top2": sum(hits),
            "query_count": len(hits),
            "training_ok_final": all(record.get("training_ok_final") is True for record in records),
            "error_queries": sum(bool(record.get("error")) for record in records),
            "candidate_sets": candidate_sets,
        }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verification_groups(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    passed = [row for row in rows if row[f"{prefix}_training_ok_final"]]
    failed = [row for row in rows if not row[f"{prefix}_training_ok_final"]]

    def summarize(selected: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "tasks": len(selected),
            "exact_tasks": sum(row[f"{prefix}_exact_top2"] for row in selected),
            "exact_rate": (
                sum(row[f"{prefix}_exact_top2"] for row in selected) / len(selected)
                if selected
                else None
            ),
        }

    return {"passed": summarize(passed), "failed": summarize(failed)}


def greedy_wall(rows: list[dict[str, Any]], seconds_key: str, workers: int = 8) -> float:
    free_at = [0.0] * workers
    for row in sorted(rows, key=lambda item: (item[seconds_key], item["task_id"])):
        worker = min(range(workers), key=free_at.__getitem__)
        free_at[worker] += row[seconds_key]
    return max(free_at)


def main() -> int:
    args = parse_args()
    solutions = load(args.solutions)
    left = task_rows(args.left, solutions)
    right = task_rows(args.right, solutions)
    overlap = sorted(set(left) & set(right))
    if not overlap:
        raise SystemExit("no matched tasks")
    rows = []
    for task_id in overlap:
        a = left[task_id]
        b = right[task_id]
        rows.append(
            {
                "task_id": task_id,
                "left_seconds": a["seconds"],
                "right_seconds": b["seconds"],
                "seconds_ratio_right_over_left": b["seconds"] / a["seconds"],
                "left_exact_top2": a["exact_top2"],
                "right_exact_top2": b["exact_top2"],
                "union_exact_top2": a["exact_top2"] or b["exact_top2"],
                "left_official_top2_points": a["official_top2_points"],
                "right_official_top2_points": b["official_top2_points"],
                "union_query_hits_top2": sum(
                    any(values)
                    for values in zip(
                        [
                            candidate(record, "attempt_1") == answer
                            or candidate(record, "attempt_2") == answer
                            for record, answer in zip(
                                sorted(
                                    [r for r in load(args.left)["records"] if r["task_id"] == task_id],
                                    key=lambda row: int(row["test_index"]),
                                ),
                                solutions[task_id],
                                strict=True,
                            )
                        ],
                        [
                            candidate(record, "attempt_1") == answer
                            or candidate(record, "attempt_2") == answer
                            for record, answer in zip(
                                sorted(
                                    [r for r in load(args.right)["records"] if r["task_id"] == task_id],
                                    key=lambda row: int(row["test_index"]),
                                ),
                                solutions[task_id],
                                strict=True,
                            )
                        ],
                        strict=True,
                    )
                ),
                "query_count": a["query_count"],
                "left_training_ok_final": a["training_ok_final"],
                "right_training_ok_final": b["training_ok_final"],
                "candidate_sets_identical": a["candidate_sets"] == b["candidate_sets"],
            }
        )
    left_exact = {row["task_id"] for row in rows if row["left_exact_top2"]}
    right_exact = {row["task_id"] for row in rows if row["right_exact_top2"]}
    ratios = [row["seconds_ratio_right_over_left"] for row in rows]
    payload = {
        "format_version": 1,
        "protocol": "matched-task retrospective over two frozen OpenCode runs",
        "warning": (
            "Solution labels are used only for offline scoring. This estimates stochastic "
            "repeatability on the same tasks and settings; it is not a hidden-task router."
        ),
        "inputs": {
            "left": str(args.left),
            "left_sha256": sha256(args.left),
            "right": str(args.right),
            "right_sha256": sha256(args.right),
            "solutions_sha256": sha256(args.solutions),
        },
        "matched_task_count": len(rows),
        "runtime_repeatability": {
            "spearman_seconds": spearman(
                [row["left_seconds"] for row in rows],
                [row["right_seconds"] for row in rows],
            ),
            "median_right_over_left": statistics.median(ratios),
            "mean_right_over_left": statistics.mean(ratios),
        },
        "quality_repeatability": {
            "left_exact_tasks": len(left_exact),
            "right_exact_tasks": len(right_exact),
            "both_exact_tasks": len(left_exact & right_exact),
            "left_only_exact_tasks": len(left_exact - right_exact),
            "right_only_exact_tasks": len(right_exact - left_exact),
            "two_run_union_exact_tasks": len(left_exact | right_exact),
            "two_run_union_gain_over_best_single": len(left_exact | right_exact)
            - max(len(left_exact), len(right_exact)),
            "candidate_sets_identical_tasks": sum(row["candidate_sets_identical"] for row in rows),
            "left_official_top2_points": sum(row["left_official_top2_points"] for row in rows),
            "right_official_top2_points": sum(row["right_official_top2_points"] for row in rows),
            "two_run_union_query_hits": sum(row["union_query_hits_top2"] for row in rows),
            "total_queries": sum(row["query_count"] for row in rows),
            "matched_second_run_c8_sjf_wall_seconds": greedy_wall(rows, "right_seconds"),
            "incremental_union_exact_solves_per_hour": (
                (len(left_exact | right_exact) - len(left_exact))
                * 3600
                / greedy_wall(rows, "right_seconds")
            ),
        },
        "training_verification": {
            "left_pass_tasks": sum(row["left_training_ok_final"] for row in rows),
            "right_pass_tasks": sum(row["right_training_ok_final"] for row in rows),
            "either_pass_tasks": sum(
                row["left_training_ok_final"] or row["right_training_ok_final"] for row in rows
            ),
            "left_exactness_by_verification": verification_groups(rows, "left"),
            "right_exactness_by_verification": verification_groups(rows, "right"),
        },
        "tasks": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_keys = (
        "matched_task_count",
        "runtime_repeatability",
        "quality_repeatability",
        "training_verification",
    )
    print(json.dumps({key: payload[key] for key in summary_keys}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
