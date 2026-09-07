#!/usr/bin/env python3
"""Build and score label-free two-seed LLaDA candidate selectors."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def thaw(grid: tuple[tuple[int, ...], ...]) -> list[list[int]]:
    return [list(row) for row in grid]


def report_map(path: Path) -> dict[str, dict[str, Any]]:
    return {row["task_id"]: row for row in load(path)}


def vote_rows(
    submission: dict[str, list[dict[str, Any]]],
    reports: dict[str, dict[str, Any]],
    task_id: str,
    query_index: int,
) -> list[tuple[tuple[tuple[int, ...], ...], int]]:
    query = reports[task_id]["checkpoints"][0]["inference"]["queries"][query_index]
    votes = query["votes"]
    predicted = submission[task_id][query_index]
    output = []
    for index, attempt in enumerate(("attempt_1", "attempt_2")):
        if index < len(votes):
            output.append((freeze(predicted[attempt]), int(votes[index])))
    return output


def aggregate_votes(
    submissions: list[dict[str, list[dict[str, Any]]]],
    reports: list[dict[str, dict[str, Any]]],
    task_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        rows = []
        for query_index in range(len(submissions[0][task_id])):
            counts: Counter[tuple[tuple[int, ...], ...]] = Counter()
            support: Counter[tuple[tuple[int, ...], ...]] = Counter()
            for submission, task_reports in zip(submissions, reports, strict=True):
                seen = set()
                for grid, votes in vote_rows(submission, task_reports, task_id, query_index):
                    counts[grid] += votes
                    seen.add(grid)
                support.update(seen)
            ranked = sorted(counts, key=lambda grid: (-support[grid], -counts[grid], grid))
            if not ranked:
                ranked = [((0,),)]
            if len(ranked) == 1:
                ranked.append(ranked[0])
            rows.append({"attempt_1": thaw(ranked[0]), "attempt_2": thaw(ranked[1])})
        merged[task_id] = rows
    return merged


def cross_source(
    first: dict[str, list[dict[str, Any]]],
    second: dict[str, list[dict[str, Any]]],
    task_ids: list[str],
    first_attempt: str,
    second_attempt: str,
) -> dict[str, list[dict[str, Any]]]:
    return {
        task_id: [
            {"attempt_1": a[first_attempt], "attempt_2": b[second_attempt]}
            for a, b in zip(first[task_id], second[task_id], strict=True)
        ]
        for task_id in task_ids
    }


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
    task_ids: list[str],
) -> dict[str, Any]:
    rows = []
    for task_id in task_ids:
        hits1 = []
        hits2 = []
        for predicted, target in zip(submission[task_id], solutions[task_id], strict=True):
            top1 = predicted["attempt_1"] == target
            hits1.append(top1)
            hits2.append(top1 or predicted["attempt_2"] == target)
        rows.append(
            {
                "task_id": task_id,
                "query_count": len(hits1),
                "query_hits_top1": sum(hits1),
                "query_hits_top2": sum(hits2),
                "top1_points": sum(hits1) / len(hits1),
                "top2_points": sum(hits2) / len(hits2),
                "exact_top1": all(hits1),
                "exact_top2": all(hits2),
            }
        )
    return {
        "official_top1_points": sum(row["top1_points"] for row in rows),
        "official_top2_points": sum(row["top2_points"] for row in rows),
        "query_hits_top1": sum(row["query_hits_top1"] for row in rows),
        "query_hits_top2": sum(row["query_hits_top2"] for row in rows),
        "exact_top1_task_ids": [row["task_id"] for row in rows if row["exact_top1"]],
        "exact_top2_task_ids": [row["task_id"] for row in rows if row["exact_top2"]],
        "tasks": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-a", type=Path, required=True)
    parser.add_argument("--reports-a", type=Path, required=True)
    parser.add_argument("--submission-b", type=Path, required=True)
    parser.add_argument("--reports-b", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    a = load(args.submission_a)
    b = load(args.submission_b)
    task_ids = list(a)
    if list(b) != task_ids:
        raise ValueError("seed source task order differs")
    reports = [report_map(args.reports_a), report_map(args.reports_b)]
    selectors = {
        "seed_a": a,
        "seed_b": b,
        "cross_a1_b1": cross_source(a, b, task_ids, "attempt_1", "attempt_1"),
        "cross_a1_b2": cross_source(a, b, task_ids, "attempt_1", "attempt_2"),
        "cross_b1_a1": cross_source(b, a, task_ids, "attempt_1", "attempt_1"),
        "cross_b1_a2": cross_source(b, a, task_ids, "attempt_1", "attempt_2"),
        "cross_seed_vote_consensus": aggregate_votes([a, b], reports, task_ids),
    }
    # Every selector above is fully constructed before this offline scorer reads labels.
    solutions = load(args.solutions)
    scores = {name: score(value, solutions, task_ids) for name, value in selectors.items()}
    best = max(
        selectors,
        key=lambda name: (
            scores[name]["official_top2_points"],
            scores[name]["official_top1_points"],
            name == "cross_seed_vote_consensus",
        ),
    )
    args.output_dir.mkdir(parents=True)
    for name, value in selectors.items():
        (args.output_dir / f"submission_{name}.json").write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    report = {
        "protocol": "llada-two-seed-label-free-candidate-selector-v1",
        "selector_constructed_before_labels_loaded": True,
        "solutions_used_only_by_offline_scorer": True,
        "task_count": len(task_ids),
        "query_count": sum(len(a[task_id]) for task_id in task_ids),
        "sources": {
            "submission_a_sha256": sha256(args.submission_a),
            "reports_a_sha256": sha256(args.reports_a),
            "submission_b_sha256": sha256(args.submission_b),
            "reports_b_sha256": sha256(args.reports_b),
            "solutions_sha256": sha256(args.solutions),
            "script_sha256": sha256(Path(__file__).resolve()),
        },
        "scores": scores,
        "best_selector_posthoc": best,
        "best_selector_is_unbiased": False,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "AUDIT_COMPLETE").write_text("complete\n", encoding="utf-8")
    files = sorted(path for path in args.output_dir.iterdir() if path.name != "SHA256SUMS")
    (args.output_dir / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in files), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
