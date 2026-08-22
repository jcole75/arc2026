#!/usr/bin/env python3
"""Audit evaluation task-id overlap with pretraining family identifiers.

This is an identifier-level diagnostic, not a proof of semantic independence:
an absent task id can still have a transformation-equivalent family in the
pretraining corpus.  Candidate metrics therefore use the label
``identifier_absent`` rather than ``held_out``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def _identifier_tokens(identifier: str) -> set[str]:
    return set(re.split(r"[^0-9A-Za-z]+", identifier))


def _component(identifier: str) -> str:
    remainder = identifier.split(":", 1)[-1]
    return remainder.split("-", 1)[0]


def count_identifier_overlap(
    identifiers: Iterable[str], eval_task_ids: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Count pretraining families containing each exact delimited task id."""
    wanted = set(eval_task_ids)
    family_counts: Counter[str] = Counter()
    component_counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    for identifier in identifiers:
        matches = wanted & _identifier_tokens(identifier)
        for task_id in matches:
            family_counts[task_id] += 1
            component_counts[task_id][_component(identifier)] += 1
            if len(examples[task_id]) < 5:
                examples[task_id].append(identifier)
    return {
        task_id: {
            "family_count": family_counts[task_id],
            "component_counts": dict(sorted(component_counts[task_id].items())),
            "examples": examples[task_id],
        }
        for task_id in sorted(wanted)
    }


def _task_id(query: dict[str, Any], task_group: str) -> str | None:
    if query.get("task_group") != task_group:
        return None
    name = str(query["task_name"])
    return name.split("::", 1)[-1]


def score_candidate_slice(
    diagnostics: dict[str, Any],
    *,
    task_group: str,
    allowed_task_ids: set[str],
) -> dict[str, Any]:
    """Score a task-id slice with ARC task-macro weighting."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in diagnostics.get("queries", ()):  # one row per official query
        task_id = _task_id(query, task_group)
        if task_id in allowed_task_ids:
            by_task[task_id].append(query)
    missing = sorted(allowed_task_ids - by_task.keys())
    if missing:
        raise ValueError(f"candidate diagnostics missing task ids: {missing[:10]}")

    pass_ks = sorted(int(value) for value in diagnostics.get("pass_Ks", ()))
    if not pass_ks:
        raise ValueError("candidate diagnostics contain no pass_Ks")
    pass_metrics = {}
    for k in pass_ks:
        task_scores = []
        for queries in by_task.values():
            task_scores.append(
                statistics.fmean(
                    float(
                        query.get("correct_rank") is not None
                        and int(query["correct_rank"]) <= k
                    )
                    for query in queries
                )
            )
        pass_metrics[str(k)] = statistics.fmean(task_scores) if task_scores else None

    rows = [query for queries in by_task.values() for query in queries]
    covered = [query for query in rows if query.get("correct_rank") is not None]
    return {
        "task_count": len(by_task),
        "query_count": len(rows),
        "oracle_covered_queries": len(covered),
        "pass_metrics_task_macro": pass_metrics,
        "covered_queries": [
            {
                "task_name": query["task_name"],
                "query_index": int(query["query_index"]),
                "correct_rank": int(query["correct_rank"]),
            }
            for query in covered
        ],
    }


def analyze_overlap(
    *,
    identifiers: list[str],
    test_puzzles: dict[str, Any],
    task_group: str,
    candidate_diagnostics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    prefix = f"{task_group}::"
    task_ids = sorted(
        name.removeprefix(prefix)
        for name in test_puzzles
        if name.startswith(prefix)
    )
    if not task_ids:
        raise ValueError(f"test puzzles contain no tasks for group {task_group!r}")
    overlap = count_identifier_overlap(identifiers, task_ids)
    present = {task_id for task_id, row in overlap.items() if row["family_count"]}
    absent = set(task_ids) - present
    return {
        "format_version": 1,
        "audit_level": "exact_delimited_task_id",
        "task_group": task_group,
        "evaluation_task_count": len(task_ids),
        "identifier_present_task_count": len(present),
        "identifier_absent_task_count": len(absent),
        "identifier_absent_task_ids": sorted(absent),
        "overlap_by_task": overlap,
        "identifier_absent_candidate_metrics": {
            name: score_candidate_slice(
                diagnostics,
                task_group=task_group,
                allowed_task_ids=absent,
            )
            for name, diagnostics in candidate_diagnostics.items()
        },
        "claim_boundary": (
            "Identifier absence is not semantic or transformation-aware "
            "deduplication and must not be called proven held-out evaluation."
        ),
    }


def _candidate_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must be NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("candidate must be NAME=PATH")
    return name, Path(path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identifiers", type=Path, required=True)
    parser.add_argument("--test-puzzles", type=Path, required=True)
    parser.add_argument("--task-group", required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        type=_candidate_argument,
        metavar="NAME=PATH",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    candidates = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in args.candidate
    }
    if len(candidates) != len(args.candidate):
        raise ValueError("candidate arm names must be unique")
    result = analyze_overlap(
        identifiers=json.loads(args.identifiers.read_text(encoding="utf-8")),
        test_puzzles=json.loads(args.test_puzzles.read_text(encoding="utf-8")),
        task_group=args.task_group,
        candidate_diagnostics=candidates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
