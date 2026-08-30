#!/usr/bin/env python3
"""Independently audit a terminal nested-AIRV result.

This intentionally does not import the evaluator.  It recomputes canonical
candidate voting and ARC task-macro scoring from the serialized result, then
checks the result against the frozen challenge/solution files and, when
provided, the isolated scratch tree.

AIRV is label-safe when solutions are deferred until aggregation, but it is not
the separate "strict no-test-execution" protocol: candidate programs may be
executed on the unlabeled test input before their outputs are committed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any


Grid = list[list[int]]


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def canonical_grid(value: Any) -> Grid | None:
    if not isinstance(value, list) or not value:
        return None
    result: Grid = []
    width: int | None = None
    for row in value:
        if not isinstance(row, list) or not row:
            return None
        try:
            normalized = [int(cell) for cell in row]
        except (TypeError, ValueError):
            return None
        if any(cell < 0 or cell > 9 for cell in normalized):
            return None
        if width is None:
            width = len(normalized)
        elif len(normalized) != width:
            return None
        result.append(normalized)
    return result


def grids_equal(left: Any, right: Any) -> bool:
    left_grid = canonical_grid(left)
    right_grid = canonical_grid(right)
    return left_grid is not None and left_grid == right_grid


def optional_grids_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return grids_equal(left, right)


def vote_top2(candidates: list[Any]) -> tuple[Grid | None, Grid | None, dict[str, Any]]:
    """Reproduce the evaluator's stable count-then-first-seen ordering."""
    valid = [grid for value in candidates if (grid := canonical_grid(value)) is not None]
    if not valid:
        return None, None, {
            "vote_counts": {},
            "total_valid_views": 0,
            "unique_candidates": 0,
        }

    counts: Counter[str] = Counter()
    key_to_grid: dict[str, Grid] = {}
    first_seen: dict[str, int] = {}
    for index, grid in enumerate(valid):
        key = json.dumps(grid)
        if key not in key_to_grid:
            key_to_grid[key] = grid
            first_seen[key] = index
        counts[key] += 1

    keys = sorted(counts, key=lambda key: (-counts[key], first_seen[key]))
    first = key_to_grid[keys[0]]
    second = key_to_grid[keys[1]] if len(keys) > 1 else first
    info = {
        "vote_counts": {key: counts[key] for key in keys},
        "unique_candidates": len(keys),
        "total_valid_views": len(valid),
        "attempt_1_votes": counts[keys[0]],
        "attempt_2_votes": counts[keys[1]] if len(keys) > 1 else counts[keys[0]],
    }
    return first, second, info


def add_issue(issues: list[str], condition: bool, message: str) -> None:
    if not condition:
        issues.append(message)


def audit_scratch(
    scratch_root: Path,
    expected_queries: set[tuple[str, int]],
    expected_views: list[str],
    issues: list[str],
) -> dict[str, Any]:
    expected_dirs = {
        f"scratch_{task_id}_{test_index}_{view}"
        for task_id, test_index in expected_queries
        for view in expected_views
    }
    actual_dirs = {path.name for path in scratch_root.iterdir() if path.is_dir()}
    add_issue(
        issues,
        actual_dirs == expected_dirs,
        "scratch directory set differs from the frozen query/view product",
    )

    invalid_arc_data: list[str] = []
    for dirname in sorted(expected_dirs & actual_dirs):
        arc_path = scratch_root / dirname / "arc_data.json"
        if not arc_path.is_file():
            invalid_arc_data.append(f"{dirname}: missing arc_data.json")
            continue
        try:
            data = json.loads(arc_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            invalid_arc_data.append(f"{dirname}: unreadable JSON: {exc}")
            continue
        if set(data) != {"train", "test_input"}:
            invalid_arc_data.append(f"{dirname}: keys={sorted(data)}")
            continue
        if not isinstance(data["train"], list) or any(
            not isinstance(example, dict) or set(example) != {"input", "output"}
            for example in data["train"]
        ):
            invalid_arc_data.append(f"{dirname}: invalid training examples")
            continue
        if canonical_grid(data["test_input"]) is None:
            invalid_arc_data.append(f"{dirname}: invalid test_input")

    add_issue(
        issues,
        not invalid_arc_data,
        f"scratch arc_data contract violations: {invalid_arc_data[:5]}",
    )
    return {
        "expected_directories": len(expected_dirs),
        "actual_directories": len(actual_dirs),
        "arc_data_contract_violations": invalid_arc_data,
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    payload = json.loads(args.result.read_text())
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    summary = payload.get("summary") or {}
    records = payload.get("records") or []

    expected_task_ids = parse_csv(args.expected_task_ids)
    expected_views = parse_csv(args.expected_views)
    expected_queries = {
        (task_id, test_index)
        for task_id in expected_task_ids
        for test_index in range(len(challenges[task_id]["test"]))
    }
    issues: list[str] = []
    add_issue(issues, set(expected_task_ids) <= set(challenges), "task missing from challenges")
    add_issue(issues, set(expected_task_ids) <= set(solutions), "task missing from solutions")
    add_issue(issues, summary.get("mode") == "nested_airv", "summary mode is not nested_airv")
    add_issue(
        issues,
        summary.get("task_ids") == expected_task_ids,
        "summary task_ids differ from the frozen ordered task list",
    )
    add_issue(
        issues,
        summary.get("outer_views") == expected_views,
        "summary outer_views differ from the frozen ordered view list",
    )
    add_issue(
        issues,
        int(summary.get("consensus_min_votes", -1)) == args.expected_consensus_min_votes,
        "summary consensus threshold differs from the frozen threshold",
    )
    add_issue(
        issues,
        summary.get("defer_solutions_until_scoring") is True,
        "solution labels were not declared deferred until scoring",
    )
    if args.require_filesystem_sandboxed:
        add_issue(
            issues,
            summary.get("filesystem_sandboxed") is True,
            "summary does not attest filesystem sandboxing",
        )

    by_query: dict[tuple[str, int], dict[str, Any]] = {}
    duplicate_queries: list[str] = []
    forbidden_hits: list[str] = []
    forbidden_pattern = re.compile(
        r"https?://|/(?:home|media|lambda|root)/|\b(?:curl|wget)\s|\brequests\.|\bsocket\."
    )
    aggregate_tokens: Counter[str] = Counter()
    view_errors = 0
    view_seconds = 0.0

    for record in records:
        key = (str(record.get("task_id")), int(record.get("test_index", -1)))
        if key in by_query:
            duplicate_queries.append(f"{key[0]}:{key[1]}")
        by_query[key] = record

    add_issue(issues, not duplicate_queries, f"duplicate query records: {duplicate_queries}")
    add_issue(
        issues,
        set(by_query) == expected_queries,
        "record query set differs from the frozen challenges",
    )

    recomputed_records: list[dict[str, Any]] = []
    task_points: defaultdict[str, list[bool]] = defaultdict(list)
    for key in sorted(expected_queries):
        record = by_query.get(key)
        if record is None:
            continue
        task_id, test_index = key
        gold = solutions[task_id][test_index]
        add_issue(issues, grids_equal(record.get("gold"), gold), f"{task_id}:{test_index} gold mismatch")

        views = record.get("airv_views") or []
        view_names = [str(view.get("view")) for view in views]
        add_issue(
            issues,
            len(view_names) == len(expected_views)
            and set(view_names) == set(expected_views),
            f"{task_id}:{test_index} AIRV views differ from the frozen set",
        )
        candidates: list[Any] = []
        usage: Counter[str] = Counter()
        seconds = 0.0
        for view in views:
            view_name = str(view.get("view"))
            add_issue(
                issues,
                str(view.get("task_id")) == task_id
                and int(view.get("test_index", -1)) == test_index,
                f"{task_id}:{test_index}:{view_name} identity mismatch",
            )
            if args.require_filesystem_sandboxed:
                add_issue(
                    issues,
                    view.get("filesystem_sandboxed") is True,
                    f"{task_id}:{test_index}:{view_name} lacks sandbox attestation",
                )
            first = canonical_grid(view.get("canonical_att1"))
            second = canonical_grid(view.get("canonical_att2"))
            if first is not None:
                candidates.append(first)
            if second is not None and second != first:
                candidates.append(second)
            seconds += float(view.get("seconds") or 0.0)
            view_seconds += float(view.get("seconds") or 0.0)
            if view.get("error"):
                view_errors += 1
            for token_key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                token_value = int((view.get("usage") or {}).get(token_key) or 0)
                usage[token_key] += token_value
                aggregate_tokens[token_key] += token_value
            for index, tool_event in enumerate(view.get("tool_trace") or []):
                arguments = str(tool_event.get("arguments") or "")
                if forbidden_pattern.search(arguments):
                    forbidden_hits.append(
                        f"{task_id}:{test_index}:{view_name}:tool[{index}]"
                    )

        first, second, voting = vote_top2(candidates)
        top1 = grids_equal(first, gold)
        top2 = top1 or grids_equal(second, gold)
        votes = int(voting.get("attempt_1_votes") or 0)
        accepted = votes >= args.expected_consensus_min_votes
        task_points[task_id].append(top2)

        add_issue(
            issues,
            optional_grids_equal(record.get("attempt_1"), first),
            f"{task_id}:{test_index} attempt_1 mismatch",
        )
        add_issue(
            issues,
            optional_grids_equal(record.get("attempt_2"), second),
            f"{task_id}:{test_index} attempt_2 mismatch",
        )
        add_issue(issues, record.get("voting_info") == voting, f"{task_id}:{test_index} voting_info mismatch")
        add_issue(issues, record.get("top1_correct") is top1, f"{task_id}:{test_index} top1 flag mismatch")
        add_issue(issues, record.get("top2_correct") is top2, f"{task_id}:{test_index} top2 flag mismatch")
        add_issue(issues, record.get("correct") is top2, f"{task_id}:{test_index} correct flag mismatch")
        add_issue(
            issues,
            int(record.get("consensus_votes", -1)) == votes,
            f"{task_id}:{test_index} consensus vote mismatch",
        )
        add_issue(
            issues,
            record.get("consensus_accepted") is accepted,
            f"{task_id}:{test_index} consensus flag mismatch",
        )
        add_issue(issues, round(seconds, 2) == float(record.get("seconds")), f"{task_id}:{test_index} seconds mismatch")
        add_issue(issues, dict(usage) == (record.get("usage") or {}), f"{task_id}:{test_index} usage mismatch")
        recomputed_records.append(
            {
                "task_id": task_id,
                "test_index": test_index,
                "top1_correct": top1,
                "top2_correct": top2,
                "consensus_votes": votes,
                "consensus_accepted": accepted,
                "valid_candidates": int(voting.get("total_valid_views") or 0),
            }
        )

    if args.fail_on_forbidden_access:
        add_issue(issues, not forbidden_hits, f"forbidden access patterns: {forbidden_hits[:10]}")

    query_top1 = sum(item["top1_correct"] for item in recomputed_records)
    query_top2 = sum(item["top2_correct"] for item in recomputed_records)
    task_exact_top1 = sum(
        all(item["top1_correct"] for item in recomputed_records if item["task_id"] == task_id)
        for task_id in expected_task_ids
    )
    task_exact_top2 = sum(all(values) for values in task_points.values())
    official_macro = sum(sum(values) / len(values) for values in task_points.values())
    consensus_accepted = sum(item["consensus_accepted"] for item in recomputed_records)

    summary_checks = {
        "tasks": len(expected_task_ids),
        "queries": len(expected_queries),
        "task_exact": task_exact_top2,
        "task_exact_top1": task_exact_top1,
        "query_exact": query_top2,
        "query_exact_top1": query_top1,
        "consensus_queries_accepted": consensus_accepted,
    }
    for field, expected in summary_checks.items():
        add_issue(issues, summary.get(field) == expected, f"summary {field} mismatch")

    scratch_report = None
    if args.scratch_root:
        scratch_report = audit_scratch(
            args.scratch_root, expected_queries, expected_views, issues
        )

    return {
        "ok": not issues,
        "issues": issues,
        "result": str(args.result.resolve()),
        "protocol": {
            "solution_labels_deferred_until_scoring": summary.get("defer_solutions_until_scoring") is True,
            "candidate_execution_on_unlabeled_test_input_allowed": True,
            "strict_no_test_execution": False,
            "filesystem_sandboxed": summary.get("filesystem_sandboxed"),
            "forbidden_tool_argument_hits": forbidden_hits,
        },
        "coverage": {
            "tasks": len(expected_task_ids),
            "queries": len(expected_queries),
            "views_per_query": len(expected_views),
            "rollouts": len(expected_queries) * len(expected_views),
        },
        "scores": {
            "official_task_macro_points": official_macro,
            "official_task_macro_denominator": len(expected_task_ids),
            "task_exact_top1": task_exact_top1,
            "task_exact_top2": task_exact_top2,
            "query_exact_top1": query_top1,
            "query_exact_top2": query_top2,
            "consensus_queries_accepted": consensus_accepted,
        },
        "runtime": {
            "reported_wall_seconds": summary.get("elapsed_s"),
            "summed_view_seconds": round(view_seconds, 2),
            "view_errors": view_errors,
            "usage": dict(aggregate_tokens),
        },
        "scratch": scratch_report,
        "records": recomputed_records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--expected-task-ids", required=True)
    parser.add_argument("--expected-views", required=True)
    parser.add_argument("--expected-consensus-min-votes", type=int, required=True)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--require-filesystem-sandboxed", action="store_true")
    parser.add_argument("--fail-on-forbidden-access", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit(args)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        sys.stdout.write(rendered)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
