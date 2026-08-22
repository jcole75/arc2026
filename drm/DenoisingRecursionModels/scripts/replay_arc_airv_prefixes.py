#!/usr/bin/env python3
"""Replay smaller AIRV budgets from one saved maximum-budget evaluation.

The ARC evaluator can optionally persist one label-free record per generated
view.  This utility takes deterministic identifier prefixes from those records
and reconstructs the ordinary vote-first pass metrics without another model
forward.  ``AIRV-N`` retains the identity view plus up to ``N`` augmented
views, matching ``build_arc_eval_suite.py --num-aug N``.

This is an evaluation replay, not a label-free selector: correctness flags are
read from the already produced candidate diagnostics solely to score the fixed
prefixes.  It currently supports the default vote-first ranking only.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


QueryKey = tuple[str, str]


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _query_key(record: dict[str, Any]) -> QueryKey:
    return str(record["task_name"]), str(record["input_hash"])


def _rank_prefix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[str, list[float]] = {}
    for record in records:
        prediction_hash = str(record["prediction_hash"])
        score = float(record["generator_score"])
        if not math.isfinite(score):
            raise ValueError("view diagnostics contain a non-finite generator score")
        aggregate = stats.setdefault(prediction_hash, [0.0, 0.0])
        aggregate[0] += 1.0
        aggregate[1] += score
    ranked = [
        {
            "prediction_hash": prediction_hash,
            "vote_count": int(values[0]),
            "mean_score": values[1] / values[0],
        }
        for prediction_hash, values in stats.items()
    ]
    # Python's stable sort preserves first-view order under exact ties, matching
    # the evaluator's insertion-ordered candidate map.
    ranked.sort(
        key=lambda candidate: (
            candidate["vote_count"], candidate["mean_score"]
        ),
        reverse=True,
    )
    return ranked


def replay_airv_prefixes(
    view_diagnostics: dict[str, Any],
    candidate_diagnostics: dict[str, Any],
    prefix_budgets: Iterable[int],
    pass_cutoffs: Iterable[int] = (1, 2, 5, 10, 32),
) -> dict[str, Any]:
    if view_diagnostics.get("contains_query_labels") is not False:
        raise ValueError("view diagnostics must explicitly be label-free")
    if view_diagnostics.get("ranking_applied") is not False:
        raise ValueError("view diagnostics must contain unranked raw views")
    if candidate_diagnostics.get("candidate_ranking", "votes") != "votes":
        raise ValueError("AIRV prefix replay currently supports vote ranking only")

    budgets = sorted(set(int(value) for value in prefix_budgets))
    if not budgets or budgets[0] < 0:
        raise ValueError("prefix budgets must contain non-negative integers")
    fixed_cutoffs = sorted(set(int(value) for value in pass_cutoffs))
    if not fixed_cutoffs or fixed_cutoffs[0] <= 0:
        raise ValueError("pass cutoffs must contain positive integers")

    views_by_query: dict[QueryKey, list[dict[str, Any]]] = defaultdict(list)
    for record in view_diagnostics.get("records", []):
        views_by_query[_query_key(record)].append(record)
    for records in views_by_query.values():
        records.sort(
            key=lambda record: (
                int(record["puzzle_identifier"]), str(record["view_name"])
            )
        )

    query_specs: dict[QueryKey, dict[str, Any]] = {}
    task_query_counts: dict[str, int] = defaultdict(int)
    task_groups: dict[str, str | None] = {}
    for query in candidate_diagnostics.get("queries", []):
        input_hash = query.get("input_hash")
        if input_hash is None:
            raise ValueError("candidate diagnostics must include input_hash")
        key = (str(query["task_name"]), str(input_hash))
        if key in query_specs:
            raise ValueError(f"duplicate candidate query key: {key}")
        correct_hashes = {
            str(candidate["prediction_hash"])
            for candidate in query.get("ranked_candidates", [])
            if bool(candidate.get("is_correct"))
        }
        if len(correct_hashes) > 1:
            raise ValueError(f"multiple correct hashes for query: {key}")
        query_specs[key] = {
            "task_group": query.get("task_group"),
            "correct_hash": next(iter(correct_hashes), None),
            "candidate_count": int(query.get("candidate_count", -1)),
            "ranked_candidates": query.get("ranked_candidates", []),
        }
        task_query_counts[key[0]] += 1
        task_groups[key[0]] = query.get("task_group")

    if set(query_specs) != set(views_by_query):
        missing = sorted(set(query_specs) - set(views_by_query))[:5]
        extra = sorted(set(views_by_query) - set(query_specs))[:5]
        raise ValueError(
            f"query coverage mismatch: missing_views={missing}, extra_views={extra}"
        )

    max_target_records = budgets[-1] + 1
    full_replay_validated = all(
        len(records) <= max_target_records for records in views_by_query.values()
    )
    if full_replay_validated:
        for key, records in views_by_query.items():
            replayed = _rank_prefix(records)
            expected = query_specs[key]["ranked_candidates"]
            if query_specs[key]["candidate_count"] != len(replayed):
                raise ValueError(f"full replay candidate count mismatch for {key}")
            if len(expected) != len(replayed):
                raise ValueError(
                    f"candidate diagnostics are truncated for full replay: {key}"
                )
            for observed, reference in zip(replayed, expected):
                if (
                    observed["prediction_hash"]
                    != str(reference["prediction_hash"])
                    or observed["vote_count"] != int(reference["vote_count"])
                    or not math.isclose(
                        observed["mean_score"],
                        float(reference["mean_score"]),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ):
                    raise ValueError(f"full replay ranking mismatch for {key}")

    rows: list[dict[str, Any]] = []
    for budget in budgets:
        target_records = budget + 1
        # Preserve the canonical reporting depths at every AIRV budget, even
        # when a cutoff exceeds the number of retained views (the evaluator
        # has the same semantics: pass@K then equals all-candidate coverage).
        # The budget itself is additionally reported so AIRV-64/128 retains
        # its natural maximum-depth result without losing pass@32.
        cutoffs = sorted(set((*fixed_cutoffs, budget)))
        cutoffs = [cutoff for cutoff in cutoffs if cutoff > 0]
        task_hits = {
            task_name: {cutoff: 0 for cutoff in cutoffs}
            for task_name in task_query_counts
        }
        retained_counts: list[int] = []

        for key, spec in query_specs.items():
            retained = views_by_query[key][:target_records]
            retained_counts.append(len(retained))
            ranked = _rank_prefix(retained)
            correct_hash = spec["correct_hash"]
            for cutoff in cutoffs:
                task_hits[key[0]][cutoff] += int(
                    correct_hash is not None
                    and any(
                        candidate["prediction_hash"] == correct_hash
                        for candidate in ranked[:cutoff]
                    )
                )

        def task_macro(tasks: list[str], cutoff: int) -> float:
            return sum(
                task_hits[task][cutoff] / task_query_counts[task]
                for task in tasks
            ) / len(tasks)

        all_tasks = sorted(task_query_counts)
        groups = sorted(
            {group for group in task_groups.values() if group is not None}
        )
        row: dict[str, Any] = {
            "airv_budget": budget,
            "target_views_including_identity": target_records,
            "query_count": len(query_specs),
            "task_count": len(all_tasks),
            "retained_view_count_min": min(retained_counts),
            "retained_view_count_max": max(retained_counts),
            "pass": {
                f"pass@{cutoff}": task_macro(all_tasks, cutoff)
                for cutoff in cutoffs
            },
            "groups": {},
        }
        for group in groups:
            tasks = sorted(
                task for task, task_group in task_groups.items()
                if task_group == group
            )
            row["groups"][group] = {
                "task_count": len(tasks),
                "pass": {
                    f"pass@{cutoff}": task_macro(tasks, cutoff)
                    for cutoff in cutoffs
                },
            }
        rows.append(row)

    return {
        "format_version": 1,
        "protocol": "deterministic per-query puzzle-identifier prefixes",
        "airv_semantics": "identity view plus up to N augmented views",
        "additional_model_forwards": 0,
        "uses_query_labels_for_selection": False,
        "uses_query_labels_for_scoring": True,
        "fixed_pass_cutoffs": fixed_cutoffs,
        "full_replay_validated": full_replay_validated,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view-diagnostics", type=Path, required=True)
    parser.add_argument("--candidate-diagnostics", type=Path, required=True)
    parser.add_argument("--prefix-budgets", type=int, nargs="+", required=True)
    parser.add_argument(
        "--pass-k",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 32],
        help="Fixed pass cutoffs to report for every replayed AIRV budget.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = replay_airv_prefixes(
        _read_json(args.view_diagnostics),
        _read_json(args.candidate_diagnostics),
        args.prefix_budgets,
        args.pass_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
