#!/usr/bin/env python3
"""Score frozen W512 rankings for preregistered deployment source groups.

The ranker is frozen without ARC solution labels.  This controller-only scorer
opens solutions only after validating the ranking receipt, then preserves the
primary candidate as attempt 1 and chooses at most one distinct candidate from
each explicitly allowed source group for attempt 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate["origins"]}


def metric(rows: list[tuple[int, int]]) -> dict[str, float | int]:
    points = sum(hits / count for hits, count in rows)
    return {
        "official_points": points,
        "official_task_macro": points / len(rows),
        "fully_solved_tasks": sum(hits == count for hits, count in rows),
        "query_hits": sum(hits for hits, _ in rows),
        "task_count": len(rows),
        "query_count": sum(count for _, count in rows),
    }


def main() -> int:  # noqa: PLR0912 - validation is deliberately fail closed
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    rankings = load(args.rankings)
    receipt = load(args.receipt)
    bank = load(args.candidate_bank)
    split = load(args.split)

    contract = plan["ranking_input"]
    if sha256(args.rankings) != receipt["rankings_sha256"]:
        raise ValueError("ranking receipt mismatch")
    if receipt["status"] != "formula_rankings_frozen_without_query_labels":
        raise ValueError("rankings are not a frozen label-free artifact")
    if receipt["selection_used_solution_labels"] is not False:
        raise ValueError("ranking receipt used solution labels")
    if rankings["selection_used_solution_labels"] is not False:
        raise ValueError("rankings used solution labels")
    if sha256(args.candidate_bank) != contract["candidate_bank_sha256"]:
        raise ValueError("candidate-bank hash mismatch")
    if sha256(args.split) != contract["paired_split_sha256"]:
        raise ValueError("paired-split hash mismatch")
    if bank["solutions_present"] is not False:
        raise ValueError("candidate bank contains solutions")
    if bank["selection_used_solution_labels"] is not False:
        raise ValueError("candidate bank used solution labels")
    if rankings["candidate_bank_sha256"] != contract["candidate_bank_sha256"]:
        raise ValueError("ranking candidate-bank mismatch")
    if rankings["task_ids"] != bank["task_ids"]:
        raise ValueError("ranking task order differs from candidate bank")

    formula = plan["selection"]["fixed_formula"]
    if formula not in rankings["formula_order"]:
        raise ValueError("fixed formula absent from frozen rankings")
    primary_source = plan["selection"]["primary_source"]
    source_names = {str(row["name"]) for row in bank["sources"]}
    if primary_source not in source_names:
        raise ValueError("primary source is absent from candidate bank")

    groups = plan["source_groups"]
    if not groups:
        raise ValueError("at least one source group is required")
    group_names = [str(group["name"]) for group in groups]
    if len(group_names) != len(set(group_names)):
        raise ValueError("source group names are not unique")
    for group in groups:
        members = [str(value) for value in group["sources"]]
        if not members or len(members) != len(set(members)):
            raise ValueError(f"invalid members for source group {group['name']}")
        if not set(members) <= source_names:
            raise ValueError(f"unknown source in group {group['name']}")
        if primary_source in members:
            raise ValueError("primary source cannot also be an extra source")

    # Solution access begins only after every label-free artifact and deployment
    # choice above has been validated.
    solutions = load(args.solutions)
    if sha256(args.solutions) != plan["scoring"]["solution_sha256"]:
        raise ValueError("solution hash mismatch")

    metric_names = ("primary_top1", "hybrid_top2", "candidate_oracle")
    per_group: dict[str, dict[str, dict[str, tuple[int, int]]]] = {
        name: {
            task_id: {metric_name: (0, 0) for metric_name in metric_names}
            for task_id in bank["task_ids"]
        }
        for name in group_names
    }
    coverage = {
        name: {"queries_with_distinct_candidate": 0, "unique_candidate_hashes": set()}
        for name in group_names
    }

    for task_id in bank["task_ids"]:
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = {
                candidate["candidate_sha256"]: candidate
                for candidate in bank_query["candidates"]
            }
            order = rankings["tasks"][task_id][query_index]["formulas"][formula]
            if set(order) != set(candidates) or len(order) != len(candidates):
                raise ValueError(f"candidate-order mismatch: {task_id}/{query_index}")
            primary_candidate = next(
                (
                    candidate
                    for candidate in candidates.values()
                    if primary_source in candidate_sources(candidate)
                ),
                None,
            )
            primary = (
                primary_candidate["grid"]
                if primary_candidate is not None
                else bank_query["input"]
            )
            gold = solutions[task_id][query_index]

            for group in groups:
                name = str(group["name"])
                members = {str(value) for value in group["sources"]}
                eligible = [
                    candidate_hash
                    for candidate_hash in order
                    if candidate_sources(candidates[candidate_hash]) & members
                ]
                second_hash = next(
                    (
                        candidate_hash
                        for candidate_hash in eligible
                        if candidates[candidate_hash]["grid"] != primary
                    ),
                    None,
                )
                second = candidates[second_hash]["grid"] if second_hash else primary
                if second_hash is not None:
                    coverage[name]["queries_with_distinct_candidate"] += 1
                    coverage[name]["unique_candidate_hashes"].add(second_hash)
                oracle = primary == gold or any(
                    candidates[candidate_hash]["grid"] == gold
                    for candidate_hash in eligible
                )
                checks = {
                    "primary_top1": primary == gold,
                    "hybrid_top2": primary == gold or second == gold,
                    "candidate_oracle": oracle,
                }
                for metric_name, correct in checks.items():
                    hits, count = per_group[name][task_id][metric_name]
                    per_group[name][task_id][metric_name] = (
                        hits + int(correct),
                        count + 1,
                    )

    panels = {
        "dev15": [str(value) for value in split["dev_task_ids"]],
        "confirm15": [str(value) for value in split["confirm_task_ids"]],
    }
    panels["full30"] = panels["dev15"] + panels["confirm15"]
    results = {
        group_name: {
            panel_name: {
                metric_name: metric(
                    [
                        per_group[group_name][task_id][metric_name]
                        for task_id in task_ids
                    ]
                )
                for metric_name in metric_names
            }
            for panel_name, task_ids in panels.items()
        }
        for group_name in group_names
    }
    for group_name in group_names:
        coverage[group_name]["unique_candidate_count"] = len(
            coverage[group_name].pop("unique_candidate_hashes")
        )

    selected_group = plan["selection"]["fixed_source_group"]
    if selected_group not in results:
        raise ValueError("fixed source group absent from plan")
    selected = results[selected_group]
    full_primary = selected["full30"]["primary_top1"]
    full_hybrid = selected["full30"]["hybrid_top2"]
    delta = {
        key: full_hybrid[key] - full_primary[key]
        for key in ("official_points", "fully_solved_tasks", "query_hits")
    }
    payload = {
        "format_version": 1,
        "protocol": "w512-frozen-grouped-source-policy-score-v1",
        "rankings_frozen_before_solution_access": True,
        "source_group_fixed_before_solution_access": True,
        "confirmation_labels_used_for_selection": False,
        "plan_sha256": sha256(args.plan),
        "rankings_sha256": sha256(args.rankings),
        "candidate_bank_sha256": sha256(args.candidate_bank),
        "solution_sha256": sha256(args.solutions),
        "fixed_formula": formula,
        "fixed_source_group": selected_group,
        "coverage": coverage,
        "groups": results,
        "selected": selected,
        "full30_delta": delta,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "fixed_formula": formula,
                "fixed_source_group": selected_group,
                "dev15": selected["dev15"]["hybrid_top2"],
                "confirm15": selected["confirm15"]["hybrid_top2"],
                "full30": selected["full30"]["hybrid_top2"],
                "full30_delta": delta,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
