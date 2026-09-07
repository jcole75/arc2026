#!/usr/bin/env python3
"""Build a label-free frozen W512 hybrid submission for selected sources."""

from __future__ import annotations

import argparse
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


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate["origins"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--formula", required=True)
    parser.add_argument("--primary-source", required=True)
    parser.add_argument("--extra-source", action="append", default=[])
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    bank = load(args.candidate_bank)
    rankings = load(args.rankings)
    if bank.get("selection_used_solution_labels") is not False:
        raise SystemExit("candidate bank was not frozen label-free")
    if bank.get("solutions_present") is not False:
        raise SystemExit("candidate bank contains solutions")
    if rankings.get("selection_used_solution_labels") is not False:
        raise SystemExit("rankings used solution labels")
    if args.formula not in rankings["formula_order"]:
        raise SystemExit("formula missing from frozen rankings")

    task_ids = [str(value) for value in args.task_id]
    if len(task_ids) != len(set(task_ids)) or not set(task_ids) <= set(bank["task_ids"]):
        raise SystemExit("task panel drift")
    allowed = {args.primary_source, *[str(value) for value in args.extra_source]}
    available = {str(source["name"]) for source in bank["sources"]}
    if not allowed <= available:
        raise SystemExit("requested source missing from candidate bank")

    submission: dict[str, list[dict[str, Any]]] = {}
    selections = []
    for task_id in task_ids:
        submission[task_id] = []
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = bank_query["candidates"]
            by_hash = {candidate["candidate_sha256"]: candidate for candidate in candidates}
            primary = next(
                (
                    candidate
                    for candidate in candidates
                    if args.primary_source in source_names(candidate)
                ),
                None,
            )
            primary_grid = primary["grid"] if primary else bank_query["input"]
            order = rankings["tasks"][task_id][query_index]["formulas"][args.formula]
            if set(order) != set(by_hash) or len(order) != len(by_hash):
                raise SystemExit(f"candidate order mismatch: {task_id}/{query_index}")
            eligible = [
                candidate_hash
                for candidate_hash in order
                if source_names(by_hash[candidate_hash]) & allowed
            ]
            second_hash = next(
                (
                    candidate_hash
                    for candidate_hash in eligible
                    if by_hash[candidate_hash]["grid"] != primary_grid
                ),
                None,
            )
            second_grid = by_hash[second_hash]["grid"] if second_hash else primary_grid
            submission[task_id].append(
                {"attempt_1": primary_grid, "attempt_2": second_grid}
            )
            selections.append(
                {
                    "task_id": task_id,
                    "query_index": query_index,
                    "primary_candidate_sha256": (
                        primary["candidate_sha256"] if primary else None
                    ),
                    "second_candidate_sha256": second_hash,
                    "eligible_candidate_count": len(eligible),
                }
            )

    atomic_json(args.output, submission)
    atomic_json(
        args.receipt,
        {
            "schema_version": "w512-frozen-hybrid-submission-v1",
            "candidate_bank_sha256": sha256(args.candidate_bank),
            "rankings_sha256": sha256(args.rankings),
            "formula": args.formula,
            "primary_source": args.primary_source,
            "extra_sources": sorted(str(value) for value in args.extra_source),
            "task_ids": task_ids,
            "submission_sha256": sha256(args.output),
            "selection_used_solution_labels": False,
            "test_labels_accessed": False,
            "selections": selections,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
