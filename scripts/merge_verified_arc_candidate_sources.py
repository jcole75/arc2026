#!/usr/bin/env python3
"""Merge ARC candidate sources, preferring whole-task training-verified programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    return payload.get("records", payload) if isinstance(payload, dict) else payload


def verified_tasks(records: list[dict[str, Any]], challenges: dict[str, Any]) -> set[str]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(str(row.get("task_id")), []).append(row)
    verified = set()
    for task_id, task in challenges.items():
        rows = grouped.get(task_id, [])
        indices = {int(row.get("test_index", -1)) for row in rows}
        if indices == set(range(len(task.get("test", [])))) and all(
            row.get("training_ok_final") is True for row in rows
        ):
            verified.add(task_id)
    return verified


def merge_sources(
    challenges: dict[str, Any],
    sources: list[tuple[dict[str, Any], set[str]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    merged: dict[str, Any] = {}
    receipt: dict[str, Any] = {"tasks": {}}
    for task_id, task in challenges.items():
        task_rows = []
        source_verified = [task_id in verified for _, verified in sources]
        for query_index in range(len(task.get("test", []))):
            ranked: list[tuple[bool, int, str, Any]] = []
            for source_index, (submission, _) in enumerate(sources):
                rows = submission.get(task_id, [])
                if query_index >= len(rows):
                    continue
                for slot in ("attempt_1", "attempt_2"):
                    grid = rows[query_index].get(slot)
                    if grid is not None:
                        ranked.append((source_verified[source_index], source_index, slot, grid))
            ranked.sort(key=lambda item: (not item[0], item[1], item[2]))
            selected = []
            seen = set()
            for verified, source_index, slot, grid in ranked:
                key = json.dumps(grid, separators=(",", ":"))
                if key in seen:
                    continue
                seen.add(key)
                selected.append({
                    "grid": grid,
                    "verified": verified,
                    "source_index": source_index,
                    "source_slot": slot,
                })
                if len(selected) == 2:
                    break
            while len(selected) < 2:
                selected.append({
                    "grid": [[0]], "verified": False,
                    "source_index": None, "source_slot": "empty_fallback",
                })
            task_rows.append({
                "attempt_1": selected[0]["grid"],
                "attempt_2": selected[1]["grid"],
            })
            receipt["tasks"].setdefault(task_id, []).append({
                "query_index": query_index,
                "selected": [{k: v for k, v in row.items() if k != "grid"} for row in selected],
            })
        merged[task_id] = task_rows
    return merged, receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--submission", type=Path, action="append", required=True)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if len(args.submission) != len(args.records):
        raise SystemExit("Each submission must have one records file")
    challenges = json.loads(args.challenges.read_text())
    sources = []
    receipt_sources = []
    for submission_path, records_path in zip(args.submission, args.records):
        submission = json.loads(submission_path.read_text())
        verified = verified_tasks(load_records(records_path), challenges)
        sources.append((submission, verified))
        receipt_sources.append({
            "submission": str(submission_path),
            "records": str(records_path),
            "verified_task_ids": sorted(verified),
        })
    merged, receipt = merge_sources(challenges, sources)
    receipt["sources"] = receipt_sources
    receipt["selection_uses_query_labels"] = False
    args.output.write_text(json.dumps(merged, indent=2) + "\n")
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
