#!/usr/bin/env python3
"""Freeze a label-free ARC candidate bank for reverse-reconstruction ranking.

This program deliberately accepts only challenge inputs, a preselected panel,
and completed generator artifacts.  It has no solutions argument and never
scores candidates while constructing the bank.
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


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and 1 <= len(value) <= 30
        and all(isinstance(row, list) for row in value)
        and len({len(row) for row in value}) == 1
        and 1 <= len(value[0]) <= 30
        and all(
            isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9
            for row in value
            for cell in row
        )
    )


def canonical_grid(grid: list[list[int]]) -> str:
    return json.dumps(grid, separators=(",", ":"))


def task_artifacts(root: Path, task_id: str) -> tuple[Path, Path]:
    task_root = root / task_id
    submission = task_root / "submission.json"
    records = task_root / "records.json"
    if not submission.is_file() or not records.is_file():
        raise FileNotFoundError(
            f"candidate source lacks task artifacts for {task_id}: {root}"
        )
    return submission, records


def active_attempt_sources(records_payload: dict[str, Any]) -> dict[int, dict[str, str]]:
    rows = records_payload.get("records")
    if not isinstance(rows, list):
        raise ValueError("records payload must contain a records list")
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("test_index"), int):
            raise ValueError("records contain an invalid test_index")
        test_index = int(row["test_index"])
        if test_index in result:
            raise ValueError(f"duplicate record for test_index={test_index}")
        result[test_index] = {
            attempt: str(source)
            for attempt in ("attempt_1", "attempt_2")
            if (source := row.get(f"{attempt}_source"))
        }
    return result


def parse_source(value: str) -> tuple[str, Path]:
    name, separator, root = value.partition("=")
    if not separator or not name.strip() or not root.strip():
        raise argparse.ArgumentTypeError("source must be NAME=/absolute/task/root")
    path = Path(root).resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"source root is not a directory: {path}")
    return name.strip(), path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-key", default="dev_task_ids")
    parser.add_argument("--source", action="append", type=parse_source, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    challenges = load_json(args.challenges)
    panel = load_json(args.panel)
    task_ids = [str(value) for value in panel[args.panel_key]]
    if len(task_ids) != len(set(task_ids)) or not task_ids:
        raise ValueError("panel task IDs must be nonempty and unique")
    if panel.get("selection_used_solution_labels") is not False:
        raise ValueError("panel is not explicitly label-free")
    if any(task_id not in challenges for task_id in task_ids):
        raise ValueError("panel contains tasks absent from challenges")

    source_rows = []
    tasks: dict[str, list[dict[str, Any]]] = {}
    artifact_rows: list[dict[str, str]] = []
    for name, root in args.source:
        source_rows.append({"name": name, "root": str(root)})

    for task_id in task_ids:
        query_count = len(challenges[task_id]["test"])
        loaded_sources: list[
            tuple[str, list[dict[str, Any]], dict[int, dict[str, str]]]
        ] = []
        for source_name, root in args.source:
            submission_path, records_path = task_artifacts(root, task_id)
            submission_payload = load_json(submission_path)
            records_payload = load_json(records_path)
            source_map = active_attempt_sources(records_payload)
            task_submission = submission_payload.get(task_id)
            if not isinstance(task_submission, list) or len(task_submission) != query_count:
                raise ValueError(
                    f"query count drift in {submission_path}: expected {query_count}"
                )
            if set(source_map) != set(range(query_count)):
                raise ValueError(f"record coverage drift in {records_path}")
            artifact_rows.extend(
                [
                    {"path": str(submission_path), "sha256": sha256(submission_path)},
                    {"path": str(records_path), "sha256": sha256(records_path)},
                ]
            )
            loaded_sources.append((source_name, task_submission, source_map))
        query_rows: list[dict[str, Any]] = []
        for test_index in range(query_count):
            by_grid: dict[str, dict[str, Any]] = {}
            for source_name, task_submission, source_map in loaded_sources:
                row = task_submission[test_index]
                if not isinstance(row, dict):
                    raise ValueError(
                        f"invalid submission row for {source_name}/{task_id}/{test_index}"
                    )
                for attempt, generation_source in source_map[test_index].items():
                    grid = row.get(attempt)
                    if not valid_grid(grid):
                        raise ValueError(
                            f"active {attempt} is not a valid grid: {source_name}/{task_id}/{test_index}"
                        )
                    key = canonical_grid(grid)
                    candidate = by_grid.setdefault(
                        key,
                        {
                            "candidate_sha256": hashlib.sha256(key.encode()).hexdigest(),
                            "grid": grid,
                            "origins": [],
                        },
                    )
                    candidate["origins"].append(
                        {
                            "source": source_name,
                            "attempt": attempt,
                            "generation_source": generation_source,
                        }
                    )
            candidates = sorted(by_grid.values(), key=lambda row: row["candidate_sha256"])
            if not candidates:
                raise ValueError(f"no valid candidates for {task_id}/{test_index}")
            query_rows.append(
                {
                    "test_index": test_index,
                    "input": challenges[task_id]["test"][test_index]["input"],
                    "candidates": candidates,
                }
            )
        tasks[task_id] = query_rows

    # De-duplicate artifact receipts accumulated once per query.
    artifacts = {
        row["path"]: row["sha256"]
        for row in artifact_rows
    }
    payload = {
        "format_version": 1,
        "protocol": "arc2-candidate-reverse-reconstruction-bank-v1",
        "selection_used_solution_labels": False,
        "solutions_present": False,
        "challenge_path": str(args.challenges.resolve()),
        "challenge_sha256": sha256(args.challenges),
        "panel_path": str(args.panel.resolve()),
        "panel_sha256": sha256(args.panel),
        "panel_key": args.panel_key,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(tasks[task_id]) for task_id in task_ids),
        "sources": source_rows,
        "source_artifact_sha256": dict(sorted(artifacts.items())),
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"froze {payload['task_count']} tasks/{payload['query_count']} queries "
        f"from {len(source_rows)} sources at {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
