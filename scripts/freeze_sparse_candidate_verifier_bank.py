#!/usr/bin/env python3
"""Freeze a label-free ARC candidate bank from complete or sparse run artifacts.

Sources may be either per-task directories (``ROOT/TASK/{submission,records}.json``)
or aggregate runs (``ROOT/{submission,records}.json``).  Only attempts with an
explicit generator source in records.json are admitted; untouched submission
fillers are ignored.  This program has no solutions argument and never scores
the candidates it freezes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


FORBIDDEN_GENERATION_SOURCES = {
    "copy_input",
    "default",
    "filler",
    "nvarc_fallback",
    "placeholder",
}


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


def parse_source(value: str) -> tuple[str, Path]:
    name, separator, root = value.partition("=")
    if not separator or not name.strip() or not root.strip():
        raise argparse.ArgumentTypeError("source must be NAME=/absolute/root")
    path = Path(root).resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"source root is not a directory: {path}")
    return name.strip(), path


def active_attempt_sources(
    records_payload: dict[str, Any], *, task_id: str
) -> dict[int, dict[str, str]]:
    rows = records_payload.get("records")
    if not isinstance(rows, list):
        raise ValueError("records payload must contain a records list")
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("records contain a non-object row")
        row_task_id = row.get("task_id")
        if row_task_id is not None and str(row_task_id) != task_id:
            continue
        if not isinstance(row.get("test_index"), int):
            raise ValueError(f"records contain an invalid test_index for {task_id}")
        test_index = int(row["test_index"])
        if test_index in result:
            raise ValueError(f"duplicate record for {task_id}/{test_index}")
        attempts: dict[str, str] = {}
        for attempt in ("attempt_1", "attempt_2"):
            source = row.get(f"{attempt}_source")
            if not source:
                continue
            source = str(source)
            if source.lower() in FORBIDDEN_GENERATION_SOURCES:
                raise ValueError(
                    f"forbidden filler source {source!r} at {task_id}/{test_index}"
                )
            attempts[attempt] = source
        if attempts:
            result[test_index] = attempts
    return result


@dataclass(frozen=True)
class Source:
    name: str
    root: Path
    layout: str
    aggregate_submission: dict[str, Any] | None = None
    aggregate_records: dict[str, Any] | None = None

    @classmethod
    def open(cls, name: str, root: Path) -> Source:
        submission = root / "submission.json"
        records = root / "records.json"
        if submission.is_file() and records.is_file():
            submission_payload = load_json(submission)
            records_payload = load_json(records)
            if not isinstance(submission_payload, dict) or not isinstance(
                records_payload, dict
            ):
                raise ValueError(f"aggregate source is not JSON objects: {root}")
            return cls(
                name=name,
                root=root,
                layout="aggregate",
                aggregate_submission=submission_payload,
                aggregate_records=records_payload,
            )
        return cls(name=name, root=root, layout="per_task")

    def artifacts(self, task_id: str) -> tuple[Path, Path] | None:
        if self.layout == "aggregate":
            assert self.aggregate_submission is not None
            assert self.aggregate_records is not None
            if task_id not in self.aggregate_submission:
                return None
            return self.root / "submission.json", self.root / "records.json"
        submission = self.root / task_id / "submission.json"
        records = self.root / task_id / "records.json"
        if submission.is_file() and records.is_file():
            return submission, records
        return None

    def task_payloads(
        self, task_id: str
    ) -> tuple[list[dict[str, Any]], dict[int, dict[str, str]], Path, Path] | None:
        paths = self.artifacts(task_id)
        if paths is None:
            return None
        submission_path, records_path = paths
        if self.layout == "aggregate":
            assert self.aggregate_submission is not None
            assert self.aggregate_records is not None
            submission_payload = self.aggregate_submission
            records_payload = self.aggregate_records
        else:
            submission_payload = load_json(submission_path)
            records_payload = load_json(records_path)
        task_submission = submission_payload.get(task_id)
        if not isinstance(task_submission, list):
            raise ValueError(f"submission lacks list for {task_id}: {submission_path}")
        source_map = active_attempt_sources(records_payload, task_id=task_id)
        if not source_map:
            return None
        return task_submission, source_map, submission_path, records_path


def main() -> int:  # noqa: PLR0912 - fail-closed validation is intentionally explicit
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

    sources = [Source.open(name, root) for name, root in args.source]
    if len({source.name for source in sources}) != len(sources):
        raise ValueError("source names must be unique")
    source_rows = [
        {"name": source.name, "root": str(source.root), "layout": source.layout}
        for source in sources
    ]
    artifact_sha256: dict[str, str] = {}
    source_coverage = {
        source.name: {"task_ids": set(), "queries": 0, "active_attempts": 0}
        for source in sources
    }
    tasks: dict[str, list[dict[str, Any]]] = {}

    for task_id in task_ids:
        query_count = len(challenges[task_id]["test"])
        loaded_sources: list[
            tuple[Source, list[dict[str, Any]], dict[int, dict[str, str]]]
        ] = []
        for source in sources:
            loaded = source.task_payloads(task_id)
            if loaded is None:
                continue
            task_submission, source_map, submission_path, records_path = loaded
            if len(task_submission) != query_count:
                raise ValueError(
                    f"query count drift in {submission_path}: expected {query_count}"
                )
            if not set(source_map) <= set(range(query_count)):
                raise ValueError(f"record coverage drift in {records_path}")
            artifact_sha256[str(submission_path)] = sha256(submission_path)
            artifact_sha256[str(records_path)] = sha256(records_path)
            source_coverage[source.name]["task_ids"].add(task_id)
            source_coverage[source.name]["queries"] += len(source_map)
            source_coverage[source.name]["active_attempts"] += sum(
                len(attempts) for attempts in source_map.values()
            )
            loaded_sources.append((source, task_submission, source_map))

        query_rows: list[dict[str, Any]] = []
        for test_index in range(query_count):
            by_grid: dict[str, dict[str, Any]] = {}
            for source, task_submission, source_map in loaded_sources:
                attempts = source_map.get(test_index)
                if not attempts:
                    continue
                row = task_submission[test_index]
                if not isinstance(row, dict):
                    raise ValueError(
                        f"invalid submission row for {source.name}/{task_id}/{test_index}"
                    )
                for attempt, generation_source in attempts.items():
                    grid = row.get(attempt)
                    if not valid_grid(grid):
                        raise ValueError(
                            f"active {attempt} is not a valid grid: "
                            f"{source.name}/{task_id}/{test_index}"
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
                            "source": source.name,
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

    coverage_payload = {
        name: {
            "task_ids": sorted(values["task_ids"]),
            "task_count": len(values["task_ids"]),
            "queries": values["queries"],
            "active_attempts": values["active_attempts"],
        }
        for name, values in source_coverage.items()
    }
    payload = {
        "format_version": 2,
        "protocol": "arc2-sparse-candidate-reverse-reconstruction-bank-v2",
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
        "candidate_count": sum(
            len(query["candidates"]) for rows in tasks.values() for query in rows
        ),
        "sources": source_rows,
        "source_coverage": coverage_payload,
        "source_artifact_sha256": dict(sorted(artifact_sha256.items())),
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"froze {payload['task_count']} tasks/{payload['query_count']} queries/"
        f"{payload['candidate_count']} unique candidates from {len(sources)} sources "
        f"at {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
