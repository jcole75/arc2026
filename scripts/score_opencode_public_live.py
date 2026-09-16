#!/usr/bin/env python3
"""Score one immutable visible ARC prediction checkpoint.

This file is intentionally small and self-contained because the Kaggle
generator embeds it in a separate ``python -I`` worker.  The worker receives
only an immutable, label-free challenge panel, the matching visible
evaluation solutions, an immutable prediction checkpoint, and an immutable
records checkpoint.  It never imports the solver, scheduler, or PRoot
runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


ATTEMPTS = ("attempt_1", "attempt_2")


def canonical_bytes(value: Any) -> bytes:
    """Return the content identity used for prediction checkpoints."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _valid_grid(value: Any) -> bool:
    if not isinstance(value, list) or not value or len(value) > 30:
        return False
    width: int | None = None
    for row in value:
        if not isinstance(row, list) or not row or len(row) > 30:
            return False
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False
        if any(
            isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9
            for cell in row
        ):
            return False
    return True


def _candidate(value: Any) -> Any | None:
    return value if _valid_grid(value) else None


def _validate_panel(panel: Any) -> tuple[list[str], dict[str, int]]:
    if not isinstance(panel, dict) or not panel:
        raise ValueError("public evaluation panel must be a non-empty object")
    task_ids = list(panel)
    counts: dict[str, int] = {}
    for task_id, task in panel.items():
        if not isinstance(task, dict) or set(task) != {"train", "test"}:
            raise ValueError(f"malformed public evaluation task: {task_id}")
        train = task["train"]
        test = task["test"]
        if not isinstance(train, list) or not isinstance(test, list) or not test:
            raise ValueError(f"public evaluation task has no test queries: {task_id}")
        for pair in train:
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise ValueError(f"training pair is malformed: {task_id}")
            if not _valid_grid(pair["input"]) or not _valid_grid(pair["output"]):
                raise ValueError(f"training grid is malformed: {task_id}")
        for pair in test:
            # This is the label-safety boundary for the challenge input.
            if not isinstance(pair, dict) or set(pair) != {"input"}:
                raise ValueError(f"public test query contains a label or extra field: {task_id}")
            if not _valid_grid(pair["input"]):
                raise ValueError(f"public test input is malformed: {task_id}")
        counts[str(task_id)] = len(test)
    return task_ids, counts


def _validate_solutions(
    solutions: Any,
    *,
    task_ids: list[str],
    query_counts: Mapping[str, int],
) -> dict[str, list[Any]]:
    if not isinstance(solutions, dict) or set(solutions) != set(task_ids):
        raise ValueError("matching evaluation solutions must contain exactly the public task IDs")
    selected: dict[str, list[Any]] = {}
    for task_id in task_ids:
        targets = solutions.get(task_id)
        if not isinstance(targets, list) or len(targets) != query_counts[task_id]:
            raise ValueError(f"solution query count mismatch: {task_id}")
        if any(not _valid_grid(target) for target in targets):
            raise ValueError(f"solution grid is malformed: {task_id}")
        selected[task_id] = targets
    return selected


def _records_by_key(records: Any, *, task_ids: list[str], query_counts: Mapping[str, int]) -> dict[tuple[str, int], dict[str, Any]]:
    if not isinstance(records, dict) or not isinstance(records.get("records"), list):
        raise ValueError("records checkpoint must contain a records list")
    expected = set(task_ids)
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for position, row in enumerate(records["records"]):
        if not isinstance(row, dict):
            raise ValueError(f"records checkpoint row {position} is not an object")
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or task_id not in expected:
            raise ValueError(f"records checkpoint row {position} is outside the public panel")
        index = row.get("test_index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < query_counts[task_id]:
            raise ValueError(f"records checkpoint row {position} has an invalid test_index")
        key = (task_id, index)
        if key in result:
            raise ValueError(f"records checkpoint has duplicate query: {task_id}:{index}")
        result[key] = row
    return result


def _row_for(submission: Any, task_id: str, index: int) -> dict[str, Any]:
    if not isinstance(submission, dict):
        return {}
    rows = submission.get(task_id)
    if not isinstance(rows, list) or index >= len(rows) or not isinstance(rows[index], dict):
        return {}
    return rows[index]


def _attempts(row: dict[str, Any], record: dict[str, Any] | None) -> tuple[Any | None, Any | None]:
    # Official-equivalent scoring follows the exact immutable serialized
    # submission.  Records provide completion/provenance details only; an
    # error flag must not silently rewrite a valid submitted attempt.
    return _candidate(row.get("attempt_1")), _candidate(row.get("attempt_2"))


def score_public_checkpoint(
    *,
    panel: Any,
    solutions: Any,
    submission: Any,
    records: Any | None,
    started_unix: float | None,
    observed_unix: float | None,
    panel_sha256: str | None = None,
    solutions_sha256: str | None = None,
    submission_sha256: str | None = None,
    records_sha256: str | None = None,
    checkpoint_sequence: Any = None,
) -> dict[str, Any]:
    """Return independent full-panel top-1/top-2 scores for one checkpoint."""
    task_ids, query_counts = _validate_panel(panel)
    targets = _validate_solutions(solutions, task_ids=task_ids, query_counts=query_counts)
    record_map = (
        _records_by_key(records, task_ids=task_ids, query_counts=query_counts)
        if records is not None
        else None
    )

    task_scores: list[dict[str, Any]] = []
    top1_points = 0.0
    top2_points = 0.0
    expected_queries = sum(query_counts.values())
    completed_queries = 0
    available_queries = 0
    for task_id in task_ids:
        expected = query_counts[task_id]
        hits1 = 0
        hits2 = 0
        completed = 0
        available = 0
        missing_indices: list[int] = []
        query_scores: list[dict[str, Any]] = []
        for index, target in enumerate(targets[task_id]):
            record = record_map.get((task_id, index)) if record_map is not None else {}
            row = _row_for(submission, task_id, index)
            first, second = _attempts(row, record)
            has_prediction = first is not None or second is not None
            # With records present, completion is tied to the immutable record
            # checkpoint.  Without records, a valid candidate is the only
            # available evidence for direct unit-test/host use.  This status
            # never gates correctness scoring above.
            terminal = (
                (record_map is None and has_prediction)
                or (record_map is not None and (task_id, index) in record_map)
            )
            if terminal:
                completed += 1
            if has_prediction:
                available += 1
            else:
                missing_indices.append(index)
            hit1 = first == target
            hit2 = hit1 or second == target
            hits1 += int(hit1)
            hits2 += int(hit2)
            query_scores.append({
                "test_index": index,
                "record_present": terminal,
                "available": has_prediction,
                "top1": hit1,
                "top2": hit2,
                "missing": not has_prediction,
            })
        p1 = hits1 / expected
        p2 = hits2 / expected
        top1_points += p1
        top2_points += p2
        completed_queries += completed
        available_queries += available
        task_scores.append({
            "task_id": task_id,
            "status": "complete" if completed == expected else "partial" if completed else "missing",
            "expected_queries": expected,
            "completed_queries": completed,
            "available_queries": available,
            "missing_query_indices": missing_indices,
            "top1_hits": hits1,
            "top2_hits": hits2,
            "top1_points": p1,
            "top2_points": p2,
            "fully_solved_top1": hits1 == expected,
            "fully_solved_top2": hits2 == expected,
            "queries": query_scores,
        })

    task_count = len(task_ids)
    completed_tasks = sum(
        row["status"] == "complete" for row in task_scores
    )
    observed = None if observed_unix is None else float(observed_unix)
    started = None if started_unix is None else float(started_unix)
    elapsed = None
    if observed is not None and started is not None:
        if not math.isfinite(observed) or not math.isfinite(started) or observed < started:
            raise ValueError("observed/startup clock is invalid")
        elapsed = observed - started
    return {
        "schema": "arc-public-score-observation-v1",
        "score_scope": "visible public evaluation only",
        "task_ids": task_ids,
        "task_count": task_count,
        "completed_tasks": completed_tasks,
        "query_count": expected_queries,
        "completed_queries": completed_queries,
        "available_queries": available_queries,
        "full_panel_denominator": "every visible evaluation task and every query; missing receives zero",
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "official_top1_rate": top1_points / task_count if task_count else None,
        "official_top2_rate": top2_points / task_count if task_count else None,
        "query_top1_hits": sum(row["top1_hits"] for row in task_scores),
        "query_top2_hits": sum(row["top2_hits"] for row in task_scores),
        "fully_solved_tasks_top1": sum(row["fully_solved_top1"] for row in task_scores),
        "fully_solved_tasks_top2": sum(row["fully_solved_top2"] for row in task_scores),
        "timing": {
            "started_unix": started,
            "observed_unix": observed,
            "startup_inclusive_elapsed_seconds": elapsed,
            "elapsed_basis": "immutable checkpoint observed_unix minus source run started_unix",
        },
        "hashes": {
            "panel_sha256": panel_sha256,
            "solutions_sha256": solutions_sha256,
            "submission_sha256": submission_sha256,
            "records_sha256": records_sha256,
        },
        "checkpoint_sequence": checkpoint_sequence,
        "selection": "none; each checkpoint scored independently, without cumulative maximum or oracle union",
        "labels": {
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": True,
            "solver_query_labels_available": False,
        },
        "task_scores": task_scores,
    }


def _load(path: Path) -> tuple[bytes, Any]:
    raw = path.read_bytes()
    return raw, json.loads(raw.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--started-unix", type=float)
    parser.add_argument("--observed-unix", type=float)
    parser.add_argument("--checkpoint-sequence", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel_raw, panel = _load(args.panel)
    solutions_raw, solutions = _load(args.solutions)
    submission_raw, submission = _load(args.submission)
    records_raw = records = None
    if args.records is not None:
        records_raw, records = _load(args.records)
    result = score_public_checkpoint(
        panel=panel,
        solutions=solutions,
        submission=submission,
        records=records,
        started_unix=args.started_unix,
        observed_unix=args.observed_unix,
        panel_sha256=sha256_bytes(panel_raw),
        solutions_sha256=sha256_bytes(solutions_raw),
        submission_sha256=sha256_bytes(submission_raw),
        records_sha256=sha256_bytes(records_raw) if records_raw is not None else None,
        checkpoint_sequence=args.checkpoint_sequence,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if args.output.read_bytes() != encoded:
            raise RuntimeError(f"refusing to overwrite score artifact: {args.output}")
    else:
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_bytes(encoded)
        temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "official_top1_points": result["official_top1_points"],
        "official_top2_points": result["official_top2_points"],
        "completed_queries": result["completed_queries"],
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
