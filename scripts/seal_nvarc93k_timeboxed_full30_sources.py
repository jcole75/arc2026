#!/usr/bin/env python3
"""Seal the exact time-boxed NVARC submission from primary and continuation sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
) -> dict[str, Any]:
    top1_points = 0.0
    top2_points = 0.0
    top1_hits = 0
    top2_hits = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    tasks: list[dict[str, Any]] = []
    for task_id, gold in solutions.items():
        rows = submission[task_id]
        if len(rows) != len(gold):
            raise ValueError(f"query-count mismatch for {task_id}")
        first = [row["attempt_1"] == answer for row, answer in zip(rows, gold, strict=True)]
        second = [
            hit or row["attempt_2"] == answer
            for row, answer, hit in zip(rows, gold, first, strict=True)
        ]
        task_top1 = sum(first) / len(first)
        task_top2 = sum(second) / len(second)
        top1_points += task_top1
        top2_points += task_top2
        top1_hits += sum(first)
        top2_hits += sum(second)
        if all(first):
            exact_top1.append(task_id)
        if all(second):
            exact_top2.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "query_count": len(second),
                "query_hits_top1": sum(first),
                "query_hits_top2": sum(second),
                "official_top1_points": task_top1,
                "official_top2_points": task_top2,
            }
        )
    return {
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "query_hits_top1": top1_hits,
        "query_hits_top2": top2_hits,
        "query_count": sum(len(value) for value in solutions.values()),
        "fully_solved_tasks_top1": len(exact_top1),
        "fully_solved_tasks_top2": len(exact_top2),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "tasks": tasks,
    }


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--continuation", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")

    challenges = load(args.challenges)
    solutions = load(args.solutions)
    primary_summary = load(args.primary / "summary.json")
    continuation_summary = load(args.continuation / "summary.json")
    primary_submission = load(args.primary / "submission.json")
    continuation_submission = load(args.continuation / "submission.json")
    if list(primary_submission) != list(challenges):
        raise ValueError("primary task ordering or coverage drift")
    if set(continuation_submission) != set(continuation_summary["task_ids"]):
        raise ValueError("continuation task coverage drift")
    if primary_summary["runtime_errors"] or continuation_summary["runtime_errors"]:
        raise ValueError("runtime errors are not allowed in time-boxed source audit")
    if primary_summary["executed_settings"] != continuation_summary["executed_settings"]:
        raise ValueError("executed settings differ between primary and continuation")

    primary_decoded = set(primary_summary["decoded_result_keys"])
    continuation_decoded = set(continuation_summary["decoded_result_keys"])
    expected = {
        f"{task_id}_{index}"
        for task_id, task in challenges.items()
        for index in range(len(task["test"]))
    }
    if not primary_decoded <= expected or not continuation_decoded <= expected:
        raise ValueError("decoded key outside the frozen panel")
    merged_decoded = primary_decoded | continuation_decoded
    submission: dict[str, list[dict[str, Any]]] = {}
    continuation_replacements: list[str] = []
    for task_id, task in challenges.items():
        rows = []
        for index in range(len(task["test"])):
            key = f"{task_id}_{index}"
            if key in continuation_decoded and key not in primary_decoded:
                rows.append(continuation_submission[task_id][index])
                continuation_replacements.append(key)
            else:
                rows.append(primary_submission[task_id][index])
        submission[task_id] = rows

    scored = score(submission, solutions)
    source_audit = {
        "status": "complete_timeboxed_exact_sources",
        "protocol": "nvarc93k-timeboxed-full30-source-merge-v1",
        "settings_contract": "notebook_authoritative",
        "task_count": len(challenges),
        "query_count": len(expected),
        "decoded_query_count": len(merged_decoded),
        "unresolved_query_count": len(expected - merged_decoded),
        "decoded_result_keys": sorted(merged_decoded),
        "unresolved_result_keys": sorted(expected - merged_decoded),
        "continuation_replacements": sorted(continuation_replacements),
        "runtime_errors": [],
        "primary_elapsed_seconds": float(primary_summary["elapsed_seconds"]),
        "continuation_elapsed_seconds": float(continuation_summary["elapsed_seconds"]),
        "executed_settings": primary_summary["executed_settings"],
        "source_hashes": {
            "primary_summary": sha256(args.primary / "summary.json"),
            "primary_submission": sha256(args.primary / "submission.json"),
            "primary_run_log": sha256(args.primary / "run.log"),
            "continuation_summary": sha256(args.continuation / "summary.json"),
            "continuation_submission": sha256(args.continuation / "submission.json"),
            "continuation_run_log": sha256(args.continuation / "run.log"),
            "challenges": sha256(args.challenges),
            "solutions": sha256(args.solutions),
        },
    }
    summary = {
        "status": "complete_timeboxed_submission",
        "run_valid": True,
        "complete_decode_coverage": len(merged_decoded) == len(expected),
        "runtime_errors": [],
        "task_ids": list(challenges),
        "expected_result_keys": sorted(expected),
        "decoded_result_keys": sorted(merged_decoded),
        "unresolved_result_keys": sorted(expected - merged_decoded),
        "train_aug_count": primary_summary["train_aug_count"],
        **scored,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.staging.", dir=args.output.parent))
    try:
        sources = stage / "sources"
        sources.mkdir()
        for label, root in (("primary", args.primary), ("continuation", args.continuation)):
            target = sources / label
            target.mkdir()
            for name in ("summary.json", "submission.json", "run.log", "RUNNER_EXIT_CODE"):
                path = root / name
                if path.is_file():
                    shutil.copy2(path, target / name)
        (stage / "submission.json").write_text(json.dumps(submission, indent=2, sort_keys=True) + "\n")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (stage / "SOURCE_AUDIT.json").write_text(json.dumps(source_audit, indent=2, sort_keys=True) + "\n")
        shutil.copy2(Path(__file__), stage / Path(__file__).name)
        (stage / "COMPLETE").touch()
        (stage / "AUDIT_COMPLETE").touch()
        files = sorted(path for path in stage.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
        manifest = [f"{sha256(path)}  {path.relative_to(stage)}" for path in files]
        (stage / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
        for path in [*files, stage / "SHA256SUMS"]:
            os.chmod(path, 0o444)
        stage.rename(args.output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps({"summary": summary, "source_audit": source_audit}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
