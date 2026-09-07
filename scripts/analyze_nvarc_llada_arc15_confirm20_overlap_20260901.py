#!/usr/bin/env python3
"""Audit NVARC/LLaDA exact-task complementarity on ARC-1.5 hard61-80."""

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


def task_hits(
    submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        predictions = submission[task_id]
        targets = solutions[task_id]
        if len(predictions) != len(targets):
            raise ValueError(f"{task_id}: query-count mismatch")
        hits = [
            target in (prediction.get("attempt_1"), prediction.get("attempt_2"))
            for prediction, target in zip(predictions, targets, strict=True)
        ]
        result[task_id] = {
            "query_count": len(hits),
            "query_hits": sum(hits),
            "exact": all(hits),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvarc-root", type=Path, required=True)
    parser.add_argument("--llada-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not (args.nvarc_root / "QUALITY_EVIDENCE_COMPLETE").is_file():
        raise FileNotFoundError("NVARC quality marker missing")
    if not (args.llada_root / "AUDIT_COMPLETE").is_file():
        raise FileNotFoundError("LLaDA audit marker missing")
    for root in (args.nvarc_root, args.llada_root):
        if not (root / "SHA256SUMS").is_file():
            raise FileNotFoundError(f"manifest missing: {root}")

    nvarc_path = args.nvarc_root / "submission.json"
    llada_path = args.llada_root / "run" / "run" / "submission_step_16.json"
    nvarc_submission = load(nvarc_path)
    llada_submission = load(llada_path)
    solutions = load(args.solutions)
    task_ids = [f"task_{value}" for value in range(61, 81)]
    nvarc = task_hits(nvarc_submission, solutions, task_ids)
    llada = task_hits(llada_submission, solutions, task_ids)

    nvarc_exact = {task for task, row in nvarc.items() if row["exact"]}
    llada_exact = {task for task, row in llada.items() if row["exact"]}
    union = nvarc_exact | llada_exact
    report = {
        "schema_version": "nvarc93k-llada-arc15-confirm20-overlap-v1",
        "status": "complete",
        "panel": {
            "task_ids": task_ids,
            "task_count": len(task_ids),
            "query_count": sum(nvarc[task]["query_count"] for task in task_ids),
            "role": "untouched LLaDA confirmation panel; descriptive cross-solver audit",
        },
        "scores": {
            "nvarc": {
                "exact_tasks": len(nvarc_exact),
                "query_hits": sum(row["query_hits"] for row in nvarc.values()),
            },
            "llada": {
                "exact_tasks": len(llada_exact),
                "query_hits": sum(row["query_hits"] for row in llada.values()),
            },
            "union": {
                "exact_tasks": len(union),
                "nvarc_only": sorted(nvarc_exact - llada_exact),
                "llada_only": sorted(llada_exact - nvarc_exact),
                "both": sorted(nvarc_exact & llada_exact),
                "neither": sorted(set(task_ids) - union),
            },
        },
        "per_task": {
            task: {"nvarc": nvarc[task], "llada": llada[task]} for task in task_ids
        },
        "decision": {
            "llada_adds_exact_coverage": bool(llada_exact - nvarc_exact),
            "observed_additive_exact_tasks": len(llada_exact - nvarc_exact),
            "train_router_from_this_panel": False,
            "reason": (
                "This confirmation panel can establish complementarity, but is too small "
                "to train and validate a task-feature router on the same labels."
            ),
        },
        "label_safety": {
            "generation_used_query_labels": False,
            "offline_overlap_audit_used_query_labels": True,
        },
        "sources": {
            "nvarc_submission_sha256": sha256(nvarc_path),
            "nvarc_sha256sums_sha256": sha256(args.nvarc_root / "SHA256SUMS"),
            "llada_submission_sha256": sha256(llada_path),
            "llada_sha256sums_sha256": sha256(args.llada_root / "SHA256SUMS"),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
