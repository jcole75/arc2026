#!/usr/bin/env python3
"""Build an immutable post-terminal checkpoint-0 versus checkpoint-16 audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archive(root: Path) -> None:
    if not (root / "AUDIT_COMPLETE").is_file():
        raise ValueError(f"source archive is not audited: {root}")
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError(f"source archive has no SHA256SUMS: {root}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = root / relative.removeprefix("./")
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"source archive verification failed: {path}")


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
    task_ids: list[str],
) -> dict[str, Any]:
    points_top1 = 0.0
    points_top2 = 0.0
    hits_top1 = 0
    hits_top2 = 0
    queries = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    tasks: list[dict[str, Any]] = []
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise ValueError(f"query-count drift for {task_id}")
        first = [row["attempt_1"] == answer for row, answer in zip(predicted, gold, strict=True)]
        second = [
            hit or row["attempt_2"] == answer
            for row, answer, hit in zip(predicted, gold, first, strict=True)
        ]
        task_top1 = sum(first) / len(first)
        task_top2 = sum(second) / len(second)
        points_top1 += task_top1
        points_top2 += task_top2
        hits_top1 += sum(first)
        hits_top2 += sum(second)
        queries += len(second)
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
        "official_top1_points": points_top1,
        "official_top2_points": points_top2,
        "fully_solved_tasks_top1": len(exact_top1),
        "fully_solved_tasks_top2": len(exact_top2),
        "query_hits_top1": hits_top1,
        "query_hits_top2": hits_top2,
        "query_count": queries,
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "tasks": tasks,
    }


def timing(run: dict[str, Any]) -> dict[str, Any]:
    inference_seconds = {0: 0.0, 16: 0.0}
    training_seconds = 0.0
    for report in run["task_reports"]:
        training_seconds += sum(float(row["wall_seconds"]) for row in report["training"])
        for checkpoint in report["checkpoints"]:
            inference_seconds[int(checkpoint["step"])] += float(checkpoint["wall_seconds"])
    return {
        "wall_seconds": float(run["wall_seconds"]),
        "training_seconds": training_seconds,
        "inference_seconds": {str(key): value for key, value in inference_seconds.items()},
        "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.archive) != 2:
        raise SystemExit("exactly two untouched confirmation archives are required")
    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")

    solutions = load(args.solutions)
    panels: list[dict[str, Any]] = []
    aggregate_ids = {0: set(), 16: set()}
    aggregate_points = {0: 0.0, 16: 0.0}
    aggregate_queries = {0: 0, 16: 0}
    for archive in args.archive:
        verify_archive(archive)
        run_root = archive / "run/run"
        plan = load(archive / "run/plan.json")
        run = load(run_root / "run.json")
        task_ids = plan["panel"]["task_ids"]
        if run["task_ids"] != task_ids or run["checkpoints"] != [0, 16]:
            raise ValueError(f"source checkpoint contract drift: {archive}")
        if run["query_labels_used_for_training"] is not False:
            raise ValueError(f"source label-safety contract drift: {archive}")
        scores = {
            step: score(load(run_root / f"submission_step_{step}.json"), solutions, task_ids)
            for step in (0, 16)
        }
        for step in (0, 16):
            aggregate_ids[step].update(scores[step]["exact_top2_task_ids"])
            aggregate_points[step] += float(scores[step]["official_top2_points"])
            aggregate_queries[step] += int(scores[step]["query_hits_top2"])
        zero_ids = set(scores[0]["exact_top2_task_ids"])
        ttt_ids = set(scores[16]["exact_top2_task_ids"])
        panels.append(
            {
                "archive": str(archive),
                "archive_sha256sums_sha256": sha256(archive / "SHA256SUMS"),
                "plan_sha256": sha256(archive / "run/plan.json"),
                "task_ids": task_ids,
                "step0": scores[0],
                "step16": scores[16],
                "step16_additive_exact_tasks": sorted(ttt_ids - zero_ids),
                "step16_lost_exact_tasks": sorted(zero_ids - ttt_ids),
                "union_exact_tasks": sorted(zero_ids | ttt_ids),
                "runtime": timing(run),
            }
        )

    zero_ids = aggregate_ids[0]
    ttt_ids = aggregate_ids[16]
    report = {
        "format_version": 1,
        "status": "complete",
        "protocol": "architects-llada-step0-vs-step16-untouched-confirm40-audit-v1",
        "label_safe": True,
        "query_labels_used_for_generation_or_training": False,
        "selection_changed_after_confirmation": False,
        "task_count": 40,
        "query_count": 40,
        "panels": panels,
        "aggregate": {
            "step0_official_top2_points": aggregate_points[0],
            "step16_official_top2_points": aggregate_points[16],
            "step0_query_hits_top2": aggregate_queries[0],
            "step16_query_hits_top2": aggregate_queries[16],
            "step0_exact_tasks": sorted(zero_ids),
            "step16_exact_tasks": sorted(ttt_ids),
            "step16_additive_exact_tasks": sorted(ttt_ids - zero_ids),
            "step16_lost_exact_tasks": sorted(zero_ids - ttt_ids),
            "step0_step16_union_exact_tasks": sorted(zero_ids | ttt_ids),
        },
        "solutions_sha256": sha256(args.solutions),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.staging.", dir=args.output.parent))
    try:
        (stage / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        shutil.copy2(Path(__file__), stage / Path(__file__).name)
        (stage / "AUDIT_COMPLETE").touch()
        files = sorted(path for path in stage.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
        lines = [f"{sha256(path)}  {path.relative_to(stage)}" for path in files]
        (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        os.chmod(stage / "SHA256SUMS", 0o444)
        for path in files:
            os.chmod(path, 0o444)
        stage.rename(args.output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps(report["aggregate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
