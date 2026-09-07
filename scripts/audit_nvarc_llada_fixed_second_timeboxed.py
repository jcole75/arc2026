#!/usr/bin/env python3
"""Audit a fixed-second LLaDA merge over a time-boxed NVARC submission."""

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


def verify_archive(root: Path) -> None:
    if not (root / "AUDIT_COMPLETE").is_file():
        raise ValueError(f"archive lacks AUDIT_COMPLETE: {root}")
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = root / relative.removeprefix("./")
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"archive verification failed: {path}")


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[list[list[int]]]],
) -> dict[str, Any]:
    points_top1 = 0.0
    points_top2 = 0.0
    hits_top1 = 0
    hits_top2 = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    query_hits: dict[str, bool] = {}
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
        for index, hit in enumerate(second):
            query_hits[f"{task_id}_{index}"] = hit
        task_top1 = sum(first) / len(first)
        task_top2 = sum(second) / len(second)
        points_top1 += task_top1
        points_top2 += task_top2
        hits_top1 += sum(first)
        hits_top2 += sum(second)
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
        "query_count": len(query_hits),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "query_hit_map": query_hits,
        "tasks": tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvarc", type=Path, required=True)
    parser.add_argument("--llada", type=Path, required=True)
    parser.add_argument("--llada-run-subdir", type=Path, default=Path("run/run"))
    parser.add_argument("--llada-step", type=int, required=True)
    parser.add_argument("--llada-attempt", choices=("attempt_1", "attempt_2"), required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")
    verify_archive(args.nvarc)
    verify_archive(args.llada)

    challenges = load(args.challenges)
    solutions = load(args.solutions)
    nvarc_submission = load(args.nvarc / "submission.json")
    nvarc_summary = load(args.nvarc / "summary.json")
    nvarc_audit = load(args.nvarc / "SOURCE_AUDIT.json")
    llada_root = args.llada / args.llada_run_subdir
    llada_submission_path = llada_root / f"submission_step_{args.llada_step}.json"
    llada_submission = load(llada_submission_path)
    llada_run = load(llada_root / "run.json")
    if list(nvarc_submission) != list(challenges) or list(llada_submission) != list(challenges):
        raise ValueError("submission task ordering or coverage drift")
    if nvarc_summary["status"] != "complete_timeboxed_submission":
        raise ValueError("NVARC input is not the sealed time-boxed source")
    if nvarc_audit["runtime_errors"] or nvarc_summary["runtime_errors"]:
        raise ValueError("NVARC source contains runtime errors")
    if llada_run["status"] != "complete" or llada_run["query_labels_used_for_training"] is not False:
        raise ValueError("LLaDA run or label-safety contract failed")
    if args.llada_step not in llada_run["checkpoints"]:
        raise ValueError("requested LLaDA checkpoint was not generated")

    merged: dict[str, list[dict[str, Any]]] = {}
    llada_only: dict[str, list[dict[str, Any]]] = {}
    for task_id, task in challenges.items():
        if len(nvarc_submission[task_id]) != len(task["test"]):
            raise ValueError(f"NVARC query coverage drift for {task_id}")
        if len(llada_submission[task_id]) != len(task["test"]):
            raise ValueError(f"LLaDA query coverage drift for {task_id}")
        merged[task_id] = []
        llada_only[task_id] = []
        for nvarc_row, llada_row in zip(
            nvarc_submission[task_id], llada_submission[task_id], strict=True
        ):
            candidate = llada_row[args.llada_attempt]
            merged[task_id].append({"attempt_1": nvarc_row["attempt_1"], "attempt_2": candidate})
            llada_only[task_id].append(
                {"attempt_1": llada_row["attempt_1"], "attempt_2": llada_row["attempt_2"]}
            )

    baseline_score = score(nvarc_submission, solutions)
    llada_score = score(llada_only, solutions)
    merged_score = score(merged, solutions)
    baseline_hits = baseline_score.pop("query_hit_map")
    llada_score.pop("query_hit_map")
    merged_hits = merged_score.pop("query_hit_map")
    gained = sorted(key for key in merged_hits if merged_hits[key] and not baseline_hits[key])
    lost = sorted(key for key in baseline_hits if baseline_hits[key] and not merged_hits[key])
    delta = merged_score["official_top2_points"] - baseline_score["official_top2_points"]
    report = {
        "format_version": 1,
        "status": "complete",
        "protocol": "nvarc93k-llada-fixed-second-timeboxed-gate-v1",
        "label_safe": True,
        "query_labels_used_for_generation_or_training": False,
        "merge_policy": f"preserve_nvarc_attempt1__llada_{args.llada_attempt}_as_attempt2",
        "llada_step": args.llada_step,
        "baseline": baseline_score,
        "llada_standalone": llada_score,
        "merged": merged_score,
        "delta_official_top2_points": delta,
        "gained_query_keys": gained,
        "lost_query_keys": lost,
        "promotion_gate": {
            "positive_official_delta": delta > 0,
            "zero_lost_query_hits": not lost,
            "passed": delta > 0 and not lost,
        },
        "source_provenance": {
            "nvarc_archive": str(args.nvarc),
            "nvarc_sha256sums_sha256": sha256(args.nvarc / "SHA256SUMS"),
            "nvarc_decoded_query_count": nvarc_audit["decoded_query_count"],
            "nvarc_unresolved_query_count": nvarc_audit["unresolved_query_count"],
            "llada_archive": str(args.llada),
            "llada_sha256sums_sha256": sha256(args.llada / "SHA256SUMS"),
            "llada_submission_sha256": sha256(llada_submission_path),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.staging.", dir=args.output.parent))
    try:
        (stage / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        (stage / "submission.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
        shutil.copy2(Path(__file__), stage / Path(__file__).name)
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
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
