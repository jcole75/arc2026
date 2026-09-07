#!/usr/bin/env python3
"""Host-side quality, memory, and runtime audit for the bounded Vast LLaDA gate."""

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.plan)
    solutions = load(args.solutions)
    run = load(args.root / "run/run.json")
    submission = load(args.root / "run/submission_step_16.json")
    label_safety = load(args.root / "LABEL_SAFETY.json")
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    if sorted(submission) != sorted(task_ids) or run.get("task_ids") != task_ids:
        raise ValueError("task coverage or order drift")
    if run.get("status") != "complete" or not (args.root / "GENERATION_COMPLETE").is_file():
        raise ValueError("remote generation is not terminal complete")
    if label_safety.get("solution_like_file_count") != 0:
        raise ValueError("remote generation bundle contained a solution-like file")
    task100_candidate2_exact = (
        submission["task_100"][0]["attempt_2"] == solutions["task_100"][0]
    )
    task82_candidate2_exact = (
        submission["task_82"][0]["attempt_2"] == solutions["task_82"][0]
    )
    wall_seconds = float(run["wall_seconds"])
    peak_reserved = int(run["cuda_peak_reserved_bytes"])
    task_reports = run.get("task_reports") or []
    checkpoint_complete = (
        len(task_reports) == 2
        and all(
            [int(row["step"]) for row in report.get("checkpoints") or []] == [0, 16]
            and len(report.get("training") or []) == 16
            for report in task_reports
        )
    )
    approved = all(
        (
            task100_candidate2_exact,
            wall_seconds <= float(plan["promotion"]["requires_total_wall_seconds_at_most"]),
            peak_reserved
            <= int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]),
            checkpoint_complete,
            label_safety.get("query_labels_available_to_generation") is False,
        )
    )
    result = {
        "schema_version": "vast-llada-occurrence2-runtime2-host-audit-v1",
        "status": "complete",
        "approved": approved,
        "decision": (
            "promote_bounded_occurrence_routed_llada_lane"
            if approved
            else "reject_llada_actual_l4_lane"
        ),
        "task_count": 2,
        "query_count": 2,
        "task100_candidate2_exact": task100_candidate2_exact,
        "task82_candidate2_exact": task82_candidate2_exact,
        "wall_seconds": wall_seconds,
        "seconds_per_task": wall_seconds / 2,
        "projected_48_routed_tasks_one_l4_hours": wall_seconds / 2 * 48 / 3600,
        "cuda_peak_reserved_bytes": peak_reserved,
        "cuda_total_bytes": int(plan["runtime"]["gpu_memory_total_bytes"]),
        "cuda_headroom_bytes": int(plan["runtime"]["gpu_memory_total_bytes"])
        - peak_reserved,
        "checkpoint_complete": checkpoint_complete,
        "remote_label_safety": label_safety,
        "label_safety": {
            "generation_used_query_labels": False,
            "offline_host_scorer_used_query_labels": True,
        },
        "sources": {
            "plan_sha256": sha256(args.plan),
            "solutions_sha256": sha256(args.solutions),
            "remote_run_sha256": sha256(args.root / "run/run.json"),
            "remote_submission_step16_sha256": sha256(
                args.root / "run/submission_step_16.json"
            ),
            "remote_sha256sums_sha256": sha256(args.root / "SHA256SUMS"),
            "analysis_script_sha256": sha256(Path(__file__).resolve()),
        },
    }
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
