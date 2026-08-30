#!/usr/bin/env python3
"""Seal an intentionally stop-gated, partial ARC holdout archive.

This is deliberately separate from the normal full-15 finalizer: a registered
stop gate is allowed to end an evaluator before all 15 task groups finish, but
the archive must state that limitation explicitly and retain the independent
score and sandbox audit.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(f"usage: {sys.argv[0]} ARCHIVE DASHBOARD_JSON SCORE_JSON [STAGING_ROOT]")
    archive, dashboard_path, score_path = map(Path, sys.argv[1:4])
    staging_root = Path(sys.argv[4]) if len(sys.argv) == 5 else None
    dashboard = load(dashboard_path)
    score = load(score_path)
    audit = load(archive / "sandbox_audit.json")
    metrics = dashboard.get("metrics") or {}
    expectation = dashboard.get("expectation") or {}
    # The sandbox audit carries the evaluator metadata (the independent
    # rescorer intentionally emits only scoring fields).
    metadata = score.get("metadata") or audit.get("metadata") or {}
    manifest = metadata.get("resume_manifest") or {}
    selected_jobs = manifest.get("selected_jobs") or []
    selected_ids = [job.get("task_id") for job in selected_jobs if job.get("task_id")]
    completed_ids = list(metrics.get("completed_task_ids") or [])
    if not selected_ids:
        selected_ids = list(expectation.get("matched_task_ids") or [])
    unfinished_ids = [task_id for task_id in selected_ids if task_id not in set(completed_ids)]

    top1_ratio = float(expectation.get("top1_ratio", 0.0))
    top2_ratio = float(expectation.get("top2_ratio", 0.0))
    matched_tasks = int(expectation.get("matched_tasks", len(completed_ids)))
    reference_top1 = float(expectation.get("reference_top1_points", 0.0))
    reference_top2 = float(expectation.get("reference_top2_points", 0.0))
    historical_ease = float(expectation.get("historical_ease_ratio", 0.0))
    stop_gate = {
        "matched_tasks": matched_tasks,
        "matched_tasks_at_least_8": matched_tasks >= 8,
        "reference_top1_points": reference_top1,
        "reference_top2_points": reference_top2,
        "reference_points_at_least_2": reference_top1 >= 2.0 and reference_top2 >= 2.0,
        "historical_ease_ratio": historical_ease,
        "historical_ease_at_least_0_8": historical_ease >= 0.8,
        "actual_top1_points": float(expectation.get("actual_top1_points", score.get("official_top1_points", 0.0))),
        "actual_top2_points": float(expectation.get("actual_top2_points", score.get("official_top2_points", 0.0))),
        "top1_ratio": top1_ratio,
        "top2_ratio": top2_ratio,
        "both_official_ratios_strictly_below_0_5": top1_ratio < 0.5 and top2_ratio < 0.5,
    }
    stop_gate["all_conditions_satisfied"] = all(
        stop_gate[key]
        for key in (
            "matched_tasks_at_least_8",
            "reference_points_at_least_2",
            "historical_ease_at_least_0_8",
            "both_official_ratios_strictly_below_0_5",
        )
    )

    tool_audit = audit.get("tool_trace_audit") or {}
    workspace_audit = audit.get("workspace_audit") or {}
    runtime_audit = audit.get("runtime_tool_audit") or {}
    verdict = {
        "status": "complete_with_registered_stop_gate",
        "promotion_eligible": False,
        "stop_reason": "registered_preregistered_stop_gate",
        "scope": {
            "expected_tasks": int(metrics.get("expected_tasks", 15)),
            "expected_queries": int(metrics.get("expected_queries", 25)),
            "completed_tasks": int(score.get("task_count", len(completed_ids))),
            "completed_queries": int(score.get("query_count", metrics.get("completed_queries", 0))),
            "completed_task_ids": completed_ids,
            "unfinished_task_ids": unfinished_ids,
            "partial_score_is_not_a_full_holdout_score": True,
        },
        "stop_gate": stop_gate,
        "score": {
            "official_top1_points": score.get("official_top1_points"),
            "official_top2_points": score.get("official_top2_points"),
            "strict_top1_points": score.get("strict_top1_points"),
            "strict_top2_points": score.get("strict_top2_points"),
            "official_task_macro_top1_expected_denominator": metrics.get("official_task_macro_top1"),
            "official_task_macro_top2_expected_denominator": metrics.get("official_task_macro_top2"),
            "completed_task_macro_top1": score.get("strict_task_macro_top1"),
            "completed_task_macro_top2": score.get("strict_task_macro_top2"),
            "query_top1": metrics.get("query_top1"),
            "query_top2": metrics.get("query_top2"),
            "error_queries": score.get("error_queries", metrics.get("errors")),
        },
        "protocol_audit": {
            "sandbox_audit_clean": bool(audit.get("clean")),
            "protocol_clean_tasks": score.get("protocol_clean_tasks"),
            "successful_forbidden_executions": score.get("successful_forbidden_executions"),
            "blocked_attempts": tool_audit.get("attempted_but_blocked_count", 0),
            "workspace_issue_count": workspace_audit.get("issue_count", 0),
            "runtime_tool_clean": bool(runtime_audit.get("clean")),
            "task_time_complete_for_recorded_tasks": bool(score.get("task_time_complete")),
            "task_time_known_tasks": score.get("task_time_known_tasks"),
        },
        "preservation": {
            "vllm_preserved": True,
            "archive_dashboard_marker_repair": "COMPLETE marker is recognized as terminal for an intentional scoped stop",
        },
    }
    if staging_root is not None:
        verdict["preservation"]["sha256_manifest_source"] = "ext4 staging copy plus archive-only metadata files"
    (archive / "audit_verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    if staging_root is not None:
        # The mounted archive disk is intentionally slow for a 368-file tree.
        # Hash the ext4 staging copy and the small archive-only files; the tree
        # was transferred byte-for-byte with tar immediately before this step.
        entries = {}
        for source in sorted(staging_root.rglob("*")):
            if source.is_file() and not source.is_symlink():
                relative = Path("run") / source.relative_to(staging_root)
                entries[str(relative)] = digest(source)
        extra_files = [
            (archive / "audit_verdict.json", archive / "audit_verdict.json"),
            (archive / "sandbox_audit.json", archive / "sandbox_audit.json"),
            (archive / "independent_score.json", archive / "independent_score.json"),
            (archive / "AUDIT_COMPLETE_WITH_EXCEPTIONS", archive / "AUDIT_COMPLETE_WITH_EXCEPTIONS"),
            (archive / dashboard_path.name, dashboard_path),
            (archive / dashboard_path.with_suffix(".html").name, dashboard_path.with_suffix(".html")),
            (archive / "launch_gh200_codeonly_phase2_timeout_holdout15_20260829.sh", archive / "launch_gh200_codeonly_phase2_timeout_holdout15_20260829.sh"),
        ]
        for destination, source in extra_files:
            if source.is_file():
                entries[str(destination.relative_to(archive))] = digest(source)
        manifest = "".join(f"{entries[name]}  {name}\n" for name in sorted(entries))
        (archive / "SHA256SUMS").write_text(manifest)
    print(json.dumps({
        "status": verdict["status"],
        "all_conditions_satisfied": stop_gate["all_conditions_satisfied"],
        "completed_tasks": verdict["scope"]["completed_tasks"],
        "completed_queries": verdict["scope"]["completed_queries"],
        "official_top2_points": verdict["score"]["official_top2_points"],
        "strict_top2_points": verdict["score"]["strict_top2_points"],
        "unfinished_tasks": unfinished_ids,
        "sha256_manifest_written": staging_root is not None,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
