#!/usr/bin/env python3
"""Combine disjoint grouped ARC dashboards into one audited coverage view.

The inputs are the JSON companions written by ``watch_arc_taskgroup_dashboard``.
This tool never contacts a model server or a remote host.  It deliberately
rejects duplicate task IDs and protocol drift so a coverage number cannot be
created by silently choosing a favorable rerun of the same task.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any

from watch_arc_taskgroup_dashboard import (
    PHASE_ORDER,
    _genuine_successful_forbidden,
    atomic_write,
    render_html,
)


PRODUCTION_SETTINGS: dict[str, Any] = {
    "context_size": 65536,
    "output_limit": 32768,
    "solver_tool_first": False,
    "solver_use_precommit_reasoning": False,
    "reconcile_valid_code_discrepancy": False,
    "reconcile_after_failed_runtime_recovery": False,
}

CONSISTENT_SETTING_KEYS = (
    "model_id",
    "context_size",
    "output_limit",
    "stage_timeout",
    "solver_tool_first",
    "solver_use_precommit_reasoning",
    "reconcile_valid_code_discrepancy",
    "reconcile_after_failed_runtime_recovery",
)


def _load_dashboard(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read dashboard JSON {path}: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("tasks"), list):
        raise ValueError(f"dashboard {path} must contain a task list")
    if not isinstance((value.get("protocol") or {}).get("settings"), dict):
        raise ValueError(f"dashboard {path} has no protocol.settings object")
    return value


def _validate_settings(
    dashboards: list[tuple[Path, dict[str, Any]]],
    *,
    allow_mismatch: bool,
    expected_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings_rows = [((value.get("protocol") or {}).get("settings") or {}) for _, value in dashboards]
    if allow_mismatch:
        return dict(settings_rows[0]) if settings_rows else {}

    expected_contract = expected_settings or PRODUCTION_SETTINGS
    problems: list[str] = []
    for (path, _), settings in zip(dashboards, settings_rows, strict=True):
        for key, expected in expected_contract.items():
            if key not in settings:
                problems.append(f"{path}: missing {key}")
            elif settings[key] != expected:
                problems.append(
                    f"{path}: {key}={settings[key]!r}, expected {expected!r}"
                )
    for key in CONSISTENT_SETTING_KEYS:
        values = {json.dumps(row.get(key), sort_keys=True) for row in settings_rows}
        if len(values) > 1:
            problems.append(f"inconsistent {key}: {sorted(values)}")
    if problems:
        raise ValueError("production settings check failed: " + "; ".join(problems))
    return dict(settings_rows[0]) if settings_rows else {}


def _exact(candidate: Any, gold: Any) -> bool:
    return candidate is not None and candidate == gold


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _normalize_task(task: dict[str, Any], *, source_path: Path) -> dict[str, Any]:
    result = deepcopy(task)
    result["aggregate_source_path"] = str(source_path.resolve())
    queries = result.get("queries")
    if not isinstance(queries, list):
        queries = []
        result["queries"] = queries
    test_count = int(result.get("test_count") or len(queries))
    result["test_count"] = test_count
    result["completed_queries"] = int(result.get("completed_queries") or 0)
    complete = test_count > 0 and result["completed_queries"] >= test_count
    for query in queries:
        top1 = _exact(query.get("attempt_1"), query.get("gold"))
        top2 = top1 or _exact(query.get("attempt_2"), query.get("gold"))
        query["top1_correct"] = top1
        query["top2_correct"] = top2
        query["top2_only"] = top2 and not top1
    if complete:
        top1_hits = sum(bool(query.get("top1_correct")) for query in queries)
        top2_hits = sum(bool(query.get("top2_correct")) for query in queries)
    else:
        # Pending tasks are retained in the denominator, but partial rows never
        # become a query-level or task-level score.
        top1_hits = 0
        top2_hits = 0
    result["top1_hits"] = top1_hits
    result["top2_hits"] = top2_hits
    result["top1_points"] = top1_hits / test_count if test_count else 0.0
    result["top2_points"] = top2_hits / test_count if test_count else 0.0
    result["phase_rank"] = PHASE_ORDER.get(str(result.get("phase") or "queued"), 0)
    for key, default in (
        ("train", []),
        ("stages", []),
        ("audit", {}),
        ("final_candidate_generation", {}),
        ("host_execution_feedback", []),
        ("solver_source_initial", ""),
        ("solver_source_before_reconcile", ""),
        ("solver_source_final", ""),
    ):
        if result.get(key) is None:
            result[key] = default
    return result


def _completed(task: dict[str, Any]) -> bool:
    return int(task.get("test_count") or 0) > 0 and int(
        task.get("completed_queries") or 0
    ) >= int(task.get("test_count") or 0)


def aggregate_dashboards(
    input_paths: list[Path],
    *,
    allow_settings_mismatch: bool = False,
    allow_unclean_completed: bool = False,
    expected_settings: dict[str, Any] | None = None,
    updated_at: str | None = None,
) -> dict[str, Any]:
    if not input_paths:
        raise ValueError("at least one input dashboard is required")
    dashboards = [(path, _load_dashboard(path)) for path in input_paths]
    settings = _validate_settings(
        dashboards,
        allow_mismatch=allow_settings_mismatch,
        expected_settings=expected_settings,
    )

    task_sources: dict[str, str] = {}
    tasks: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for path, dashboard in dashboards:
        source_task_ids: list[str] = []
        for raw_task in dashboard["tasks"]:
            if not isinstance(raw_task, dict) or not raw_task.get("task_id"):
                raise ValueError(f"dashboard {path} contains a task without task_id")
            task_id = str(raw_task["task_id"])
            if task_id in task_sources:
                raise ValueError(
                    f"duplicate task_id {task_id}: {task_sources[task_id]} and {path}"
                )
            task_sources[task_id] = str(path)
            source_task_ids.append(task_id)
            tasks.append(_normalize_task(raw_task, source_path=path))
        provenance.append(
            {
                "path": str(path.resolve()),
                "source": dashboard.get("source"),
                "updated_at": dashboard.get("updated_at"),
                "state": dashboard.get("state") or {},
                "protocol_settings": (dashboard.get("protocol") or {}).get("settings") or {},
                "task_ids": source_task_ids,
            }
        )

    completed = [task for task in tasks if _completed(task)]
    unclean = [task["task_id"] for task in completed if task.get("protocol_clean") is not True]
    if unclean and not allow_unclean_completed:
        raise ValueError(f"completed tasks are not protocol_clean: {unclean}")

    completed_clean = [task for task in completed if task.get("protocol_clean") is True]
    expected_tasks = len(tasks)
    expected_queries = sum(int(task.get("test_count") or 0) for task in tasks)
    completed_queries = sum(int(task.get("test_count") or 0) for task in completed)
    query_top1 = sum(int(task.get("top1_hits") or 0) for task in completed)
    query_top2 = sum(int(task.get("top2_hits") or 0) for task in completed)
    top1_points = sum(float(task.get("top1_points") or 0.0) for task in completed)
    top2_points = sum(float(task.get("top2_points") or 0.0) for task in completed)
    strict_completed = [
        task for task in completed if not bool(task.get("solver_output_inspection"))
    ]
    strict_query_top1 = sum(int(task.get("top1_hits") or 0) for task in strict_completed)
    strict_query_top2 = sum(int(task.get("top2_hits") or 0) for task in strict_completed)
    strict_top1_points = sum(
        float(task.get("top1_points") or 0.0) for task in strict_completed
    )
    strict_top2_points = sum(
        float(task.get("top2_points") or 0.0) for task in strict_completed
    )
    task_seconds = [float(task["seconds"]) for task in completed if task.get("seconds") is not None]

    metrics = {
        "completed_queries": completed_queries,
        "expected_queries": expected_queries,
        "completed_tasks": len(completed),
        "expected_tasks": expected_tasks,
        "query_top1": query_top1,
        "query_top2": query_top2,
        "query_top2_only_lift": query_top2 - query_top1,
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "official_top2_only_lift_points": top2_points - top1_points,
        "official_task_macro_top1": top1_points / expected_tasks if expected_tasks else 0.0,
        "official_task_macro_top2": top2_points / expected_tasks if expected_tasks else 0.0,
        "strict_no_test_execution_query_top1": strict_query_top1,
        "strict_no_test_execution_query_top2": strict_query_top2,
        "strict_no_test_execution_top1_points": strict_top1_points,
        "strict_no_test_execution_top2_points": strict_top2_points,
        "strict_no_test_execution_task_macro_top1": (
            strict_top1_points / expected_tasks if expected_tasks else 0.0
        ),
        "strict_no_test_execution_task_macro_top2": (
            strict_top2_points / expected_tasks if expected_tasks else 0.0
        ),
        "solver_output_inspection_top1_points": top1_points - strict_top1_points,
        "solver_output_inspection_top2_points": top2_points - strict_top2_points,
        "completed_task_macro_top1": top1_points / len(completed) if completed else 0.0,
        "completed_task_macro_top2": top2_points / len(completed) if completed else 0.0,
        "fully_solved_tasks_top1": sum(
            float(task.get("top1_points") or 0.0) == 1.0 for task in completed
        ),
        "fully_solved_tasks_top2": sum(
            float(task.get("top2_points") or 0.0) == 1.0 for task in completed
        ),
        "completed_task_ids": [task["task_id"] for task in completed],
        "completed_protocol_clean_tasks": len(completed_clean),
        "pending_tasks": expected_tasks - len(completed),
        "errors": sum(bool(task.get("error")) for task in completed),
    }

    phase_counts = Counter(str(task.get("phase") or "queued") for task in tasks)
    blocked_access_attempts = sum(
        len(
            (task.get("audit") or {}).get(
                "genuine_attempted_but_blocked",
                (task.get("audit") or {}).get("attempted_but_blocked") or [],
            )
        )
        for task in tasks
    )
    successful_forbidden_tasks = sum(
        bool(_genuine_successful_forbidden(task.get("audit") or {})) for task in tasks
    )
    workspace_preflight_tasks = sum(
        isinstance((task.get("audit") or {}).get("workspace_preflight"), dict)
        for task in tasks
    )
    stale_or_label_issue_tasks = sum(
        bool(
            ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "stale_artifacts_present"
            )
            or ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "symlinks_present"
            )
            or ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "test_solution_keys_present"
            )
            or (task.get("audit") or {}).get("protected_input_mutations")
            or (task.get("audit") or {}).get("protected_fixture_mutations")
            or (task.get("audit") or {}).get("generated_answers_modified_after_freeze")
        )
        for task in tasks
    )
    runtime_tool_rows = [
        ((task.get("audit") or {}).get("workspace_preflight") or {}).get("runtime_tool")
        for task in completed
    ]
    runtime_tool_rows = [row for row in runtime_tool_rows if isinstance(row, dict)]
    runtime_tool_hashes = sorted(
        {str(row["sha256"]) for row in runtime_tool_rows if row.get("sha256")}
    )
    runtime_tool_clean = bool(runtime_tool_rows) and all(
        not row.get("symlink")
        and not row.get("forbidden_imports")
        and not row.get("forbidden_artifact_markers")
        for row in runtime_tool_rows
    )
    protocol_metrics = {
        "precommit_available_tasks": sum(bool(task.get("precommit_available")) for task in tasks),
        "precommit_length_tasks": sum(task.get("precommit_finish_reason") == "length" for task in tasks),
        "runtime_recovery_tasks": sum(bool(task.get("runtime_recovery_ran")) for task in tasks),
        "reconciliation_tasks": sum(bool(task.get("reconciliation_ran")) for task in tasks),
        "two_guess_tasks": sum(
            bool((task.get("final_candidate_generation") or {}).get("two_guess_request_ran"))
            for task in tasks
        ),
        "second_candidate_tasks": sum(
            bool((task.get("final_candidate_generation") or {}).get("second_candidate_request_ran"))
            for task in tasks
        ),
        "missing_attempt_1": sum(
            query.get("attempt_1") is None for task in tasks for query in task.get("queries", [])
        ),
        "missing_attempt_2": sum(
            query.get("attempt_2") is None for task in tasks for query in task.get("queries", [])
        ),
        "protocol_clean_tasks": sum(task.get("protocol_clean") is True for task in tasks),
        "completed_protocol_clean_tasks": len(completed_clean),
        "completed_task_count": len(completed),
        "solver_output_inspection_tasks": sum(
            bool((task.get("audit") or {}).get("solver_output_inspection_attempts"))
            for task in tasks
        ),
        "successful_forbidden_tasks": successful_forbidden_tasks,
        "blocked_access_attempts": blocked_access_attempts,
        "workspace_preflight_tasks": workspace_preflight_tasks,
        "stale_or_label_issue_tasks": stale_or_label_issue_tasks,
        "runtime_tool_clean": runtime_tool_clean,
        "runtime_tool_hashes": runtime_tool_hashes,
    }
    stage_rows = [stage for task in completed for stage in (task.get("stages") or [])]
    aggregate_metrics = {
        "runtime_seconds": {
            "count": len(task_seconds),
            "sum": sum(task_seconds),
            "mean": statistics.fmean(task_seconds) if task_seconds else None,
            "p50": _percentile(task_seconds, 0.5),
            "p90": _percentile(task_seconds, 0.9),
            "max": max(task_seconds) if task_seconds else None,
        },
        "recovery_tasks": protocol_metrics["runtime_recovery_tasks"],
        "task_errors": sum(bool(task.get("error")) for task in completed),
        "query_errors": sum(
            bool(query.get("error")) for task in completed for query in task.get("queries", [])
        ),
        "stage_errors": sum(bool(stage.get("error")) for stage in stage_rows),
        "timed_out_stages": sum(bool(stage.get("timed_out")) for stage in stage_rows),
        "top2_only_query_lift": query_top2 - query_top1,
        "top2_only_task_points": top2_points - top1_points,
    }

    source_states = [(value.get("state") or {}) for _, value in dashboards]
    any_active = any(bool(state.get("active")) and not bool(state.get("final")) for state in source_states)
    all_complete = len(completed) == expected_tasks
    state = {
        "active": any_active,
        "final": all_complete and all(bool(state.get("final")) for state in source_states),
        # These shards ran at different times and on two hosts.  Summing task
        # durations is useful compute accounting, but it is not elapsed wall
        # time for one run and must not be rendered as such.
        "wall_seconds": None,
        "aggregate_task_seconds": sum(task_seconds),
        # Source dashboards span different hosts and times.  Their current
        # server gauges may belong to unrelated later experiments, so summing
        # them would make a completed aggregate appear to have active requests.
        "vllm_running": None,
        "vllm_waiting": None,
        "vllm_preemptions": None,
        "source_vllm_metrics_not_aggregated": True,
    }
    protocol = deepcopy(dashboards[0][1].get("protocol") or {})
    protocol["name"] = "Aggregate audit-clean GH200 production baseline"
    protocol["concurrency"] = f"source-dependent across {len(dashboards)} runs"
    protocol["settings"] = settings
    return {
        "updated_at": updated_at
        or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "source": "explicit aggregate of grouped dashboard JSON inputs",
        "state": state,
        "selected_task_ids": [task["task_id"] for task in tasks],
        "selection_explicit": True,
        "metrics": metrics,
        "aggregate_metrics": aggregate_metrics,
        "phase_counts": dict(phase_counts),
        "protocol_metrics": protocol_metrics,
        "cheat_path_audit": {
            "blocked_access_attempts": blocked_access_attempts,
            "successful_forbidden_tasks": successful_forbidden_tasks,
            "workspace_preflight_tasks": workspace_preflight_tasks,
            "completed_task_count": len(completed),
            "stale_or_label_issue_tasks": stale_or_label_issue_tasks,
            "runtime_tool_clean": runtime_tool_clean,
            "runtime_tool_hashes": runtime_tool_hashes,
        },
        "tasks": tasks,
        "protocol": protocol,
        "aggregate_provenance": provenance,
        "aggregate_policy": {
            "duplicates": "rejected",
            "settings_mismatch_allowed": allow_settings_mismatch,
            "unclean_completed_allowed": allow_unclean_completed,
            "expected_settings": expected_settings or PRODUCTION_SETTINGS,
            "partial_tasks_score_zero_until_complete": True,
        },
    }


def render_aggregate_html(data: dict[str, Any]) -> str:
    """Render the existing full task dashboard with an aggregate audit summary."""
    html = render_html(data, refresh_seconds=0)
    metrics = data.get("metrics") or {}
    aggregate_metrics = data.get("aggregate_metrics") or {}
    runtime = aggregate_metrics.get("runtime_seconds") or {}
    provenance = data.get("aggregate_provenance") or []

    def number(value: Any, digits: int = 1) -> str:
        return "—" if value is None else f"{float(value):.{digits}f}"

    panel = (
        '<section class="protocol" id="aggregate-audit-summary">'
        "<b>Aggregate audit summary:</b> "
        f'{int(metrics.get("completed_protocol_clean_tasks") or 0)} clean completed / '
        f'{int(metrics.get("expected_tasks") or 0)} expected tasks; '
        f'{int(metrics.get("pending_tasks") or 0)} pending. '
        f'Top-2-only lift: {int(metrics.get("query_top2_only_lift") or 0)} queries / '
        f'{number(metrics.get("official_top2_only_lift_points"), 2)} task points. '
        f'Aggregate task-seconds: total {number(runtime.get("sum"))}, '
        f'mean {number(runtime.get("mean"))}, '
        f'p50 {number(runtime.get("p50"))}, p90 {number(runtime.get("p90"))}, '
        f'max {number(runtime.get("max"))}; cross-shard wall time unavailable. '
        f'Recovery tasks: {int(aggregate_metrics.get("recovery_tasks") or 0)}; '
        f'task/query/stage errors: {int(aggregate_metrics.get("task_errors") or 0)} / '
        f'{int(aggregate_metrics.get("query_errors") or 0)} / '
        f'{int(aggregate_metrics.get("stage_errors") or 0)}; '
        f'timed-out stages: {int(aggregate_metrics.get("timed_out_stages") or 0)}. '
        f'Explicit source dashboards: {len(provenance)}.'
        "</section>"
    )
    marker = '<section class="phase-strip" id="phase-strip"></section>'
    if marker not in html:
        raise ValueError("existing grouped dashboard template marker is missing")
    # All dynamic task data remains embedded by render_html.  The extra panel
    # contains only recomputed numeric summaries and no model-controlled text.
    return html.replace(marker, panel + marker, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Disjoint grouped dashboard JSON files")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    parser.add_argument("--allow-settings-mismatch", action="store_true")
    parser.add_argument("--allow-unclean-completed", action="store_true")
    parser.add_argument(
        "--expected-settings-json",
        type=Path,
        help=(
            "Exact settings contract for a non-default production candidate. "
            "All supplied keys must match every source dashboard."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_settings = None
    if args.expected_settings_json is not None:
        expected_settings = json.loads(
            args.expected_settings_json.read_text(encoding="utf-8")
        )
        if not isinstance(expected_settings, dict) or not expected_settings:
            raise ValueError("--expected-settings-json must contain a non-empty object")
    data = aggregate_dashboards(
        args.inputs,
        allow_settings_mismatch=args.allow_settings_mismatch,
        allow_unclean_completed=args.allow_unclean_completed,
        expected_settings=expected_settings,
    )
    output_html = args.output_html or args.output_json.with_suffix(".html")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output_json, json.dumps(data, indent=2) + "\n")
    atomic_write(output_html, render_aggregate_html(data))
    print(
        json.dumps(
            {
                "output_json": str(args.output_json),
                "output_html": str(output_html),
                "completed_clean_tasks": data["metrics"]["completed_protocol_clean_tasks"],
                "expected_tasks": data["metrics"]["expected_tasks"],
                "official_task_macro_top1": data["metrics"]["official_task_macro_top1"],
                "official_task_macro_top2": data["metrics"]["official_task_macro_top2"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
