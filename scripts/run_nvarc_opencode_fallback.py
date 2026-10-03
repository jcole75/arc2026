#!/usr/bin/env python3
"""Run a checkpointed, label-free OpenCode fallback behind NVARC outputs."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from src.modules.nvarc_opencode_ensemble import (  # noqa: E402
    aggregate_airv_view_records,
    as_arc_grid,
    atomic_write_json,
    build_opencode_jobs,
    build_progressive_view_plan,
    classify_nvarc_slots,
    grids_equal,
    is_placeholder_grid,
    load_nvarc_occurrence_counts,
    merge_nvarc_with_opencode,
    reconstruct_airv_view_records,
    route_airv_views,
    summarize_slot_report,
    transform_task_for_view,
    validate_airv_view_records,
    validate_slot_report,
    visible_task_cost,
)


PROGRESSIVE_PHASES = (
    ("A", "identity", "both-empty identity"),
    ("B", "identity", "one-slot identity"),
    ("C", "rot90", "both-empty optional upgrade"),
)


def progressive_worker_endpoints(
    endpoints: list[str],
    *,
    concurrency: int,
    multiplex: bool,
) -> list[str]:
    """Return the worker-slot endpoint list for progressive scheduling.

    Kaggle supplies one single-slot server per distinct endpoint, so the safe
    default deduplicates URLs.  A GH200 vLLM server can intentionally multiplex
    many rollouts on one endpoint; that behavior requires an explicit opt-in so
    notebook defaults cannot accidentally oversubscribe a one-slot server.
    """
    selected = endpoints[: max(1, int(concurrency))]
    return selected if multiplex else list(dict.fromkeys(selected))


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_saved_slot_report(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    payload = _load_json(path)
    if isinstance(payload, dict) and isinstance(payload.get("slots"), dict):
        return payload["slots"]
    return payload if isinstance(payload, dict) else None


def _parse_task_ids(spec: str | None) -> list[str] | None:
    if not spec:
        return None
    return [value.strip() for value in spec.split(",") if value.strip()]


def order_jobs(
    jobs: list[dict[str, Any]],
    challenges: dict[str, Any],
    *,
    policy: str,
    explicit_task_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Order atomic tasks using label-free information only."""
    if policy == "challenge":
        return list(jobs)
    if policy == "explicit":
        if explicit_task_ids is None:
            raise ValueError("explicit job order requires task IDs")
        if len(explicit_task_ids) != len(set(explicit_task_ids)):
            raise ValueError("explicit job order contains duplicate task IDs")
        by_id = {str(job["task_id"]): job for job in jobs}
        if len(by_id) != len(jobs):
            raise ValueError("jobs contain duplicate task IDs")
        missing = sorted(set(by_id) - set(explicit_task_ids))
        if missing:
            raise ValueError(f"explicit job order omits eligible task IDs: {missing}")
        return [by_id[task_id] for task_id in explicit_task_ids if task_id in by_id]
    if policy == "multi-test-first":
        return sorted(
            jobs,
            key=lambda job: (
                int(job.get("priority", 1)),
                -len((challenges.get(str(job["task_id"])) or {}).get("test") or []),
                int(job.get("task_order", 0)),
                str(job["task_id"]),
            ),
        )
    if policy != "visible-sjf":
        raise ValueError(f"unsupported job-order policy: {policy}")
    return sorted(
        jobs,
        key=lambda job: (
            int(job.get("priority", 1)),
            visible_task_cost(challenges[str(job["task_id"])]),
            int(job.get("task_order", 0)),
            str(job["task_id"]),
        ),
    )


def load_explicit_job_order(path: Path, challenges_path: Path) -> tuple[list[str], dict[str, Any]]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("schema") != "opencode-label-free-explicit-job-order-v1":
        raise ValueError("unsupported explicit job-order manifest schema")
    expected = hashlib.sha256(challenges_path.read_bytes()).hexdigest()
    if payload.get("challenges_sha256") != expected:
        raise ValueError("explicit job-order challenge hash mismatch")
    for key in ("query_outputs_read", "scores_read", "outcomes_read"):
        if payload.get(key) is not False:
            raise ValueError(f"explicit job-order manifest does not prove {key}=false")
    task_ids = payload.get("task_ids")
    if (not isinstance(task_ids, list) or not task_ids
            or any(not isinstance(task_id, str) or not task_id for task_id in task_ids)
            or len(task_ids) != len(set(task_ids))):
        raise ValueError("explicit job-order task_ids must be a nonempty unique string list")
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    unknown = sorted(set(task_ids) - set(challenges))
    if unknown:
        raise ValueError(f"explicit job-order manifest contains unknown task IDs: {unknown}")
    if not isinstance(payload.get("order_seed"), int):
        raise ValueError("explicit job-order order_seed must be an integer")
    if not isinstance(payload.get("order_role"), str) or not payload["order_role"].strip():
        raise ValueError("explicit job-order order_role must be a nonempty string")
    return task_ids, {"schema": payload["schema"], "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "challenges_sha256": expected, "task_count": len(task_ids),
        "order_seed": payload["order_seed"], "order_role": payload["order_role"],
        "query_outputs_read": False, "scores_read": False, "outcomes_read": False}


def load_task_panel(
    manifest_path: Path,
    *,
    panel: str,
    challenges_path: Path,
    challenges: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Load a pinned label-free task panel and verify its challenge source."""
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if not isinstance(manifest, dict):
        raise SystemExit("task panel manifest must be a JSON object")
    if manifest.get("protocol") not in {
        "arc2-label-free-paired-panels-v1",
        "arc2-label-free-paired-panels-v2",
        "arc-label-free-fixed-panels-v1",
    }:
        raise SystemExit("unsupported task panel manifest protocol")
    source = manifest.get("source") or {}
    challenge_sha256 = hashlib.sha256(challenges_path.read_bytes()).hexdigest()
    if source.get("sha256") != challenge_sha256:
        raise SystemExit("task panel challenge SHA-256 mismatch; refusing a drifting panel")
    key = f"{panel}_task_ids"
    task_ids = manifest.get(key)
    if not isinstance(task_ids, list) or not task_ids:
        raise SystemExit(f"task panel manifest has no non-empty {key}")
    normalized = [str(task_id) for task_id in task_ids]
    if len(set(normalized)) != len(normalized):
        raise SystemExit(f"task panel {panel} contains duplicate task IDs")
    missing = sorted(set(normalized) - set(challenges))
    if missing:
        raise SystemExit("task panel contains IDs absent from challenges: " + ",".join(missing))
    if int(source.get("task_count", -1)) != len(challenges):
        raise SystemExit("task panel source task count does not match challenges")
    provenance = {
        "protocol": manifest["protocol"],
        "panel": panel,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "challenge_sha256": challenge_sha256,
        "task_ids": normalized,
    }
    return normalized, provenance


def _evaluate_with_repl_cleanup(evaluator, task_id, task, query_specs, *, args):
    """Retain the REPL across stages, then release this task's exact workspaces."""
    try:
        return evaluator(task_id, task, query_specs, args=args)
    finally:
        from arc_training_repl import cleanup_server

        root = getattr(args, "scratch_root", None)
        if root is not None:
            root = Path(root)
            roots = [root]
            if getattr(args, "airv_mode", None) == "adaptive_two_pass":
                roots.extend(root / "adaptive_two_pass" / phase for phase in ("first", "second"))
            for task_root in roots:
                cleanup_server(task_root / f"scratch_{task_id}")


def _evaluate_job(
    job: dict[str, Any],
    challenges: dict[str, Any],
    args: argparse.Namespace,
    endpoint: str,
) -> list[dict[str, Any]]:
    task_id = str(job["task_id"])
    query_specs = list(job.get("queries") or [])
    if float(getattr(args, "stop_at_unix", float("inf"))) - time.time() <= 10.0:
        return [{"task_id": task_id, "task_group_id": task_id,
                 "test_index": int(spec["test_index"]), "attempt_1": None, "attempt_2": None,
                 "source_written": False, "training_ok_final": False,
                 "execution_status": "not_started_deadline_exhausted", "error": None,
                 "stages": [], "fallback_priority": int(job["priority"]),
                 "nvarc_empty_slots": list(spec.get("empty_slots") or []), "endpoint": endpoint}
                for spec in query_specs]
    needs_two_candidates = any(set(spec.get("empty_slots") or []) == {"attempt_1", "attempt_2"} for spec in query_specs)
    if args.airv_mode == "adaptive_two_pass":
        # The adaptive protocol owns two nested passes.  Give it the same
        # bounded clone as the single/AIRV paths so its first pass cannot run
        # past the scheduler or per-task envelope before the second pass sees
        # the remaining time.
        worker_args = _bounded_worker_args(args, endpoint)
        remaining = float(
            getattr(worker_args, "scheduler_remaining_seconds_at_dispatch", float("inf"))
        )
        task_budget = float(getattr(worker_args, "task_budget_seconds", 0.0) or 0.0)
        if task_budget > 0:
            remaining = min(remaining, task_budget)
        first_timeout = min(
            max(1.0, float(getattr(args, "adaptive_first_stage_timeout", 900.0))),
            float(getattr(worker_args, "stage_timeout", float("inf"))),
            remaining,
        )
        second_timeout = min(
            max(1.0, float(getattr(args, "adaptive_second_stage_timeout", 900.0))),
            max(1.0, remaining - first_timeout),
        )
        worker_args.adaptive_first_stage_timeout = first_timeout
        worker_args.adaptive_second_stage_timeout = second_timeout
        if math.isfinite(remaining):
            worker_args.stop_at_unix = time.time() + remaining
        records = _evaluate_with_repl_cleanup(
            protocol.evaluate_adaptive_two_pass_task,
            task_id,
            challenges[task_id],
            query_specs,
            args=worker_args,
        )
    else:
        views = route_airv_views(job, args.airv_mode)
    if args.airv_mode == "single":
        worker_args = _bounded_worker_args(args, endpoint)
        passive = getattr(args, "_passive_candidate_coordinator", None)
        if passive is not None:
            worker_args._completed_candidate_sink = passive.sink_for_task(task_id)
            worker_args._completed_candidate_cutoff_unix = passive.cutoff_unix
        evaluator = (
            protocol.evaluate_code_only_task
            if bool(getattr(args, "single_code_only", False)) or not needs_two_candidates
            else protocol.evaluate_task
        )
        records = _evaluate_with_repl_cleanup(evaluator, task_id, challenges[task_id], query_specs, args=worker_args)
        _validated, validation_errors = validate_airv_view_records(task_id, query_specs, records)
        if validation_errors:
            records = [
                {
                    "task_id": task_id,
                    "task_group_id": task_id,
                    "test_index": int(spec["test_index"]),
                    "attempt_1": None,
                    "attempt_2": None,
                    "error": ("single-view whole-task result failed closed: " + ",".join(validation_errors)),
                    "audit": {
                        "protocol_clean": False,
                        "task_grouped": True,
                        "shared_solver_across_test_inputs": True,
                        "task_atomic_validation_errors": validation_errors,
                    },
                }
                for spec in query_specs
            ]
    elif args.airv_mode != "adaptive_two_pass":
        # Each transformed view receives an independent workspace and agent
        # rollout. Views run sequentially on this endpoint because Kaggle's
        # production llama.cpp servers use one decoding slot each; task-level
        # parallelism already keeps all four L4s occupied.
        records_by_view: dict[str, Any] = {}
        for view in views:
            if getattr(args, "stop_at_unix", float("inf")) <= time.time():
                records_by_view[view] = []
                continue
            view_args = _bounded_worker_args(args, endpoint)
            view_args.scratch_root = args.scratch_root / "airv_views" / task_id / view
            transformed_task = transform_task_for_view(challenges[task_id], view)
            try:
                records_by_view[view] = _evaluate_with_repl_cleanup(
                    protocol.evaluate_code_only_task, task_id, transformed_task, query_specs, args=view_args
                )
            except Exception as exc:
                records_by_view[view] = [
                    {
                        "task_id": task_id,
                        "test_index": int(spec["test_index"]),
                        "attempt_1": None,
                        "attempt_2": None,
                        "error": f"AIRV {view} worker failed: {type(exc).__name__}: {exc}",
                        "audit": {
                            "protocol_clean": False,
                            "task_grouped": True,
                            "shared_solver_across_test_inputs": True,
                        },
                    }
                    for spec in query_specs
                ]
        records = aggregate_airv_view_records(task_id, query_specs, views, records_by_view)
    for record in records:
        record["fallback_priority"] = int(job["priority"])
        record["endpoint"] = endpoint
        record["nvarc_empty_slots"] = next(
            (
                list(spec.get("empty_slots") or [])
                for spec in query_specs
                if int(spec["test_index"]) == int(record.get("test_index", -1))
            ),
            [],
        )
    return records


def _bounded_worker_args(args: argparse.Namespace, endpoint: str) -> argparse.Namespace:
    """Clamp a newly dispatched task to the remaining scheduler window.

    ``stop_at_unix`` previously prevented only *new* dispatch after the global
    deadline. A task admitted shortly before that boundary could still consume
    its complete solver plus no-write-rescue envelope, leaving the outer
    notebook watchdog to kill it before the task-level checkpoint was written.
    Keep a small publication allowance, bound the main stage to what remains,
    and reserve part of that same envelope for an optional no-write rescue.
    """

    worker_args = copy.copy(args)
    worker_args.base_url = endpoint
    stop_at = float(getattr(args, "stop_at_unix", float("inf")))
    if math.isfinite(stop_at):
        publication_allowance = 10.0
        remaining = max(0.0, stop_at - time.time() - publication_allowance)
    else:
        # A per-task budget still applies when the outer scheduler has no
        # deadline.  The previous early return made --task-budget-seconds a
        # no-op for this common single-task configuration.
        remaining = float("inf")
    raw_stage_timeout = getattr(
        args,
        "stage_timeout",
        float("inf") if getattr(args, "no_task_timeout", False) else 1.0,
    )
    # Older embedded callers represented --no-task-timeout as None before the
    # CLI normalized it to infinity.  Preserve that meaning while still
    # allowing a finite task budget or shared stop to clamp the worker.
    if raw_stage_timeout is None:
        raw_stage_timeout = float("inf") if getattr(args, "no_task_timeout", False) else 1.0
    configured_stage = max(1.0, float(raw_stage_timeout))
    configured_rescue = max(
        0.0,
        float(getattr(args, "no_write_rescue_timeout", 0.0) or 0.0),
    )
    # Preserve the user's ceiling separately from the initial reservation.
    # A code-only task with an enclosing deadline can reclaim unused primary
    # time after an early stop; other evaluator paths retain the static cap.
    worker_args.configured_no_write_rescue_timeout = configured_rescue
    task_budget = float(getattr(args, "task_budget_seconds", 0.0) or 0.0)
    effective_budget = min(task_budget, remaining) if task_budget > 0 else remaining
    if task_budget > 0:
        worker_args.configured_task_budget_seconds = task_budget
        worker_args.task_budget_seconds = effective_budget
    if math.isfinite(effective_budget):
        # The prior stage-first clamp consumed the whole shared window when
        # --no-task-timeout selected an infinite primary stage.  Every no-write
        # rescue then received zero seconds, even after an early unchanged-code
        # stop.  Keep at least three quarters for the primary; a finite rescue
        # receives at most its configured timeout and stays inside the same
        # task and notebook deadlines.
        rescue_reserve = min(configured_rescue, effective_budget / 4.0)
        worker_args.stage_timeout = min(
            configured_stage, max(0.0, effective_budget - rescue_reserve)
        )
        worker_args.no_write_rescue_timeout = min(
            configured_rescue, max(0.0, effective_budget - worker_args.stage_timeout)
        )
    else:
        worker_args.stage_timeout = configured_stage
        worker_args.no_write_rescue_timeout = configured_rescue
    worker_args.scheduler_remaining_seconds_at_dispatch = remaining
    worker_args.scheduler_deadline_clamped = (
        worker_args.stage_timeout < configured_stage
        or worker_args.no_write_rescue_timeout < configured_rescue
    )
    return worker_args


def _evaluate_progressive_view(
    plan_item: dict[str, Any],
    challenges: dict[str, Any],
    args: argparse.Namespace,
    endpoint: str,
) -> list[dict[str, Any]]:
    """Run exactly one independent whole-task code-only view."""
    job = plan_item["job"]
    task_id = str(job["task_id"])
    view = str(plan_item["view"])
    query_specs = list(job.get("queries") or [])
    view_args = copy.copy(args)
    view_args.base_url = endpoint
    view_args.scratch_root = args.scratch_root / "airv_views" / task_id / view
    repair_variant = getattr(args, "progressive_repair_opencode_variant", None)
    view_args.opencode_variant = repair_variant if view == "rot90" and repair_variant else args.opencode_variant
    transformed_task = transform_task_for_view(challenges[task_id], view)
    rows = _evaluate_with_repl_cleanup(
        protocol.evaluate_code_only_task, task_id, transformed_task, query_specs, args=view_args
    )
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        row["endpoint"] = endpoint
        row["airv_view"] = view
        row["progressive_opencode_variant"] = view_args.opencode_variant
        row["progressive_phase"] = plan_item["phase"]
        row["fallback_priority"] = int(job["priority"])
        row["nvarc_empty_slots"] = next(
            (
                list(spec.get("empty_slots") or [])
                for spec in query_specs
                if int(spec["test_index"]) == int(row.get("test_index", -1))
            ),
            [],
        )
    return rows


def _task_rows(records: list[dict[str, Any]], task_id: str) -> list[dict[str, Any]]:
    return [row for row in records if str(row.get("task_id")) == task_id]


def _replace_task_rows(
    records: list[dict[str, Any]],
    task_id: str,
    replacement: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output = [row for row in records if str(row.get("task_id")) != task_id]
    output.extend(replacement)
    return sorted(
        output,
        key=lambda row: (str(row.get("task_id")), int(row.get("test_index", -1))),
    )


def _annotate_progressive_aggregate(
    rows: list[dict[str, Any]],
    plan_item: dict[str, Any],
    endpoint: str,
) -> list[dict[str, Any]]:
    job = plan_item["job"]
    planned_views = ["identity", "rot90"] if int(job["priority"]) == 0 else ["identity"]
    completed_views = ["identity"] if plan_item["view"] == "identity" else ["identity", "rot90"]
    upgrade_pending = "rot90" in planned_views and "rot90" not in completed_views
    for row in rows:
        row["endpoint"] = endpoint
        row["progressive_phase"] = plan_item["phase"]
        row["progressive_checkpoint"] = "identity" if plan_item["view"] == "identity" else "identity+rot90"
        row["airv_planned_views"] = planned_views
        row["airv_completed_views"] = completed_views
        row["airv_upgrade_pending"] = upgrade_pending
        row["audit"] = {
            **dict(row.get("audit") or {}),
            "airv_planned_views": planned_views,
            "airv_completed_views": completed_views,
            "airv_upgrade_pending": upgrade_pending,
        }
        row["fallback_priority"] = int(job["priority"])
        row["nvarc_empty_slots"] = next(
            (
                list(spec.get("empty_slots") or [])
                for spec in job.get("queries") or []
                if int(spec["test_index"]) == int(row.get("test_index", -1))
            ),
            [],
        )
    return rows


def _compact_published_progressive_attempt(
    attempt: dict[str, Any],
    raw_rows: list[dict[str, Any]],
    resume_manifest: dict[str, Any],
) -> None:
    audits = [row.get("audit") or {} for row in raw_rows if isinstance(row, dict)]
    attempt.pop("raw_records", None)
    attempt["raw_record_count"] = len(raw_rows)
    attempt["raw_records_sha256"] = _canonical_sha256(raw_rows)
    attempt["generation_settings_sha256"] = _canonical_sha256(resume_manifest.get("settings") or {})
    attempt["audit_summary"] = {
        "protocol_clean_count": sum(bool(audit.get("protocol_clean")) for audit in audits),
        "task_grouped_count": sum(bool(audit.get("task_grouped")) for audit in audits),
        "shared_solver_count": sum(bool(audit.get("shared_solver_across_test_inputs")) for audit in audits),
        "error_row_count": sum(bool(row.get("error")) for row in raw_rows),
    }


def _progressive_completed_views(records: list[dict[str, Any]], job: dict[str, Any]) -> set[str]:
    task_id = str(job["task_id"])
    task_records = _task_rows(records, task_id)
    completed: set[str] = set()
    for view in ("identity", "rot90"):
        _rows, errors = reconstruct_airv_view_records(task_id, list(job.get("queries") or []), task_records, view)
        if not errors:
            completed.add(view)
    return completed


def _update_progressive_completion_metadata(
    metadata: dict[str, Any],
    records: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    challenges: dict[str, Any],
    *,
    last_event: dict[str, Any] | None,
) -> None:
    identity_tasks: list[str] = []
    rot90_tasks: list[str] = []
    for job in jobs:
        task_id = str(job["task_id"])
        completed = _progressive_completed_views(records, job)
        if "identity" in completed:
            identity_tasks.append(task_id)
        if "rot90" in completed:
            rot90_tasks.append(task_id)
    attempts = list(metadata.get("progressive_view_attempts") or [])
    useful = _progressive_useful_identity_coverage(records, jobs, challenges)
    published_useful = _progressive_useful_published_coverage(records, jobs, challenges)
    metadata["progressive_completion"] = {
        "identity_completed_task_count": len(identity_tasks),
        "identity_completed_task_ids": identity_tasks,
        "rot90_completed_task_count": len(rot90_tasks),
        "rot90_completed_task_ids": rot90_tasks,
        "clean_attempt_count": sum(bool(row.get("clean")) for row in attempts),
        "failed_or_unclean_attempt_count": sum(not bool(row.get("clean")) for row in attempts),
        **useful,
        **published_useful,
        "last_event": last_event,
    }


def _progressive_useful_identity_coverage(
    records: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    challenges: dict[str, Any],
) -> dict[str, Any]:
    """Count label-safe, non-placeholder identity candidates.

    A structurally clean checkpoint can still contain no candidate, a ``[[0]]``
    placeholder, or a fallback copy of the visible test input.  Those rows are
    useful for audit/resume but do not satisfy the production first-pass
    coverage gate.
    """
    useful_task_ids: list[str] = []
    useful_query_count = 0
    expected_query_count = 0
    unusable_queries: list[dict[str, Any]] = []
    for job in jobs:
        task_id = str(job["task_id"])
        query_specs = list(job.get("queries") or [])
        expected_query_count += len(query_specs)
        raw_rows, reconstruction_errors = reconstruct_airv_view_records(
            task_id, query_specs, _task_rows(records, task_id), "identity"
        )
        raw_by_index = {
            int(row["test_index"]): row
            for row in raw_rows
            if isinstance(row, dict) and isinstance(row.get("test_index"), int)
        }
        task_is_useful = bool(query_specs) and not reconstruction_errors
        for spec in query_specs:
            test_index = int(spec["test_index"])
            row = raw_by_index.get(test_index)
            visible_input = (
                challenges.get(task_id, {}).get("test", [{}])[test_index].get("input")
                if test_index < len(challenges.get(task_id, {}).get("test", []))
                else None
            )
            candidates: list[list[list[int]]] = []
            if row is not None:
                for attempt in ("attempt_1", "attempt_2"):
                    grid = as_arc_grid(row.get(attempt))
                    source = str(row.get(f"{attempt}_source") or "").lower()
                    if (
                        grid is not None
                        and not is_placeholder_grid(grid)
                        and not grids_equal(grid, visible_input)
                        and "copy_input" not in source
                        and "input_copy" not in source
                    ):
                        candidates.append(grid)
            if candidates:
                useful_query_count += 1
                continue
            task_is_useful = False
            unusable_queries.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "reason": (
                        "identity_reconstruction_failed"
                        if reconstruction_errors
                        else "no_nonplaceholder_noncopy_candidate"
                    ),
                }
            )
        if task_is_useful:
            useful_task_ids.append(task_id)
    return {
        "identity_useful_task_count": len(useful_task_ids),
        "identity_useful_task_ids": useful_task_ids,
        "identity_expected_task_count": len(jobs),
        "identity_useful_query_count": useful_query_count,
        "identity_expected_query_count": expected_query_count,
        "identity_unusable_queries": unusable_queries,
        "identity_useful_barrier_complete": (
            len(useful_task_ids) == len(jobs) and useful_query_count == expected_query_count
        ),
    }


def _progressive_useful_published_coverage(
    records: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    challenges: dict[str, Any],
) -> dict[str, Any]:
    """Count useful candidates in the currently published aggregate.

    This includes a rotated candidate generated specifically to repair an
    unusable identity result. It measures final breadth; it does not authorize
    broad second passes before the identity-only gate.
    """
    useful_task_ids: list[str] = []
    useful_query_count = 0
    expected_query_count = 0
    unusable_queries: list[dict[str, Any]] = []
    for job in jobs:
        task_id = str(job["task_id"])
        query_specs = list(job.get("queries") or [])
        expected_query_count += len(query_specs)
        outer_by_index, validation_errors = validate_airv_view_records(
            task_id, query_specs, _task_rows(records, task_id)
        )
        task_is_useful = bool(query_specs) and not validation_errors
        for spec in query_specs:
            test_index = int(spec["test_index"])
            row = outer_by_index.get(test_index)
            visible_input = (
                challenges.get(task_id, {}).get("test", [{}])[test_index].get("input")
                if test_index < len(challenges.get(task_id, {}).get("test", []))
                else None
            )
            candidates: list[list[list[int]]] = []
            if row is not None:
                for attempt in ("attempt_1", "attempt_2"):
                    grid = as_arc_grid(row.get(attempt))
                    source = str(row.get(f"{attempt}_source") or "").lower()
                    if (
                        grid is not None
                        and not is_placeholder_grid(grid)
                        and not grids_equal(grid, visible_input)
                        and "copy_input" not in source
                        and "input_copy" not in source
                    ):
                        candidates.append(grid)
            if candidates:
                useful_query_count += 1
                continue
            task_is_useful = False
            unusable_queries.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "reason": (
                        "published_aggregate_validation_failed"
                        if validation_errors
                        else "no_nonplaceholder_noncopy_candidate"
                    ),
                }
            )
        if task_is_useful:
            useful_task_ids.append(task_id)
    return {
        "coverage_useful_task_count": len(useful_task_ids),
        "coverage_useful_task_ids": useful_task_ids,
        "coverage_expected_task_count": len(jobs),
        "coverage_useful_query_count": useful_query_count,
        "coverage_expected_query_count": expected_query_count,
        "coverage_unusable_queries": unusable_queries,
        "coverage_barrier_complete": (len(useful_task_ids) == len(jobs) and useful_query_count == expected_query_count),
    }


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _label_free_challenge_projection(challenges: dict[str, Any]) -> dict[str, Any]:
    """Strip any accidental test labels before checkpoint identity is computed."""
    return {
        task_id: {
            "train": [{"input": pair.get("input"), "output": pair.get("output")} for pair in task.get("train", [])],
            "test": [{"input": pair.get("input")} for pair in task.get("test", [])],
        }
        for task_id, task in challenges.items()
    }


def shared_slot_identity(args):
    """Explicit scheduling provenance; absent by default for old checkpoints."""
    root = getattr(args, 'shared_slot_pool', None)
    names = ('shared_slot_capacity', 'shared_slot_server_fingerprint',
             'shared_slot_run_id', 'shared_slot_arm')
    if root is None:
        if any(getattr(args, name, None) for name in names):
            raise ValueError('Shared-slot options require --shared-slot-pool')
        return {}
    if not all(getattr(args, name, None) for name in names):
        raise ValueError('Shared-slot pool requires capacity, server fingerprint, run ID and arm')
    if int(args.shared_slot_capacity) < 1:
        raise ValueError('Shared-slot capacity must be positive')
    fingerprint = str(args.shared_slot_server_fingerprint)
    if len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint):
        raise ValueError('Shared-slot server fingerprint must be SHA256')
    if not args.single_code_only or args.airv_mode != 'single':
        raise ValueError('Shared-slot scheduling currently requires single-code-only and single AIRV')
    return {'shared_slots': {
        'pool_root': str(Path(root).resolve()), 'capacity': int(args.shared_slot_capacity),
        'server_fingerprint': fingerprint, 'run_id': args.shared_slot_run_id,
        'arm': args.shared_slot_arm, 'policy': 'whole_task_lease_until_checkpoint_v1',
    }}


def _run_shared_slot_jobs(*, args, challenges, jobs, endpoints, records,
                          nvarc_submission, slot_report, records_path, metadata, stop_at):
    from opencode_shared_slots import SharedSlotPool
    from opencode_shared_dispatch import dispatch_shared_jobs
    identity = shared_slot_identity(args)['shared_slots']
    pool = SharedSlotPool(Path(identity['pool_root']), pool_id=identity['server_fingerprint'],
                          capacity=identity['capacity'], model_identity=args.model_id,
                          server_fingerprint=identity['server_fingerprint'])
    current = list(records)

    def publish(job, task_records, endpoint, timing, error):
        if error is not None:
            task_records = [{
                'task_id': job['task_id'], 'task_group_id': job['task_id'],
                'test_index': int(spec['test_index']), 'attempt_1': None, 'attempt_2': None,
                'error': f'fallback worker failed: {type(error).__name__}: {error}',
                'audit': {'protocol_clean': False, 'task_grouped': True,
                          'shared_solver_across_test_inputs': False},
                'endpoint': endpoint,
            } for spec in job.get('queries') or []]
        for row in task_records:
            row['shared_slot_timing'] = dict(timing)
        keys = {(str(row.get('task_id')), int(row.get('test_index', -1))) for row in task_records}
        current[:] = [row for row in current
                      if (str(row.get('task_id')), int(row.get('test_index', -1))) not in keys]
        current.extend(task_records)
        current.sort(key=lambda row: (str(row.get('task_id')), int(row.get('test_index', -1))))
        metadata['last_completed_task_checkpoint'] = {
            'task_id': str(job['task_id']), 'record_count': len(task_records),
            'test_indices': sorted(int(spec['test_index']) for spec in job.get('queries') or []),
        }
        publish_progress(records=current, nvarc_submission=nvarc_submission, challenges=challenges,
                         slot_report=slot_report, output_path=args.output, records_path=records_path,
                         metadata=metadata, require_clean_protocol=not args.allow_unclean_protocol)
        print(json.dumps({'task_id': job['task_id'], 'shared_slot_timing': timing,
                          'checkpoint': metadata.get('checkpoint_sequence')}), flush=True)

    def abort():
        protocol.harness.terminate_active_opencode_process_groups(signal.SIGTERM)
        time.sleep(2)
        protocol.harness.terminate_active_opencode_process_groups(signal.SIGKILL)

    metadata['shared_dispatch'] = dispatch_shared_jobs(jobs=jobs, endpoints=endpoints, pool=pool,
                         owner={'run_id': identity['run_id'], 'arm': identity['arm']},
                         evaluate=lambda job, endpoint: _evaluate_job(job, challenges, args, endpoint),
                         publish=publish, stop_at=stop_at, abort=abort)
    return current


def _resume_manifest(
    args: argparse.Namespace,
    *,
    challenges: dict[str, Any],
    nvarc_submission: dict[str, Any],
    slot_report: dict[str, Any],
    selected_jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bind checkpoint reuse to label-free inputs and generation settings."""
    selected_job_projection = [
        {
            "task_id": str(job["task_id"]),
            "queries": [
                {
                    "test_index": int(query["test_index"]),
                    "empty_slots": list(query.get("empty_slots") or []),
                }
                for query in job.get("queries") or []
            ],
            "all_test_indices": [int(test_index) for test_index in job.get("all_test_indices") or []],
            "priority": int(job.get("priority", 1)),
            "task_order": int(job.get("task_order", 0)),
        }
        for job in selected_jobs
    ]

    def path_setting(name: str) -> str | None:
        value = getattr(args, name, None)
        return str(Path(value).resolve()) if value is not None else None

    return {
        "format_version": 3,
        "protocol": (
            "nvarc-opencode-adaptive-two-pass-v1"
            if args.airv_mode == "adaptive_two_pass"
            else "nvarc-opencode-progressive-airv-v3"
        ),
        "challenges_sha256": _canonical_sha256(_label_free_challenge_projection(challenges)),
        "nvarc_submission_sha256": _canonical_sha256(nvarc_submission),
        "slot_report_sha256": _canonical_sha256(slot_report),
        "selected_jobs": selected_job_projection,
        "selected_jobs_sha256": _canonical_sha256(selected_job_projection),
        "settings": {
            **shared_slot_identity(args),
            **({'rlm_state_ledger': True} if getattr(args, 'rlm_state_ledger', False) else {}),
            **({'pseudocode_handoff_sha256': args.pseudocode_handoff_sha256}
               if getattr(args, 'pseudocode_handoff_sha256', None) else {}),
            **protocol.rlm_helper_identity(args),
            **protocol.native_bash_timeout_identity(args),
            **protocol.autonomous_artifact_identity(args),
            **protocol.native_repl_tool_identity(args),
            **protocol.native_compaction_continue_identity(args),
            **({"rlm_helper_wall_seconds": protocol.rlm_helper_wall_seconds(args)}
               if getattr(args, "rlm_training_context", False) else {}),
            **({"rlm_helper_max_tokens": protocol.rlm_helper_max_tokens(args)}
               if getattr(args, "rlm_training_context", False) else {}),
            "rlm_inline_training_prompt": bool(
                getattr(args, "rlm_inline_training_prompt", False)
            ),
            "rlm_inline_training_boards_only": bool(getattr(args, "rlm_inline_training_boards_only", False)),
            **protocol.early_source_prompt_identity(args),
        **({'passive_candidate_prompt': True} if getattr(args, 'passive_candidate_prompt', False) else {}),
        **({'passive_candidate_capture': {
            'cutoff_unix': args.passive_candidate_cutoff_unix,
            'workers': args.passive_candidate_workers,
            'max_events': args.passive_candidate_max_events,
            'verifier_timeout': args.passive_candidate_verifier_timeout,
        }} if getattr(args, 'passive_candidate_cutoff_unix', None) is not None else {}),
            "model_id": args.model_id,
            "opencode_variant": args.opencode_variant,
            "progressive_repair_opencode_variant": (getattr(args, "progressive_repair_opencode_variant", None)),
            "adaptive_first_variant": str(getattr(args, "adaptive_first_variant", "medium") or "medium"),
            "adaptive_second_variant": str(getattr(args, "adaptive_second_variant", "xhigh") or "xhigh"),
            "adaptive_first_stage_timeout": float(getattr(args, "adaptive_first_stage_timeout", 900)),
            "adaptive_second_stage_timeout": float(getattr(args, "adaptive_second_stage_timeout", 900)),
            "adaptive_first_max_agent_steps": int(getattr(args, "adaptive_first_max_agent_steps", 12)),
            "adaptive_second_max_agent_steps": int(getattr(args, "adaptive_second_max_agent_steps", 0)),
            "adaptive_first_reasoning_budget": int(getattr(args, "adaptive_first_reasoning_budget", 4096)),
            "adaptive_second_min_remaining_seconds": float(getattr(args, "adaptive_second_min_remaining_seconds", 60)),
            "airv_mode": args.airv_mode,
            "job_order": getattr(args, "job_order", "challenge"),
            "job_order_manifest": getattr(args, "job_order_manifest_receipt", None),
            "airv_two_empty_views": ["identity", "rot90"],
            "progressive_phase_order": [{"phase": phase, "view": view} for phase, view, _ in PROGRESSIVE_PHASES],
            "progressive_sjf_policy": ("visible_cells_then_visible_pairs_then_test_count_then_manifest_order"),
            "context_size": args.context_size,
            "output_limit": args.output_limit,
            "stage_timeout": None if getattr(args, "no_task_timeout", False) else args.stage_timeout,
            "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),
            "task_budget_seconds": getattr(args, "task_budget_seconds", None),
            "max_agent_steps": int(getattr(args, "max_agent_steps", 0)),
            "max_unmodified_solver_steps": int(getattr(args, "max_unmodified_solver_steps", 0)),
            "recovery_timeout": args.recovery_timeout,
            "final_candidate_timeout": args.final_candidate_timeout,
            "direct_output_limit": args.direct_output_limit,
            "direct_candidate_output_limit": args.direct_candidate_output_limit,
            "final_candidate_reasoning_budget": args.final_candidate_reasoning_budget,
            "precommit_unrestricted_reasoning": bool(args.precommit_unrestricted_reasoning),
            "precommit_format_repair": bool(args.precommit_format_repair),
            "solver_tool_first": bool(args.solver_tool_first),
            "structured_synthesis_prompt": bool(getattr(args, "structured_synthesis_prompt", False)),
            "arc2_agent_skill_version": (
                protocol.ARC2_AGENT_SKILL_VERSION if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "arc2_agent_skill_sha256": (
                protocol.ARC2_AGENT_SKILL_SHA256 if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "wikiskill_process_addendum_sha256": getattr(args, "wikiskill_process_addendum_sha256", None),
            "detailed_training_feedback": bool(getattr(args, "detailed_training_feedback", False)),
            "no_write_rescue_timeout": float(getattr(args, "no_write_rescue_timeout", 0) or 0),
            "no_write_rescue_variant": str(getattr(args, "no_write_rescue_variant", "xhigh") or "xhigh"),
            "no_write_rescue_max_steps": int(getattr(args, "no_write_rescue_max_steps", 8) or 0),
            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),
            "stop_on_training_pass": bool(getattr(args, "stop_on_training_pass", False)),
            "atomic_commit_tool": bool(getattr(args, "atomic_commit_tool", False)),
            "atomic_tool_runtime_node_modules": path_setting("atomic_tool_runtime_node_modules"),
            "single_code_only": bool(getattr(args, "single_code_only", False)),
            "code_only_phase2_prompt": bool(getattr(args, "code_only_phase2_prompt", False)),
            "post_code_second_candidate": bool(getattr(args, "post_code_second_candidate", False)),
            "prompt_only_test_inputs": bool(getattr(args, "prompt_only_test_inputs", False)),
            "solver_use_precommit_reasoning": bool(args.solver_use_precommit_reasoning),
            "opencode_sandbox": bool(args.opencode_sandbox),
            "sandbox_network_mode": args.sandbox_network_mode,
            "context_compaction_threshold_chars": int(getattr(args, "context_compaction_threshold_chars", 0) or 0),
            "context_compaction_tail_chars": int(getattr(args, "context_compaction_tail_chars", 0) or 0),
            "proot_allow_bash": bool(args.proot_allow_bash),
            "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),
            "opencode_bin": path_setting("opencode_bin"),
            "bwrap_bin": path_setting("bwrap_bin"),
            "proot_bin": path_setting("proot_bin"),
            "proot_lib_dir": path_setting("proot_lib_dir"),
            "sandbox_python_bin": path_setting("sandbox_python_bin"),
            "sandbox_python_prefix": path_setting("sandbox_python_prefix"),
            "task_panel": getattr(args, "task_panel_metadata", None),
        },
    }


def bind_pseudocode_handoff(args, challenges):
    """Load a frozen teacher payload once; coders receive only their task text."""
    path = getattr(args, 'pseudocode_handoff', None)
    if path is None:
        return
    if (not args.single_code_only or args.airv_mode != 'single'
            or not args.prompt_only_test_inputs or not args.opencode_sandbox
            or getattr(args, 'initial_solver_sources', None)):
        raise ValueError('Pseudocode handoff requires sandboxed single-code-only, prompt-only queries and no initial solver sources')
    from opencode_rlm_pseudocode_handoff import validate_handoff_payload, sha256_bytes
    raw_panel = Path(args.challenges).read_bytes()
    if json.loads(raw_panel) != challenges:
        raise ValueError('Challenge file changed before pseudocode handoff binding')
    raw_handoff = Path(path).read_bytes()
    payload = validate_handoff_payload(json.loads(raw_handoff), raw_panel)
    args.pseudocode_handoff_sha256 = sha256_bytes(raw_handoff)
    args._pseudocode_entries = {row['task_id']: dict(row) for row in payload['entries']}
    args._pseudocode_task_sha256 = {task_id: _canonical_sha256(task)
                                   for task_id, task in challenges.items()}


def publish_progress(
    *,
    records: list[dict[str, Any]],
    nvarc_submission: dict[str, Any],
    challenges: dict[str, Any],
    slot_report: dict[str, Any],
    output_path: Path,
    records_path: Path,
    metadata: dict[str, Any],
    require_clean_protocol: bool,
    passive_candidates: list[dict[str, Any]] | None = None,
    passive_cutoff_unix: float | None = None,
) -> dict[str, Any]:
    merged, merge_stats = merge_nvarc_with_opencode(
        nvarc_submission,
        records,
        challenges,
        slot_report,
        require_clean_protocol=require_clean_protocol,
    )
    if passive_candidates is not None:
        if passive_cutoff_unix is None:
            raise ValueError('passive candidates require the authoritative run cutoff')
        from scripts.opencode_passive_publication import overlay_passive_candidates
        merged, passive_stats = overlay_passive_candidates(
            merged, passive_candidates, challenges, slot_report,
            cutoff_unix=passive_cutoff_unix,
        )
        merge_stats['passive_candidates'] = passive_stats
    payload = {
        "format_version": 1,
        "protocol": "nvarc-primary-task-grouped-opencode-fallback-v5-airv",
        "metadata": metadata,
        "merge_stats": merge_stats,
        "records": records,
    }
    if passive_candidates is not None:
        payload['passive_candidates'] = copy.deepcopy(passive_candidates)
    metadata["checkpoint_sequence"] = int(metadata.get("checkpoint_sequence", 0)) + 1
    metadata["last_checkpoint_unix"] = time.time()
    metadata["last_checkpoint_record_count"] = len(records)
    metadata["last_checkpoint_submission_sha256"] = _canonical_sha256(merged)
    pending_path = _checkpoint_journal_path(records_path)
    journal = {
        "format_version": 1,
        "protocol": "nvarc-opencode-checkpoint-journal-v1",
        "submission_sha256": metadata["last_checkpoint_submission_sha256"],
        "records_payload": payload,
    }
    # The journal makes the output-first checkpoint recoverable.  If the
    # process dies after replacing submission.json but before replacing the
    # records file, startup promotes this exact payload before doing any merge.
    atomic_write_json(pending_path, journal)
    atomic_write_json(output_path, merged)
    atomic_write_json(records_path, payload)
    pending_path.unlink(missing_ok=True)
    return merge_stats


def _checkpoint_journal_path(records_path: Path) -> Path:
    return records_path.with_name(f"{records_path.name}.pending")


def recover_pending_checkpoint(*, output_path: Path, records_path: Path) -> bool:
    """Complete an interrupted output-first checkpoint before resume loading."""
    pending_path = _checkpoint_journal_path(records_path)
    if not pending_path.is_file():
        return False
    journal = _load_json(pending_path)
    if (
        not isinstance(journal, dict)
        or journal.get("protocol") != "nvarc-opencode-checkpoint-journal-v1"
        or not isinstance(journal.get("submission_sha256"), str)
        or not isinstance(journal.get("records_payload"), dict)
    ):
        raise SystemExit("malformed OpenCode checkpoint journal; refusing resume")
    output_matches = False
    if output_path.is_file():
        output = _load_json(output_path)
        output_matches = _canonical_sha256(output) == journal["submission_sha256"]
    if output_matches:
        atomic_write_json(records_path, journal["records_payload"])
    # A mismatch means interruption happened before submission replacement, so
    # the old output/records pair is still authoritative and the journal is stale.
    pending_path.unlink(missing_ok=True)
    return output_matches


def _run_progressive2(  # noqa: PLR0912, PLR0913, PLR0915
    *,
    args: argparse.Namespace,
    challenges: dict[str, Any],
    jobs: list[dict[str, Any]],
    endpoints: list[str],
    records: list[dict[str, Any]],
    nvarc_submission: dict[str, Any],
    slot_report: dict[str, Any],
    output_path: Path,
    records_path: Path,
    metadata: dict[str, Any],
    stop_at: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run progressive phases with a publication barrier after every view."""
    plan = build_progressive_view_plan(jobs, challenges)
    job_by_task = {str(job["task_id"]): job for job in jobs}
    attempts = metadata.setdefault("progressive_view_attempts", [])
    for previous_attempt in attempts:
        previous_raw = previous_attempt.get("raw_records")
        if previous_attempt.get("published") and isinstance(previous_raw, list):
            _compact_published_progressive_attempt(
                previous_attempt,
                previous_raw,
                metadata["resume_manifest"],
            )
    metadata["progressive_phase_order"] = [
        {"phase": phase, "view": view, "purpose": purpose} for phase, view, purpose in PROGRESSIVE_PHASES
    ]
    metadata["progressive_sjf_policy"] = "visible_cells_then_visible_pairs_then_test_count_then_manifest_order"
    metadata["progressive_planned_views"] = [
        {
            key: item[key]
            for key in (
                "phase",
                "view",
                "task_id",
                "phase_order",
                "visible_cell_count",
                "visible_pair_count",
                "test_count",
            )
        }
        for item in plan
    ]
    metadata["progressive_planned_identity_view_count"] = sum(item["view"] == "identity" for item in plan)
    metadata["progressive_planned_rot90_view_count"] = sum(item["view"] == "rot90" for item in plan)
    # At most one active view per distinct endpoint.  This packs four one-slot
    # L4 servers without accidentally multiplexing two rollouts onto one model.
    worker_endpoints = progressive_worker_endpoints(
        endpoints,
        concurrency=args.concurrency,
        multiplex=bool(args.progressive_multiplex_endpoints),
    )
    metadata["progressive_worker_endpoints"] = worker_endpoints
    metadata["progressive_endpoint_multiplexing"] = bool(args.progressive_multiplex_endpoints)
    metadata["progressive_no_new_work_after_unix"] = stop_at if stop_at != float("inf") else None
    _update_progressive_completion_metadata(metadata, records, jobs, challenges, last_event=None)
    merge_stats: dict[str, Any] = {}

    for phase, view, _purpose in PROGRESSIVE_PHASES:
        if time.time() >= stop_at:
            break
        repair_task_ids: set[str] = set()
        if view == "rot90":
            coverage = _progressive_useful_identity_coverage(records, jobs, challenges)
            if not coverage["identity_useful_barrier_complete"]:
                metadata["progressive_rotation_blocked_by_useful_identity_barrier"] = True
                metadata["progressive_rotation_blocked_identity_coverage"] = coverage
                useful_task_ids = set(coverage["identity_useful_task_ids"])
                repair_task_ids = {str(job["task_id"]) for job in jobs if str(job["task_id"]) not in useful_task_ids}
                metadata["progressive_identity_gap_repair_task_ids"] = sorted(repair_task_ids)
                metadata["progressive_rotation_restricted_to_identity_gaps"] = True
        phase_items = [item for item in plan if item["phase"] == phase]
        runnable: list[dict[str, Any]] = []
        for item in phase_items:
            completed = _progressive_completed_views(records, job_by_task[item["task_id"]])
            if view in completed:
                continue
            # A rotation can only upgrade a clean, already committed identity.
            if view == "rot90" and "identity" not in completed:
                continue
            if view == "rot90" and repair_task_ids and item["task_id"] not in repair_task_ids:
                continue
            runnable.append(item)
        pending = iter(runnable)
        active: dict[Future[list[dict[str, Any]]], tuple[dict[str, Any], str]] = {}
        with ThreadPoolExecutor(max_workers=max(1, len(worker_endpoints))) as executor:
            for endpoint in worker_endpoints:
                if time.time() >= stop_at:
                    break
                try:
                    item = next(pending)
                except StopIteration:
                    break
                active[executor.submit(_evaluate_progressive_view, item, challenges, args, endpoint)] = (item, endpoint)

            while active:
                completed_futures, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in completed_futures:
                    item, endpoint = active.pop(future)
                    job = item["job"]
                    task_id = str(item["task_id"])
                    query_specs = list(job.get("queries") or [])
                    worker_error = None
                    try:
                        raw_rows = future.result()
                    except Exception as exc:
                        worker_error = f"{type(exc).__name__}: {exc}"
                        raw_rows = []
                    _validated, validation_errors = validate_airv_view_records(task_id, query_specs, raw_rows)
                    clean = not validation_errors and worker_error is None
                    attempt = {
                        "attempt_index": len(attempts),
                        "task_id": task_id,
                        "phase": phase,
                        "view": view,
                        "opencode_variant": (
                            args.progressive_repair_opencode_variant
                            if view == "rot90" and args.progressive_repair_opencode_variant
                            else args.opencode_variant
                        ),
                        "phase_order": item["phase_order"],
                        "endpoint": endpoint,
                        "visible_cell_count": item["visible_cell_count"],
                        "started_or_resumed_unix": metadata["started_unix"],
                        "finished_unix": time.time(),
                        "clean": clean,
                        "worker_error": worker_error,
                        "validation_errors": validation_errors,
                    }
                    attempts.append(attempt)
                    published = False
                    if clean and view == "identity":
                        aggregate = aggregate_airv_view_records(
                            task_id, query_specs, ["identity"], {"identity": raw_rows}
                        )
                        _rows, aggregate_errors = validate_airv_view_records(task_id, query_specs, aggregate)
                        if not aggregate_errors:
                            aggregate = _annotate_progressive_aggregate(aggregate, item, endpoint)
                            records = _replace_task_rows(records, task_id, aggregate)
                            published = True
                        else:
                            attempt["aggregate_validation_errors"] = aggregate_errors
                    elif clean and view == "rot90":
                        identity_rows, identity_errors = reconstruct_airv_view_records(
                            task_id,
                            query_specs,
                            _task_rows(records, task_id),
                            "identity",
                        )
                        if not identity_errors:
                            aggregate = aggregate_airv_view_records(
                                task_id,
                                query_specs,
                                ["identity", "rot90"],
                                {"identity": identity_rows, "rot90": raw_rows},
                            )
                            _rows, aggregate_errors = validate_airv_view_records(task_id, query_specs, aggregate)
                            if not aggregate_errors:
                                aggregate = _annotate_progressive_aggregate(aggregate, item, endpoint)
                                records = _replace_task_rows(records, task_id, aggregate)
                                published = True
                            else:
                                attempt["aggregate_validation_errors"] = aggregate_errors
                        else:
                            attempt["identity_reconstruction_errors"] = identity_errors
                    attempt["published"] = published
                    attempt["identity_preserved"] = view == "rot90" and not published
                    if published:
                        _compact_published_progressive_attempt(
                            attempt,
                            raw_rows,
                            metadata["resume_manifest"],
                        )
                    else:
                        # Failed/unpublished views are not nested in a committed
                        # aggregate, so retain their exact trace/audit/error rows.
                        attempt["raw_records"] = raw_rows
                    _update_progressive_completion_metadata(
                        metadata,
                        records,
                        jobs,
                        challenges,
                        last_event={
                            "task_id": task_id,
                            "phase": phase,
                            "view": view,
                            "phase_order": item["phase_order"],
                            "clean": clean,
                            "published": published,
                        },
                    )
                    merge_stats = publish_progress(
                        records=records,
                        nvarc_submission=nvarc_submission,
                        challenges=challenges,
                        slot_report=slot_report,
                        output_path=output_path,
                        records_path=records_path,
                        metadata=metadata,
                        require_clean_protocol=not args.allow_unclean_protocol,
                    )
                    print(
                        f"progressive2 phase={phase} view={view} task={task_id} "
                        f"clean={clean} published={published} "
                        f"remaining_empty={merge_stats['remaining_empty_slots']}",
                        flush=True,
                    )
                    if time.time() >= stop_at:
                        continue
                    try:
                        next_item = next(pending)
                    except StopIteration:
                        continue
                    active[
                        executor.submit(
                            _evaluate_progressive_view,
                            next_item,
                            challenges,
                            args,
                            endpoint,
                        )
                    ] = (next_item, endpoint)
    metadata["progressive_cutoff_reached"] = time.time() >= stop_at
    metadata["progressive_completion"]["terminal_state"] = (
        "cutoff" if metadata["progressive_cutoff_reached"] else "queue_exhausted"
    )
    return records, merge_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeated-observation-guard', action='store_true')
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--nvarc-submission", type=Path, required=True)
    parser.add_argument("--nvarc-output-dir", type=Path)
    parser.add_argument("--slot-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records-output", type=Path)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument(
        "--base-urls",
        help="Comma-separated endpoints. Worker slots are assigned round-robin across them.",
    )
    parser.add_argument("--model-id", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument(
        "--board-encoding",
        choices=sorted(protocol.harness.BOARD_ENCODING_ALPHABETS),
        default="digits",
        help="Model-facing one-character ARC color encoding; execution remains integer grids.",
    )
    parser.add_argument(
        "--opencode-variant",
        default="xhigh",
        help="Provider-specific OpenCode reasoning variant (for example high or xhigh).",
    )
    parser.add_argument(
        "--progressive-repair-opencode-variant",
        help=(
            "Optional higher-effort variant for progressive2 rot90 gap repair. "
            "Identity coverage always uses --opencode-variant."
        ),
    )
    parser.add_argument(
        "--adaptive-first-variant",
        default="medium",
        help="Reasoning variant for the bounded first pass of adaptive_two_pass.",
    )
    parser.add_argument(
        "--adaptive-second-variant",
        default="xhigh",
        help="Reasoning variant for structural-hole escalation in adaptive_two_pass.",
    )
    parser.add_argument(
        "--adaptive-first-stage-timeout",
        type=float,
        default=900,
        help="Per-stage wall ceiling for the medium first pass (900s by default).",
    )
    parser.add_argument(
        "--adaptive-second-stage-timeout",
        type=float,
        default=900,
        help="Per-stage wall ceiling for the conditional xhigh pass (900s by default).",
    )
    parser.add_argument(
        "--adaptive-first-max-agent-steps",
        type=int,
        default=12,
        help="Maximum first-pass executable turns; zero disables the cap.",
    )
    parser.add_argument(
        "--adaptive-second-max-agent-steps",
        type=int,
        default=0,
        help="Maximum second-pass executable turns; zero disables the cap.",
    )
    parser.add_argument(
        "--adaptive-first-reasoning-budget",
        type=int,
        default=4096,
        help="Bounded first-pass direct reasoning budget in tokens.",
    )
    parser.add_argument(
        "--adaptive-second-min-remaining-seconds",
        type=float,
        default=60,
        help="Skip escalation when less than this global deadline remains.",
    )
    parser.add_argument("--context-size", type=int, default=65536)
    parser.add_argument("--output-limit", type=int, default=32768)
    parser.add_argument("--stage-timeout", type=float, default=3600)
    parser.add_argument("--no-task-timeout", action="store_true",
                        help="Disable root analysis and delivery wall-clock deadlines (single-code-only).")
    parser.add_argument(
        "--task-budget-seconds",
        type=float,
        default=None,
        help="Optional total wall-clock budget for each admitted task, including rescue and repair stages.",
    )
    parser.add_argument("--passive-candidate-prompt", action="store_true")
    parser.add_argument("--passive-candidate-cutoff-unix", type=float)
    parser.add_argument("--passive-candidate-workers", type=int)
    parser.add_argument("--passive-candidate-max-events", type=int)
    parser.add_argument("--passive-candidate-verifier-timeout", type=float)
    parser.add_argument(
        "--max-agent-steps",
        type=int,
        default=0,
        help=(
            "Stop each executable OpenCode stage after this many completed model/tool "
            "turns while preserving the current solver for host validation; zero disables."
        ),
    )
    parser.add_argument(
        "--max-unmodified-solver-steps",
        type=int,
        default=0,
        help=(
            "Stop an executable OpenCode stage when this many completed turns "
            "have elapsed and solver.py is still the seeded stub; zero disables."
        ),
    )
    parser.add_argument("--precommit-timeout", type=float, default=600)
    parser.add_argument("--recovery-timeout", type=float, default=600)
    parser.add_argument("--final-candidate-timeout", type=float, default=600)
    parser.add_argument("--reconcile-output-limit", type=int, default=12288)
    parser.add_argument("--reconcile-timeout", type=float, default=900)
    parser.add_argument("--reconcile-valid-code-discrepancy", action="store_true")
    parser.add_argument(
        "--reconcile-after-failed-runtime-recovery",
        action="store_true",
        help=(
            "Opt in to a bounded reconcile/edit turn only when ordinary runtime "
            "recovery still leaves executable output missing or invalid."
        ),
    )
    parser.add_argument(
        "--solver-tool-first",
        action="store_true",
        help=(
            "Require the solver agent to write and train-test a rough executable "
            "candidate immediately after its initial workspace reads."
        ),
    )
    parser.add_argument(
        "--structured-synthesis-prompt",
        "--arc2-agent-skill",
        dest="structured_synthesis_prompt",
        action="store_true",
    )
    parser.add_argument(
        "--wikiskill-process-addendum-file",
        type=Path,
        help=(
            "Append one frozen, hash-recorded procedural skill layer derived "
            "only from anonymized public-training traces."
        ),
    )
    parser.add_argument("--prune-unused-opencode-tools", action="store_true")
    parser.add_argument("--detailed-training-feedback", action="store_true")
    parser.add_argument("--no-write-rescue-timeout", type=float, default=0)
    parser.add_argument("--no-write-rescue-variant", default="xhigh")
    parser.add_argument("--no-write-rescue-max-steps", type=int, default=8)
    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")
    parser.add_argument("--rescue-capture-first-candidate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--terminal-artifact-recovery",
        action="store_true",
        help=(
            "After a normal successful native solver exit that leaves a stub, resume the "
            "same session once without a recovery timeout or step cap. Requires "
            "--single-code-only and --no-task-timeout."
        ),
    )
    parser.add_argument(
        "--stop-on-training-pass",
        action="store_true",
        help=("Stop each code agent when a stable solver snapshot passes the immutable training-only verifier."),
    )
    parser.add_argument(
        "--atomic-commit-tool",
        action="store_true",
        help=("Use the isolated host-verified commit_solver custom tool instead of generic mutation and shell tools."),
    )
    parser.add_argument(
        "--native-compaction-continue",
        action="store_true",
        help=(
            "Opt into the exact project-local native compaction continuation plugin. "
            "Requires the isolated bubblewrap sandbox; disabled by default."
        ),
    )
    parser.add_argument(
        "--atomic-tool-runtime-node-modules",
        type=Path,
        help="Frozen offline OpenCode custom-tool node_modules tree.",
    )
    parser.add_argument(
        "--solver-use-precommit-reasoning",
        action="store_true",
        help=(
            "Experimental: pass the already frozen label-free no-tools transcript "
            "to the executable solver as a fallible hypothesis."
        ),
    )
    parser.add_argument("--precommit-reasoning-budget", type=int, default=8192)
    parser.add_argument(
        "--precommit-unrestricted-reasoning",
        action="store_true",
        help=(
            "Compatibility mode: omit all reasoning/thinking budget fields from the primary no-tools precommit request."
        ),
    )
    parser.add_argument(
        "--no-precommit-format-repair",
        dest="precommit_format_repair",
        action="store_false",
        default=True,
        help="Do not issue a second no-tools formatting request when precommit parsing fails.",
    )
    parser.add_argument("--precommit-output-limit", type=int, default=16384)
    parser.add_argument("--direct-output-limit", type=int, default=16384)
    parser.add_argument("--direct-candidate-output-limit", type=int, default=24576)
    parser.add_argument("--final-candidate-reasoning-budget", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument('--shared-slot-pool', type=Path)
    parser.add_argument('--shared-slot-capacity', type=int, default=0)
    parser.add_argument('--shared-slot-server-fingerprint')
    parser.add_argument('--shared-slot-run-id')
    parser.add_argument('--shared-slot-arm')
    parser.add_argument(
        "--progressive-multiplex-endpoints",
        action="store_true",
        help=(
            "Allow progressive2 to assign multiple concurrent workers to the "
            "same endpoint. Intended for multi-sequence vLLM servers such as "
            "GH200; keep disabled for Kaggle's one-slot llama.cpp endpoints."
        ),
    )
    parser.add_argument(
        "--airv-mode",
        choices=("single", "adaptive2", "progressive2", "adaptive_two_pass"),
        default="single",
        help=(
            "single preserves the existing precommit+code behavior; adaptive2 "
            "uses independent identity+rot90 code rollouts only for tasks with "
            "both NVARC slots empty and identity only for one-slot holes; "
            "progressive2 checkpoints SJF identity results before optional rot90 upgrades; "
            "adaptive_two_pass runs bounded medium/tool-first then xhigh only for "
            "structural candidate holes"
        ),
    )
    parser.add_argument(
        "--job-order",
        choices=("challenge", "visible-sjf", "explicit", "multi-test-first"),
        default="challenge",
        help=(
            "Order whole-task admissions by challenge order or by a stable "
            "label-free visible-size shortest-job-first policy."
        ),
    )
    parser.add_argument("--job-order-manifest", type=Path)
    parser.add_argument(
        "--single-code-only",
        action="store_true",
        help=(
            "Experimental: in single mode, skip the precommit branch and run "
            "one executable code-only rollout even when both candidate slots are empty."
        ),
    )
    parser.add_argument("--code-delivery-reserve-seconds", type=float, default=0,
                        help="Within the code-only stage budget, reserve a code-generation interval for an unchanged stub.")
    parser.add_argument('--training-repl', action='store_true',
                        help='Provide persistent training-only Python inspection via arc_training_repl.py')
    parser.add_argument('--rlm-training-context', action='store_true',
                        help='Externalize training context in the REPL and enable two bounded depth-one model helper calls')
    parser.add_argument('--rlm-inline-training-prompt', action='store_true',
                        help=('With RLM, also place the compact training pairs in the initial root prompt '
                              'to avoid discovery turns that only re-read the training fixture.'))
    from arc_second_answer import options as second_answer_options
    second_answer_options(parser)
    parser.add_argument('--rlm-inline-training-boards-only', action='store_true',
                        help='Include complete training boards without changing any RLM instructions.')
    parser.add_argument('--rlm-native-repl-tool', action='store_true',
                        help='Expose the persistent training-only Python REPL as a native OpenCode tool; requires offline tool dependencies')
    parser.add_argument('--rlm-native-repl-prompt', choices=('append', 'direct'), default='append',
                        help='Direct mode teaches the native cell API in place of the Bash REPL example')
    parser.add_argument('--rlm-state-ledger', action='store_true',
                        help='Opt in to a compact live REPL variable inventory and solver hash for recovery after compaction')
    parser.add_argument('--landlock-rlm-bridge', action='store_true',
                        help='Opt in to the host model relay over a Landlock-confined TCP bridge (requires ABI 4, RLM and prompt-only queries).')
    parser.add_argument('--rlm-vision', action='store_true',
                        help='Attach deterministic board images to the RLM root via the host-only isolated relay')
    parser.add_argument('--rlm-vision-cell-size', type=int, default=32,
                        help='Pixels per cell for RLM board images (default: 32)')
    parser.add_argument('--rlm-helper-thinking-budget', type=int, default=None,
                        help='Optional helper thinking-token budget within the configured helper output cap')
    parser.add_argument('--rlm-helper-reasoning-effort', choices=['low', 'medium', 'xhigh'], default=None,
                        help='Optional helper reasoning effort; omission preserves the model default')
    parser.add_argument('--rlm-helper-base-url', default=None,
                        help='Optional host-loopback HTTP endpoint for depth-one RLM helper calls; requires --rlm-helper-model-id')
    parser.add_argument('--rlm-helper-model-id', default=None,
                        help='Optional model identifier sent to the host-loopback RLM helper endpoint; requires --rlm-helper-base-url')
    parser.add_argument('--rlm-helper-wall-seconds', type=protocol.parse_rlm_helper_wall_seconds,
                        default=protocol.DEFAULT_RLM_HELPER_WALL_SECONDS,
                        help=("Depth-one helper wall deadline in seconds (90 by default). "
                              "Use 'none' for no helper-specific wall cap; task deadline, token "
                              "limit, and transport idle timeout remain active."))
    parser.add_argument('--opencode-bash-default-timeout-ms', type=protocol.parse_opencode_bash_timeout_ms,
                        default=None,
                        help='Opt-in native Bash default in milliseconds; explicit tool and outer task deadlines still apply.')
    parser.add_argument('--autonomous-artifact-contract', action='store_true',
                        help='Add a persistent autonomous solver-artifact instruction while preserving the native system prompt.')
    parser.add_argument('--early-runnable-hypothesis', action='store_true',
                        help=('Opt in to the early runnable solver.py checkpoint addendum; '
                              'requires --autonomous-artifact-contract.'))
    parser.add_argument('--rlm-helper-max-tokens', type=protocol.parse_rlm_helper_max_tokens,
                        default=protocol.DEFAULT_RLM_HELPER_MAX_TOKENS,
                        help=('Depth-one helper output-token cap (8192 by default; up to 32768 '
                              'for an explicitly admitted long-output experiment).'))
    parser.add_argument('--rlm-compaction-policy', choices=['default', 'qwen27_nonthinking', 'qwen27_nonthinking_matched'], default='default',
                        help='Explicit experimental native summary policy; leaves the RLM solver settings unchanged')
    parser.add_argument('--early-source-queue', type=Path,
                        help='Opt-in durable source snapshots outside agent scratch; an independent host worker must execute and publish predictions.')
    parser.add_argument('--early-source-prompt', action='store_true',
                        help='Add the opt-in runnable-source checkpoint instruction to the initial single-code solver prompt.')
    parser.add_argument('--early-source-run-id', default=None,
                        help='Run identity for the source queue; defaults to the queue parent directory name.')
    parser.add_argument('--early-source-provenance', type=Path,
                        help='Frozen generation plan to hash as provenance; defaults to the challenge file.')
    parser.add_argument('--allow-training-analysis', action='store_true',
                        help='Permit Python inspection of training examples; query execution remains host-only')
    parser.add_argument('--initial-solver-sources', type=Path,
                        help='Task-ID to Python source mapping from an earlier inference phase; no scores or query labels.')
    parser.add_argument('--pseudocode-handoff', type=Path,
                        help='Frozen RLM pseudocode handoff to implement with this coder; no teacher source or query answers.')
    parser.add_argument("--disable-direct-candidates", action="store_true",
                        help="Publish executable candidates only; skip post-code direct-grid requests.")
    parser.add_argument("--disable-runtime-recovery", action="store_true",
                        help="Explicitly skip code-only runtime repair; do not emulate disabling it with a one-second timeout.")
    parser.add_argument(
        "--code-only-phase2-prompt",
        action="store_true",
        help=(
            "With --single-code-only, use the exact independent Phase-2 solver "
            "prompt from the precommit+code protocol while skipping precommit."
        ),
    )
    parser.add_argument(
        "--post-code-second-candidate",
        action="store_true",
        help=(
            "With --single-code-only, preserve top-2 coverage by requesting one "
            "bounded distinct candidate only after the executable solver finishes. "
            "This never runs the expensive precommit-before-code branch."
        ),
    )
    parser.add_argument(
        "--prompt-only-test-inputs",
        action="store_true",
        help=(
            "Keep test grids out of executable workspace files, deliver them only "
            "in the solver model prompt, and apply the final solver host-side."
        ),
    )
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--deadline-seconds", type=float, default=0)
    parser.add_argument("--final-buffer-seconds", type=float, default=600)
    parser.add_argument("--allowed-task-ids")
    parser.add_argument("--task-panel-manifest", type=Path)
    parser.add_argument("--task-panel", choices=("dev", "confirm"))
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--allow-unclean-protocol", action="store_true")
    parser.add_argument("--opencode-bin", default=str(Path.home() / ".opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--proot-bin", default="/usr/bin/proot")
    parser.add_argument("--proot-lib-dir", type=Path)
    parser.add_argument(
        "--sandbox-python-bin",
        "--proot-python-bin",
        dest="sandbox_python_bin",
        type=Path,
        help="Exact interpreter used inside the PRoot guest.",
    )
    parser.add_argument(
        "--sandbox-python-prefix",
        "--proot-python-prefix",
        dest="sandbox_python_prefix",
        type=Path,
        help="Validated narrow /opt runtime prefix for a non-/usr guest interpreter.",
    )
    parser.add_argument("--proot-allow-bash", action="store_true")
    parser.add_argument(
        "--proot-native-tools-verified",
        action="store_true",
        help=(
            "Opt into native PRoot read/edit/write tools after the exact runtime's "
            "startup-hardening and native-tools smoke tests pass; requires --proot-allow-bash."
        ),
    )
    parser.add_argument(
        "--opencode-sandbox",
        dest="opencode_sandbox",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-opencode-sandbox",
        dest="opencode_sandbox",
        action="store_false",
    )
    parser.add_argument(
        "--sandbox-network-mode",
        choices=("isolated", "host", "landlock", "proot"),
        default="isolated",
    )
    parser.add_argument(
        "--context-compaction-threshold-chars",
        type=int,
        default=0,
        help=(
            "Opt-in isolated-relay gate: compact chat messages only above this "
            "deterministic serialized character count."
        ),
    )
    parser.add_argument(
        "--context-compaction-tail-chars",
        type=int,
        default=0,
        help="Minimum contiguous recent assistant/tool-round character budget to retain.",
    )
    args = parser.parse_args()
    if args.early_runnable_hypothesis and not args.autonomous_artifact_contract:
        parser.error('--early-runnable-hypothesis requires --autonomous-artifact-contract')
    if args.rlm_inline_training_prompt and not args.rlm_training_context:
        parser.error('--rlm-inline-training-prompt requires --rlm-training-context')
    if args.rlm_inline_training_prompt and not args.prompt_only_test_inputs:
        parser.error('--rlm-inline-training-prompt requires --prompt-only-test-inputs')
    if args.rlm_inline_training_boards_only and (
        not args.rlm_training_context or not args.prompt_only_test_inputs or args.rlm_inline_training_prompt
    ):
        parser.error('--rlm-inline-training-boards-only requires RLM prompt-only queries and excludes --rlm-inline-training-prompt')
    if args.second_answer_phase and args.second_answer_max_seconds > 0 and (
        not args.single_code_only or args.airv_mode != 'single'
        or not args.prompt_only_test_inputs or not args.opencode_sandbox
        or not args.disable_direct_candidates or not args.disable_runtime_recovery
    ):
        parser.error('--second-answer-phase requires single code-only mode, sandboxed prompt-only queries, and disabled direct/runtime recovery')
    from arc_second_answer import configuration as second_answer_configuration
    second_answer_configuration(args)
    return args


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    try:
        shared_slot_identity(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        protocol.rlm_helper_identity(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        protocol.rlm_helper_wall_seconds(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        protocol.rlm_helper_max_tokens(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        protocol.early_source_prompt_identity(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        protocol.autonomous_artifact_identity(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.proot_native_tools_verified and (
        not args.opencode_sandbox
        or args.sandbox_network_mode != "proot"
        or not args.proot_allow_bash
    ):
        raise SystemExit(
            "--proot-native-tools-verified requires --opencode-sandbox, "
            "--sandbox-network-mode proot, and --proot-allow-bash"
        )
    if args.native_compaction_continue and (
        not args.opencode_sandbox or args.sandbox_network_mode != "isolated"
    ):
        raise SystemExit(
            "--native-compaction-continue requires --opencode-sandbox and isolated mode"
        )
    if args.no_task_timeout:
        if not args.single_code_only or args.deadline_seconds > 0:
            raise SystemExit("--no-task-timeout requires --single-code-only and --deadline-seconds 0")
        args.stage_timeout = float("inf")
    if args.task_budget_seconds is not None and (
        not math.isfinite(args.task_budget_seconds) or args.task_budget_seconds < 60
    ):
        raise SystemExit("--task-budget-seconds must be finite and at least 60 seconds")
    passive_options = (args.passive_candidate_workers, args.passive_candidate_max_events,
                       args.passive_candidate_verifier_timeout, args.passive_candidate_cutoff_unix)
    if any(option is not None for option in passive_options):
        if not all(option is not None for option in passive_options):
            raise SystemExit("passive candidate capture requires cutoff, workers, max events, and verifier timeout")
        if args.passive_candidate_workers <= 0 or args.passive_candidate_max_events <= 0 or args.passive_candidate_verifier_timeout <= 0:
            raise SystemExit("passive candidate workers, max events, and verifier timeout must be positive")
        if not (args.single_code_only and args.airv_mode == 'single' and args.prompt_only_test_inputs and args.opencode_sandbox and args.sandbox_network_mode == 'isolated'):
            raise SystemExit("passive candidate capture requires single-code-only isolated sandbox with prompt-only test inputs")
    if args.passive_candidate_prompt and not args.single_code_only:
        raise SystemExit("--passive-candidate-prompt requires --single-code-only")
    try:
        protocol._terminal_artifact_recovery_settings(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    protocol.configure_wikiskill_process_addendum(args)
    args.opencode_variant = str(args.opencode_variant).strip()
    if not args.opencode_variant:
        raise SystemExit("--opencode-variant must be non-empty")
    for option in ("adaptive_first_variant", "adaptive_second_variant"):
        value = str(getattr(args, option) or "").strip()
        if not value:
            raise SystemExit(f"--{option.replace('_', '-')} must be non-empty")
        setattr(args, option, value)
    for option in (
        "adaptive_first_stage_timeout",
        "adaptive_second_stage_timeout",
        "adaptive_second_min_remaining_seconds",
    ):
        if float(getattr(args, option)) < 0:
            raise SystemExit(f"--{option.replace('_', '-')} must be non-negative")
    for option in (
        "adaptive_first_max_agent_steps",
        "adaptive_second_max_agent_steps",
        "adaptive_first_reasoning_budget",
    ):
        if int(getattr(args, option)) < 0:
            raise SystemExit(f"--{option.replace('_', '-')} must be non-negative")
    if args.max_agent_steps < 0:
        raise SystemExit("--max-agent-steps must be non-negative")
    if args.max_unmodified_solver_steps < 0:
        raise SystemExit("--max-unmodified-solver-steps must be non-negative")
    if args.context_compaction_threshold_chars < 0 or args.context_compaction_tail_chars < 0:
        raise SystemExit("context compaction budgets must be non-negative")
    if bool(args.context_compaction_threshold_chars) != bool(args.context_compaction_tail_chars):
        raise SystemExit("context compaction threshold and tail must be enabled together")
    if (
        args.context_compaction_threshold_chars
        and args.context_compaction_tail_chars >= args.context_compaction_threshold_chars
    ):
        raise SystemExit("context compaction tail must be smaller than the threshold")
    if args.context_compaction_threshold_chars and (
        not args.opencode_sandbox or args.sandbox_network_mode != "isolated"
    ):
        raise SystemExit("context compaction requires --opencode-sandbox and isolated mode")
    if args.atomic_commit_tool and (
        not args.opencode_sandbox
        or args.sandbox_network_mode != "isolated"
        or not args.prompt_only_test_inputs
        or not args.single_code_only
    ):
        raise SystemExit(
            "atomic commit requires --single-code-only, --prompt-only-test-inputs, "
            "--opencode-sandbox, and isolated mode"
        )
    if args.code_delivery_reserve_seconds < 0:
        raise SystemExit("code delivery reserve must be non-negative")
    if args.code_delivery_reserve_seconds and (
        not args.single_code_only or not args.disable_runtime_recovery or not args.disable_direct_candidates
        or args.no_write_rescue_timeout or args.post_code_second_candidate
        or args.code_only_phase2_prompt
    ):
        raise SystemExit("reserved delivery requires single-code-only, disabled runtime recovery, and no extra rescue, second-candidate, or Phase-2 prompt")
    if args.no_write_rescue_timeout < 0:
        raise SystemExit("--no-write-rescue-timeout must be non-negative")
    if args.no_write_rescue_max_steps < 0:
        raise SystemExit("--no-write-rescue-max-steps must be non-negative")
    if args.progressive_repair_opencode_variant is not None:
        args.progressive_repair_opencode_variant = str(args.progressive_repair_opencode_variant).strip()
        if not args.progressive_repair_opencode_variant:
            raise SystemExit("--progressive-repair-opencode-variant must be non-empty")
    if args.single_code_only and args.airv_mode != "single":
        raise SystemExit("--single-code-only requires --airv-mode single")
    if args.rlm_native_repl_tool and (not args.rlm_training_context or not args.single_code_only):
        raise SystemExit('Native REPL tool requires single-code-only and RLM training context')
    if args.rlm_native_repl_prompt == 'direct' and not args.rlm_native_repl_tool:
        raise SystemExit('Direct REPL prompt requires --rlm-native-repl-tool')
    if args.rlm_state_ledger and (not args.rlm_training_context or not args.single_code_only):
        raise SystemExit('REPL state ledger requires single-code-only and RLM training context')
    if args.landlock_rlm_bridge and (
        not args.rlm_training_context or not args.single_code_only
        or not args.opencode_sandbox or args.sandbox_network_mode != 'landlock'
        or not args.prompt_only_test_inputs
    ):
        raise SystemExit('Landlock RLM bridge requires single-code-only, RLM training context, Landlock sandbox and prompt-only queries')
    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and not args.single_code_only:
        option = "--code-only-phase2-prompt" if args.code_only_phase2_prompt else "--post-code-second-candidate"
        raise SystemExit(f"{option} requires --single-code-only")
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _hard_stop(signum: int, _frame: Any) -> None:
        protocol.harness.terminate_active_opencode_process_groups(signal.SIGTERM)
        time.sleep(2)
        protocol.harness.terminate_active_opencode_process_groups(signal.SIGKILL)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _hard_stop)
    args.concurrency = max(1, int(args.concurrency))
    endpoints = [
        endpoint.strip().rstrip("/") for endpoint in (args.base_urls or args.base_url).split(",") if endpoint.strip()
    ]
    if not endpoints:
        raise SystemExit("at least one model endpoint is required")
    worker_endpoints = [endpoints[index % len(endpoints)] for index in range(args.concurrency)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    records_path = args.records_output or args.output.with_suffix(".records.json")
    records_path.parent.mkdir(parents=True, exist_ok=True)
    recovered_checkpoint = recover_pending_checkpoint(
        output_path=args.output,
        records_path=records_path,
    )
    if recovered_checkpoint:
        print(
            "Recovered interrupted output-first OpenCode checkpoint",
            flush=True,
        )

    challenges = _load_json(args.challenges)
    nvarc_submission = _load_json(args.nvarc_submission)
    if not isinstance(challenges, dict) or not isinstance(nvarc_submission, dict):
        raise SystemExit("challenges and NVARC submission must both be JSON objects")
    bind_pseudocode_handoff(args, challenges)
    if bool(args.task_panel_manifest) != bool(args.task_panel):
        raise SystemExit("--task-panel-manifest and --task-panel must be supplied together")
    if args.task_panel_manifest is not None and args.allowed_task_ids:
        raise SystemExit("--task-panel-manifest cannot be combined with --allowed-task-ids")
    allowed_task_ids = _parse_task_ids(args.allowed_task_ids)
    task_panel_metadata = None
    if args.task_panel_manifest is not None:
        allowed_task_ids, task_panel_metadata = load_task_panel(
            args.task_panel_manifest,
            panel=args.task_panel,
            challenges_path=args.challenges,
            challenges=challenges,
        )
    args.task_panel_metadata = task_panel_metadata

    slot_report = _load_saved_slot_report(args.slot_report)
    if slot_report is None:
        occurrence_counts = (
            load_nvarc_occurrence_counts(args.nvarc_output_dir) if args.nvarc_output_dir is not None else {}
        )
        slot_report = classify_nvarc_slots(
            nvarc_submission,
            challenges,
            occurrence_counts=occurrence_counts,
        )
    try:
        validate_slot_report(
            slot_report,
            challenges,
            baseline_submission=nvarc_submission,
        )
    except ValueError as exc:
        source = "frozen" if args.slot_report is not None else "generated"
        raise SystemExit(f"invalid {source} NVARC slot report: {exc}") from exc
    slot_summary = summarize_slot_report(slot_report)
    jobs = build_opencode_jobs(
        slot_report,
        challenges,
        allowed_task_ids=allowed_task_ids,
        baseline_submission=nvarc_submission,
    )
    explicit_task_ids = None
    args.job_order_manifest_receipt = None
    if args.job_order == "explicit":
        if args.job_order_manifest is None:
            raise SystemExit("--job-order explicit requires --job-order-manifest")
        try:
            explicit_task_ids, args.job_order_manifest_receipt = load_explicit_job_order(
                args.job_order_manifest, args.challenges)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"invalid explicit job-order manifest: {exc}") from exc
    elif args.job_order_manifest is not None:
        raise SystemExit("--job-order-manifest requires --job-order explicit")
    jobs = order_jobs(jobs, challenges, policy=args.job_order, explicit_task_ids=explicit_task_ids)
    if args.max_items > 0:
        if args.airv_mode == "progressive2":
            identity_plan = [
                item for item in build_progressive_view_plan(jobs, challenges) if item["view"] == "identity"
            ]
            selected = {item["task_id"] for item in identity_plan[: args.max_items]}
            jobs = [job for job in jobs if str(job["task_id"]) in selected]
        else:
            jobs = jobs[: args.max_items]
    planned_jobs = list(jobs)
    resume_manifest = _resume_manifest(
        args,
        challenges=challenges,
        nvarc_submission=nvarc_submission,
        slot_report=slot_report,
        selected_jobs=planned_jobs,
    )

    records: list[dict[str, Any]] = []
    saved_metadata: dict[str, Any] = {}
    saved_passive_bank: list[dict[str, Any]] = []
    if records_path.is_file():
        saved = _load_json(records_path)
        if isinstance(saved, dict) and isinstance(saved.get("records"), list):
            saved_manifest = (saved.get("metadata") or {}).get("resume_manifest")
            if saved_manifest != resume_manifest:
                raise SystemExit(
                    "fallback checkpoint resume manifest mismatch; refusing to mix "
                    "different tasks, NVARC slots, AIRV routing, or generation settings"
                )
            records = saved["records"]
            saved_metadata = dict(saved.get("metadata") or {})
            bank = saved.get('passive_candidates') or []
            if not isinstance(bank, list) or any(not isinstance(item, dict) for item in bank):
                raise SystemExit('invalid saved passive candidate bank')
            saved_passive_bank = bank
    if args.airv_mode != "progressive2":
        done: set[tuple[str, int]] = set()
        for record in records:
            key = (str(record.get("task_id")), int(record.get("test_index", -1)))
            audit = record.get("audit") or {}
            task_test_count = len(challenges.get(key[0], {}).get("test", []))
            grouped_or_single = task_test_count <= 1 or (
                audit.get("task_grouped") and audit.get("shared_solver_across_test_inputs")
            )
            adaptive_state = record.get("adaptive_two_pass") or {}
            adaptive_needs_resume = bool(
                args.airv_mode == "adaptive_two_pass"
                and adaptive_state.get("unresolved_slots")
                and not adaptive_state.get("second_pass_ran")
            )
            if grouped_or_single and not adaptive_needs_resume and (not args.retry_errors or not record.get("error")):
                done.add(key)
        pending_jobs = [
            job
            for job in jobs
            if not all((str(job["task_id"]), int(spec["test_index"])) in done for spec in job.get("queries") or [])
        ]
        pending_task_ids = {str(job["task_id"]) for job in pending_jobs}
        # A partial task cannot be resumed query-by-query because that would use a
        # different transform. Remove its old rows until the whole task reruns.
        records = [record for record in records if str(record.get("task_id")) not in pending_task_ids]
        jobs = pending_jobs

    started = time.time()
    stop_at = (
        started + args.deadline_seconds - max(0.0, args.final_buffer_seconds)
        if args.deadline_seconds > 0
        else float("inf")
    )
    args.stop_at_unix = stop_at
    passive_coordinator = None
    if getattr(args, "passive_candidate_cutoff_unix", None) is not None:
        from scripts.opencode_passive_candidate_coordinator import PassiveCandidateCoordinator
        passive_coordinator = PassiveCandidateCoordinator(
            challenges=challenges, scratch_parent=args.scratch_root,
            cutoff_unix=args.passive_candidate_cutoff_unix,
            max_workers=args.passive_candidate_workers,
            max_events=args.passive_candidate_max_events,
            timeout_seconds=args.passive_candidate_verifier_timeout,
        )
        passive_coordinator.bank.extend(saved_passive_bank)
        args._passive_candidate_coordinator = passive_coordinator
    metadata = {
        **shared_slot_identity(args),
        "model_id": args.model_id,
        "opencode_variant": args.opencode_variant,
        "progressive_repair_opencode_variant": (args.progressive_repair_opencode_variant),
        "adaptive_first_variant": str(getattr(args, "adaptive_first_variant", "medium") or "medium"),
        "adaptive_second_variant": str(getattr(args, "adaptive_second_variant", "xhigh") or "xhigh"),
        "adaptive_first_stage_timeout": float(getattr(args, "adaptive_first_stage_timeout", 900)),
        "adaptive_second_stage_timeout": float(getattr(args, "adaptive_second_stage_timeout", 900)),
        "adaptive_first_max_agent_steps": int(getattr(args, "adaptive_first_max_agent_steps", 12)),
        "adaptive_second_max_agent_steps": int(getattr(args, "adaptive_second_max_agent_steps", 0)),
        "adaptive_first_reasoning_budget": int(getattr(args, "adaptive_first_reasoning_budget", 4096)),
        "adaptive_second_min_remaining_seconds": float(getattr(args, "adaptive_second_min_remaining_seconds", 60)),
        "base_urls": endpoints,
        **protocol.rlm_helper_identity(args),
        **protocol.native_bash_timeout_identity(args),
        **protocol.autonomous_artifact_identity(args),
        **protocol.native_repl_tool_identity(args),
        **protocol.native_compaction_continue_identity(args),
        **({"rlm_helper_wall_seconds": protocol.rlm_helper_wall_seconds(args)}
           if getattr(args, "rlm_training_context", False) else {}),
        **({"rlm_helper_max_tokens": protocol.rlm_helper_max_tokens(args)}
           if getattr(args, "rlm_training_context", False) else {}),
        "rlm_inline_training_prompt": bool(
            getattr(args, "rlm_inline_training_prompt", False)
        ),
        "rlm_inline_training_boards_only": bool(getattr(args, "rlm_inline_training_boards_only", False)),
        **protocol.early_source_prompt_identity(args),
        **({'passive_candidate_prompt': True} if getattr(args, 'passive_candidate_prompt', False) else {}),
        **({'passive_candidate_capture': {
            'cutoff_unix': args.passive_candidate_cutoff_unix,
            'workers': args.passive_candidate_workers,
            'max_events': args.passive_candidate_max_events,
            'verifier_timeout': args.passive_candidate_verifier_timeout,
        }} if getattr(args, 'passive_candidate_cutoff_unix', None) is not None else {}),
        "context_size": args.context_size,
        "output_limit": args.output_limit,
        "stage_timeout": None if getattr(args, "no_task_timeout", False) else args.stage_timeout,
        "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),
        "task_budget_seconds": getattr(args, "task_budget_seconds", None),
        "code_delivery_reserve_seconds": args.code_delivery_reserve_seconds,
        "disable_runtime_recovery": args.disable_runtime_recovery,
        "disable_direct_candidates": args.disable_direct_candidates,
        "max_agent_steps": int(args.max_agent_steps),
        "max_unmodified_solver_steps": int(args.max_unmodified_solver_steps),
        "precommit_timeout": args.precommit_timeout,
        "recovery_timeout": args.recovery_timeout,
        "final_candidate_timeout": args.final_candidate_timeout,
        "reconcile_output_limit": args.reconcile_output_limit,
        "reconcile_timeout": args.reconcile_timeout,
        "reconcile_valid_code_discrepancy": bool(args.reconcile_valid_code_discrepancy),
        "reconcile_after_failed_runtime_recovery": bool(args.reconcile_after_failed_runtime_recovery),
        "solver_tool_first": bool(args.solver_tool_first),
        "structured_synthesis_prompt": bool(args.structured_synthesis_prompt),
        "arc2_agent_skill_version": (protocol.ARC2_AGENT_SKILL_VERSION if args.structured_synthesis_prompt else None),
        "arc2_agent_skill_sha256": (protocol.ARC2_AGENT_SKILL_SHA256 if args.structured_synthesis_prompt else None),
        "wikiskill_process_addendum_sha256": getattr(args, "wikiskill_process_addendum_sha256", None),
        "detailed_training_feedback": bool(args.detailed_training_feedback),
        "no_write_rescue_timeout": float(args.no_write_rescue_timeout),
        "no_write_rescue_variant": str(args.no_write_rescue_variant),
        "no_write_rescue_max_steps": int(args.no_write_rescue_max_steps),
        "no_write_rescue_disable_thinking": bool(args.no_write_rescue_disable_thinking),
        **protocol._terminal_artifact_recovery_settings(args),
        "stop_on_training_pass": bool(getattr(args, "stop_on_training_pass", False)),
        "atomic_commit_tool": bool(getattr(args, "atomic_commit_tool", False)),
        "atomic_tool_runtime_node_modules": (
            str(args.atomic_tool_runtime_node_modules.resolve())
            if args.atomic_tool_runtime_node_modules is not None
            else None
        ),
        "native_compaction_continue": bool(
            getattr(args, "native_compaction_continue", False)
        ),
        "native_compaction_continue_plugin_sha256": getattr(
            args, "_native_compaction_continue_plugin_sha256", None
        ),
        "single_code_only": bool(getattr(args, "single_code_only", False)),
        "code_only_phase2_prompt": bool(getattr(args, "code_only_phase2_prompt", False)),
        "post_code_second_candidate": bool(getattr(args, "post_code_second_candidate", False)),
        "prompt_only_test_inputs": bool(getattr(args, "prompt_only_test_inputs", False)),
        "solver_use_precommit_reasoning": bool(args.solver_use_precommit_reasoning),
        "precommit_unrestricted_reasoning": bool(args.precommit_unrestricted_reasoning),
        "precommit_format_repair": bool(args.precommit_format_repair),
        "precommit_reasoning_budget": args.precommit_reasoning_budget,
        "precommit_output_limit": args.precommit_output_limit,
        "direct_output_limit": args.direct_output_limit,
        "direct_candidate_output_limit": args.direct_candidate_output_limit,
        "final_candidate_reasoning_budget": args.final_candidate_reasoning_budget,
        "sandboxed": bool(args.opencode_sandbox),
        "sandbox_network_mode": args.sandbox_network_mode,
        "context_compaction_threshold_chars": int(args.context_compaction_threshold_chars),
        "context_compaction_tail_chars": int(args.context_compaction_tail_chars),
        "proot_allow_bash": bool(args.proot_allow_bash),
        "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),
        "sandbox_python_bin": str(args.sandbox_python_bin.resolve()) if args.sandbox_python_bin is not None else None,
        "sandbox_python_prefix": str(args.sandbox_python_prefix.resolve())
        if args.sandbox_python_prefix is not None
        else None,
        "sandbox_network_policy": (
            protocol.harness.PROOT_NETWORK_POLICY
            if args.opencode_sandbox and args.sandbox_network_mode == "proot"
            else None
        ),
        "concurrency": args.concurrency,
        "airv_mode": args.airv_mode,
        "job_order": args.job_order,
        "job_order_manifest": args.job_order_manifest_receipt,
        "airv_two_empty_views": ["identity", "rot90"],
        "resume_manifest": resume_manifest,
        "slot_summary": slot_summary,
        "planned_task_count": len(planned_jobs),
        "planned_query_count": sum(len(job.get("queries") or []) for job in planned_jobs),
        "task_panel": task_panel_metadata,
        "started_unix": started,
    }
    if args.airv_mode == "progressive2":
        metadata["progressive_view_attempts"] = list(saved_metadata.get("progressive_view_attempts") or [])
    def passive_publication_kwargs() -> dict[str, Any]:
        if passive_coordinator is None:
            return {}
        metadata['passive_candidate_capture'] = {
            'cutoff_unix': passive_coordinator.cutoff_unix,
            'stats': dict(passive_coordinator.stats),
            'bank_events': len(passive_coordinator.bank),
        }
        return {'passive_candidates': passive_coordinator.bank,
                'passive_cutoff_unix': passive_coordinator.cutoff_unix}
    merge_stats = publish_progress(
        records=records,
        nvarc_submission=nvarc_submission,
        challenges=challenges,
        slot_report=slot_report,
        output_path=args.output,
        records_path=records_path,
        metadata=metadata,
        require_clean_protocol=not args.allow_unclean_protocol,
        **passive_publication_kwargs(),
    )
    print("NVARC slot summary:", json.dumps(slot_summary, sort_keys=True), flush=True)
    print(
        f"OpenCode task_queue={len(jobs)} concurrency={args.concurrency} "
        f"initial_empty={merge_stats['remaining_empty_slots']}",
        flush=True,
    )

    if args.airv_mode == "progressive2":
        records, merge_stats = _run_progressive2(
            args=args,
            challenges=challenges,
            jobs=jobs,
            endpoints=worker_endpoints,
            records=records,
            nvarc_submission=nvarc_submission,
            slot_report=slot_report,
            output_path=args.output,
            records_path=records_path,
            metadata=metadata,
            stop_at=stop_at,
        )
    elif args.shared_slot_pool is not None:
        records = _run_shared_slot_jobs(
            args=args, challenges=challenges, jobs=jobs, endpoints=worker_endpoints,
            records=records, nvarc_submission=nvarc_submission, slot_report=slot_report,
            records_path=records_path, metadata=metadata, stop_at=stop_at,
        )
    else:
        pending_jobs = iter(jobs)
        active: dict[Future[list[dict[str, Any]]], tuple[dict[str, Any], str]] = {}
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            for endpoint in worker_endpoints:
                if time.time() >= stop_at:
                    break
                try:
                    job = next(pending_jobs)
                except StopIteration:
                    break
                active[executor.submit(_evaluate_job, job, challenges, args, endpoint)] = (
                    job,
                    endpoint,
                )

            while active:
                completed, _ = wait(active, timeout=0.2 if passive_coordinator else None,
                                    return_when=FIRST_COMPLETED)
                if passive_coordinator is not None and passive_coordinator.drain():
                    merge_stats = publish_progress(
                        records=records, nvarc_submission=nvarc_submission,
                        challenges=challenges, slot_report=slot_report,
                        output_path=args.output, records_path=records_path,
                        metadata=metadata,
                        require_clean_protocol=not args.allow_unclean_protocol,
                        **passive_publication_kwargs(),
                    )
                for future in completed:
                    job, endpoint = active.pop(future)
                    try:
                        task_records = future.result()
                    except Exception as exc:
                        task_records = [
                            {
                                "task_id": job["task_id"],
                                "task_group_id": job["task_id"],
                                "test_index": int(spec["test_index"]),
                                "attempt_1": None,
                                "attempt_2": None,
                                "error": (f"fallback worker failed: {type(exc).__name__}: {exc}"),
                                "audit": {
                                    "protocol_clean": False,
                                    "task_grouped": True,
                                    "shared_solver_across_test_inputs": False,
                                },
                                "fallback_priority": job["priority"],
                                "nvarc_empty_slots": list(spec.get("empty_slots") or []),
                                "endpoint": endpoint,
                            }
                            for spec in job.get("queries") or []
                        ]
                    completed_keys = {
                        (
                            str(record.get("task_id")),
                            int(record.get("test_index", -1)),
                        )
                        for record in task_records
                    }
                    records = [
                        existing
                        for existing in records
                        if (
                            existing.get("task_id"),
                            int(existing.get("test_index", -1)),
                        )
                        not in completed_keys
                    ]
                    records.extend(task_records)
                    records.sort(
                        key=lambda row: (
                            str(row.get("task_id")),
                            int(row.get("test_index", -1)),
                        )
                    )
                    metadata["last_completed_task_checkpoint"] = {
                        "task_id": str(job.get("task_id")),
                        "test_indices": sorted(int(spec.get("test_index", -1)) for spec in job.get("queries") or []),
                        "record_count": len(task_records),
                    }
                    merge_stats = publish_progress(
                        records=records,
                        nvarc_submission=nvarc_submission,
                        challenges=challenges,
                        slot_report=slot_report,
                        output_path=args.output,
                        records_path=records_path,
                        metadata=metadata,
                        require_clean_protocol=not args.allow_unclean_protocol,
        **passive_publication_kwargs(),
                    )
                    print(
                        f"{job.get('task_id')} "
                        f"tests={len(job.get('all_test_indices') or [])} "
                        f"rows={len(task_records)} "
                        f"seconds={task_records[0].get('seconds') if task_records else None} "
                        f"error={task_records[0].get('error') if task_records else 'no records'!r} "
                        f"remaining_empty={merge_stats['remaining_empty_slots']} "
                        f"checkpoint={metadata['checkpoint_sequence']}",
                        flush=True,
                    )
                    if time.time() >= stop_at:
                        continue
                    try:
                        next_job = next(pending_jobs)
                    except StopIteration:
                        continue
                    active[
                        executor.submit(
                            _evaluate_job,
                            next_job,
                            challenges,
                            args,
                            endpoint,
                        )
                    ] = (next_job, endpoint)

    if passive_coordinator is not None:
        passive_coordinator.drain()
        passive_coordinator.close()
        passive_coordinator.drain()
    metadata["finished_unix"] = time.time()
    metadata["elapsed_seconds"] = round(metadata["finished_unix"] - started, 2)
    merge_stats = publish_progress(
        records=records,
        nvarc_submission=nvarc_submission,
        challenges=challenges,
        slot_report=slot_report,
        output_path=args.output,
        records_path=records_path,
        metadata=metadata,
        require_clean_protocol=not args.allow_unclean_protocol,
        **passive_publication_kwargs(),
    )
    print("Final merge stats:", json.dumps(merge_stats, sort_keys=True), flush=True)
    print("Wrote progressive submission:", args.output, flush=True)
    print("Wrote fallback records:", records_path, flush=True)
    signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
