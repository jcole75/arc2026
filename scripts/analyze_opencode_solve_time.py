#!/usr/bin/env python3
"""Audit frozen OpenCode solve/time evidence without rerunning a model.

The inputs are host-written, frozen ``RESULT.json`` files plus optional records
and publication-observer receipts.  This tool deliberately treats a final
score and a publication observation as different kinds of evidence.  In
particular, it never assigns the final score to an earlier checkpoint merely
because a later result exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


FROZEN_STATUS_MARKER = "frozen"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_labeled_path(value: str) -> tuple[str, Path]:
    """Parse the CLI's ``LABEL=PATH`` form."""

    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("expected non-empty LABEL=PATH")
    return label, Path(raw_path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read JSON source {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON source {path}: {exc}") from exc


def _finite_number(value: Any, *, field: str, path: Path) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {field} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{path}: {field} is not finite: {value!r}")
    return result


def _first_number(mapping: dict[str, Any], keys: Iterable[str]) -> tuple[float | None, str | None]:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return float(value), key
    return None, None


def _task_point(task: dict[str, Any], kind: str) -> float | None:
    keys = (f"{kind}_points", kind)
    for key in keys:
        if task.get(key) is not None:
            return float(task[key])
    return None


def _task_ids_from_result(result: dict[str, Any]) -> list[str]:
    rows = result.get("task_scores")
    if isinstance(rows, list):
        return [str(row["task_id"]) for row in rows if isinstance(row, dict) and row.get("task_id") is not None]
    rows = result.get("tasks_by_id")
    if isinstance(rows, list):
        return [str(row["task_id"]) for row in rows if isinstance(row, dict) and row.get("task_id") is not None]
    return []


def _derive_task_points(result: dict[str, Any], kind: str) -> float | None:
    rows = result.get("task_scores")
    if not isinstance(rows, list) or not rows:
        return None
    values = [_task_point(row, kind) for row in rows if isinstance(row, dict)]
    if not values or any(value is None for value in values):
        return None
    return float(sum(value for value in values if value is not None))


def _plan_metadata(plan: dict[str, Any] | None) -> dict[str, Any]:
    if not plan:
        return {}
    metadata: dict[str, Any] = {}
    for key in ("experiment", "panel", "concurrency", "runtime_gate_seconds", "quality_gate_top2_points"):
        if plan.get(key) is not None:
            metadata[key] = plan[key]
    return metadata


def _extract_concurrency(result: dict[str, Any], plan: dict[str, Any] | None) -> tuple[int | None, str | None]:
    for source_name, source in (("result", result), ("plan", plan or {})):
        value = source.get("concurrency")
        if value is not None:
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed, source_name
    return None, None


def _extract_wall_times(result: dict[str, Any], path: Path) -> dict[str, Any]:
    candidate, candidate_field = _first_number(
        result,
        ("startup_inclusive_candidate_seconds", "startup_inclusive_seconds"),
    )
    service, service_field = _first_number(result, ("startup_inclusive_service_seconds",))
    if candidate is None or candidate <= 0:
        raise ValueError(
            f"{path}: frozen result has no positive startup-inclusive candidate wall time"
        )
    return {
        "candidate_seconds": candidate,
        "candidate_field": candidate_field,
        "service_seconds": service,
        "service_field": service_field,
        "candidate_hours": candidate / 3600.0,
        "service_hours": service / 3600.0 if service is not None else None,
    }


def _recursive_timed_out(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("timed_out") is True:
            return True
        return any(_recursive_timed_out(child) for child in value.values())
    if isinstance(value, list):
        return any(_recursive_timed_out(child) for child in value)
    return False


def summarize_records(
    path: Path,
    scheduled_task_ids: list[str] | None,
    concurrency: int | None,
    wall_seconds: float,
) -> dict[str, Any]:
    """Summarize timing/censoring fields while ignoring model content."""

    data = _read_json(path)
    records = data.get("records") if isinstance(data, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a top-level records list")

    scheduled = set(scheduled_task_ids) if scheduled_task_ids is not None else None
    by_task: dict[str, set[float]] = {}
    timed_out_task_ids: set[str] = set()
    records_without_task_id = 0
    records_with_seconds = 0
    duration_values: list[float] = []
    for record in records:
        if not isinstance(record, dict):
            records_without_task_id += 1
            continue
        raw_task_id = record.get("task_id")
        task_id = str(raw_task_id) if raw_task_id is not None else None
        if task_id is None:
            records_without_task_id += 1
        if _recursive_timed_out(record) and task_id is not None:
            timed_out_task_ids.add(task_id)
        raw_seconds = record.get("seconds")
        if raw_seconds is None or task_id is None:
            continue
        try:
            seconds = float(raw_seconds)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(seconds) or seconds < 0:
            continue
        records_with_seconds += 1
        duration_values.append(seconds)
        by_task.setdefault(task_id, set()).add(seconds)

    duration_conflicts = sorted(task_id for task_id, values in by_task.items() if len(values) > 1)
    usable_durations = {
        task_id: next(iter(values))
        for task_id, values in by_task.items()
        if len(values) == 1 and (scheduled is None or task_id in scheduled)
    }
    unique_task_ids = set(by_task)
    missing_task_ids = sorted(scheduled - unique_task_ids) if scheduled is not None else None
    unexpected_task_ids = sorted(unique_task_ids - scheduled) if scheduled is not None else None
    durations_missing_task_ids = (
        sorted(scheduled - set(usable_durations)) if scheduled is not None else None
    )
    estimated_worker_seconds = sum(usable_durations.values())
    utilization = None
    utilization_note = None
    duration_complete = (
        scheduled is not None and len(usable_durations) == len(scheduled)
    )
    if (
        concurrency
        and duration_complete
        and not duration_conflicts
        and not timed_out_task_ids
        and wall_seconds > 0
        and usable_durations
    ):
        utilization = estimated_worker_seconds / (concurrency * wall_seconds)
        utilization_note = (
            "proxy from deduplicated task durations; it is not an L4 utilization measurement "
            "and is omitted for partial, timed-out, or conflicting records"
        )
    return {
        "source": str(path),
        "source_sha256": sha256(path),
        "record_count": len(records),
        "unique_record_task_count": len(unique_task_ids),
        "records_with_seconds": records_with_seconds,
        "records_without_task_id": records_without_task_id,
        "scheduled_task_count": len(scheduled_task_ids) if scheduled_task_ids is not None else None,
        "duration_task_count": len(usable_durations),
        "missing_task_ids": missing_task_ids,
        "duration_missing_task_ids": durations_missing_task_ids,
        "unexpected_task_ids": unexpected_task_ids,
        "duration_conflict_task_ids": duration_conflicts,
        "timed_out_task_ids": sorted(timed_out_task_ids),
        "censored_or_missing": bool(
            timed_out_task_ids
            or (missing_task_ids is not None and missing_task_ids)
            or (durations_missing_task_ids is not None and durations_missing_task_ids)
        ),
        "duration_semantics": "deduplicated by task_id; duplicate query rows are retained in record_count",
        "estimated_worker_seconds": estimated_worker_seconds,
        "estimated_worker_hours": estimated_worker_seconds / 3600.0,
        "realized_utilization_proxy": utilization,
        "realized_utilization_note": utilization_note,
    }


def _publication_timing_origin(path: Path) -> dict[str, Any]:
    """Resolve the run's startup clock without treating observer uptime as startup time."""

    origin_path = path.parent / "GLOBAL_STARTED_UNIX"
    if not origin_path.exists():
        return {
            "startup_inclusive_timing": False,
            "timing_basis": "observer_elapsed_seconds",
            "source": None,
        }
    try:
        value = float(origin_path.read_text(encoding="utf-8").strip())
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid publication timing origin {origin_path}: {exc}") from exc
    if not math.isfinite(value):
        raise ValueError(f"invalid publication timing origin {origin_path}: {value!r}")
    return {
        "startup_inclusive_timing": True,
        "timing_basis": "global_started_unix_to_observed_unix",
        "global_started_unix": value,
        "source": str(origin_path),
        "source_sha256": sha256(origin_path),
    }


def _receipt_timing(receipt: dict[str, Any], origin: dict[str, Any]) -> dict[str, Any]:
    observed_unix = receipt.get("observed_unix")
    startup_elapsed = None
    timing_basis = "observer_elapsed_seconds"
    startup_inclusive = False
    if origin.get("startup_inclusive_timing") and observed_unix is not None:
        observed_unix = float(observed_unix)
        startup_elapsed = observed_unix - float(origin["global_started_unix"])
        if startup_elapsed < 0:
            raise ValueError(
                "publication observed_unix precedes GLOBAL_STARTED_UNIX: "
                f"{observed_unix} < {origin['global_started_unix']}"
            )
        timing_basis = "global_started_unix_to_observed_unix"
        startup_inclusive = True
    return {
        "startup_inclusive_elapsed_seconds": startup_elapsed,
        "timing_basis": timing_basis,
        "startup_inclusive_timing": startup_inclusive,
    }


def _publication_receipts(path: Path) -> tuple[list[dict[str, Any]], bool, bool, dict[str, Any]]:
    if not path.exists() or not path.is_dir():
        raise ValueError(f"publication source is not a directory: {path}")
    origin = _publication_timing_origin(path)
    receipts: list[dict[str, Any]] = []
    for receipt_path in sorted(path.glob("checkpoint_*.receipt.json")):
        data = _read_json(receipt_path)
        if not isinstance(data, dict):
            continue
        elapsed = data.get("observed_elapsed_seconds")
        if elapsed is None:
            elapsed = data.get("elapsed_seconds")
        if elapsed is None:
            continue
        receipts.append(
            {
                "checkpoint_sequence": data.get("checkpoint_sequence"),
                "observed_elapsed_seconds": float(elapsed),
                "record_count": data.get("record_count"),
                "source_checkpoint_unix": data.get("source_checkpoint_unix"),
                "observed_unix": data.get("observed_unix"),
                "submission_sha256": data.get("submission_sha256"),
                "receipt": str(receipt_path),
                "receipt_sha256": sha256(receipt_path),
                **_receipt_timing(data, origin),
            }
        )
    return receipts, (path / "OBSERVER_COMPLETE").exists(), (path / "OBSERVER_TIMEOUT").exists(), origin


def _load_publication_scores(path: Path) -> list[dict[str, Any]]:
    data = _read_json(path)
    if isinstance(data, dict):
        rows = data.get("checkpoints")
    else:
        rows = data
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list or {{\"checkpoints\": [...]}}")
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: publication score row is not an object")
        if row.get("host_scored") is not True:
            raise ValueError(
                f"{path}: publication score rows must explicitly set host_scored=true"
            )
        elapsed = row.get("observed_elapsed_seconds", row.get("elapsed_seconds"))
        if elapsed is None:
            raise ValueError(f"{path}: publication score row has no observed elapsed time")
        tasks = row.get("scheduled_tasks", row.get("tasks"))
        if tasks is None or int(tasks) <= 0:
            raise ValueError(f"{path}: publication score row has no positive scheduled task count")
        top1 = row.get("official_top1_points")
        top2 = row.get("official_top2_points")
        if top1 is None or top2 is None:
            raise ValueError(f"{path}: publication score row needs official_top1_points and official_top2_points")
        observed_elapsed = float(elapsed)
        startup_elapsed_raw = row.get("startup_inclusive_elapsed_seconds")
        startup_elapsed = (
            float(startup_elapsed_raw) if startup_elapsed_raw is not None else None
        )
        timing_basis = (
            str(row.get("timing_basis") or "supplied_startup_inclusive_elapsed_seconds")
            if startup_elapsed is not None
            else "observer_elapsed_seconds"
        )
        startup_inclusive = startup_elapsed is not None
        normalized.append(
            {
                "checkpoint_sequence": row.get("checkpoint_sequence"),
                "observed_elapsed_seconds": observed_elapsed,
                "startup_inclusive_elapsed_seconds": startup_elapsed,
                "timing_basis": timing_basis,
                "startup_inclusive_timing": startup_inclusive,
                "scheduled_tasks": int(tasks),
                "official_top1_points": float(top1),
                "official_top2_points": float(top2),
                "official_top1_rate": float(top1) / int(tasks),
                "official_top2_rate": float(top2) / int(tasks),
                "official_top1_points_per_hour": (
                    float(top1) * 3600.0 / startup_elapsed
                    if startup_elapsed is not None and startup_elapsed > 0
                    else None
                ),
                "official_top2_points_per_hour": (
                    float(top2) * 3600.0 / startup_elapsed
                    if startup_elapsed is not None and startup_elapsed > 0
                    else None
                ),
                "fully_solved_tasks_top2": row.get("fully_solved_tasks_top2"),
                "host_scored": True,
            }
        )
    return sorted(normalized, key=lambda row: (row["observed_elapsed_seconds"], str(row["checkpoint_sequence"])))


def score_publication_snapshots(
    publication_path: Path,
    panel_path: Path,
    solutions_path: Path,
) -> list[dict[str, Any]]:
    """Score frozen checkpoint submissions after generation has stopped.

    This is deliberately a host-side operation.  It reads the panel and its
    host-only solutions only after the publication directory has frozen, and
    it records the source hashes.  The model never receives either file.
    """

    panel = _read_json(panel_path)
    solutions = _read_json(solutions_path)
    if not isinstance(panel, dict) or not isinstance(solutions, dict):
        raise ValueError("publication scoring sources must be JSON objects")
    task_ids = panel.get("confirm_task_ids") or panel.get("dev_task_ids") or []
    if not isinstance(task_ids, list) or not task_ids:
        raise ValueError(f"{panel_path}: no confirm_task_ids or dev_task_ids")
    task_ids = [str(task_id) for task_id in task_ids]
    timing_origin = _publication_timing_origin(publication_path)

    scored: list[dict[str, Any]] = []
    for receipt_path in sorted(publication_path.glob("checkpoint_*.receipt.json")):
        receipt = _read_json(receipt_path)
        if not isinstance(receipt, dict):
            continue
        submission_path = receipt_path.with_name(
            receipt_path.name.replace(".receipt.json", ".submission.json")
        )
        if not submission_path.exists():
            continue
        raw_submission = submission_path.read_bytes()
        expected_sha = receipt.get("submission_sha256")
        if expected_sha and sha256_bytes(raw_submission) != expected_sha:
            raise ValueError(f"{receipt_path}: submission hash does not match receipt")
        submission = json.loads(raw_submission)
        if not isinstance(submission, dict):
            raise ValueError(f"{submission_path}: submission is not an object")

        top1_points = 0.0
        top2_points = 0.0
        query_count = 0
        query_top1_hits = 0
        query_top2_hits = 0
        exact_top2_tasks = 0
        for task_id in task_ids:
            targets = solutions.get(task_id)
            if not isinstance(targets, list) or not targets:
                raise ValueError(f"{solutions_path}: missing targets for {task_id}")
            rows = submission.get(task_id)
            if not isinstance(rows, list):
                rows = []
            task_top1 = 0
            task_top2 = 0
            for index, target in enumerate(targets):
                row = rows[index] if index < len(rows) and isinstance(rows[index], dict) else {}
                top1 = row.get("attempt_1") == target
                top2 = top1 or row.get("attempt_2") == target
                task_top1 += int(top1)
                task_top2 += int(top2)
                query_top1_hits += int(top1)
                query_top2_hits += int(top2)
                query_count += 1
            top1_points += task_top1 / len(targets)
            top2_points += task_top2 / len(targets)
            exact_top2_tasks += int(task_top2 == len(targets))
        elapsed = receipt.get("observed_elapsed_seconds", receipt.get("elapsed_seconds"))
        if elapsed is None:
            continue
        elapsed = float(elapsed)
        timing = _receipt_timing(receipt, timing_origin)
        startup_elapsed = timing["startup_inclusive_elapsed_seconds"]
        scored.append(
            {
                "checkpoint_sequence": receipt.get("checkpoint_sequence"),
                "observed_elapsed_seconds": elapsed,
                **timing,
                "scheduled_tasks": len(task_ids),
                "scheduled_queries": query_count,
                "official_top1_points": top1_points,
                "official_top2_points": top2_points,
                "official_top1_rate": top1_points / len(task_ids),
                "official_top2_rate": top2_points / len(task_ids),
                "official_top1_points_per_hour": (
                    top1_points * 3600.0 / startup_elapsed
                    if startup_elapsed is not None and startup_elapsed > 0
                    else None
                ),
                "official_top2_points_per_hour": (
                    top2_points * 3600.0 / startup_elapsed
                    if startup_elapsed is not None and startup_elapsed > 0
                    else None
                ),
                "query_top1_hits": query_top1_hits,
                "query_top2_hits": query_top2_hits,
                "fully_solved_tasks_top2": exact_top2_tasks,
                "host_scored": True,
                "submission_sha256": expected_sha,
                "receipt_sha256": sha256(receipt_path),
            }
        )
    return sorted(
        scored,
        key=lambda row: (
            row["startup_inclusive_elapsed_seconds"]
            if row["startup_inclusive_elapsed_seconds"] is not None
            else row["observed_elapsed_seconds"],
            str(row["checkpoint_sequence"]),
        ),
    )


def _first_positive(rows: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    for row in rows:
        if float(row[field]) > 0:
            return {
                "checkpoint_sequence": row.get("checkpoint_sequence"),
                "observed_elapsed_seconds": row["observed_elapsed_seconds"],
                "startup_inclusive_elapsed_seconds": row.get("startup_inclusive_elapsed_seconds"),
                "timing_basis": row.get("timing_basis"),
                "startup_inclusive_timing": row.get("startup_inclusive_timing", False),
                "points": row[field],
            }
    return None


def summarize_publication(
    path: Path,
    score_path: Path | None = None,
    *,
    panel_path: Path | None = None,
    solutions_path: Path | None = None,
) -> dict[str, Any]:
    receipts, observer_complete, observer_timeout, timing_origin = _publication_receipts(path)
    result: dict[str, Any] = {
        "source": str(path),
        "receipt_count": len(receipts),
        "receipts": receipts,
        "observer_complete_marker": observer_complete,
        "observer_timeout_marker": observer_timeout,
        "history_censored_or_unclosed": bool(not observer_complete),
        "latest_observed_elapsed_seconds": max(
            (row["observed_elapsed_seconds"] for row in receipts), default=None
        ),
        "latest_startup_inclusive_elapsed_seconds": max(
            (
                row["startup_inclusive_elapsed_seconds"]
                for row in receipts
                if row["startup_inclusive_elapsed_seconds"] is not None
            ),
            default=None,
        ),
        "timing_origin": timing_origin,
        "publication_score_status": "unavailable_without_host_scored_checkpoints",
        "first_correct_publication": None,
        "final_result_not_backdated": True,
    }
    if panel_path is not None or solutions_path is not None:
        if panel_path is None or solutions_path is None:
            raise ValueError("publication panel and solutions must be supplied together")
        panel_metadata = _read_json(panel_path)
        if not isinstance(panel_metadata, dict):
            raise ValueError(f"{panel_path}: panel is not a JSON object")
        scores = score_publication_snapshots(path, panel_path, solutions_path)
        result["publication_score_status"] = "host_scored_checkpoints_computed_after_freeze"
        result["publication_score_source"] = {
            "panel": str(panel_path),
            "panel_sha256": sha256(panel_path),
            "panel_role": panel_metadata.get("panel_role"),
            "panel_task_ids": panel_metadata.get("confirm_task_ids") or panel_metadata.get("dev_task_ids") or [],
            "solutions": str(solutions_path),
            "solutions_sha256": sha256(solutions_path),
            "scoring_host_side_after_freeze": True,
            "timing_origin": timing_origin,
        }
        result["scored_checkpoints"] = scores
        result["first_correct_publication"] = {
            "first_nonzero_official_top1": _first_positive(scores, "official_top1_points"),
            "first_nonzero_official_top2": _first_positive(scores, "official_top2_points"),
            "first_exact_task_top2": _first_positive(scores, "fully_solved_tasks_top2"),
            "time_semantics": (
                "startup-inclusive observed checkpoint availability upper bound; not exact generation time"
                if timing_origin.get("startup_inclusive_timing")
                else "observer-relative checkpoint availability upper bound; startup origin unavailable and not exact generation time"
            ),
        }
        return result

    if score_path is None:
        if receipts:
            result["publication_score_note"] = (
                "Receipt-only history: checkpoint availability is recorded, but no host-scored "
                "checkpoint labels were supplied. Final RESULT scores are not assigned to these times."
            )
        else:
            result["publication_score_note"] = "No publication receipts were found."
        return result

    scores = _load_publication_scores(score_path)
    result["publication_score_source"] = str(score_path)
    result["publication_score_source_sha256"] = sha256(score_path)
    result["publication_score_status"] = "host_scored_checkpoints_available"
    result["scored_checkpoints"] = scores
    result["first_correct_publication"] = {
        "first_nonzero_official_top1": _first_positive(scores, "official_top1_points"),
        "first_nonzero_official_top2": _first_positive(scores, "official_top2_points"),
        "first_exact_task_top2": _first_positive(scores, "fully_solved_tasks_top2")
        if all(row.get("fully_solved_tasks_top2") is not None for row in scores)
        else None,
        "time_semantics": "supplied checkpoint elapsed time; startup-inclusive status follows each score row",
    }
    return result


def analyze_result(
    label: str,
    result_path: Path,
    *,
    records_path: Path | None = None,
    plan_path: Path | None = None,
    publication_path: Path | None = None,
    publication_score_path: Path | None = None,
    publication_panel_path: Path | None = None,
    publication_solutions_path: Path | None = None,
) -> dict[str, Any]:
    result = _read_json(result_path)
    if not isinstance(result, dict):
        raise ValueError(f"{result_path}: result is not an object")
    status = str(result.get("status", ""))
    if FROZEN_STATUS_MARKER not in status:
        raise ValueError(f"{result_path}: result status is not frozen: {status!r}")
    scheduled_tasks = int(result.get("tasks") or 0)
    scheduled_queries = int(result.get("queries") or 0)
    if scheduled_tasks <= 0:
        raise ValueError(f"{result_path}: no positive scheduled task count")
    wall = _extract_wall_times(result, result_path)
    top1, top1_field = _first_number(
        result,
        ("official_top1_points",),
    )
    top2, top2_field = _first_number(
        result,
        ("official_top2_points",),
    )
    official = result.get("official_equivalent")
    if isinstance(official, dict):
        if top1 is None and official.get("top1_points") is not None:
            top1, top1_field = float(official["top1_points"]), "official_equivalent.top1_points"
        if top2 is None and official.get("top2_points") is not None:
            top2, top2_field = float(official["top2_points"]), "official_equivalent.top2_points"
    derived_top1 = _derive_task_points(result, "top1")
    derived_top2 = _derive_task_points(result, "top2")
    if top1 is None:
        top1 = derived_top1
        top1_field = "derived_from_task_scores" if top1 is not None else None
    if top2 is None:
        top2 = derived_top2
        top2_field = "derived_from_task_scores" if top2 is not None else None
    if top1 is None or top2 is None:
        raise ValueError(f"{result_path}: official top1/top2 points are unavailable")

    task_ids = _task_ids_from_result(result)
    scored_tasks = len(task_ids) if task_ids else scheduled_tasks
    plan = _read_json(plan_path) if plan_path else None
    concurrency, concurrency_source = _extract_concurrency(result, plan)
    reported_tokens = result.get("reported_tokens")
    tokens = result.get("tokens")
    if reported_tokens is None and isinstance(tokens, dict):
        reported_tokens = tokens.get("total")
    reported_tokens = float(reported_tokens) if reported_tokens is not None else None
    record_summary = None
    if records_path is not None:
        record_summary = summarize_records(
            records_path,
            task_ids if task_ids else None,
            concurrency,
            wall["candidate_seconds"],
        )
    publication = None
    if publication_path is not None:
        publication = summarize_publication(
            publication_path,
            publication_score_path,
            panel_path=publication_panel_path,
            solutions_path=publication_solutions_path,
        )
    elif publication_score_path is not None or publication_panel_path is not None or publication_solutions_path is not None:
        raise ValueError(f"{label}: publication scoring requires --publication receipt directory")

    warnings: list[str] = []
    if not task_ids:
        warnings.append("RESULT has no per-task score rows; denominator comes from top-level scheduled tasks")
    if scored_tasks != scheduled_tasks:
        warnings.append(f"per-task score rows cover {scored_tasks}/{scheduled_tasks} scheduled tasks")
    if record_summary and record_summary["censored_or_missing"]:
        warnings.append("records are incomplete, conflicting, or contain timeout/censoring markers")
    if publication and publication["history_censored_or_unclosed"]:
        warnings.append("publication observer history has no OBSERVER_COMPLETE marker")
    if result.get("selection_uses_query_labels") is True or result.get("query_labels_on_generation_host") is True:
        warnings.append("result reports label use on or during selection; inspect protocol before comparison")

    exact_top2 = result.get("fully_solved_tasks_top2")
    if exact_top2 is None and isinstance(result.get("top2_solved_tasks"), list):
        exact_top2 = len(result["top2_solved_tasks"])
    if exact_top2 is None:
        task_rows = result.get("task_scores")
        if isinstance(task_rows, list):
            task_points = [_task_point(row, "top2") for row in task_rows if isinstance(row, dict)]
            if task_points and all(value is not None for value in task_points):
                exact_top2 = sum(float(value) == 1.0 for value in task_points if value is not None)

    return {
        "label": label,
        "result_source": str(result_path),
        "result_sha256": sha256(result_path),
        "status": status,
        "policy": result.get("policy"),
        "panel": result.get("panel"),
        "scheduled_tasks": scheduled_tasks,
        "scored_tasks": scored_tasks,
        "scheduled_queries": scheduled_queries,
        "official_top1_points": top1,
        "official_top2_points": top2,
        "official_top1_rate": top1 / scheduled_tasks,
        "official_top2_rate": top2 / scheduled_tasks,
        "official_top1_source_field": top1_field,
        "official_top2_source_field": top2_field,
        "derived_task_top1_points": derived_top1,
        "derived_task_top2_points": derived_top2,
        "fully_solved_tasks_top2": exact_top2,
        "wall": wall,
        "official_top1_points_per_hour": top1 * 3600.0 / wall["candidate_seconds"],
        "official_top2_points_per_hour": top2 * 3600.0 / wall["candidate_seconds"],
        "exact_top2_solves_per_hour": (
            float(exact_top2) * 3600.0 / wall["candidate_seconds"]
            if exact_top2 is not None
            else None
        ),
        "concurrency": concurrency,
        "concurrency_source": concurrency_source,
        "reported_tokens": reported_tokens,
        "reported_tokens_per_scheduled_task": reported_tokens / scheduled_tasks if reported_tokens is not None else None,
        "runtime_gate_seconds": result.get("runtime_gate_seconds"),
        "runtime_gate_passed": result.get("runtime_gate_passed"),
        "records": record_summary,
        "publication": publication,
        "warnings": warnings,
        "selection_uses_query_labels": result.get("selection_uses_query_labels"),
        "query_labels_on_generation_host": result.get("query_labels_on_generation_host"),
    }


def _format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# OpenCode solve-versus-time audit",
        "",
        "This is a bounded retrospective audit of frozen host-scored OpenCode results. It uses startup-inclusive wall time from each frozen `RESULT.json`; it does not rerun models, infer L4 timing, or add historical policies together as one execution.",
        "",
        "## Scope against the broader frozen record",
        "",
        "The four `RESULT.json` rows below are the current 15-item arms available in the local evidence set. They should be read alongside the matched reference and transfer results in `docs/experiments/arc_relaxed_pseudocode_optimization_20260906.md`:",
        "",
        "- The usual digits OpenCode reference scored 6/15 top-2 in 2,776.9 startup-inclusive seconds at concurrency 4 with 3,889,116 reported tokens.",
        "- The earlier v3 public-evaluation seeds scored 3/15 in 924.6 seconds and 3/15 in 925.3 seconds; their 5/15 complementary union is a diagnostic comparison, not a valid single execution.",
        "- The broader transfer sweep outside holdout-30 totals 13/90 for seed 0, 10.67/90 for seed 1, and 18/90 for the per-query two-seed union; the frozen holdout-30 result is 1/30.",
        "",
        "## Frozen public-evaluation results",
        "",
        "| Run | Status | Scheduled | Scored rows | Top-1 | Top-2 | Top-2 rate | Startup-inclusive min | Service min | Top-2 points/hour | Concurrency | Reported tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["runs"]:
        wall = row["wall"]
        lines.append(
            "| {label} | {status} | {scheduled_tasks} | {scored_tasks} | {top1} | {top2} | {rate} | {candidate} | {service} | {pph} | {concurrency} | {tokens} |".format(
                label=row["label"],
                status=row["status"],
                scheduled_tasks=row["scheduled_tasks"],
                scored_tasks=row["scored_tasks"],
                top1=_format_number(row["official_top1_points"]),
                top2=_format_number(row["official_top2_points"]),
                rate=f"{100.0 * row['official_top2_rate']:.1f}%",
                candidate=f"{wall['candidate_seconds'] / 60.0:.2f}",
                service=(f"{wall['service_seconds'] / 60.0:.2f}" if wall["service_seconds"] is not None else "—"),
                pph=_format_number(row["official_top2_points_per_hour"]),
                concurrency=row["concurrency"] if row["concurrency"] is not None else "—",
                tokens=(f"{row['reported_tokens']:.0f}" if row["reported_tokens"] is not None else "—"),
            )
        )
    lines.extend([
        "",
        "Top-1 and top-2 are official-equivalent task-macro points divided by the total scheduled task count. Startup-inclusive candidate wall time is the primary throughput denominator; service wall time is shown when the receipt reports it.",
        "",
        "## Publication timing",
        "",
        "Publication observer receipts record when a checkpoint was observed to be available. They do not provide a host-scored answer for that checkpoint unless a separate host-scored checkpoint file is supplied. The final result score is therefore never backdated to an earlier receipt.",
        "",
    ])
    for row in payload["runs"]:
        publication = row.get("publication")
        if not publication:
            lines.append(f"- **{row['label']}**: no publication-observer receipt directory supplied.")
            continue
        if publication["publication_score_status"] == "host_scored_checkpoints_available":
            first = publication.get("first_correct_publication") or {}
            lines.append(
                f"- **{row['label']}**: {publication['receipt_count']} receipts; first nonzero top-2 publication upper bound = {first.get('first_nonzero_official_top2')}.")
        else:
            latest = publication.get("latest_observed_elapsed_seconds")
            latest_text = f"latest observed checkpoint at {latest:.2f}s" if latest is not None else "no checkpoint receipt"
            latest_startup = publication.get("latest_startup_inclusive_elapsed_seconds")
            if latest_startup is not None:
                latest_text += f" ({latest_startup:.2f}s startup-inclusive from GLOBAL_STARTED_UNIX)"
            lines.append(
                f"- **{row['label']}**: {latest_text}; receipt-only history, so first correct publication is unavailable and the final score remains at final-result time.")
    curves = payload.get("publication_curves") or []
    if curves:
        lines.extend([
            "",
            "## Host-scored publication cutoff curves",
            "",
            "These curves are scored after the frozen run from each immutable submission snapshot and its host-only solution file. The elapsed time is the observer's checkpoint-availability upper bound; when the sibling `GLOBAL_STARTED_UNIX` marker exists it is startup-inclusive, otherwise it remains observer-relative. They are separate from final `RESULT.json` timing; a checkpoint score is not substituted for a final-result score.",
            "",
            "| Curve | Panel role | Timing basis | Checkpoint | Elapsed sec | Top-1 points | Top-2 points | Top-2 rate | Top-2 points/hour | Exact top-2 tasks |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for item in curves:
            label = item["label"]
            publication = item["publication"]
            source = publication.get("publication_score_source") or {}
            role = source.get("panel_role") or "—"
            for score in publication.get("scored_checkpoints") or []:
                startup_elapsed = score.get("startup_inclusive_elapsed_seconds")
                elapsed = (
                    float(startup_elapsed)
                    if startup_elapsed is not None
                    else float(score["observed_elapsed_seconds"])
                )
                timing_basis = "startup-inclusive" if score.get("startup_inclusive_timing") else "observer-relative"
                lines.append(
                    "| {label} | {role} | {timing_basis} | {checkpoint} | {elapsed:.2f} | {top1} | {top2} | {rate} | {pph} | {exact} |".format(
                        label=label,
                        role=role,
                        timing_basis=timing_basis,
                        checkpoint=score.get("checkpoint_sequence", "—"),
                        elapsed=elapsed,
                        top1=_format_number(score["official_top1_points"]),
                        top2=_format_number(score["official_top2_points"]),
                        rate=f"{100.0 * float(score['official_top2_rate']):.1f}%",
                        pph=_format_number(score["official_top2_points_per_hour"]),
                        exact=score.get("fully_solved_tasks_top2", "—"),
                    )
                )
        lines.append("")
    lines.extend([
        "",
        "## Data quality and limits",
        "",
        "The records section reports missing task rows, timeout markers, duplicate query rows, and a utilization proxy only when task durations are complete, untimed-out, and unambiguous. That proxy describes the source host's deduplicated task durations; it is not a measurement of competition L4 utilization.",
        "",
        "No historical score union is treated as a deployable ensemble. A run with a faster clock but a lower score remains a separate policy observation. Public-evaluation labels were consumed only by the frozen host scoring evidence represented by the input results.",
        "",
        "### Per-run notes",
        "",
    ])
    for row in payload["runs"]:
        notes = row.get("warnings") or ["No parser warnings."]
        if row.get("records"):
            rec = row["records"]
            notes = list(notes) + [
                f"records: {rec['record_count']} rows, {rec['unique_record_task_count']} unique tasks, {rec['duration_task_count']} usable task durations",
            ]
            if rec.get("realized_utilization_proxy") is not None:
                notes.append(f"deduplicated worker-duration utilization proxy: {100.0 * rec['realized_utilization_proxy']:.1f}%")
        lines.append(f"- **{row['label']}**: " + "; ".join(str(note) for note in notes))
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", required=True, type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--records", action="append", default=[], type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--plan", action="append", default=[], type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--publication", action="append", default=[], type=parse_labeled_path, metavar="LABEL=DIR")
    parser.add_argument("--publication-score", action="append", default=[], type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--publication-panel", action="append", default=[], type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--publication-solutions", action="append", default=[], type=parse_labeled_path, metavar="LABEL=PATH")
    parser.add_argument("--publication-only", action="append", default=[], type=parse_labeled_path, metavar="LABEL=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    return parser.parse_args()


def _mapping(entries: list[tuple[str, Path]], kind: str) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for label, path in entries:
        if label in output:
            raise ValueError(f"duplicate {kind} label: {label}")
        output[label] = path
    return output


def main() -> int:
    args = parse_args()
    result_specs = _mapping(args.result, "result")
    records = _mapping(args.records, "records")
    plans = _mapping(args.plan, "plan")
    publications = _mapping(args.publication, "publication")
    publication_scores = _mapping(args.publication_score, "publication score")
    publication_panels = _mapping(args.publication_panel, "publication panel")
    publication_solutions = _mapping(args.publication_solutions, "publication solutions")
    publication_only = _mapping(args.publication_only, "publication-only")
    unknown = (
        set(records)
        | set(plans)
        | set(publications)
        | set(publication_scores)
        | set(publication_panels)
        | set(publication_solutions)
    ) - set(result_specs) - set(publication_only)
    if unknown:
        raise SystemExit(f"metadata supplied for unknown result labels: {sorted(unknown)}")
    missing_publication_sources = set(publication_panels) ^ set(publication_solutions)
    if missing_publication_sources:
        raise SystemExit(
            "publication panel and solutions labels must match: "
            f"{sorted(missing_publication_sources)}"
        )
    missing_only_sources = (
        (set(publication_only) - set(publication_panels))
        | (set(publication_only) - set(publication_solutions))
    )
    if missing_only_sources:
        raise SystemExit(
            "publication-only labels need matching panel and solutions sources: "
            f"{sorted(missing_only_sources)}"
        )
    runs = []
    for label, result_path in result_specs.items():
        runs.append(
            analyze_result(
                label,
                result_path,
                records_path=records.get(label),
                plan_path=plans.get(label),
                publication_path=publications.get(label),
                publication_score_path=publication_scores.get(label),
                publication_panel_path=publication_panels.get(label),
                publication_solutions_path=publication_solutions.get(label),
            )
        )
    publication_curves = []
    for label, publication_path in publication_only.items():
        panel_path = publication_panels[label]
        solutions_path = publication_solutions[label]
        publication_curves.append(
            {
                "label": label,
                "publication": summarize_publication(
                    publication_path,
                    panel_path=panel_path,
                    solutions_path=solutions_path,
                ),
            }
        )
    payload = {
        "schema_version": 1,
        "status": "complete_retrospective",
        "protocol": "frozen-host-opencode-solve-time-v1",
        "score_semantics": "official-equivalent task-macro top1/top2 points over total scheduled tasks",
        "timing_semantics": "startup-inclusive candidate wall time from frozen RESULT; service wall retained separately",
        "label_safety": {
            "model_reruns": False,
            "prompt_or_routing_changes": False,
            "public_query_labels_to_model": False,
            "historical_union_as_execution": False,
        },
        "runs": runs,
        "publication_curves": publication_curves,
        "limitations": [
            "A final RESULT score is measured at final-result time only; it is not backdated to a checkpoint receipt.",
            "Receipt-only publication histories cannot establish first-correct-publication time.",
            "Wall times are host-specific observations. No L4 scaling factor or GH200-to-L4 equivalence is inferred.",
            "Records may be incomplete or censored even when a host RESULT exists; those conditions are reported per run.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"runs": len(runs), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
