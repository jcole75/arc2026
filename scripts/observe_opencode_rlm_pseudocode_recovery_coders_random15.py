#!/usr/bin/env python3
"""Host-only observer for the frozen pseudocode-coder recovery run.

The recovery queue deliberately has only the fourteen teacher handoffs that
passed the protocol checks.  This observer keeps the *original* fifteen-task
panel as the scoring denominator and records the missing task as an explicit
zero-contribution exclusion.  It never sends solutions, scores, or query
labels to the GH200 and it never mutates the frozen recovery bundle.

This is a separate observer rather than a mode of the older three-stage
observer: the recovery queue has no teacher process to observe and its plan's
``challenges.json`` is a fourteen-task subset.  The old observer would either
misreport the denominator or accept the superseded run identity.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

try:
    from scripts import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as base
    from scripts.validate_rlm_recovered_handoff import validate_recovery
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as base
    from validate_rlm_recovered_handoff import validate_recovery


RUN_ID = "opencode_rlm_pseudocode_recovery_coders_random15_20260909"
SCHEMA = "opencode-rlm-pseudocode-recovery-public-checkpoint-observer-v1"
CODER_STAGES = ("coder27", "coder9")
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
DEFAULT_BUNDLE = DEFAULT_ARCHIVE / "bundle"
DEFAULT_PLAN = DEFAULT_BUNDLE / "PLAN.json"
DEFAULT_CHALLENGES = DEFAULT_BUNDLE / "challenges.json"
DEFAULT_ORIGINAL_CHALLENGES = DEFAULT_BUNDLE / "original_challenges.json"
DEFAULT_SOLUTIONS = ROOT / "data" / "arc-agi-2_evaluation_solutions.json"
DEFAULT_CONTROL = ROOT / "eval_out" / RUN_ID


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(_regular(path, "input file").read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_bundle_path(bundle: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a relative bundle path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} escapes the frozen bundle")
    path = (bundle / relative).resolve()
    if not path.is_relative_to(bundle.resolve()):
        raise ValueError(f"{label} escapes the frozen bundle")
    return _regular(path, label)


def validate_recovery_binding(
    plan_path: Path,
    *,
    run_id: str = RUN_ID,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str], list[str], dict[str, Any]]:
    """Validate the immutable recovery plan and return cohort plus original panel."""
    plan_file = _regular(plan_path, "recovery PLAN.json")
    plan = _read(plan_file)
    if not isinstance(plan, dict):
        raise ValueError("recovery plan is not a JSON object")
    if str(plan.get("run_id") or "") != run_id:
        raise ValueError(f"plan run_id mismatch: {plan.get('run_id')!r} != {run_id!r}")
    if plan.get("public_eval") is not True:
        raise ValueError("recovery plan must explicitly declare public_eval=true")
    for key in ("query_labels_deployed", "query_outputs_available", "query_solution_file_read"):
        if plan.get(key) is not False:
            raise ValueError(f"recovery plan must keep {key} false")
    recovery_spec = plan.get("recovery_cohort")
    if not isinstance(recovery_spec, Mapping):
        raise ValueError("recovery plan must contain a recovery_cohort")
    bundle = plan_file.parent.resolve()
    plan_for_validation = dict(plan)
    plan_for_validation["_bundle"] = str(bundle)
    # This checks the exact subset/handoff bytes, source teacher clock, labels,
    # excluded IDs, and original denominator.  It performs no network actions.
    recovery = validate_recovery(plan_for_validation)
    if not isinstance(recovery, Mapping):
        raise ValueError("recovery provenance did not validate")
    cohort_path = _safe_bundle_path(bundle, plan.get("challenges"), "cohort challenges")
    original_path = _safe_bundle_path(bundle, recovery_spec.get("original_panel"), "original challenges")
    cohort = _read(cohort_path)
    original = _read(original_path)
    if not isinstance(cohort, dict) or not isinstance(original, dict):
        raise ValueError("recovery challenge panels are invalid")
    # The handoff validator already checks ARC shape and label safety.  Reuse
    # the canonical panel checker here so the observer's reads are explicit.
    try:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
    except ModuleNotFoundError:  # pragma: no cover
        from opencode_rlm_pseudocode_handoff import _checked_panel
    cohort = _checked_panel(cohort)
    original = _checked_panel(original)
    cohort_ids = sorted(cohort)
    original_ids = sorted(original)
    if cohort_ids != list(plan.get("task_ids") or []):
        raise ValueError("recovery plan task_ids differ from the frozen cohort")
    if len(original_ids) != int(recovery["original_task_denominator"]):
        raise ValueError("original panel denominator differs from recovery provenance")
    excluded = sorted(set(original_ids) - set(cohort_ids))
    if excluded != list(recovery.get("excluded_task_ids") or []):
        raise ValueError("recovery excluded task IDs differ from source provenance")
    if _sha256(cohort_path) != str(plan.get("challenge_sha256") or ""):
        raise ValueError("cohort challenge hash differs from the frozen plan")
    if _sha256(original_path) != str(recovery_spec.get("original_panel_sha256") or ""):
        raise ValueError("original challenge hash differs from recovery provenance")
    if int(plan.get("task_count") or -1) != len(cohort_ids):
        raise ValueError("cohort task_count differs from the frozen plan")
    binding = {
        "cohort_challenge_sha256": _sha256(cohort_path),
        "original_challenge_sha256": _sha256(original_path),
        "cohort_task_ids": cohort_ids,
        "original_task_ids": original_ids,
        "excluded_task_ids": excluded,
        "cohort_task_count": len(cohort_ids),
        "original_task_count": len(original_ids),
        "cohort_query_count": sum(len((cohort[item].get("test") or [])) for item in cohort_ids),
        "original_query_count": sum(len((original[item].get("test") or [])) for item in original_ids),
        "teacher_startup_inclusive_seconds": float(recovery["teacher_startup_inclusive_seconds"]),
        "teacher_clock": str(_safe_bundle_path(bundle, recovery_spec.get("teacher_clock"), "teacher clock")),
    }
    return plan, cohort, original, cohort_ids, original_ids, {**dict(recovery), **binding}


def _recovery_checkpoint_root(archive: Path, stage_name: str) -> Path:
    return base._checkpoint_root(archive, stage_name)


def _checkpoint_receipt(archive: Path, stage_name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    curve, receipt, sidecar = base._checkpoint_receipt(_recovery_checkpoint_root(archive, stage_name))
    merged = dict(receipt) if isinstance(receipt, Mapping) else {}
    if isinstance(sidecar, Mapping):
        for key in (
            "recovery_final", "recovery_final_scope", "official_equivalent_top1_points",
            "official_equivalent_top2_points", "eligible_task_count", "original_task_denominator",
            "excluded_task_ids", "teacher_startup_inclusive_seconds", "arm_charged_elapsed_seconds",
        ):
            if key in sidecar:
                merged[key] = sidecar[key]
    return curve, merged, sidecar


def _publish_recovery_checkpoint(
    *,
    archive: Path,
    stage_name: str,
    candidate: dict[str, Any],
    score: dict[str, Any],
    run_started_unix: float | None,
    stage_root: Path,
    observed_unix: float,
    original_task_denominator: int,
    eligible_task_count: int,
    excluded_task_ids: list[str],
    teacher_startup_inclusive_seconds: float,
) -> dict[str, Any]:
    from opencode_prediction_checkpoints import _durable_write, publish_checkpoint

    checkpoint_root = _recovery_checkpoint_root(archive, stage_name)
    receipt = publish_checkpoint(checkpoint_root, candidate, score, run_started_unix, observed_unix)
    checkpoint_id = str(receipt["checkpoint_id"])
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
    sequence = metadata.get("checkpoint_sequence")
    sequence_text = str(sequence) if sequence is not None else checkpoint_id
    if not sequence_text or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in sequence_text):
        sequence_text = checkpoint_id
    clock = base._clock_times(stage_root, observed_unix, run_started_unix)
    coder_startup = clock.get("startup_inclusive_stage_wall_seconds")
    charged = None
    if isinstance(coder_startup, (int, float)) and coder_startup >= 0:
        charged = float(teacher_startup_inclusive_seconds) + float(coder_startup)
    observer_path = checkpoint_root / f"{sequence_text}-{receipt['submission_sha256']}.observer.json"
    observer_payload = {
        "schema_version": "opencode-recovery-pseudocode-observer-checkpoint-v1",
        "run_id": RUN_ID,
        "arm": stage_name,
        "checkpoint_id": checkpoint_id,
        "checkpoint_sequence": sequence,
        "submission_sha256": receipt.get("submission_sha256"),
        "records_sha256": receipt.get("records_sha256"),
        "observed_unix": observed_unix,
        "observed_utc": datetime.fromtimestamp(observed_unix, timezone.utc).isoformat(),
        "stage_clock": base._read(stage_root / "CLOCK.json") or {},
        "score_status": score.get("score_status"),
        "recovery_final": bool(score.get("recovery_final")),
        "recovery_final_scope": score.get("recovery_final_scope"),
        "official_equivalent_top1_points": score.get("official_equivalent_top1_points"),
        "official_equivalent_top2_points": score.get("official_equivalent_top2_points"),
        "full_denominator_top1_points": score.get("full_denominator_top1_points"),
        "full_denominator_top2_points": score.get("full_denominator_top2_points"),
        "original_task_denominator": original_task_denominator,
        "eligible_task_count": eligible_task_count,
        "excluded_task_ids": list(excluded_task_ids),
        "teacher_startup_inclusive_seconds": teacher_startup_inclusive_seconds,
        "arm_charged_elapsed_seconds": charged,
        "submission_path": receipt.get("submission_path"),
        "records_path": receipt.get("records_path"),
    }
    if not observer_path.exists():
        _durable_write(observer_path, json.dumps(observer_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return receipt


def _validate_recovery_candidate_coverage(
    candidate: Mapping[str, Any],
    *,
    cohort_task_ids: list[str],
    stage_name: str,
) -> None:
    """Reject any prediction or record row outside the frozen coder cohort.

    The recovery scorer deliberately passes the original fifteen-task panel to
    the scoring primitive so the denominator stays fifteen.  That makes an
    unexpected excluded-task row dangerous: it could silently turn the
    teacher failure into a scored task.  Fail closed before scoring and keep
    the rejection visible to the caller instead of filtering it invisibly.
    """
    cohort = set(cohort_task_ids)
    submission = candidate.get("submission")
    if not isinstance(submission, Mapping):
        raise ValueError(f"{stage_name} candidate submission is not an object")
    submission_ids = {str(task_id) for task_id in submission}
    unexpected_submission = sorted(submission_ids - cohort)
    if unexpected_submission:
        raise ValueError(
            f"{stage_name} candidate contains non-cohort task IDs: "
            f"{unexpected_submission}"
        )
    records = candidate.get("records")
    rows = records.get("records") if isinstance(records, Mapping) else None
    if not isinstance(rows, list):
        raise ValueError(f"{stage_name} candidate records are not a list")
    unexpected_records = sorted({
        str(row.get("task_id") or "") for row in rows
        if isinstance(row, Mapping) and str(row.get("task_id") or "") not in cohort
    })
    if unexpected_records:
        raise ValueError(
            f"{stage_name} candidate records contain non-cohort task IDs: "
            f"{unexpected_records}"
        )


def _sanitized_recovery_candidate(candidate: Mapping[str, Any], cohort_task_ids: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a cohort-only candidate after the explicit coverage audit."""
    cohort = set(cohort_task_ids)
    submission = {
        str(task_id): value for task_id, value in candidate["submission"].items()
        if str(task_id) in cohort
    }
    records = dict(candidate["records"])
    records["records"] = [
        row for row in records.get("records", [])
        if isinstance(row, Mapping) and str(row.get("task_id") or "") in cohort
    ]
    return submission, records


def _score_recovery_stage(
    stage_name: str,
    stage_root: Path,
    *,
    archive: Path,
    original_task_ids: list[str],
    cohort_task_ids: list[str],
    original_challenges: dict[str, Any],
    solutions: dict[str, Any],
    run_started_unix: float | None,
    observed_unix: float,
    recovery: Mapping[str, Any],
) -> dict[str, Any] | None:
    if stage_name not in CODER_STAGES:
        return None
    output = base._stage_output(stage_root)
    if (output / "records.json.pending").is_file() or (stage_root / "records.json.pending").is_file():
        return None
    submission = output / "submission.json"
    records = output / "records.json"
    if not submission.is_file() or not records.is_file():
        return None
    from opencode_prediction_checkpoints import coherent_candidate, score_candidate

    candidate = coherent_candidate(submission, records)
    if candidate is None:
        return None
    _validate_recovery_candidate_coverage(
        candidate, cohort_task_ids=cohort_task_ids, stage_name=stage_name,
    )
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
    if str(metadata.get("last_checkpoint_submission_sha256") or "") != candidate["submission_sha256"]:
        return None
    expected_count = metadata.get("last_checkpoint_record_count")
    try:
        if expected_count is not None and int(expected_count) != len(candidate["records"].get("records") or []):
            return None
    except (TypeError, ValueError):
        return None
    sanitized_submission, sanitized_records = _sanitized_recovery_candidate(
        candidate, cohort_task_ids,
    )
    safe_records, _invalid_tasks = base._records_without_invalid_task_coverage(
        sanitized_records, cohort_task_ids, original_challenges,
    )
    score = score_candidate(sanitized_submission, original_task_ids, original_challenges, solutions, safe_records)
    task_scores = {str(item.get("task_id")): item for item in score.get("task_scores", []) if isinstance(item, Mapping)}
    recovery_final = bool(
        cohort_task_ids
        and all(task_scores.get(task_id, {}).get("status") == "complete" for task_id in cohort_task_ids)
    )
    score["recovery_final"] = recovery_final
    score["recovery_final_scope"] = "original_denominator_with_excluded_zero" if recovery_final else None
    score["official_equivalent_top1_points"] = score.get("full_denominator_top1_points")
    score["official_equivalent_top2_points"] = score.get("full_denominator_top2_points")
    score["original_task_denominator"] = len(original_task_ids)
    score["eligible_task_count"] = len(cohort_task_ids)
    score["excluded_task_ids"] = list(recovery.get("excluded_task_ids") or [])
    return _publish_recovery_checkpoint(
        archive=archive, stage_name=stage_name, candidate=candidate, score=score,
        run_started_unix=run_started_unix, stage_root=stage_root, observed_unix=observed_unix,
        original_task_denominator=len(original_task_ids), eligible_task_count=len(cohort_task_ids),
        excluded_task_ids=list(recovery.get("excluded_task_ids") or []),
        teacher_startup_inclusive_seconds=float(recovery["teacher_startup_inclusive_seconds"]),
    )


def _stage_projection(
    stage_name: str,
    stage_root: Path,
    *,
    archive: Path,
    original_task_ids: list[str],
    cohort_task_ids: list[str],
    original_challenges: Mapping[str, Any],
    terminal: bool,
    run_started_unix: float | None,
    run_end_unix: float | None,
    observed_unix: float,
    recovery: Mapping[str, Any],
) -> dict[str, Any]:
    stage = base._stage_projection(
        stage_name, stage_root, archive=archive, task_ids=original_task_ids,
        challenges=dict(original_challenges), terminal=terminal,
        run_started_unix=run_started_unix, run_end_unix=run_end_unix,
        observed_unix=observed_unix, final_allowed=False,
    )
    _curve, receipt, sidecar = _checkpoint_receipt(archive, stage_name)
    excluded = set(recovery.get("excluded_task_ids") or [])
    for row in stage["rows"]:
        if row["task_id"] in excluded:
            row.update({
                "status": "excluded",
                "excluded": True,
                "score_status": "excluded_zero",
                "official_equivalent_top1_points": None,
                "official_equivalent_top2_points": None,
                "error": "teacher handoff was not protocol-clean; zero contribution retained on original denominator",
            })
        else:
            row["excluded"] = False
    stage["task_count"] = len(original_task_ids)
    stage["eligible_task_count"] = len(cohort_task_ids)
    stage["original_task_denominator"] = len(original_task_ids)
    stage["excluded_task_ids"] = sorted(excluded)
    stage["recovery_final"] = bool(receipt.get("recovery_final"))
    stage["recovery_final_scope"] = receipt.get("recovery_final_scope")
    stage["official_equivalent_top1_points"] = receipt.get(
        "official_equivalent_top1_points", stage.get("official_equivalent_top1_points")
    )
    stage["official_equivalent_top2_points"] = receipt.get(
        "official_equivalent_top2_points", stage.get("official_equivalent_top2_points")
    )
    if stage["recovery_final"]:
        stage["score_status"] = "final_recovery_cohort"
    elif receipt:
        stage["score_status"] = "interim"
    # A sequential coder arm can reach a successful terminal state before the
    # parent recovery run has written its root TERMINAL marker.  The base
    # projection intentionally keeps that parent-level state conservative and
    # reports a terminal arm as ``unfinished`` while the root is live.  This
    # recovery observer has an immutable cohort-final checkpoint, so expose
    # the arm-local completion without promoting the whole run early.
    if stage["recovery_final"] and base._stage_terminal_success(stage_root, terminal=False):
        stage["status"] = "complete"
    clock = stage.get("clock") if isinstance(stage.get("clock"), Mapping) else {}
    stage["teacher_startup_inclusive_seconds"] = float(recovery["teacher_startup_inclusive_seconds"])
    coder_startup = clock.get("startup_inclusive_stage_wall_seconds")
    stage["arm_charged_elapsed_seconds"] = (
        float(recovery["teacher_startup_inclusive_seconds"]) + float(coder_startup)
        if isinstance(coder_startup, (int, float)) and coder_startup >= 0 else None
    )
    stage["checkpoint"] = {
        "curve": _curve,
        "latest": receipt,
        "observer_sidecar": sidecar,
    }
    stage["timing_basis"] = (
        "coder startup-inclusive stage time plus full reused teacher startup-inclusive charge; "
        "teacher was completed before this recovery and is not rerun"
    )
    return stage


def project_snapshot(
    *,
    plan_path: Path = DEFAULT_PLAN,
    archive_root: Path = DEFAULT_ARCHIVE,
    solutions_path: Path = DEFAULT_SOLUTIONS,
    run_id: str = RUN_ID,
    observed_unix: float | None = None,
) -> dict[str, Any]:
    plan, cohort, original, cohort_ids, original_ids, recovery = validate_recovery_binding(plan_path, run_id=run_id)
    solutions = _read(_regular(solutions_path, "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    archive = Path(archive_root)
    observed = time.time() if observed_unix is None else float(observed_unix)
    run_started = base._started_unix(archive)
    terminal = (archive / "TERMINAL").is_file()
    completed_marker = (archive / "COMPLETED").is_file()
    run_end = base._marker_unix(archive, ("TERMINAL", "COMPLETED")) if terminal or completed_marker else None
    root_result = base._root_result_status(archive)
    stages = [
        _stage_projection(
            stage, archive / stage, archive=archive, original_task_ids=original_ids,
            cohort_task_ids=cohort_ids, original_challenges=original, terminal=terminal,
            run_started_unix=run_started, run_end_unix=run_end, observed_unix=observed,
            recovery=recovery,
        )
        for stage in CODER_STAGES
    ]
    recovery_final_allowed = bool(
        completed_marker and terminal and root_result == "complete"
        and all(stage["recovery_final"] and base._stage_terminal_success(archive / stage["name"], terminal=True)
                for stage in stages)
    )
    failed = (archive / "FAILED").is_file() or root_result == "failed" or any(stage["status"] == "failed" for stage in stages)
    if recovery_final_allowed:
        status = "complete_recovery_cohort"
    elif failed and terminal:
        status = "terminal_incomplete"
    elif terminal:
        status = "terminal_incomplete"
    elif (archive / "STARTED").is_file():
        status = "running"
    else:
        status = "queued"
    current_stage = next((stage["name"] for stage in stages if stage["status"] == "running"), None)
    if current_stage is None and status in {"queued", "running"}:
        current_stage = next((stage["name"] for stage in stages if stage["status"] == "queued"), None)
    coder_scores = {
        stage["name"]: {
            "official_equivalent_top1_points": stage.get("official_equivalent_top1_points"),
            "official_equivalent_top2_points": stage.get("official_equivalent_top2_points"),
            "official_top1_points": None,
            "official_top2_points": None,
            "score_status": stage.get("score_status"),
            "recovery_final": stage.get("recovery_final", False),
            "arm_charged_elapsed_seconds": stage.get("arm_charged_elapsed_seconds"),
        }
        for stage in stages
    }
    pipeline_end = run_end if run_end is not None else observed
    pipeline_elapsed = pipeline_end - run_started if run_started is not None and pipeline_end >= run_started else None
    official_equivalent_top1 = coder_scores.get("coder27", {}).get("official_equivalent_top1_points")
    official_equivalent_top2 = coder_scores.get("coder27", {}).get("official_equivalent_top2_points")
    return {
        "schema_version": SCHEMA,
        "generated_utc": datetime.fromtimestamp(observed, timezone.utc).isoformat(),
        "run": "pseudocode_recovery_coders_public",
        "run_id": run_id,
        "title": "PUBLIC EVALUATION · recovered pseudocode → 27B/9B coders · original random15 denominator",
        "scope": "PUBLIC EVALUATION",
        "training_only": False,
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"}, "final": status in {"complete_recovery_cohort", "terminal_incomplete"}},
        "current_stage": current_stage,
        "current_stage_progress": next((stage for stage in stages if stage["name"] == current_stage), None),
        "expected_tasks": len(original_ids),
        "expected_queries": recovery["original_query_count"],
        "eligible_tasks": len(cohort_ids),
        "eligible_queries": recovery["cohort_query_count"],
        "completed_tasks": {stage["name"]: stage["completed_tasks"] for stage in stages},
        "stages": stages,
        "arms": stages,
        "rows": [{**row, "stage": stage["name"], "stage_label": stage["label"],
                  "score_source": "host_public_solutions"} for stage in stages for row in stage["rows"]],
        "official_equivalent_top1_points": official_equivalent_top1,
        "official_equivalent_top2_points": official_equivalent_top2,
        "official_top1_points": None,
        "official_top2_points": None,
        "coder_scores": coder_scores,
        "recovery_final_score_allowed": recovery_final_allowed,
        "final_score_allowed": False,
        "source": {
            "kind": "arc2_public_evaluation",
            "panel": (plan.get("panel_selection") or {}).get("panel", "random15"),
            "task_count": len(original_ids),
            "eligible_task_count": len(cohort_ids),
            "query_count": recovery["original_query_count"],
            "task_ids": original_ids,
            "eligible_task_ids": cohort_ids,
            "excluded_task_ids": list(recovery["excluded_task_ids"]),
            "challenge_sha256": recovery["original_challenge_sha256"],
            "cohort_challenge_sha256": recovery["cohort_challenge_sha256"],
            "query_labels_used_only_host_side": True,
            "query_outputs_on_remote": False,
            "solutions_in_generation_bundle": False,
            "known_training_collection_overlap_ids": (plan.get("panel_selection") or {}).get("known_training_collection_overlap_ids", []),
            "archive_root": str(archive),
            "remote_run_root": plan.get("remote_output") or plan.get("output"),
            "plan_path": str(plan_path),
            "recovery_manifest": str(_safe_bundle_path(Path(plan_path).parent.resolve(), plan["recovery_cohort"]["manifest"], "recovery manifest")),
        },
        "provenance": (
            "PUBLIC EVALUATION fixed random15 panel. The original teacher produced fourteen protocol-clean "
            "pseudocode handoffs; both coder arms consume that immutable cohort. Scores are host-only and use "
            "the original fifteen-task denominator, with excluded task(s) contributing zero. Recovery-final "
            "scores are official-equivalent diagnostics, not leaderboard claims. Full reused teacher startup "
            "time is charged to each arm."
        ),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "leaderboard_eligible": False,
        "promotion_status": "not_promoted",
        "root_result_status": root_result,
        "root_markers": {"started": (archive / "STARTED").is_file(), "completed": completed_marker,
                         "failed": (archive / "FAILED").is_file(), "terminal": terminal},
        "recovery": recovery,
        "teacher_charge": {
            "startup_inclusive_seconds": recovery["teacher_startup_inclusive_seconds"],
            "clock_path": recovery["teacher_clock"],
            "reused": True,
            "rerun": False,
        },
        "timing": {
            "pipeline_start_unix": run_started,
            "pipeline_elapsed_seconds": pipeline_elapsed,
            "pipeline_elapsed_frozen": run_end is not None,
            "pipeline_end_unix": run_end,
            "pipeline_time_basis": "recovery coder queue STARTED to terminal; excludes prior teacher because teacher charge is explicit per arm",
            "coder_only_time_basis": "each coder CLOCK generation_started_unix to generation_finished_unix",
            "arm_time_basis": "full reused teacher startup-inclusive charge plus coder startup-inclusive stage time",
            "teacher_startup_inclusive_seconds": recovery["teacher_startup_inclusive_seconds"],
            "stage_timings": {stage["name"]: stage["clock"] for stage in stages},
            "arm_charged_elapsed_seconds": {stage["name"]: stage.get("arm_charged_elapsed_seconds") for stage in stages},
            "stage_comparison_eligible": True,
        },
        "checkpoint_summaries": {stage["name"]: stage["checkpoint"] for stage in stages},
    }


def _rsync_recovery_named(*, remote_host: str, remote_port: int, ssh_key: Path,
                          remote_root: str, archive_root: Path) -> None:
    if not remote_root.startswith("/"):
        raise ValueError("remote_run_root must be absolute")
    if ssh_key.is_symlink() or not ssh_key.is_file():
        raise ValueError(f"SSH key must be a regular file: {ssh_key}")
    archive_root.mkdir(parents=True, exist_ok=True)
    includes = [
        "queue_status.json", "DISPATCH_RECEIPT.json", "REMOTE_QUEUE_VALIDATION.json",
        "STARTED", "COMPLETED", "FAILED", "TERMINAL", "RESULT.json", "HANDOFF_FROZEN.json", "CLOCK.json",
    ]
    for stage in CODER_STAGES:
        includes.extend([
            f"{stage}/", f"{stage}/STATUS.json", f"{stage}/CLOCK.json", f"{stage}/RESULT.json",
            f"{stage}/ARM_RECEIPT.json", f"{stage}/DISPATCH.json", f"{stage}/PROCESS.json",
            f"{stage}/output/", f"{stage}/output/records.json", f"{stage}/output/records.json.pending",
            f"{stage}/output/submission.json", f"{stage}/output/RESULT.json",
            f"{stage}/output/ARM_RECEIPT.json", f"{stage}/output/DISPATCH.json",
            f"{stage}/output/PROCESS.json", f"{stage}/output/panel_state.json",
            f"{stage}/output/panel_result.json", f"{stage}/output/handoff.json",
            f"{stage}/records.json", f"{stage}/records.json.pending", f"{stage}/submission.json",
            f"{stage}/panel_state.json", f"{stage}/panel_result.json", f"{stage}/handoff.json",
        ])
    command = [
        "rsync", "-a", "--timeout=30", "--prune-empty-dirs", "--ignore-missing-args",
        "-e", f"ssh -i {ssh_key} -p {int(remote_port)} -o BatchMode=yes -o ConnectTimeout=10",
    ]
    for pattern in includes:
        command.extend(["--include", pattern])
    command.extend(["--exclude", "*", f"{remote_host}:{remote_root.rstrip('/')}/", str(archive_root) + "/"])
    subprocess.run(command, check=True, timeout=120)


def _probe_remote_binding_files(*, remote_host: str, remote_port: int, ssh_key: Path,
                                remote_root: str) -> None:
    """Require the remote queue's immutable identity receipts before scoring."""
    if not remote_root.startswith("/"):
        raise ValueError("remote_run_root must be absolute")
    for name in ("DISPATCH_RECEIPT.json", "REMOTE_QUEUE_VALIDATION.json"):
        command = [
            "ssh", "-i", str(ssh_key), "-p", str(int(remote_port)),
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", remote_host,
            "test", "-f", f"{remote_root.rstrip('/')}/{name}",
        ]
        result = subprocess.run(command, check=False, timeout=30)
        if getattr(result, "returncode", 1) != 0:
            raise ValueError(f"remote binding receipt missing: {name}")


def _validate_remote_binding(
    *, archive: Path, plan_path: Path, remote_run_root: str,
    run_id: str, recovery: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed if the remote queue is for another plan or run."""
    expected_plan_sha = _sha256(plan_path)
    dispatch = _read(_regular(archive / "DISPATCH_RECEIPT.json", "remote dispatch receipt"))
    validation = _read(_regular(archive / "REMOTE_QUEUE_VALIDATION.json", "remote queue validation"))
    if not isinstance(dispatch, Mapping) or not isinstance(validation, Mapping):
        raise ValueError("remote binding receipts are invalid JSON objects")
    if dispatch.get("schema") != "opencode-recovery-coder-dispatch-v1":
        raise ValueError("remote dispatch receipt schema mismatch")
    if dispatch.get("run_id") != run_id or validation.get("run_id") != run_id:
        raise ValueError("remote recovery run_id mismatch")
    if dispatch.get("plan_sha256") != expected_plan_sha or validation.get("plan_sha256") != expected_plan_sha:
        raise ValueError("remote recovery plan SHA-256 mismatch")
    if str(dispatch.get("remote_output") or "") != remote_run_root:
        raise ValueError("remote dispatch output path mismatch")
    for source, label in ((dispatch, "dispatch"), (validation, "validation")):
        if source.get("query_labels_deployed") is not False:
            raise ValueError(f"remote {label} receipt exposes query labels")
    if validation.get("official_score_claimed") is not False:
        raise ValueError("remote validation claims an official score")
    nested = validation.get("recovery_cohort")
    if not isinstance(nested, Mapping):
        raise ValueError("remote validation lacks recovery provenance")
    if int(nested.get("original_task_denominator") or -1) != int(recovery["original_task_denominator"]):
        raise ValueError("remote recovery denominator mismatch")
    if int(nested.get("coder_cohort_tasks") or -1) != int(recovery["coder_cohort_tasks"]):
        raise ValueError("remote recovery cohort count mismatch")
    if sorted(nested.get("excluded_task_ids") or []) != sorted(recovery["excluded_task_ids"]):
        raise ValueError("remote recovery excluded IDs mismatch")
    if nested.get("handoff_sha256") != recovery["handoff_sha256"]:
        raise ValueError("remote recovery handoff SHA-256 mismatch")
    if float(nested.get("teacher_startup_inclusive_seconds")) != float(recovery["teacher_startup_inclusive_seconds"]):
        raise ValueError("remote teacher clock charge mismatch")
    return {
        "status": "bound",
        "run_id": run_id,
        "plan_sha256": expected_plan_sha,
        "remote_output": remote_run_root,
        "dispatch_status": dispatch.get("status"),
        "validation_schema": validation.get("schema"),
        "query_labels_deployed": False,
        "official_score_claimed": False,
    }


def sync_once(*, remote_host: str, remote_port: int, ssh_key: str | Path,
              remote_run_root: str, archive_root: str | Path = DEFAULT_ARCHIVE,
              control_root: str | Path = DEFAULT_CONTROL, plan_path: str | Path = DEFAULT_PLAN,
              solutions_path: str | Path = DEFAULT_SOLUTIONS, run_id: str = RUN_ID,
              observed_unix: float | None = None) -> dict[str, Any]:
    plan, cohort, original, cohort_ids, original_ids, recovery = validate_recovery_binding(Path(plan_path), run_id=run_id)
    solutions = _read(_regular(Path(solutions_path), "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    archive = Path(archive_root)
    _probe_remote_binding_files(
        remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
        remote_root=remote_run_root,
    )
    _rsync_recovery_named(remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
                          remote_root=remote_run_root, archive_root=archive)
    remote_binding = _validate_remote_binding(
        archive=archive, plan_path=Path(plan_path), remote_run_root=remote_run_root,
        run_id=run_id, recovery=recovery,
    )
    base._reconcile_pending_markers(remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
                                    remote_root=remote_run_root, archive_root=archive)
    observed = time.time() if observed_unix is None else float(observed_unix)
    run_started = base._started_unix(archive)
    checkpoints: dict[str, Any] = {}
    deferred: dict[str, str] = {}
    for stage_name in CODER_STAGES:
        stage_root = archive / stage_name
        if not stage_root.exists():
            deferred[stage_name] = "stage directory not observed"
            continue
        try:
            receipt = _score_recovery_stage(
                stage_name, stage_root, archive=archive, original_task_ids=original_ids,
                cohort_task_ids=cohort_ids, original_challenges=original, solutions=solutions,
                run_started_unix=run_started, observed_unix=observed, recovery=recovery,
            )
        except ValueError as exc:
            # A non-cohort row is a producer-integrity failure.  Do not score
            # a filtered version silently; leave the prior immutable checkpoint
            # untouched and surface the rejection to the dashboard.
            receipt = None
            deferred[stage_name] = f"candidate rejected: {exc}"
        if receipt is not None:
            _curve, merged, _sidecar = _checkpoint_receipt(archive, stage_name)
            checkpoints[stage_name] = {
                "checkpoint_id": merged.get("checkpoint_id"),
                "score_status": merged.get("score_status"),
                "recovery_final": merged.get("recovery_final", False),
                "official_equivalent_top1_points": merged.get("official_equivalent_top1_points"),
                "official_equivalent_top2_points": merged.get("official_equivalent_top2_points"),
            }
        elif (base._stage_output(stage_root) / "records.json.pending").is_file() or (stage_root / "records.json.pending").is_file():
            deferred[stage_name] = "records.json.pending present; prior coherent checkpoint retained"
        else:
            deferred[stage_name] = "no new coherent submission/records checkpoint"
    snapshot = project_snapshot(plan_path=Path(plan_path), archive_root=archive,
                               solutions_path=Path(solutions_path), run_id=run_id, observed_unix=observed)
    snapshot["dashboard"] = {"stage_roots": {stage: str(archive / stage) for stage in CODER_STAGES}}
    snapshot["sync"] = {
        "status": "ok", "observed_unix": observed, "run_id": run_id,
        "remote_host": remote_host, "remote_port": int(remote_port),
        "remote_run_root": remote_run_root, "archive_root": str(archive),
        "checkpoints_published": checkpoints, "deferred": deferred,
        "solutions_host_only": True, "original_task_denominator": len(original_ids),
        "eligible_task_count": len(cohort_ids), "excluded_task_ids": list(recovery["excluded_task_ids"]),
        "remote_binding": remote_binding,
    }
    control = Path(control_root)
    # Keep the host-owned status beside the immutable 8T archive as well as in
    # the control directory.  This path is deliberately outside the rsync
    # allowlist, so it can never be sent back to the model host.
    _atomic_json(archive / "LIVE_STATUS.json", snapshot)
    _atomic_json(archive / "SYNC_HEALTH.json", snapshot["sync"])
    _atomic_json(control / "LIVE_STATUS.json", snapshot)
    _atomic_json(control / "SYNC_HEALTH.json", snapshot["sync"])
    return snapshot["sync"]


def _parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host", required=True)
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--remote-run-root", required=True)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--control-root", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = sync_once(
        remote_host=args.remote_host, remote_port=args.remote_port, ssh_key=args.ssh_key,
        remote_run_root=args.remote_run_root, archive_root=args.archive_root,
        control_root=args.control_root, plan_path=args.plan, solutions_path=args.solutions,
        run_id=args.run_id,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
