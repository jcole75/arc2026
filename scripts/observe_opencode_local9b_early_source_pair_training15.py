#!/usr/bin/env python3
"""Host-only dashboard sync for the local RTX 3090 early-source pair.

The local Q4 server and the two arm wrappers write directly to the approved
8T run directory, so this adapter intentionally has no SSH/rsync path.  It
only validates the explicitly frozen per-arm plans, scores immutable early
checkpoints against the workstation's training solutions, and writes a small
local health receipt.  It never executes a query, changes a candidate, or
places solutions in a generation-visible directory.

The pair is registered as two independent entries in the existing
``early_submission_dashboard.json`` registry.  ``metadata_template`` is pure
and disabled by default.  The long-lived summary observer may promote the
treatment arm only after its own immutable PLAN/challenge projection and
dispatch receipt have been observed; a frozen plan alone never enables it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for import_root in (SCRIPTS, ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

RUN_ID = "opencode_rlm_local9b_early_source_pair_training15_20260908"
PAIR_ROOT = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID / "pair"
CONTROL = ROOT / "eval_out" / RUN_ID
ARM_NAMES = ("control", "early_source")
EXPECTED_CHALLENGE_SHA256 = (
    "8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0"
)
SCHEMA_VERSION = "opencode-rlm-local9b-early-source-pair-dashboard-v1"
METADATA_SCHEMA = "opencode-early-submission-dashboard-v1"
MODEL = "Qwen3.5-9B Q4_K_M · local RTX 3090"
FINAL_SCORE_FILENAME = "00_FINAL_HOST_SCORE.json"
FINAL_SCORE_SCHEMA = "opencode-early-submission-score-v1"


class FinalizationError(ValueError):
    """The immutable local arm cannot be promoted from interim to final."""


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _has_symlink(path: Path) -> bool:
    """Reject an explicitly declared path whose existing parents are links."""
    try:
        current = Path(path)
        return any(component.is_symlink() for component in (current, *current.parents))
    except OSError:
        return True


def _absolute(value: str | Path, *, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{label} must be absolute")
    if _has_symlink(path):
        raise ValueError(f"{label} crosses a symlink")
    return path.absolute()


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _assert_score_root_outside_generation(score_root: Path, generation_root: Path,
                                          bundle_root: Path) -> None:
    """Keep host score receipts outside the generation and solver trees."""
    if _inside(score_root, generation_root) or _inside(score_root, bundle_root):
        raise ValueError("host score root must be outside generation and bundle roots")


def _arm_run_id(pair_run_id: str, arm: str) -> str:
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown local early-source arm: {arm}")
    return f"{pair_run_id}_{arm}"


def _plan_arm_entries(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    arms = plan.get("arms")
    if not isinstance(arms, list):
        # The wrapper's per-arm plans are authoritative; a parent plan may
        # only name the two arms.  Do not infer any additional arm.
        arms = [{"name": name} for name in ARM_NAMES]
    result: list[dict[str, Any]] = []
    for raw in arms:
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict) or raw.get("name") not in ARM_NAMES:
            continue
        result.append(dict(raw))
    if {item["name"] for item in result} != set(ARM_NAMES):
        raise ValueError("local early-source pair must declare exactly control and early_source")
    return [next(item for item in result if item["name"] == name) for name in ARM_NAMES]


def metadata_template(
    plan: Mapping[str, Any],
    pair_root: str | Path,
    bundle_root: str | Path | None = None,
    *,
    host_score_root: str | Path,
    arm_roots: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Build disabled registry entries for the two local arms.

    This function performs no filesystem writes and does not enable the
    entries.  The per-arm run IDs match the wrapper's per-arm PLAN files;
    prediction/checkpoint paths are explicit and never discovered by sibling
    scanning.  ``host_score_root`` must be outside ``pair_root`` and
    ``bundle_root`` so a score receipt cannot enter the model's workspace.
    """
    if not isinstance(plan, Mapping):
        raise ValueError("plan must be a mapping")
    pair_id = plan.get("run_id", RUN_ID)
    if not isinstance(pair_id, str) or not pair_id:
        raise ValueError("plan.run_id is required")
    pair = _absolute(pair_root, label="pair_root")
    # The wrapper stores arm bundles at ``<pair>/bundles/<arm>``.  Accepting
    # the pair root as the optional bundle argument keeps this helper useful
    # before the arm directories are created without scanning the filesystem.
    if bundle_root is None:
        bundle_parent = pair / "bundles"
    else:
        declared_bundle = _absolute(bundle_root, label="bundle_root")
        bundle_parent = (declared_bundle if declared_bundle.name == "bundles"
                         else declared_bundle / "bundles")
    score_base = _absolute(host_score_root, label="host_score_root")
    _assert_score_root_outside_generation(score_base, pair, bundle_parent)
    entries = _plan_arm_entries(plan)
    panel_sha = plan.get("challenge_sha256") or EXPECTED_CHALLENGE_SHA256
    if panel_sha != EXPECTED_CHALLENGE_SHA256:
        raise ValueError("local pair must use the frozen training15 challenge hash")
    expected_tasks = plan.get("task_count", 15)
    expected_queries = plan.get("query_count", 15)
    if not isinstance(expected_tasks, int) or not isinstance(expected_queries, int):
        raise ValueError("task/query denominators must be integers")
    arm_roots = dict(arm_roots or {})
    runs: dict[str, dict[str, Any]] = {}
    for arm in entries:
        name = arm["name"]
        root = _absolute(arm_roots.get(name, pair / name), label=f"{name}_root")
        if not _inside(root, pair):
            raise ValueError(f"{name}_root must remain under pair_root")
        arm_bundle = _absolute(bundle_parent / name, label=f"{name}_bundle_root")
        arm_score = score_base / name
        _assert_score_root_outside_generation(arm_score, root, arm_bundle)
        run_id = _arm_run_id(pair_id, name)
        metadata_key = f"{pair_id}:{name}"
        local_pair = plan.get("local_pair") if isinstance(plan.get("local_pair"), Mapping) else {}
        runtime_plan = plan.get("runtime") if isinstance(plan.get("runtime"), Mapping) else {}
        server_clock = (plan.get("server_clock_path") or local_pair.get("server_clock_path")
                        or runtime_plan.get("server_clock_path"))
        server_plan = plan.get("server_plan_path") or local_pair.get("server_plan_path")
        runtime = {
            "hardware": "local RTX 3090",
            "model": MODEL,
            "server_plan_path": server_plan,
            "server_clock_path": server_clock,
            "arm_clock_path": str(root / "ARM_CLOCK.json"),
            "shared_server_startup": True,
            "time_basis": (
                "shared server startup is counted once; arm-local timing is read "
                "from ARM_CLOCK/records and is never backdated"
            ),
        }
        sync = {
            "transport": "local",
            "local_only": True,
            "run_id": run_id,
            "pair_run_id": pair_id,
            "arm": name,
            "archive_root": str(root),
            "plan_path": str(arm_bundle / "PLAN.json"),
            "challenges_path": str(arm_bundle / "challenges.json"),
            "solutions_path": str(ROOT / "data/arc-agi-2_training_solutions.json"),
            "score_root": str(arm_score),
            "health_path": str(CONTROL / f"SYNC_HEALTH_{name}.json"),
            "shared_server_clock_path": server_clock,
            "arm_clock_path": str(root / "ARM_CLOCK.json"),
        }
        runs[metadata_key] = {
            "schema_version": METADATA_SCHEMA,
            "enabled": False,
            "status": "prepared_not_dispatched",
            "run_id": run_id,
            "pair_run_id": pair_id,
            "arm": name,
            "title": (
                f"PUBLIC TRAINING · local RTX 3090 · Qwen3.5-9B Q4_K_M · "
                f"{name} · 15 tasks"
            ),
            "scope": "PUBLIC TRAINING",
            "provenance": (
                "ARC-AGI-2 public training fixed salted-hash15 panel · local RTX 3090 "
                "Qwen3.5-9B Q4_K_M · shared server with arm-local timing · "
                f"{name} early-source pair arm"
            ),
            "model": MODEL,
            "expected_tasks": expected_tasks,
            "expected_queries": expected_queries,
            "concurrency": plan.get("concurrency", 4),
            "challenges_path": str(arm_bundle / "challenges.json"),
            "progress_root": str(root / "early_queue"),
            "consumer_root": str(root / "early_worker"),
            "worker_root": str(root / "early_worker" / "worker"),
            "checkpoint_root": str(root / "early_checkpoints"),
            "records_path": str(root / "pilot" / "records.json"),
            "task_completion_path": str(root / "FINAL_STATUS.json"),
            "host_score_root": str(arm_score),
            "host_score_receipt_path": None,
            "sync_health_path": str(CONTROL / f"SYNC_HEALTH_{name}.json"),
            "sync_config": sync,
            "runtime_provenance": runtime,
            "leaderboard_eligible": False,
            "synthetic_smoke": False,
            "selection_contract": "complete-first training-fit top2 distinct whole-task grids",
            "host_score_contract": {
                "schema_version": "opencode-early-submission-score-v1",
                "solutions_read_only_host_side": True,
                "model_feedback_sent": False,
                "selection_changed_by_scoring": False,
                "full_denominator_required": True,
            },
        }
    return {
        "schema_version": METADATA_SCHEMA,
        "current_run": f"{pair_id}:control",
        "runs": runs,
        "pair_run_id": pair_id,
        "status": "prepared_not_dispatched",
    }


def _safe_json(path: Path) -> Any:
    """Read a declared local artifact without following a symlink."""
    try:
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
            return None
    except OSError:
        return None
    return _read(path)


def _required_json(path: Path, *, label: str) -> tuple[dict[str, Any], str]:
    """Read one stable regular JSON file and return its bytes hash."""
    try:
        if path.is_symlink() or not path.is_file():
            raise FinalizationError(f"{label} is unavailable: {path}")
        first = path.read_bytes()
        value = json.loads(first.decode("utf-8"))
        second = path.read_bytes()
    except FinalizationError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise FinalizationError(f"{label} is invalid: {path}") from exc
    if first != second or not isinstance(value, dict):
        raise FinalizationError(f"{label} changed while being read or is not an object: {path}")
    return value, _sha256_bytes(first)


def _required_marker(path: Path, *, label: str) -> tuple[float, str]:
    """Read a controller marker containing one finite Unix timestamp."""
    try:
        if path.is_symlink() or not path.is_file():
            raise FinalizationError(f"{label} marker is unavailable: {path}")
        first = path.read_bytes()
        value = float(first.decode("utf-8").strip())
        second = path.read_bytes()
    except FinalizationError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise FinalizationError(f"{label} marker is invalid: {path}") from exc
    if first != second or not math.isfinite(value) or value < 0:
        raise FinalizationError(f"{label} marker changed or is not finite: {path}")
    return value, _sha256_bytes(first)


def _expected_query_keys(plan: Mapping[str, Any], challenges: Mapping[str, Any]) -> set[tuple[str, int]]:
    task_ids = plan.get("task_ids")
    if not isinstance(task_ids, list) or {str(item) for item in task_ids} != set(challenges):
        task_ids = list(challenges)
    result: set[tuple[str, int]] = set()
    for task_id in task_ids:
        task = challenges.get(str(task_id))
        if not isinstance(task, Mapping) or not isinstance(task.get("test"), list):
            raise FinalizationError(f"challenge task is malformed: {task_id}")
        result.update((str(task_id), index) for index in range(len(task["test"])))
    return result


def _validate_final_records(
    archive: Path, *, plan: Mapping[str, Any], challenges: Mapping[str, Any],
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Require terminal query coverage without interpreting query answers."""
    records, records_sha = _required_json(archive / "pilot" / "records.json", label="final records")
    raw = records.get("records")
    if not isinstance(raw, list):
        raise FinalizationError("final records payload has no records list")
    expected = _expected_query_keys(plan, challenges)
    actual: list[tuple[str, int]] = []
    for row in raw:
        if not isinstance(row, Mapping) or not isinstance(row.get("task_id"), str):
            raise FinalizationError("final records contain a malformed task row")
        index = row.get("test_index")
        if type(index) is not int or index < 0:
            raise FinalizationError("final records contain a malformed test index")
        actual.append((row["task_id"], index))
    if len(actual) != len(set(actual)):
        raise FinalizationError("final records contain duplicate task/query rows")
    if set(actual) != expected:
        raise FinalizationError(
            f"final records do not cover the frozen panel: {len(actual)} observed, {len(expected)} expected"
        )
    return records, records_sha, {
        "record_count": len(actual),
        "expected_query_count": len(expected),
        "task_count": len({task_id for task_id, _ in actual}),
    }


def _validate_final_submission(
    submission: Mapping[str, Any], *, plan: Mapping[str, Any], challenges: Mapping[str, Any],
) -> dict[str, int]:
    """Require every selected immutable checkpoint slot to exist."""
    expected_ids = {str(item) for item in plan.get("task_ids", list(challenges))}
    if set(submission) != expected_ids:
        raise FinalizationError("final checkpoint submission task coverage is incomplete")
    query_count = 0
    for task_id in expected_ids:
        task = challenges.get(task_id)
        rows = submission.get(task_id)
        expected_count = len((task or {}).get("test") or []) if isinstance(task, Mapping) else 0
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise FinalizationError(f"final checkpoint submission coverage is incomplete for {task_id}")
        query_count += expected_count
        for row in rows:
            if not isinstance(row, Mapping) or "attempt_1" not in row or "attempt_2" not in row:
                raise FinalizationError(f"final checkpoint submission has an incomplete slot for {task_id}")
    return {"task_count": len(expected_ids), "query_count": query_count}


def _terminal_success_evidence(
    archive: Path, *, expected_run_id: str, arm: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Require authoritative successful terminal markers before final scoring."""
    final, final_sha = _required_json(archive / "FINAL_STATUS.json", label="FINAL_STATUS")
    if final.get("run_id") != expected_run_id or final.get("status") != "complete":
        raise FinalizationError("FINAL_STATUS is not a successful matching terminal record")
    if type(final.get("generation_exit_code")) is not int or final["generation_exit_code"] != 0:
        raise FinalizationError("generation did not exit successfully")
    if type(final.get("consumer_exit_code")) is not int or final["consumer_exit_code"] != 0:
        raise FinalizationError("consumer did not exit successfully")
    if final.get("query_solutions_loaded") is not False or final.get("scoring_performed") is not False:
        raise FinalizationError("terminal run does not prove label-safe generation")
    arm_result, arm_result_sha = _required_json(archive / "ARM_RESULT.json", label="ARM_RESULT")
    if (arm_result.get("arm") != arm or arm_result.get("status") != "complete"
            or arm_result.get("controller_exit_code") != 0 or arm_result.get("failure") not in (None, "")):
        raise FinalizationError("ARM_RESULT is not a successful matching terminal record")
    arm_clock, arm_clock_sha = _required_json(archive / "ARM_CLOCK.json", label="ARM_CLOCK")
    if arm_clock.get("arm") != arm or not isinstance(arm_clock.get("arm_finished_unix"), (int, float)):
        raise FinalizationError("ARM_CLOCK has no completed arm timestamp")
    terminal_unix, terminal_sha = _required_marker(archive / "TERMINAL", label="TERMINAL")
    completed_unix, completed_sha = _required_marker(archive / "COMPLETED", label="COMPLETED")
    if completed_unix < terminal_unix:
        raise FinalizationError("COMPLETED marker predates TERMINAL")
    evidence = {
        "status": "complete",
        "generation_exit_code": 0,
        "consumer_exit_code": 0,
        "terminal_unix": terminal_unix,
        "completed_unix": completed_unix,
        "arm_finished_unix": float(arm_clock["arm_finished_unix"]),
    }
    hashes = {
        "final_status_sha256": final_sha,
        "arm_result_sha256": arm_result_sha,
        "arm_clock_sha256": arm_clock_sha,
        "terminal_marker_sha256": terminal_sha,
        "completed_marker_sha256": completed_sha,
    }
    return evidence, hashes


def finalize_host_score(
    *, archive_root: str | Path, plan_path: str | Path, challenges_path: str | Path,
    solutions_path: str | Path, score_root: str | Path, expected_run_id: str,
    arm: str, now: float | None = None, score_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Promote one immutable early checkpoint to a final host score.

    Interim checkpoint score files remain unchanged.  Finalization is allowed
    only after successful generation and consumer terminal markers, complete
    label-free records coverage, and a latest immutable checkpoint that was
    durable before terminality.  The mutable ``pilot/submission.json`` is
    deliberately never used as the final prediction source.
    """
    if arm not in ARM_NAMES:
        raise FinalizationError(f"unknown arm: {arm}")
    archive = _absolute(archive_root, label="archive_root")
    plan_path = _absolute(plan_path, label="plan_path")
    challenges_path = _absolute(challenges_path, label="challenges_path")
    solutions_path = _absolute(solutions_path, label="solutions_path")
    score_root = _absolute(score_root, label="score_root")
    _assert_score_root_outside_generation(score_root, archive, plan_path.parent)
    plan, _plan_sha = _required_json(plan_path, label="arm plan")
    challenges, challenges_sha = _required_json(challenges_path, label="arm challenges")
    if plan.get("run_id") != expected_run_id or plan.get("challenge_sha256") != challenges_sha:
        raise FinalizationError("finalization plan identity or challenge hash mismatch")
    evidence, evidence_hashes = _terminal_success_evidence(
        archive, expected_run_id=expected_run_id, arm=arm,
    )
    _records, records_sha, records_coverage = _validate_final_records(
        archive, plan=plan, challenges=challenges,
    )
    expected_tasks = int(plan.get("task_count") or records_coverage["task_count"])
    expected_queries = records_coverage["expected_query_count"]
    from sync_rlm_l4_early_dashboard import valid_checkpoints
    checkpoints = valid_checkpoints(
        archive / "early_checkpoints", run_id=expected_run_id,
        challenge_sha256=challenges_sha, expected_tasks=expected_tasks,
        expected_queries=expected_queries,
    )
    if not checkpoints:
        raise FinalizationError("no immutable early checkpoint is available for finalization")
    terminal_unix = evidence["terminal_unix"]
    for checkpoint in checkpoints:
        value = checkpoint["receipt"].get("submission_durable_unix")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise FinalizationError("checkpoint has no stable durable timestamp")
        if float(value) > terminal_unix:
            raise FinalizationError("checkpoint was published after the terminal marker")
    latest = max(checkpoints, key=lambda item: float(item["receipt"]["submission_durable_unix"]))
    _validate_final_submission(latest["submission"], plan=plan, challenges=challenges)
    checkpoint_id = latest["complete"]["snapshot_id"]
    if score_fn is None:
        from scripts.score_opencode_early_submission import score_checkpoint
        score_fn = score_checkpoint
    interim = score_fn(
        checkpoint_dir=latest["directory"], solutions_path=solutions_path,
        output_root=score_root,
    )
    if (not isinstance(interim, Mapping)
            or interim.get("schema_version") != FINAL_SCORE_SCHEMA
            or interim.get("run_id") != expected_run_id
            or interim.get("score_status") != "interim_prediction_checkpoint"
            or interim.get("external_competition_score") is not False
            or interim.get("model_feedback_sent") is not False
            or interim.get("selection_changed_by_scoring") is not False
            or (interim.get("binding") or {}).get("checkpoint_id") != checkpoint_id):
        raise FinalizationError("immutable checkpoint did not produce a valid interim host score")
    finalization_binding = {
        "run_id": expected_run_id,
        "arm": arm,
        "checkpoint_id": checkpoint_id,
        "checkpoint_complete_sha256": _sha256_file(latest["directory"] / "COMPLETE.json"),
        "checkpoint_submission_sha256": latest["complete"].get("submission_sha256"),
        "checkpoint_manifest_sha256": latest["complete"].get("manifest_sha256"),
        "checkpoint_receipt_sha256": latest["complete"].get("receipt_sha256"),
        "records_sha256": records_sha,
        "terminal_evidence": evidence_hashes,
    }
    finalization_sha = _sha256_bytes(_json_bytes(finalization_binding))
    final_path = score_root / FINAL_SCORE_FILENAME
    final_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _safe_json(final_path)
    if existing is not None:
        if (existing.get("score_status") != "final"
                or existing.get("finalization_sha256") != finalization_sha
                or existing.get("finalization_binding") != finalization_binding):
            raise FinalizationError("existing final host score is bound to different terminal evidence")
        return existing
    final = dict(interim)
    final.update({
        "score_status": "final",
        "score_is_final": True,
        "final": True,
        "task_terminality": "complete",
        "finalized_unix": time.time() if now is None else float(now),
        "finalization_schema": "opencode-local-early-finalization-v1",
        "finalization_sha256": finalization_sha,
        "finalization_binding": finalization_binding,
        "terminal_evidence": evidence,
        "records_coverage": records_coverage,
        "final_checkpoint_id": checkpoint_id,
        "final_checkpoint_path": str(latest["directory"]),
        "final_submission_source": "latest_immutable_early_checkpoint",
        "mutable_pilot_submission_used": False,
        "solutions_local_only": True,
    })
    _atomic_json(final_path, final)
    return final


def _dispatch_receipt_for_arm(
    arm_root: Path, *, expected_run_id: str,
) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """Return a matching controller dispatch receipt, if one is present.

    The native local controller currently calls this file ``DISPATCH.json``;
    accepting ``DISPATCH_RECEIPT.json`` as well keeps the dashboard compatible
    with the newer wrapper without weakening the identity gate.  A matching
    run id plus controller/generation dispatch evidence is required.
    """
    found_mismatch = False
    for name in ("DISPATCH_RECEIPT.json", "DISPATCH.json"):
        path = arm_root / name
        value = _safe_json(path)
        if not isinstance(value, dict):
            continue
        claimed = value.get("run_id") or value.get("arm_run_id")
        if claimed != expected_run_id:
            found_mismatch = True
            continue
        evidence_keys = (
            "generation_dispatched_unix", "dispatched_unix", "dispatch_unix",
            "controller_pid", "pids", "status",
        )
        if not any(key in value for key in evidence_keys):
            return None, None, "dispatch_evidence_missing"
        return path, value, None
    if found_mismatch:
        return None, None, "dispatch_identity_mismatch"
    return None, None, "dispatch_missing"


def _validated_dispatched_arm(
    pair_root: Path, *, arm: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, Path | None, str | None]:
    """Validate the exact local arm before it is made visible in the registry."""
    if arm not in ARM_NAMES:
        return None, None, None, "unknown_arm"
    pair_plan = _safe_json(pair_root / "PAIR_PLAN.json")
    if not isinstance(pair_plan, dict) or pair_plan.get("run_id") != RUN_ID:
        return None, None, None, "pair_plan_identity_mismatch"
    declared_arms = pair_plan.get("arms")
    names = {
        item.get("name") for item in declared_arms
        if isinstance(item, Mapping)
    } if isinstance(declared_arms, list) else set()
    if names != set(ARM_NAMES):
        return None, None, None, "pair_arm_declaration_mismatch"
    if pair_plan.get("query_outputs_on_remote") is not False:
        return None, None, None, "query_output_boundary_missing"

    expected_run_id = _arm_run_id(RUN_ID, arm)
    arm_root = pair_root / arm
    plan_path = pair_root / "bundles" / arm / "PLAN.json"
    challenge_path = pair_root / "bundles" / arm / "challenges.json"
    plan = _safe_json(plan_path)
    if not isinstance(plan, dict):
        return None, None, None, "arm_plan_missing"
    if plan.get("run_id") != expected_run_id or plan.get("experiment") != RUN_ID:
        return None, None, None, "arm_plan_identity_mismatch"
    local_pair = plan.get("local_pair")
    if not isinstance(local_pair, Mapping) or local_pair.get("arm") != arm:
        return None, None, None, "arm_plan_label_mismatch"
    if local_pair.get("early_source_prompt") is not (arm == "early_source"):
        return None, None, None, "arm_plan_treatment_mismatch"
    model_id = pair_plan.get("model_id")
    if not isinstance(model_id, str) or plan.get("model_id") != model_id:
        return None, None, None, "arm_plan_model_mismatch"
    hardware = plan.get("hardware")
    if not isinstance(hardware, Mapping) or "rtx3090" not in str(hardware.get("gpu", "")).lower():
        return None, None, None, "arm_plan_hardware_mismatch"
    if plan.get("query_outputs_on_remote") is not False:
        return None, None, None, "arm_plan_query_boundary_missing"
    if plan.get("challenge_sha256") != EXPECTED_CHALLENGE_SHA256:
        return None, None, None, "arm_plan_challenge_mismatch"
    if _sha256_file(challenge_path) != EXPECTED_CHALLENGE_SHA256:
        return None, None, None, "arm_challenge_mismatch"
    if plan.get("task_count") != 15:
        return None, None, None, "arm_task_denominator_mismatch"

    dispatch_path, dispatch, reason = _dispatch_receipt_for_arm(
        arm_root, expected_run_id=expected_run_id,
    )
    if dispatch is None:
        return None, None, None, reason
    return pair_plan, plan, dispatch_path, None


def promote_dispatched_arm(
    registry: Mapping[str, Any], *,
    pair_root: str | Path = PAIR_ROOT,
    host_score_root: str | Path | None = None,
    arm: str = "early_source",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Promote one treatment arm only after a real local dispatch receipt.

    This is a pure registry transformation.  It requires the already
    registered, enabled control arm as an opt-in anchor, the pair's exact
    frozen training panel, the treatment PLAN, and a matching treatment
    dispatch receipt.  It never scans unrelated runs and never changes
    ``current_run``; the caller may atomically publish the returned registry.
    """
    if not isinstance(registry, Mapping):
        return {}, {"activated": False, "reason": "registry_invalid"}
    if arm != "early_source":
        return dict(registry), {"activated": False, "reason": "arm_not_auto_promoted"}
    runs = registry.get("runs")
    if not isinstance(runs, Mapping):
        return dict(registry), {"activated": False, "reason": "registry_runs_missing"}
    control_key = f"{RUN_ID}:control"
    control = runs.get(control_key)
    if not isinstance(control, Mapping):
        return dict(registry), {"activated": False, "reason": "control_anchor_missing"}
    control_sync = control.get("sync_config")
    if (control.get("enabled") is not True or control.get("run_id") != _arm_run_id(RUN_ID, "control")
            or control.get("pair_run_id") != RUN_ID
            or not isinstance(control_sync, Mapping)
            or control_sync.get("transport") != "local"
            or control_sync.get("local_only") is not True):
        return dict(registry), {"activated": False, "reason": "control_anchor_invalid"}
    pair = _absolute(pair_root, label="pair_root")
    pair_plan, arm_plan, dispatch_path, reason = _validated_dispatched_arm(pair, arm=arm)
    if pair_plan is None or arm_plan is None or dispatch_path is None:
        return dict(registry), {"activated": False, "reason": reason or "dispatch_invalid"}
    score_root = (Path(host_score_root) if host_score_root is not None
                  else CONTROL / "host_scores")
    template_plan = dict(pair_plan)
    panel = _safe_json(pair / "bundles" / arm / "challenges.json")
    if not isinstance(panel, Mapping):
        return dict(registry), {"activated": False, "reason": "arm_challenges_invalid"}
    template_plan.update({
        "challenge_sha256": EXPECTED_CHALLENGE_SHA256,
        "task_count": 15,
        "query_count": sum(
            len(task.get("test") or [])
            for task in panel.values()
            if isinstance(task, Mapping)
        ),
        "arms": pair_plan.get("arms"),
    })
    generated = metadata_template(
        template_plan, pair, pair, host_score_root=score_root,
    )
    key = f"{RUN_ID}:{arm}"
    generated_entry = generated["runs"][key]
    generated_entry["status"] = "dispatched"
    generated_entry["enabled"] = True
    generated_entry["dispatch_receipt_path"] = str(dispatch_path)
    generated_entry["dispatch_verified"] = {
        "run_id": _arm_run_id(RUN_ID, arm),
        "plan_path": str(pair / "bundles" / arm / "PLAN.json"),
        "challenge_sha256": EXPECTED_CHALLENGE_SHA256,
    }
    existing = runs.get(key)
    if isinstance(existing, Mapping):
        existing_sync = existing.get("sync_config")
        generated_sync = generated_entry.get("sync_config")
        for field in ("run_id", "pair_run_id", "arm", "challenges_path",
                      "host_score_root", "archive_root"):
            existing_value = existing.get(field)
            generated_value = generated_entry.get(field)
            if existing_value not in (None, generated_value):
                return dict(registry), {"activated": False, "reason": "existing_arm_identity_mismatch"}
        if not isinstance(existing_sync, Mapping) or not isinstance(generated_sync, Mapping):
            return dict(registry), {"activated": False, "reason": "existing_arm_sync_missing"}
        for field in ("run_id", "pair_run_id", "arm", "archive_root", "plan_path",
                      "challenges_path", "score_root", "solutions_path", "health_path"):
            if existing_sync.get(field) not in (None, generated_sync.get(field)):
                return dict(registry), {"activated": False, "reason": "existing_arm_identity_mismatch"}
        updated_entry = json.loads(json.dumps(existing))
        updated_entry["enabled"] = True
        if updated_entry.get("status") in (None, "prepared_not_dispatched", "disabled"):
            updated_entry["status"] = "dispatched"
        updated_entry.setdefault("dispatch_receipt_path", str(dispatch_path))
        updated_entry.setdefault("dispatch_verified", generated_entry["dispatch_verified"])
    else:
        updated_entry = generated_entry
    updated = json.loads(json.dumps(registry))
    updated_runs = updated.setdefault("runs", {})
    before = updated_runs.get(key)
    updated_runs[key] = updated_entry
    changed = before != updated_entry
    return updated, {
        "activated": True,
        "changed": changed,
        "status": "activated" if changed else "already_active",
        "registry_key": key,
        "dispatch_receipt_path": str(dispatch_path),
        "run_id": _arm_run_id(RUN_ID, arm),
    }


def auto_activate_dispatched_arm(
    registry_path: str | Path,
    *, pair_root: str | Path = PAIR_ROOT,
    host_score_root: str | Path | None = None,
    arm: str = "early_source",
) -> dict[str, Any]:
    """Atomically publish a treatment entry when its dispatch becomes real."""
    path = _absolute(registry_path, label="registry_path")
    registry = _safe_json(path)
    updated, activation = promote_dispatched_arm(
        registry if isinstance(registry, Mapping) else {},
        pair_root=pair_root, host_score_root=host_score_root, arm=arm,
    )
    if activation.get("activated") and activation.get("changed"):
        _atomic_json(path, updated)
    activation["registry"] = updated
    return activation


def _plan_paths() -> tuple[Path, Path, dict[str, Any]]:
    pair = PAIR_ROOT
    parent = _read(pair / "DISPATCH.json") or _read(pair / "DISPATCH_RECEIPT.json")
    if not isinstance(parent, dict):
        return pair / "DISPATCH.json", pair / "bundles", {}
    plans: dict[str, Any] = {}
    for arm in ARM_NAMES:
        plans[arm] = _read(pair / "bundles" / arm / "PLAN.json")
    return pair / "DISPATCH.json", pair / "bundles", {"dispatch": parent, "plans": plans}


def dispatch_state(
    *, pair_root: str | Path = PAIR_ROOT,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Validate the local pair gate without contacting or starting anything."""
    pair = _absolute(pair_root, label="pair_root")
    dispatch_path = pair / "DISPATCH.json"
    dispatch = _read(dispatch_path)
    if not isinstance(dispatch, dict):
        dispatch = _read(pair / "DISPATCH_RECEIPT.json")
        dispatch_path = pair / "DISPATCH_RECEIPT.json"
    if not isinstance(dispatch, dict):
        return {}, {}, "dispatch_missing"
    plan_values: dict[str, Any] = {}
    for arm in ARM_NAMES:
        plan = _read(pair / "bundles" / arm / "PLAN.json")
        if not isinstance(plan, dict):
            return dispatch, plan_values, f"{arm}_plan_missing"
        if plan.get("arm") not in (None, arm) or plan.get("run_id") != _arm_run_id(
                str(plan.get("pair_run_id") or RUN_ID), arm):
            return dispatch, plan_values, f"{arm}_plan_identity_mismatch"
        challenge_path = pair / "bundles" / arm / "challenges.json"
        challenge_sha = plan.get("challenge_sha256") or EXPECTED_CHALLENGE_SHA256
        if challenge_sha != EXPECTED_CHALLENGE_SHA256 or _sha256_file(challenge_path) != EXPECTED_CHALLENGE_SHA256:
            return dispatch, plan_values, f"{arm}_challenge_mismatch"
        plan_values[arm] = plan
    pair_id = str(plan_values[ARM_NAMES[0]].get("pair_run_id") or RUN_ID)
    if any(str(plan_values[arm].get("pair_run_id") or pair_id) != pair_id for arm in ARM_NAMES):
        return dispatch, plan_values, "pair_run_id_mismatch"
    claimed = {dispatch.get(key) for key in ("run_id", "pair_run_id")
               if isinstance(dispatch.get(key), str)}
    if claimed and pair_id not in claimed:
        return dispatch, plan_values, "dispatch_pair_identity_mismatch"
    return dispatch, plan_values, None


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sync_once_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Score one explicitly registered local arm; never infer sibling paths."""
    if not isinstance(metadata, Mapping):
        raise ValueError("local dashboard metadata must be a mapping")
    sync = metadata.get("sync_config")
    if not isinstance(sync, Mapping) or sync.get("transport") != "local":
        return {"status": "not_synced", "sync_status": "not_synced", "reason": "not_local"}
    if sync.get("local_only") is not True:
        return {"status": "not_synced", "sync_status": "not_synced", "reason": "local_only_not_asserted"}
    from sync_rlm_l4_early_dashboard import (
        SyncError,
        _controller_status_details,
        atomic_json,
        read_json,
        score_unscored_checkpoints,
        valid_checkpoints,
    )

    run_id = sync.get("run_id") or metadata.get("run_id")
    arm = sync.get("arm") or metadata.get("arm")
    required = ("archive_root", "plan_path", "challenges_path", "solutions_path", "score_root")
    if not isinstance(run_id, str) or not run_id or arm not in ARM_NAMES:
        raise SyncError("local sync run_id and arm are required")
    if any(not isinstance(sync.get(key), str) or not sync.get(key) for key in required):
        raise SyncError("local sync declaration is incomplete")
    archive = _absolute(sync["archive_root"], label="archive_root")
    plan_path = _absolute(sync["plan_path"], label="plan_path")
    challenges_path = _absolute(sync["challenges_path"], label="challenges_path")
    solutions_path = _absolute(sync["solutions_path"], label="solutions_path")
    score_root = _absolute(sync["score_root"], label="score_root")
    _assert_score_root_outside_generation(score_root, archive, plan_path.parent)
    plan = read_json(plan_path)
    challenges = read_json(challenges_path)
    if not isinstance(plan, dict) or plan.get("run_id") != run_id:
        raise SyncError("local arm plan does not match declared run_id")
    dispatch = read_json(archive / "DISPATCH.json")
    if not isinstance(dispatch, dict):
        dispatch = read_json(archive / "DISPATCH_RECEIPT.json")
    if not isinstance(dispatch, dict):
        raise SyncError("local arm dispatch receipt is unavailable")
    dispatch_run_id = dispatch.get("run_id") or dispatch.get("arm_run_id")
    if dispatch_run_id != run_id:
        raise SyncError("local arm dispatch receipt does not match declared run_id")
    challenge_sha = plan.get("challenge_sha256") or EXPECTED_CHALLENGE_SHA256
    if challenge_sha != EXPECTED_CHALLENGE_SHA256 or _sha256_file(challenges_path) != EXPECTED_CHALLENGE_SHA256:
        raise SyncError("local arm challenge projection differs from frozen training15")
    panel = challenges if isinstance(challenges, dict) else {}
    expected_tasks = int(plan.get("task_count") or len(plan.get("task_ids") or panel))
    expected_queries = int(plan.get("query_count") or sum(
        len((panel.get(task_id) or {}).get("test") or []) for task_id in (plan.get("task_ids") or panel)))
    checkpoints = valid_checkpoints(
        archive / "early_checkpoints", run_id=run_id,
        challenge_sha256=challenge_sha, expected_tasks=expected_tasks,
        expected_queries=expected_queries,
    )
    receipts = score_unscored_checkpoints(
        checkpoints, solutions_path=solutions_path, output_root=score_root,
        run_id=run_id, expected_tasks=expected_tasks, expected_queries=expected_queries,
    )
    controller_status = _controller_status_details(archive)
    status = controller_status.get("status", "queued")
    final_score = None
    finalization_error = None
    if status == "complete":
        try:
            final_score = finalize_host_score(
                archive_root=archive,
                plan_path=plan_path,
                challenges_path=challenges_path,
                solutions_path=solutions_path,
                score_root=score_root,
                expected_run_id=run_id,
                arm=str(arm),
            )
        except FinalizationError as exc:
            # A terminal marker alone is not enough to promote a score.  Keep
            # the arm visible while explicitly distinguishing a terminal arm
            # whose final host score is still pending validation.
            status = "terminal_score_pending"
            finalization_error = str(exc)
    final_score_summary = None
    if isinstance(final_score, Mapping):
        final_score_summary = {
            "path": str(score_root / FINAL_SCORE_FILENAME),
            "score_status": final_score.get("score_status"),
            "finalization_sha256": final_score.get("finalization_sha256"),
            "final_checkpoint_id": final_score.get("final_checkpoint_id"),
            "top1_points": final_score.get("top1_points"),
            "top2_points": final_score.get("top2_points"),
        }
    health = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id, "pair_run_id": sync.get("pair_run_id"), "arm": arm,
        "status": status, "sync_status": "synced", "local_only": True,
        "controller_status": controller_status,
        "observed_unix": time.time(), "archive_root": str(archive),
        "plan_path": str(plan_path), "challenge_sha256": challenge_sha,
        "checkpoint_count": len(checkpoints), "score_count": len(receipts),
        "score_root": str(score_root), "solutions_uploaded": False,
        "remote_write_performed": False,
        "final_score": final_score_summary,
        "finalization_error": finalization_error,
        "shared_server_clock_path": sync.get("shared_server_clock_path"),
        "arm_clock_path": sync.get("arm_clock_path"),
    }
    health_path = sync.get("health_path")
    if isinstance(health_path, str) and health_path:
        health_file = _absolute(health_path, label="health_path")
        atomic_json(health_file, health)
    return health


def sync_once() -> dict[str, Any]:
    """Validate future local pair dispatch without making a local run live."""
    dispatch, plans, reason = dispatch_state()
    if reason:
        return {"schema_version": SCHEMA_VERSION, "run_id": RUN_ID,
                "status": "unavailable", "sync_status": "not_synced",
                "activated": False, "activation_reason": reason,
                "local_only": True, "dispatch": dispatch,
                "plans": {arm: bool(plans.get(arm)) for arm in ARM_NAMES}}
    return {"schema_version": SCHEMA_VERSION, "run_id": RUN_ID,
            "status": "dispatched", "sync_status": "dispatched",
            "activated": True, "local_only": True, "dispatch": dispatch,
            "plans": {arm: plans[arm].get("run_id") for arm in ARM_NAMES}}


if __name__ == "__main__":
    print(json.dumps(sync_once(), indent=2, sort_keys=True))
