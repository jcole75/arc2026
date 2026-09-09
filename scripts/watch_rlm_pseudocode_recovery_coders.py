#!/usr/bin/env python3
"""Read-only host observer for the queued recovery and its early predictions.

The recovery observer and the early-prediction scorer are deliberately coupled
only by this host process.  The scorer reads completed immutable snapshots
from the separately captured coder arms, uses the host-only public solutions,
and writes receipts beside (rather than inside) the prediction tree.  Nothing
in this module is imported by the remote producer and no score is sent back to
candidate capture, selection, scheduling, or generation.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


try:
    from scripts import observe_opencode_rlm_pseudocode_recovery_coders_random15 as observer
    from scripts.score_opencode_early_submission import score_checkpoint
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import observe_opencode_rlm_pseudocode_recovery_coders_random15 as observer
    from score_opencode_early_submission import score_checkpoint


RUN_ID = "opencode_rlm_pseudocode_recovery_coders_random15_20260909"
CAPTURE_ROOT = Path("/media/jcole75/8T/arc2026-runs/opencode_recovery_live_candidate_capture_20260909")
EXECUTION_ID = "driver_start_v3"
STAGES = ("coder27", "coder9")
ORIGINAL_DENOMINATOR_TASKS = 15
CURVE_SCHEMA = "opencode-recovery-early-host-score-curve-v1"
CAPTURE_WATCH_STAGE = "coder9"
CAPTURE_WATCH_LAUNCH = "CODER9_WATCH_LAUNCH.json"
CAPTURE_WATCH_STATUS = "WATCH_STATUS.json"
CAPTURE_WATCH_SCRIPT = "watch_recovered_coder_candidates_20260909.py"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Replace a mutable dashboard projection atomically on the same mount."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_DIRECTORY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def _snapshot_root(stage_root: Path, execution_id: str = EXECUTION_ID) -> Path:
    return stage_root / "executions" / execution_id / "predictions" / "snapshots"


def _score_root(stage_root: Path, execution_id: str = EXECUTION_ID) -> Path:
    return stage_root / "executions" / execution_id / "host_scores"


def _curve_path(stage_root: Path, execution_id: str = EXECUTION_ID) -> Path:
    return stage_root / "executions" / execution_id / "HOST_SCORE_CURVE.json"


def _completed_snapshots(snapshot_root: Path) -> list[Path]:
    """Return only directories with a publisher completion marker.

    The capture publisher writes ``COMPLETE.json`` last.  Ignoring every other
    directory avoids scoring a half-written submission and preserves the
    immutable checkpoint contract.
    """
    if not snapshot_root.is_dir():
        return []
    return sorted(
        (candidate for candidate in snapshot_root.iterdir()
         if candidate.is_dir() and (candidate / "COMPLETE.json").is_file()),
        key=lambda candidate: candidate.name,
    )


def _error_record(snapshot_id: str | None, exc: BaseException) -> dict[str, Any]:
    # Keep errors useful to the dashboard without copying candidate source or
    # grid contents into the mutable projection.
    return {
        "status": "unavailable",
        "snapshot_id": snapshot_id,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _curve_row(score: Mapping[str, Any]) -> dict[str, Any]:
    """Project the scorer receipt into the dashboard-safe curve schema."""
    binding = score.get("binding")
    if not isinstance(binding, Mapping) or not binding.get("checkpoint_id"):
        raise ValueError("score receipt has no checkpoint binding")
    expected_tasks = score.get("expected_tasks")
    if expected_tasks != ORIGINAL_DENOMINATOR_TASKS:
        raise ValueError(
            f"score denominator {expected_tasks!r} does not match original "
            f"{ORIGINAL_DENOMINATOR_TASKS}-task panel"
        )
    row = {
        "snapshot_id": binding["checkpoint_id"],
        "startup_inclusive_seconds": score.get("startup_inclusive_seconds"),
        "available_queries": score.get("available_queries"),
        "top1_points": score.get("top1_points"),
        "top2_points": score.get("top2_points"),
        "official_equivalent_top1": score.get("official_equivalent_top1"),
        "official_equivalent_top2": score.get("official_equivalent_top2"),
        "submission_durable_unix": score.get("submission_durable_unix"),
        "score_status": "scored",
    }
    required = ("startup_inclusive_seconds", "available_queries", "top1_points",
                "top2_points", "submission_durable_unix")
    if any(row[key] is None for key in required):
        raise ValueError("score receipt is missing a curve metric")
    return row


def score_early_stage(
    stage: str,
    *,
    capture_root: Path = CAPTURE_ROOT,
    solutions_path: Path = observer.DEFAULT_SOLUTIONS,
    execution_id: str = EXECUTION_ID,
    score_fn: Callable[..., Mapping[str, Any]] | None = None,
    generated_unix: float | None = None,
) -> dict[str, Any]:
    """Score completed snapshots for one arm and publish its host curve.

    An exception for one checkpoint is retained as an ``unavailable`` error;
    it cannot become a fabricated zero and cannot prevent later checkpoints or
    the canonical recovery observer from running.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown recovery capture stage: {stage}")
    stage_root = Path(capture_root) / stage
    snapshot_root = _snapshot_root(stage_root, execution_id)
    score_root = _score_root(stage_root, execution_id)
    prediction_root = snapshot_root.parent
    resolved_score_root = score_root.resolve()
    if resolved_score_root == prediction_root.resolve() or prediction_root.resolve() in resolved_score_root.parents:
        raise ValueError("host score receipts must be outside immutable prediction checkpoints")
    score_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    scorer = score_checkpoint if score_fn is None else score_fn
    for checkpoint in _completed_snapshots(snapshot_root):
        marker = _read_json(checkpoint / "COMPLETE.json")
        snapshot_id = marker.get("snapshot_id") if isinstance(marker, Mapping) else checkpoint.name
        try:
            if snapshot_id != checkpoint.name:
                raise ValueError("completion marker snapshot identity mismatch")
            score = scorer(
                checkpoint_dir=checkpoint,
                solutions_path=Path(solutions_path),
                output_root=score_root,
            )
            rows.append(_curve_row(score))
        except Exception as exc:  # scoring must be isolated from observation
            errors.append(_error_record(str(snapshot_id) if snapshot_id else checkpoint.name, exc))

    rows.sort(key=lambda row: (
        float(row["startup_inclusive_seconds"]),
        float(row["submission_durable_unix"]),
        str(row["snapshot_id"]),
    ))
    if rows:
        latest = max(rows, key=lambda row: (float(row["submission_durable_unix"]), str(row["snapshot_id"])))
        status = "partial" if errors else "ok"
        latest_id = latest["snapshot_id"]
    else:
        status = "unavailable"
        latest_id = None

    generated = time.time() if generated_unix is None else float(generated_unix)
    curve: dict[str, Any] = {
        "schema_version": CURVE_SCHEMA,
        "run_id": RUN_ID,
        "stage": stage,
        "execution_id": execution_id,
        "generated_unix": generated,
        "generated_utc": datetime.fromtimestamp(generated, timezone.utc).isoformat(),
        "status": status,
        "denominator_tasks": ORIGINAL_DENOMINATOR_TASKS,
        "selection_or_scheduling_feedback": False,
        "teacher_charge_separate": True,
        "curve": rows,
        "latest_scored_snapshot_id": latest_id,
        "errors": errors,
    }
    _atomic_json(_curve_path(stage_root, execution_id), curve)
    return curve


def score_early_predictions(
    *,
    capture_root: Path = CAPTURE_ROOT,
    solutions_path: Path = observer.DEFAULT_SOLUTIONS,
    execution_id: str = EXECUTION_ID,
    generated_unix: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Publish both arm curves while isolating failures per arm."""
    generated = time.time() if generated_unix is None else float(generated_unix)
    result: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        try:
            result[stage] = score_early_stage(
                stage, capture_root=capture_root, solutions_path=solutions_path,
                execution_id=execution_id, generated_unix=generated,
            )
        except Exception as exc:
            # Keep a dashboard file even when a path/solutions failure occurs;
            # callers can continue the canonical observer loop.
            stage_root = Path(capture_root) / stage
            curve = {
                "schema_version": CURVE_SCHEMA,
                "run_id": RUN_ID,
                "stage": stage,
                "execution_id": execution_id,
                "generated_unix": generated,
                "generated_utc": datetime.fromtimestamp(generated, timezone.utc).isoformat(),
                "status": "unavailable",
                "denominator_tasks": ORIGINAL_DENOMINATOR_TASKS,
                "selection_or_scheduling_feedback": False,
                "teacher_charge_separate": True,
                "curve": [],
                "latest_scored_snapshot_id": None,
                "errors": [_error_record(None, exc)],
            }
            try:
                _atomic_json(_curve_path(stage_root, execution_id), curve)
            except Exception as publish_exc:
                curve["errors"].append(_error_record(None, publish_exc))
            result[stage] = curve
    return result


def _read_proc_cmdline(pid: int, *, proc_root: Path = Path("/proc")) -> list[str]:
    raw = (proc_root / str(pid) / "cmdline").read_bytes()
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]


def _registered_capture_watcher_alive(
    *,
    capture_root: Path = CAPTURE_ROOT,
    execution_id: str = EXECUTION_ID,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Require a registered, exact coder9 watcher before delaying exit.

    A terminal parent observation can race the watcher's final 45-second scan.
    Waiting is safe only when the host launch receipt names a live process and
    its command line exactly matches that receipt.  An absent/stale/mismatched
    registration is treated as no watcher so the canonical observer still
    exits after its final score pass.
    """
    launch = _read_json(Path(capture_root) / CAPTURE_WATCH_LAUNCH)
    if not isinstance(launch, Mapping):
        return False
    try:
        pid = int(launch.get("pid"))
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    command = launch.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
        return False
    # A launch record for another script/stage/execution must never prolong
    # this observer.  The process comparison below then prevents PID reuse.
    if (len(command) < 3 or Path(command[2]).name != CAPTURE_WATCH_SCRIPT
            or "--stage" not in command or "--execution-id" not in command):
        return False
    try:
        stage_index = command.index("--stage")
        execution_index = command.index("--execution-id")
        if (command[stage_index + 1] != CAPTURE_WATCH_STAGE
                or command[execution_index + 1] != execution_id):
            return False
    except (IndexError, ValueError):
        return False
    try:
        actual = _read_proc_cmdline(pid, proc_root=proc_root)
    except (OSError, UnicodeDecodeError):
        return False
    if actual != command:
        return False
    status = _read_json(Path(capture_root) / CAPTURE_WATCH_STAGE / CAPTURE_WATCH_STATUS)
    return not (
        isinstance(status, Mapping)
        and status.get("execution_id") == execution_id
        and status.get("state") == "complete"
    )


def _canonical_terminal(archive: Path) -> bool:
    status = _read_json(Path(archive) / "LIVE_STATUS.json")
    return isinstance(status, Mapping) and status.get("status") in {
        "complete_recovery_cohort", "terminal_incomplete",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    default_archive = Path(f"/media/jcole75/8T/arc2026-runs/{RUN_ID}")
    parser.add_argument("--archive-root", type=Path, default=default_archive)
    parser.add_argument("--capture-root", type=Path, default=CAPTURE_ROOT)
    parser.add_argument("--control-root", type=Path, default=None)
    parser.add_argument("--solutions", type=Path, default=observer.DEFAULT_SOLUTIONS)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true", help="perform one observation/scoring pass")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    archive = args.archive_root
    control = args.control_root or archive / "host_observer"
    while True:
        try:
            result = observer.sync_once(
                remote_host="ubuntu@192.222.56.189", remote_port=22,
                ssh_key="/home/jcole75/.ssh/tpu_key",
                remote_run_root="/lambda/nfs/east-3/arc2026-drm/runs/" + archive.name,
                archive_root=archive, control_root=control,
                plan_path=archive / "bundle/PLAN.json",
                solutions_path=args.solutions,
            )
            print(json.dumps(result), flush=True)
        except Exception as exc:
            # Keep the prior timestamp visibly stale on observation errors.
            # Never restart or terminate remote work from this observer.
            print(json.dumps({"status": "observation_failed", "time": time.time(),
                              "error": str(exc)}), flush=True)
        try:
            early = score_early_predictions(
                capture_root=args.capture_root, solutions_path=args.solutions,
            )
            print(json.dumps({"status": "early_score_projection",
                              "stages": {stage: value.get("status") for stage, value in early.items()},
                              "generated_unix": time.time()}), flush=True)
        except Exception as exc:  # defensive: scoring cannot stop observation
            print(json.dumps({"status": "early_score_projection_failed", "time": time.time(),
                              "error": str(exc)}), flush=True)
        if args.once:
            return 0
        if _canonical_terminal(archive):
            if _registered_capture_watcher_alive(capture_root=args.capture_root):
                time.sleep(max(0.1, args.poll_seconds))
                continue
            # Completion may have landed between this iteration's scoring
            # pass and the watcher check. Read the now-final snapshots again
            # after observing completion, before exiting.
            score_early_predictions(capture_root=args.capture_root, solutions_path=args.solutions)
            return 0
        time.sleep(max(0.1, args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
