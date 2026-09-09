#!/usr/bin/env python3
"""Pull and host-score one Qwen3.5-9B L4 early-answer pilot.

This is a bounded one-shot collector.  It only pulls the controller receipts,
label-free early queue/worker/checkpoint artifacts, and ``pilot/records.json``
from the declared Vast run.  It never writes to the remote host, copies the
remote scratch tree, or sends the workstation's training solutions anywhere.
Each immutable checkpoint is validated against the frozen challenge hash and
then passed to the existing host-only scorer.  Dashboard metadata stays
disabled unless an operator explicitly supplies ``--activate-metadata`` and
``--live-verified`` after checking the live run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))
RUN_ID = "opencode_rlm_qwen35_9b_training15_l4_20260908"
DEFAULT_REMOTE_HOST = "root@ssh1.vast.ai"
DEFAULT_REMOTE_PORT = 18892
DEFAULT_REMOTE_RUN_ROOT = f"/workspace/{RUN_ID}"
DEFAULT_ARCHIVE_ROOT = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
DEFAULT_SSH_KEY = "/home/jcole75/.ssh/vast_ai_ed25519"
DEFAULT_CONTROL_ROOT = ROOT / "eval_out" / RUN_ID
DEFAULT_PLAN = DEFAULT_CONTROL_ROOT / "bundle/PLAN.json"
DEFAULT_PREPARED_METADATA = DEFAULT_CONTROL_ROOT / "DASHBOARD_METADATA_PREPARED.json"
DEFAULT_CHALLENGES = DEFAULT_CONTROL_ROOT / "bundle/challenges.json"
DEFAULT_SOLUTIONS = ROOT / "data/arc-agi-2_training_solutions.json"

TOP_LEVEL_FILES = (
    "STARTED",
    "GLOBAL_STARTED_UNIX",
    "DISPATCH.json",
    "CONTROLLER_STATUS.json",
    "GENERATION_EXIT_CODE",
    "GENERATION_TERMINAL",
    "FINAL_STATUS.json",
    "TERMINAL",
    "COMPLETED",
)
INCLUDED_TREES = ("early_queue", "early_worker", "early_checkpoints")
RSYNC_EXCLUDES = (
    # Worker roots may be nested under early_worker/worker. Match the
    # temporary directory by basename at any depth, before broad includes.
    ".worker_tmp/",
    "/pilot/scratch/***",
    "/http_capture/***",
    "/workspace/***",
)


class SyncError(RuntimeError):
    """The local dashboard sync cannot make an evidence-safe claim."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise SyncError(f"required regular file is unavailable: {path}")
    return sha256_bytes(path.read_bytes())


def read_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        first = path.read_bytes()
        value = json.loads(first.decode("utf-8"))
        second = path.read_bytes()
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if first != second:
        return None
    return value


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path: Path, value: Any) -> None:
    """Publish health/metadata without exposing a half-written JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _json_bytes(value) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def build_rsync_command(
    *, remote_host: str = DEFAULT_REMOTE_HOST,
    remote_port: int = DEFAULT_REMOTE_PORT,
    ssh_key: str = DEFAULT_SSH_KEY,
    remote_run_root: str = DEFAULT_REMOTE_RUN_ROOT,
    archive_root: Path,
) -> list[str]:
    """Build a remote-to-local pull with an allowlist of durable paths."""
    if not remote_host or not remote_run_root.startswith("/"):
        raise ValueError("remote host and absolute remote run root are required")
    if isinstance(remote_port, bool) or not isinstance(remote_port, int) or not 1 <= remote_port <= 65535:
        raise ValueError("remote port is invalid")
    ssh = (
        f"ssh -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=12 "
        f"-o ServerAliveInterval=15 -o ServerAliveCountMax=2 -i {ssh_key} -p {remote_port}"
    )
    command = [
        "rsync", "-a", "--partial", "--protect-args", "--timeout=60",
    ]
    for pattern in RSYNC_EXCLUDES:
        command += ["--exclude", pattern]
    for name in TOP_LEVEL_FILES:
        command += ["--include", f"/{name}"]
    for tree in INCLUDED_TREES:
        command += ["--include", f"/{tree}/***"]
    # The controller's task-progress stream is durable evidence used by the
    # dashboard for interim completion.  Keep it while the pilot scratch
    # workspace remains excluded above.
    command += ["--include", "/pilot/", "--include", "/pilot/records.json"]
    # A final deny rule makes an accidental new remote directory invisible to
    # this collector.  The include rules above are the complete contract.
    command += ["--exclude", "*", "-e", ssh,
                f"{remote_host}:{remote_run_root.rstrip('/')}/", f"{Path(archive_root).absolute()}/"]
    return command


def run_rsync(command: list[str], *, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True,
                          timeout=timeout, check=False)


def _assert_local_tree(path: Path, *, label: str) -> Path:
    path = Path(path).absolute()
    if path.is_symlink():
        raise SyncError(f"{label} is a symlink: {path}")
    return path


def _checkpoint_artifact(directory: Path, name: str, expected_sha: str) -> Any:
    path = directory / f"{name}.json"
    if path.is_symlink() or not path.is_file():
        raise SyncError(f"checkpoint {directory.name} is missing {name}.json")
    data = path.read_bytes()
    if sha256_bytes(data) != expected_sha:
        raise SyncError(f"checkpoint {directory.name} has a bad {name} hash")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise SyncError(f"checkpoint {directory.name} has invalid {name}.json") from exc


def valid_checkpoints(
    checkpoint_root: Path, *, run_id: str, challenge_sha256: str,
    expected_tasks: int, expected_queries: int,
) -> list[dict[str, Any]]:
    """Return only complete, hash-bound publisher snapshots."""
    root = _assert_local_tree(checkpoint_root, label="checkpoint root")
    snapshots_root = root / "snapshots"
    if not snapshots_root.is_dir() or snapshots_root.is_symlink():
        return []
    result = []
    for directory in sorted(snapshots_root.iterdir()):
        if not directory.is_dir() or directory.is_symlink():
            continue
        complete_path = directory / "COMPLETE.json"
        complete = read_json(complete_path)
        if not isinstance(complete, dict):
            continue
        if (complete.get("schema_version") != "opencode-early-submission-complete-v1"
                or complete.get("status") != "complete"
                or complete.get("snapshot_id") != directory.name):
            raise SyncError(f"invalid checkpoint completion marker: {directory}")
        submission = _checkpoint_artifact(directory, "submission", complete.get("submission_sha256"))
        manifest = _checkpoint_artifact(directory, "manifest", complete.get("manifest_sha256"))
        receipt = _checkpoint_artifact(directory, "receipt", complete.get("receipt_sha256"))
        if (manifest.get("run_id") != run_id or receipt.get("run_id") != run_id
                or manifest.get("challenge_sha256") != challenge_sha256
                or manifest.get("selection_uses_query_labels") is not False
                or manifest.get("expected_tasks") != expected_tasks
                or manifest.get("expected_queries") != expected_queries
                or receipt.get("snapshot_id") != directory.name):
            raise SyncError(f"checkpoint provenance differs from frozen pilot: {directory}")
        if not isinstance(submission, dict):
            raise SyncError(f"checkpoint submission is not an object: {directory}")
        result.append({"directory": directory, "complete": complete,
                       "submission": submission, "manifest": manifest,
                       "receipt": receipt})
    return result


def validate_local_run(
    archive_root: Path, *, plan_path: Path, challenges_path: Path,
    expected_run_id: str | None = None,
) -> dict[str, Any]:
    """Validate local run identity and label-safe checkpoint provenance."""
    archive = _assert_local_tree(archive_root, label="archive root")
    plan = read_json(plan_path)
    if not isinstance(plan, dict):
        raise SyncError(f"pilot plan is unavailable: {plan_path}")
    run_id = plan.get("run_id")
    panel = plan.get("panel") if isinstance(plan.get("panel"), dict) else {}
    challenge_sha256 = plan.get("challenge_sha256") or panel.get("challenge_sha256")
    expected = expected_run_id or RUN_ID
    if run_id != expected or not isinstance(challenge_sha256, str):
        raise SyncError(f"pilot plan does not match registered run {expected}")
    challenge = _assert_local_tree(challenges_path, label="challenge projection")
    if sha256_file(challenge) != challenge_sha256:
        raise SyncError("local challenge projection hash differs from frozen plan")
    expected_tasks = int(plan.get("task_count") or panel.get("tasks") or 0)
    expected_queries = int(plan.get("query_count") or panel.get("queries") or 0)
    if expected_tasks <= 0 or expected_queries <= 0:
        raise SyncError("frozen plan has no task/query denominator")

    identity_files = [archive / "DISPATCH.json", archive / "FINAL_STATUS.json",
                      archive / "early_queue" / "QUEUE_SCHEMA.json"]
    identity_observations = []
    for path in identity_files:
        value = read_json(path)
        if not isinstance(value, dict):
            continue
        if value.get("run_id") is not None and value.get("run_id") != run_id:
            raise SyncError(f"run identity differs in {path.name}")
        identity_observations.append(path.name)
    checkpoints = valid_checkpoints(
        archive / "early_checkpoints", run_id=run_id,
        challenge_sha256=challenge_sha256, expected_tasks=expected_tasks,
        expected_queries=expected_queries,
    )
    return {
        "run_id": run_id, "challenge_sha256": challenge_sha256,
        "expected_tasks": expected_tasks, "expected_queries": expected_queries,
        "identity_files_observed": identity_observations,
        "checkpoints": checkpoints,
    }


def score_unscored_checkpoints(
    checkpoints: list[dict[str, Any]], *, solutions_path: Path,
    output_root: Path, run_id: str, expected_tasks: int,
    expected_queries: int,
) -> list[dict[str, Any]]:
    """Score every valid checkpoint idempotently with the existing scorer."""
    solutions = _assert_local_tree(solutions_path, label="training solutions")
    output = _assert_local_tree(output_root, label="host score root")
    output.mkdir(parents=True, exist_ok=True)
    from scripts.score_opencode_early_submission import score_checkpoint

    receipts = []
    for checkpoint in checkpoints:
        result = score_checkpoint(
            checkpoint_dir=checkpoint["directory"],
            solutions_path=solutions,
            output_root=output,
        )
        if (result.get("schema_version") != "opencode-early-submission-score-v1"
                or result.get("run_id") != run_id
                or result.get("expected_tasks") != expected_tasks
                or result.get("expected_queries") != expected_queries
                or result.get("external_competition_score") is not False
                or result.get("model_feedback_sent") is not False
                or result.get("selection_changed_by_scoring") is not False
                or result.get("score_status") != "interim_prediction_checkpoint"):
            raise SyncError(f"host score receipt failed its label-safe contract: {checkpoint['directory']}")
        receipts.append(result)
    return receipts


def score_receipt_path(output_root: Path, receipt: dict[str, Any]) -> Path:
    """Find the immutable scorer file bound to one returned receipt.

    The scorer names files from a hash of its canonical binding, which is
    intentionally different from the prediction checkpoint id.  Resolve the
    path from the binding and verify the on-disk JSON before exposing it to the
    dashboard health record.
    """
    output_root = Path(output_root).absolute()
    binding = receipt.get("binding") if isinstance(receipt, dict) else None
    if not isinstance(binding, dict):
        raise SyncError("host score receipt has no binding")
    expected = output_root / f"{sha256_bytes(_json_bytes(binding))}.json"
    candidates = [expected]
    if not expected.is_file():
        candidates = sorted(output_root.glob("*.json"))
    for path in candidates:
        if path.is_symlink() or not path.is_file():
            continue
        stored = read_json(path)
        if isinstance(stored, dict) and stored.get("binding") == binding:
            return path
    raise SyncError(f"host score receipt file is missing for binding {binding.get('checkpoint_id')}")


def _controller_status_details(archive: Path, *, now: float | None = None) -> dict[str, Any]:
    """Project controller state without treating a stale heartbeat as live.

    The remote controller rewrites ``CONTROLLER_STATUS.json`` while the
    generator is active.  A copied status file older than 90 seconds is
    therefore explicitly unknown, even if it still says ``running``.  Final
    status remains authoritative when present.
    """
    now = time.time() if now is None else float(now)
    final = read_json(archive / "FINAL_STATUS.json")
    if isinstance(final, dict) and final.get("status"):
        return {"status": str(final["status"]), "source": "FINAL_STATUS.json",
                "stale": False}
    controller = read_json(archive / "CONTROLLER_STATUS.json")
    if isinstance(controller, dict) and controller.get("status"):
        observed = controller.get("observed_unix")
        try:
            age = max(0.0, now - float(observed))
        except (TypeError, ValueError):
            age = None
        pids = controller.get("pids")
        exit_codes = controller.get("exit_codes")
        has_process_evidence = isinstance(pids, dict) and isinstance(exit_codes, dict)
        if age is None or age > 90.0 or not has_process_evidence:
            return {
                "status": "unknown_stale", "source": "CONTROLLER_STATUS.json",
                "stale": True, "observed_unix": observed, "age_seconds": age,
                "pids": pids, "exit_codes": exit_codes,
            }
        return {
            "status": str(controller["status"]), "source": "CONTROLLER_STATUS.json",
            "stale": False, "observed_unix": observed, "age_seconds": age,
            "pids": pids, "exit_codes": exit_codes,
        }
    if (archive / "GENERATION_TERMINAL").is_file() or (archive / "TERMINAL").is_file():
        return {"status": "unknown_terminal", "source": "terminal marker", "stale": False}
    if (archive / "STARTED").is_file():
        return {"status": "unknown", "source": "STARTED marker", "stale": True}
    return {"status": "synced", "source": "archive", "stale": False}


def _controller_status(archive: Path, *, now: float | None = None) -> str:
    """Compatibility wrapper returning the conservative status label."""
    return str(_controller_status_details(archive, now=now).get("status", "unknown"))


def _failure_health(*, run_id: str, archive: Path, error: str, observed_unix: float) -> dict[str, Any]:
    return {
        "schema_version": "opencode-rlm-l4-early-dashboard-sync-v1",
        "run_id": run_id,
        "status": "error",
        "observed_unix": observed_unix,
        "archive_root": str(archive),
        "error": error[:2000],
        "remote_write_performed": False,
        "solutions_uploaded": False,
    }


def _activate_metadata(
    *, metadata_input: Path, metadata_output: Path, archive_root: Path,
    score_root: Path, health_path: Path, health: dict[str, Any],
    live_verified: bool, expected_run_id: str,
) -> None:
    if not live_verified:
        raise SyncError("metadata activation requires the separate --live-verified assertion")
    if health.get("status") not in {"running", "complete", "synced"}:
        raise SyncError("metadata activation is blocked by an unhealthy sync")
    metadata = read_json(metadata_input)
    if not isinstance(metadata, dict) or metadata.get("run_id") != expected_run_id:
        raise SyncError("prepared dashboard metadata is missing or bound to another run")
    metadata.update({
        "enabled": True,
        "status": health.get("status"),
        "progress_root": str(archive_root / "early_queue"),
        "consumer_root": str(archive_root / "early_worker"),
        "worker_root": str(archive_root / "early_worker" / "worker"),
        "checkpoint_root": str(archive_root / "early_checkpoints"),
        "records_path": str(archive_root / "pilot" / "records.json"),
        "task_completion_path": str(archive_root / "FINAL_STATUS.json"),
        "host_score_root": str(score_root),
        "host_score_receipt_path": None,
        "sync_health_path": str(health_path),
        "remote_write_performed": False,
        "solutions_uploaded": False,
    })
    atomic_json(metadata_output, metadata)


def sync_once(
    *, remote_host: str = DEFAULT_REMOTE_HOST,
    remote_port: int = DEFAULT_REMOTE_PORT,
    ssh_key: str = DEFAULT_SSH_KEY,
    remote_run_root: str = DEFAULT_REMOTE_RUN_ROOT,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
    plan_path: Path = DEFAULT_PLAN,
    challenges_path: Path = DEFAULT_CHALLENGES,
    solutions_path: Path = DEFAULT_SOLUTIONS,
    score_root: Path | None = None,
    run_id: str | None = None,
    prepared_metadata: Path | None = None,
    metadata_output: Path | None = None,
    live_verified: bool = False,
    activate_metadata: bool = False,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Pull once, validate, score, and optionally activate metadata."""
    registered_run_id = run_id or RUN_ID
    if not isinstance(registered_run_id, str) or not registered_run_id:
        raise SyncError("a non-empty registered run_id is required")
    archive = Path(archive_root).absolute()
    archive.mkdir(parents=True, exist_ok=True)
    score = Path(score_root or archive / "host_scores").absolute()
    health_path = archive / "SYNC_HEALTH.json"
    started = time.time()
    command = build_rsync_command(
        remote_host=remote_host, remote_port=remote_port, ssh_key=ssh_key,
        remote_run_root=remote_run_root, archive_root=archive,
    )
    try:
        result = (runner(command) if runner is not None else run_rsync(command))
        if result.returncode != 0:
            stderr = (result.stderr or result.stdout or "rsync failed").strip()
            health = _failure_health(run_id=registered_run_id, archive=archive,
                                     error=f"rsync exit {result.returncode}: {stderr}",
                                     observed_unix=time.time())
            atomic_json(health_path, health)
            return health
        validation = validate_local_run(
            archive, plan_path=Path(plan_path), challenges_path=Path(challenges_path),
            expected_run_id=registered_run_id,
        )
        receipts = score_unscored_checkpoints(
            validation["checkpoints"], solutions_path=Path(solutions_path),
            output_root=score, run_id=validation["run_id"],
            expected_tasks=validation["expected_tasks"],
            expected_queries=validation["expected_queries"],
        )
        status_details = _controller_status_details(archive)
        status = status_details["status"]
        health = {
            "schema_version": "opencode-rlm-l4-early-dashboard-sync-v1",
            "run_id": validation["run_id"], "status": status,
            "observed_unix": time.time(), "sync_started_unix": started,
            "archive_root": str(archive), "remote_host": remote_host,
            "remote_run_root": remote_run_root,
            "controller_status": status_details,
            "challenge_sha256": validation["challenge_sha256"],
            "expected_tasks": validation["expected_tasks"],
            "expected_queries": validation["expected_queries"],
            "identity_files_observed": validation["identity_files_observed"],
            "checkpoint_count": len(validation["checkpoints"]),
            "score_count": len(receipts),
            "score_receipts": [
                {"checkpoint_id": item["binding"]["checkpoint_id"],
                 "receipt_path": str(score_receipt_path(score, item)),
                 "top1_points": item.get("top1_points"),
                 "top2_points": item.get("top2_points"),
                 "startup_inclusive_seconds": item.get("startup_inclusive_seconds")}
                for item in receipts
            ],
            "solutions_local_only": True,
            "solutions_uploaded": False,
            "remote_write_performed": False,
            "metadata_activated": False,
        }
        atomic_json(health_path, health)
        if activate_metadata:
            if prepared_metadata is None or metadata_output is None:
                raise SyncError("metadata activation requires prepared and output paths")
            _activate_metadata(
                metadata_input=Path(prepared_metadata), metadata_output=Path(metadata_output),
                archive_root=archive, score_root=score, health_path=health_path,
                health=health, live_verified=live_verified,
                expected_run_id=registered_run_id,
            )
            health["metadata_activated"] = True
            atomic_json(health_path, health)
        elif live_verified:
            raise SyncError("--live-verified requires --activate-metadata")
        return health
    except Exception as exc:
        health = _failure_health(run_id=registered_run_id, archive=archive,
                                 error=f"{type(exc).__name__}: {exc}",
                                 observed_unix=time.time())
        atomic_json(health_path, health)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    parser.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    parser.add_argument("--remote-run-root", default=DEFAULT_REMOTE_RUN_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--host-score-root", type=Path, default=None)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--prepared-metadata", type=Path, default=DEFAULT_PREPARED_METADATA)
    parser.add_argument("--activate-metadata", type=Path, default=None)
    parser.add_argument("--live-verified", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"command": build_rsync_command(
            remote_host=args.remote_host, remote_port=args.remote_port,
            ssh_key=args.ssh_key, remote_run_root=args.remote_run_root,
            archive_root=args.archive_root)}, indent=2))
        return 0
    try:
        health = sync_once(
            remote_host=args.remote_host, remote_port=args.remote_port,
            ssh_key=args.ssh_key, remote_run_root=args.remote_run_root,
            archive_root=args.archive_root, plan_path=args.plan,
            challenges_path=args.challenges, solutions_path=args.solutions,
            score_root=args.host_score_root,
            run_id=args.run_id,
            prepared_metadata=args.prepared_metadata,
            metadata_output=args.activate_metadata,
            live_verified=args.live_verified,
            activate_metadata=args.activate_metadata is not None,
        )
    except (OSError, SyncError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 2
    print(json.dumps(health, indent=2, sort_keys=True))
    return 0 if health.get("status") != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
