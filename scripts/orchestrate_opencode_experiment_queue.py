#!/usr/bin/env python3
"""Keep a model endpoint full while preserving task/experiment provenance.

The orchestrator launches the existing fallback runner once per whole ARC task.
Each child is isolated in its own output directory and always receives
``--concurrency 1``.  A single supervisor therefore owns the global admission
limit, so tasks from the next queued experiment can backfill completed slots
without oversubscribing the model server.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any


FORMAT_VERSION = 1
MANAGED_FLAGS = {
    "--allowed-task-ids",
    "--concurrency",
    "--output",
    "--records-output",
    "--scratch-root",
}
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _validate_argv(argv: Any, *, experiment: str) -> list[str]:
    if not isinstance(argv, list) or not argv or not all(isinstance(item, str) and item for item in argv):
        raise ValueError(f"experiment {experiment!r} argv must be non-empty strings")
    conflicts = sorted({item.split("=", 1)[0] for item in argv if item.split("=", 1)[0] in MANAGED_FLAGS})
    if conflicts:
        raise ValueError(f"experiment {experiment!r} argv contains orchestrator-managed flags: " + ", ".join(conflicts))
    return list(argv)


def _option_value(argv: list[str], option: str) -> str | None:
    for index, item in enumerate(argv):
        if item == option and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith(f"{option}="):
            return item.split("=", 1)[1]
    return None


def _query_counts(argv: list[str], task_ids: list[str]) -> dict[str, int]:
    raw_path = _option_value(argv, "--challenges")
    if raw_path is None:
        return dict.fromkeys(task_ids, 1)
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"challenge file does not exist: {path}")
    challenges = _load_json(path)
    if not isinstance(challenges, dict):
        raise ValueError(f"challenge file is not an object: {path}")
    counts: dict[str, int] = {}
    for task_id in task_ids:
        task = challenges.get(task_id)
        tests = task.get("test") if isinstance(task, dict) else None
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"task {task_id!r} is absent or has no tests in {path}")
        counts[task_id] = len(tests)
    return counts


def load_plan(path: Path) -> dict[str, Any]:
    plan = _load_json(path)
    if not isinstance(plan, dict) or plan.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"plan format_version must be {FORMAT_VERSION}")
    target = plan.get("target_concurrency")
    if not isinstance(target, int) or target < 1:
        raise ValueError("target_concurrency must be a positive integer")
    experiments = plan.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("experiments must be a non-empty list")

    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    job_keys: set[tuple[str, str]] = set()
    for raw in experiments:
        if not isinstance(raw, dict):
            raise ValueError("each experiment must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or name in names:
            raise ValueError("experiment names must be safe, non-empty, and unique")
        names.add(name)
        tasks = raw.get("task_ids")
        if (
            not isinstance(tasks, list)
            or not tasks
            or not all(isinstance(item, str) and SAFE_NAME.fullmatch(item) for item in tasks)
        ):
            raise ValueError(f"experiment {name!r} task_ids must be safe names")
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"experiment {name!r} contains duplicate task_ids")
        argv = _validate_argv(raw.get("argv"), experiment=name)
        for task_id in tasks:
            key = (name, task_id)
            if key in job_keys:
                raise ValueError(f"duplicate queued job {name}/{task_id}")
            job_keys.add(key)
        normalized.append({"name": name, "task_ids": tasks, "argv": argv})

    return {
        "format_version": FORMAT_VERSION,
        "target_concurrency": target,
        "experiments": normalized,
    }


def build_jobs(plan: dict[str, Any], output_root: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    ordinal = 0
    for experiment in plan["experiments"]:
        settings_sha = _canonical_sha(experiment["argv"])
        query_counts = _query_counts(experiment["argv"], experiment["task_ids"])
        for task_id in experiment["task_ids"]:
            job_dir = output_root / experiment["name"] / task_id
            command = [
                *experiment["argv"],
                "--allowed-task-ids",
                task_id,
                "--concurrency",
                "1",
                "--output",
                str(job_dir / "submission.json"),
                "--records-output",
                str(job_dir / "records.json"),
                "--scratch-root",
                str(job_dir / "scratch"),
            ]
            jobs.append(
                {
                    "key": f"{experiment['name']}/{task_id}",
                    "experiment": experiment["name"],
                    "task_id": task_id,
                    "ordinal": ordinal,
                    "expected_query_count": query_counts[task_id],
                    "job_dir": str(job_dir),
                    "settings_sha256": settings_sha,
                    "command_sha256": _canonical_sha(command),
                    "command": command,
                }
            )
            ordinal += 1
    return jobs


def _records_finished(job: dict[str, Any]) -> bool:
    path = Path(job["job_dir"]) / "records.json"
    manifest_path = Path(job["job_dir"]) / "job.manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        return False
    try:
        payload = _load_json(path)
        manifest = _load_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict) or manifest.get("command_sha256") != job.get("command_sha256"):
        return False
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    return isinstance(metadata, dict) and isinstance(metadata.get("finished_unix"), (int, float))


def _pid_matches(pid: int, command_sha256: str) -> bool:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    argv = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
    return bool(argv) and _canonical_sha(argv) == command_sha256


@dataclass
class ActiveChild:
    job: dict[str, Any]
    pid: int
    process: subprocess.Popen[bytes] | None
    started_unix: float


def _initial_state(plan: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    now = time.time()
    return {
        "format_version": FORMAT_VERSION,
        "plan_sha256": _canonical_sha(plan),
        "target_concurrency": plan["target_concurrency"],
        "started_unix": now,
        "updated_unix": now,
        "peak_active": 0,
        "launch_events": [],
        "jobs": {
            job["key"]: {
                "experiment": job["experiment"],
                "task_id": job["task_id"],
                "ordinal": job["ordinal"],
                "settings_sha256": job["settings_sha256"],
                "command_sha256": job["command_sha256"],
                "status": "pending",
                "attempts": 0,
            }
            for job in jobs
        },
    }


def _load_state(path: Path, plan: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    expected_sha = _canonical_sha(plan)
    if not path.is_file():
        return _initial_state(plan, jobs)
    state = _load_json(path)
    if not isinstance(state, dict) or state.get("plan_sha256") != expected_sha:
        raise ValueError("state plan hash mismatch; refusing to mix experiment queues")
    expected_keys = {job["key"] for job in jobs}
    if set((state.get("jobs") or {}).keys()) != expected_keys:
        raise ValueError("state job set mismatch; refusing unsafe resume")
    jobs_by_key = {job["key"]: job for job in jobs}
    for key, row in state["jobs"].items():
        if row.get("command_sha256") != jobs_by_key[key]["command_sha256"]:
            raise ValueError("state job command hash mismatch; refusing changed output root or argv")
    return state


def _write_state(path: Path, state: dict[str, Any], active: dict[str, ActiveChild]) -> None:
    state["updated_unix"] = time.time()
    state["active_count"] = len(active)
    state["completed_count"] = sum(row.get("status") == "complete" for row in state["jobs"].values())
    state["failed_count"] = sum(row.get("status") == "failed" for row in state["jobs"].values())
    _atomic_json(path, state)


def _publish_arm_aggregates(
    *,
    plan: dict[str, Any],
    jobs: list[dict[str, Any]],
    state: dict[str, Any],
    output_root: Path,
) -> None:
    plan_sha = _canonical_sha(plan)
    for experiment in plan["experiments"]:
        arm_jobs = [job for job in jobs if job["experiment"] == experiment["name"]]
        records: list[dict[str, Any]] = []
        child_metadata: dict[str, Any] = {}
        completed_keys: list[str] = []
        for job in arm_jobs:
            if not _records_finished(job):
                continue
            payload = _load_json(Path(job["job_dir"]) / "records.json")
            rows = payload.get("records") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                continue
            if not child_metadata and isinstance(payload.get("metadata"), dict):
                child_metadata = dict(payload["metadata"])
            records.extend(row for row in rows if isinstance(row, dict))
            completed_keys.append(job["key"])
        records.sort(
            key=lambda row: (
                str(row.get("task_id")),
                int(row.get("test_index", -1)),
            )
        )
        arm_state = [state["jobs"][job["key"]] for job in arm_jobs]
        starts = [float(row["started_unix"]) for row in arm_state if isinstance(row.get("started_unix"), (int, float))]
        terminal = all(row.get("status") in {"complete", "failed"} for row in arm_state)
        metadata = {
            **child_metadata,
            "concurrency": plan["target_concurrency"],
            "planned_task_count": len(arm_jobs),
            "planned_query_count": sum(int(job["expected_query_count"]) for job in arm_jobs),
            "orchestrator": {
                "format_version": FORMAT_VERSION,
                "plan_sha256": plan_sha,
                "experiment": experiment["name"],
                "settings_sha256": arm_jobs[0]["settings_sha256"],
                "target_concurrency": plan["target_concurrency"],
                "completed_job_keys": completed_keys,
                "failed_job_keys": [
                    job["key"] for job in arm_jobs if state["jobs"][job["key"]].get("status") == "failed"
                ],
            },
        }
        if starts:
            metadata["started_unix"] = min(starts)
        if terminal:
            finishes = [
                float(row["finished_unix"]) for row in arm_state if isinstance(row.get("finished_unix"), (int, float))
            ]
            metadata["finished_unix"] = max(finishes, default=time.time())
            if starts:
                metadata["elapsed_seconds"] = round(metadata["finished_unix"] - min(starts), 3)
        else:
            metadata.pop("finished_unix", None)
            metadata.pop("elapsed_seconds", None)
        _atomic_json(
            output_root / experiment["name"] / "aggregate.records.json",
            {"metadata": metadata, "records": records},
        )


def _terminate_children(active: dict[str, ActiveChild]) -> None:
    owned = [child for child in active.values() if child.process is not None]
    for child in owned:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.time() + 5
    while time.time() < deadline and any(child.process is not None and child.process.poll() is None for child in owned):
        time.sleep(0.1)
    for child in owned:
        if child.process is not None and child.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)


def run_queue(  # noqa: PLR0912
    *,
    plan: dict[str, Any],
    output_root: Path,
    state_path: Path,
    poll_seconds: float,
) -> int:
    output_root.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(plan, output_root)
    jobs_by_key = {job["key"]: job for job in jobs}
    state = _load_state(state_path, plan, jobs)
    active: dict[str, ActiveChild] = {}

    for key, row in state["jobs"].items():
        job = jobs_by_key[key]
        if _records_finished(job):
            row["status"] = "complete"
            continue
        if (
            row.get("status") == "running"
            and isinstance(row.get("pid"), int)
            and _pid_matches(row["pid"], job["command_sha256"])
        ):
            active[key] = ActiveChild(
                job=job,
                pid=row["pid"],
                process=None,
                started_unix=float(row.get("started_unix") or time.time()),
            )
            continue
        if row.get("status") in {"running", "complete"}:
            row["status"] = "pending"

    stop_requested = False

    def _request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_term = signal.signal(signal.SIGTERM, _request_stop)
    previous_int = signal.signal(signal.SIGINT, _request_stop)
    try:
        while True:
            aggregate_changed = False
            for key, child in list(active.items()):
                row = state["jobs"][key]
                if child.process is None:
                    if _pid_matches(child.pid, child.job["command_sha256"]):
                        continue
                    returncode = 0 if _records_finished(child.job) else 1
                else:
                    polled = child.process.poll()
                    if polled is None:
                        continue
                    returncode = polled
                row["finished_unix"] = time.time()
                row["elapsed_seconds"] = round(row["finished_unix"] - child.started_unix, 3)
                row["returncode"] = returncode
                row["status"] = "complete" if returncode == 0 and _records_finished(child.job) else "failed"
                state["launch_events"].append(
                    {
                        "event": "finish",
                        "key": key,
                        "unix": row["finished_unix"],
                        "returncode": returncode,
                        "status": row["status"],
                        "active_after": len(active) - 1,
                    }
                )
                active.pop(key)
                aggregate_changed = True

            if stop_requested:
                _write_state(state_path, state, active)
                _terminate_children(active)
                return 128 + signal.SIGTERM

            pending = [job for job in jobs if state["jobs"][job["key"]]["status"] == "pending"]
            while pending and len(active) < plan["target_concurrency"]:
                job = pending.pop(0)
                job_dir = Path(job["job_dir"])
                job_dir.mkdir(parents=True, exist_ok=True)
                _atomic_json(
                    job_dir / "job.manifest.json",
                    {
                        "format_version": FORMAT_VERSION,
                        "key": job["key"],
                        "experiment": job["experiment"],
                        "task_id": job["task_id"],
                        "settings_sha256": job["settings_sha256"],
                        "command_sha256": job["command_sha256"],
                        "command": job["command"],
                    },
                )
                stdout_handle = (job_dir / "runner.stdout.log").open("ab")
                stderr_handle = (job_dir / "runner.stderr.log").open("ab")
                process = subprocess.Popen(
                    job["command"],
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    start_new_session=True,
                )
                stdout_handle.close()
                stderr_handle.close()
                started_unix = time.time()
                active[job["key"]] = ActiveChild(
                    job=job,
                    pid=process.pid,
                    process=process,
                    started_unix=started_unix,
                )
                row = state["jobs"][job["key"]]
                row.update(
                    {
                        "status": "running",
                        "pid": process.pid,
                        "started_unix": started_unix,
                        "attempts": int(row.get("attempts") or 0) + 1,
                    }
                )
                state["peak_active"] = max(state["peak_active"], len(active))
                state["launch_events"].append(
                    {
                        "event": "start",
                        "key": job["key"],
                        "unix": started_unix,
                        "pid": process.pid,
                        "active_after": len(active),
                    }
                )

            if aggregate_changed:
                _publish_arm_aggregates(
                    plan=plan,
                    jobs=jobs,
                    state=state,
                    output_root=output_root,
                )
            _write_state(state_path, state, active)
            if not active and not pending:
                state["finished_unix"] = time.time()
                state["elapsed_seconds"] = round(state["finished_unix"] - state["started_unix"], 3)
                _publish_arm_aggregates(
                    plan=plan,
                    jobs=jobs,
                    state=state,
                    output_root=output_root,
                )
                _write_state(state_path, state, active)
                return 0 if state["failed_count"] == 0 else 1
            time.sleep(max(0.02, poll_seconds))
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan = load_plan(args.plan)
    state_path = args.state or args.output_root / "orchestrator.state.json"
    pid_file = args.pid_file or args.output_root / "orchestrator.pid"
    _atomic_text(pid_file, f"{os.getpid()}\n")
    return run_queue(
        plan=plan,
        output_root=args.output_root,
        state_path=state_path,
        poll_seconds=args.poll_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
