from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import sys
import textwrap

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.opencode_shared_server_supervisor import (
    FAILURE_POLICY,
    RegisteredJob,
    SharedServerSupervisor,
    SupervisorConfigError,
)
from scripts.opencode_tail_backfill import build_tail_backfill_jobs


MODEL = "qwen38-nvfp4"
FINGERPRINT = "sha256:" + "c" * 64


_FAKE_RUNTIME = textwrap.dedent(
    """
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    mode = sys.argv[1]
    if mode == "server":
        ready, stopped = map(Path, sys.argv[2:4])
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text("ready", encoding="utf-8")
        def stop(_signum, _frame):
            stopped.write_text("stopped", encoding="utf-8")
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, stop)
        while True:
            time.sleep(0.01)
    elif mode == "server-delayed":
        ready, stopped = map(Path, sys.argv[2:4])
        delay = float(sys.argv[4])
        ready.parent.mkdir(parents=True, exist_ok=True)
        def stop(_signum, _frame):
            stopped.write_text("stopped", encoding="utf-8")
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, stop)
        time.sleep(delay)
        ready.write_text("ready", encoding="utf-8")
        while True:
            time.sleep(0.01)
    elif mode == "proxy":
        ready = Path(sys.argv[2])
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text("ready", encoding="utf-8")
        signal.signal(signal.SIGTERM, lambda _signum, _frame: (_ for _ in ()).throw(SystemExit(0)))
        while True:
            time.sleep(0.01)
    elif mode == "solver":
        duration = float(sys.argv[2])
        exit_code = int(sys.argv[3])
        started, drained, finished = map(Path, sys.argv[4:7])
        started.write_text("started", encoding="utf-8")
        time.sleep(duration)
        drained.write_text("drained", encoding="utf-8")
        finished.write_text("finished", encoding="utf-8")
        raise SystemExit(exit_code)
    elif mode == "orphan":
        drained, child_ready, child_stopped, finished = map(Path, sys.argv[2:6])
        child_code = (
            "import os,signal,sys,time\\n"
            "from pathlib import Path\\n"
            "ready=Path(sys.argv[1]); stopped=Path(sys.argv[2])\\n"
            "os.setsid()\\n"
            "ready.write_text('ready', encoding='utf-8')\\n"
            "def stop(_signum, _frame):\\n"
            " stopped.write_text('stopped', encoding='utf-8')\\n"
            " raise SystemExit(0)\\n"
            "signal.signal(signal.SIGTERM, stop)\\n"
            "while True: time.sleep(0.01)\\n"
        )
        subprocess.Popen([sys.executable, "-c", child_code, str(child_ready), str(child_stopped)])
        while not child_ready.exists():
            time.sleep(0.01)
        time.sleep(0.15)
        drained.write_text("drained", encoding="utf-8")
        finished.write_text("finished", encoding="utf-8")
        raise SystemExit(7)
    else:
        raise SystemExit("unknown fake mode")
    """
)


_FAKE_OWNED_SERVER_WRAPPER = textwrap.dedent(
    """
    import json
    import signal
    import sys
    import time
    from pathlib import Path

    ready = Path(sys.argv[1])
    shutdown = Path(sys.argv[2])
    mode = sys.argv[3]
    exit_code = int(sys.argv[4])
    ready.parent.mkdir(parents=True, exist_ok=True)
    shutdown.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text("ready", encoding="utf-8")

    def stop(_signum, _frame):
        if mode != "missing":
            shutdown.write_text(
                json.dumps({
                    "status": "stopped" if mode == "confirmed" else "cleanup_unconfirmed",
                    "shutdown_confirmed": mode == "confirmed",
                }),
                encoding="utf-8",
            )
        raise SystemExit(exit_code)

    signal.signal(signal.SIGTERM, stop)
    while True:
        time.sleep(0.01)
    """
)


def _runtime(tmp_path: Path) -> Path:
    script = tmp_path / "fake_runtime.py"
    script.write_text(_FAKE_RUNTIME, encoding="utf-8")
    return script


def _owned_wrapper(tmp_path: Path) -> Path:
    script = tmp_path / "fake_owned_server_wrapper.py"
    script.write_text(_FAKE_OWNED_SERVER_WRAPPER, encoding="utf-8")
    return script


def _job(
    tmp_path: Path,
    script: Path,
    job_id: str,
    experiment: str,
    duration: float,
    exit_code: int = 0,
) -> RegisteredJob:
    root = tmp_path / "jobs" / job_id
    ready = root / "proxy.ready"
    drained = root / "capture.drained"
    started = root / "solver.started"
    finished = root / "solver.finished"
    proxy = [sys.executable, str(script), "proxy", str(ready)]
    solver = [
        sys.executable,
        str(script),
        "solver",
        str(duration),
        str(exit_code),
        str(started),
        str(drained),
        str(finished),
    ]
    return RegisteredJob(
        job_id=job_id,
        experiment_id=experiment,
        arm=f"{experiment}-arm",
        task_id=job_id,
        model_identity=MODEL,
        server_fingerprint=FINGERPRINT,
        argv=solver,
        proxy_argv=proxy,
        proxy_ready_file=ready,
        capture_drain_file=drained,
        output_root=root,
        proxy_ready_timeout_seconds=3,
        capture_drain_timeout_seconds=3,
    )


def _orphan_job(tmp_path: Path, script: Path, job_id: str, experiment: str) -> RegisteredJob:
    root = tmp_path / "jobs" / job_id
    drained = root / "capture.drained"
    child_ready = root / "grandchild.ready"
    child_stopped = root / "grandchild.stopped"
    finished = root / "solver.finished"
    return RegisteredJob(
        job_id=job_id,
        experiment_id=experiment,
        arm=f"{experiment}-arm",
        task_id=job_id,
        model_identity=MODEL,
        server_fingerprint=FINGERPRINT,
        argv=[
            sys.executable,
            str(script),
            "orphan",
            str(drained),
            str(child_ready),
            str(child_stopped),
            str(finished),
        ],
        capture_drain_file=drained,
        output_root=root,
        capture_drain_timeout_seconds=3,
    )


def _supervisor(
    tmp_path: Path,
    script: Path,
    jobs: list[RegisteredJob],
    capacity: int = 2,
    *,
    server_mode: str = "server",
    server_ready_timeout_seconds: float | None = 3,
    model_identity: str = MODEL,
    server_fingerprint: str = FINGERPRINT,
) -> SharedServerSupervisor:
    server_ready = tmp_path / "run" / "server.ready"
    server_stopped = tmp_path / "run" / "server.stopped"
    server = [sys.executable, str(script), server_mode, str(server_ready), str(server_stopped)]
    if server_mode == "server-delayed":
        server.append("0.15")
    return SharedServerSupervisor(
        supervisor_id="cpu-supervisor",
        pool_root=tmp_path / "pool",
        capacity=capacity,
        model_identity=model_identity,
        server_fingerprint=server_fingerprint,
        server_argv=server,
        output_root=tmp_path / "run",
        server_ready_file=server_ready,
        jobs=jobs,
        server_ready_timeout_seconds=server_ready_timeout_seconds,
        poll_interval_seconds=0.01,
        server_stop_timeout_seconds=2,
    )


def _authoritative_supervisor(
    tmp_path: Path,
    runtime: Path,
    wrapper: Path,
    mode: str,
    exit_code: int = 0,
) -> SharedServerSupervisor:
    ready = tmp_path / "run" / "SERVER_READY.marker"
    shutdown = tmp_path / "run" / "SERVER_SHUTDOWN.json"
    job = _job(tmp_path, runtime, "authoritative-job", "experimentA", 0.01)
    server = [sys.executable, str(wrapper), str(ready), str(shutdown), mode, str(exit_code)]
    return SharedServerSupervisor(
        supervisor_id="authoritative-supervisor",
        pool_root=tmp_path / "pool",
        capacity=1,
        model_identity=MODEL,
        server_fingerprint=FINGERPRINT,
        server_argv=server,
        output_root=tmp_path / "run",
        server_ready_file=ready,
        server_shutdown_file=shutdown,
        jobs=[job],
        server_ready_timeout_seconds=2,
        poll_interval_seconds=0.01,
        server_stop_timeout_seconds=2,
    )


def _tail_plan() -> dict:
    return {
        "schema": "opencode-tail-backfill-plan-v1",
        "run_id": "tail-parent",
        "seed": 20260910,
        "model_id": MODEL,
        "server_fingerprint": "a" * 64,
        "shared_task_slots": 15,
        "concurrency": 15,
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "server_context_limit": 262144,
        "kv_cache_bytes": 40 * 1024**3,
        "query_outputs_on_remote": False,
        "query_solution_file_read": False,
        "panel": {
            "task_ids": ["task-a", "task-b", "task-c"],
            "task_count": 3,
            "challenge_sha256": "b" * 64,
            "panel_manifest_sha256": "c" * 64,
        },
        "scheduling": {
            "admission_order": "primary_then_backfill",
            "lease_policy": "whole_task_lease_until_checkpoint_v1",
        },
        "primary": {
            "run_id": "reference-run",
            "arm": "text_reference",
            "model_id": MODEL,
            "vision": False,
            "compaction_policy": "default",
            "seed": 20260910,
        },
        "backfill": {
            "run_id": "alternative-run",
            "arm": "vision_backfill",
            "model_id": MODEL,
            "vision": True,
            "compaction_policy": "default",
            "seed": 20260910,
        },
    }


def _tail_command_factory(script: Path):
    def factory(arm, task_id, root):
        ready = root / "proxy.ready"
        drained = root / "capture.drained"
        started = root / "solver.started"
        finished = root / "solver.finished"
        argv = [
            sys.executable,
            str(script),
            "solver",
            "0.7" if arm["arm"] == "text_reference" and task_id == "task-a" else "0.03",
            "0",
            str(started),
            str(drained),
            str(finished),
            "--single-code-only",
            "--prompt-only-test-inputs",
            "--disable-runtime-recovery",
            "--disable-direct-candidates",
            "--rlm-training-context",
            "--airv-mode",
            "single",
            "--no-task-timeout",
            "--deadline-seconds",
            "0",
            "--context-size",
            "65536",
            "--output-limit",
            "32768",
            "--concurrency",
            "1",
            "--model-id",
            MODEL,
            "--opencode-sandbox",
            "--sandbox-network-mode",
            "isolated",
            "--allowed-task-ids",
            task_id,
            "--output",
            str(root / "submission.json"),
            "--records-output",
            str(root / "records.json"),
            "--scratch-root",
            str(root / "scratch"),
        ]
        if arm["vision"]:
            argv.extend(["--rlm-vision"])
        return {
            "argv": argv,
            "proxy_argv": [sys.executable, str(script), "proxy", str(ready)],
            "proxy_ready_file": ready,
            "capture_drain_file": drained,
            "env": {"ARC_OPENCODE_SAMPLING_SEED": "20260910"},
        }

    return factory


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_compatible_experiments_backfill_and_server_waits_for_capture_drain(tmp_path):
    script = _runtime(tmp_path)
    # A1 and B2 are deliberately slow tails. B1 frees a slot for B2 while A1
    # remains active; A1 then frees a slot for A2 while B2 remains active.
    jobs = [
        _job(tmp_path, script, "a1", "experimentA", 0.50),
        _job(tmp_path, script, "b1", "experimentB", 0.06),
        _job(tmp_path, script, "b2", "experimentB", 0.50),
        _job(tmp_path, script, "a2", "experimentA", 0.06),
    ]
    result = _supervisor(tmp_path, script, jobs).run()

    assert result.status == "completed"
    assert set(result.completed_job_ids) == {job.job_id for job in jobs}
    assert result.unadmitted_job_ids == ()
    dispatch = {job.job_id: _read(job.output_root / "JOB_DISPATCH.json") for job in jobs}
    terminal = {job.job_id: _read(job.output_root / "JOB_TERMINAL.json") for job in jobs}
    assert dispatch["b2"]["solver_started_unix"] < terminal["a1"]["finished_unix"]
    assert dispatch["a2"]["solver_started_unix"] < terminal["b2"]["finished_unix"]
    assert all(row["status"] == "completed" for row in terminal.values())
    assert all(row["capture_drain_unix"] is not None for row in terminal.values())

    stopped = _read(tmp_path / "run" / "server" / "SERVER_STOPPED.json")
    assert stopped["status"] == "completed"
    assert stopped["stopped_unix"] >= max(row["released_unix"] for row in terminal.values())
    assert (tmp_path / "run" / "server.stopped").is_file()
    assert _read(tmp_path / "run" / "SUPERVISOR_RESULT.json")["status"] == "completed"


def test_none_server_ready_timeout_waits_for_live_compiling_server(tmp_path):
    script = _runtime(tmp_path)
    job = _job(tmp_path, script, "delayed", "experimentA", 0.01)
    result = _supervisor(
        tmp_path,
        script,
        [job],
        server_mode="server-delayed",
        server_ready_timeout_seconds=None,
    ).run()

    assert result.status == "completed"
    assert result.server_ready_unix is not None
    terminal = _read(job.output_root / "JOB_TERMINAL.json")
    assert terminal["status"] == "completed"
    assert terminal["capture_drain_unix"] is not None
    assert (tmp_path / "run" / "server.stopped").is_file()


def test_tail_adapter_jobs_complete_through_supervisor_and_capture_drain(tmp_path):
    """Exercise adapter registration, admission, release, and drain together."""

    script = _runtime(tmp_path)
    plan = _tail_plan()
    jobs = build_tail_backfill_jobs(
        plan,
        output_root=tmp_path / "tail-jobs",
        command_factory=_tail_command_factory(script),
    )
    assert [job.arm for job in jobs[:3]] == ["text_reference"] * 3
    assert [job.arm for job in jobs[3:]] == ["vision_backfill"] * 3

    result = _supervisor(
        tmp_path,
        script,
        list(jobs),
        capacity=2,
        model_identity=MODEL,
        server_fingerprint=plan["server_fingerprint"],
    ).run()

    assert result.status == "completed"
    assert set(result.completed_job_ids) == {job.job_id for job in jobs}
    dispatch = {job.job_id: _read(job.output_root / "JOB_DISPATCH.json") for job in jobs}
    terminal = {job.job_id: _read(job.output_root / "JOB_TERMINAL.json") for job in jobs}
    assert all(row["status"] == "completed" for row in terminal.values())
    assert all(row["capture_drain_unix"] is not None for row in terminal.values())
    first_backfill = jobs[3]
    first_primary_release = min(row["released_unix"] for row in (terminal[job.job_id] for job in jobs[:3]))
    assert first_primary_release <= dispatch[first_backfill.job_id]["solver_started_unix"]
    # A serial implementation would also satisfy the preceding assertion.
    # Require actual overlap with the deliberately slow primary task.
    assert dispatch[first_backfill.job_id]["solver_started_unix"] < terminal[jobs[0].job_id]["released_unix"]


def test_incompatible_fingerprint_rejected_before_server_launch(tmp_path):
    script = _runtime(tmp_path)
    bad = _job(tmp_path, script, "bad", "experimentA", 0.01)
    bad = RegisteredJob(
        **{**bad.__dict__, "server_fingerprint": "sha256:" + "d" * 64},
    )
    with pytest.raises(SupervisorConfigError, match="server fingerprint"):
        _supervisor(tmp_path, script, [bad])
    assert not (tmp_path / "run").exists()


def test_registered_job_without_proxy_is_valid(tmp_path):
    script = _runtime(tmp_path)
    with_proxy = _job(tmp_path, script, "plain", "experimentA", 0.01)
    plain = RegisteredJob(
        **{
            **with_proxy.__dict__,
            "proxy_argv": (),
            "proxy_ready_file": None,
            "capture_drain_file": None,
        },
    )
    assert plain.proxy_argv == ()
    assert plain.capture_drain_file is None


def test_child_failure_stops_only_owned_descendants_and_preserves_peers(tmp_path):
    script = _runtime(tmp_path)
    slow_peer = _job(tmp_path, script, "a-slow", "experimentA", 0.70)
    failing = _orphan_job(tmp_path, script, "b-fail", "experimentB")
    queued = _job(tmp_path, script, "a-queued", "experimentA", 0.01)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    try:
        result = _supervisor(tmp_path, script, [slow_peer, failing, queued]).run()
        assert result.status == "failed"
        assert result.failed_job_id == "b-fail"
        assert result.unadmitted_job_ids == ("a-queued",)
        assert result.failure_reason and "surviving descendants" in result.failure_reason
        assert unrelated.poll() is None, "failure cleanup must not signal unrelated processes"

        assert (slow_peer.output_root / "JOB_DISPATCH.json").is_file()
        aborted = _read(slow_peer.output_root / "JOB_ABORTED.json")
        assert aborted["failure_policy"] == FAILURE_POLICY
        failed = _read(failing.output_root / "JOB_TERMINAL.json")
        assert failed["status"] == "failed"
        assert failed["solver_exit_code"] == 7
        assert (failing.output_root / "grandchild.stopped").is_file()
        assert _read(queued.output_root / "JOB_NOT_ADMITTED.json")["status"] == "not_admitted"
        stopped = _read(tmp_path / "run" / "server" / "SERVER_STOPPED.json")
        assert stopped["status"] == "failed"
        assert _read(tmp_path / "run" / "SUPERVISOR_RESULT.json")["failure_policy"] == FAILURE_POLICY
    finally:
        if unrelated.poll() is None:
            unrelated.send_signal(signal.SIGTERM)
            unrelated.wait(timeout=2)


@pytest.mark.parametrize(
    ("mode", "exit_code", "expected_status", "expected_reason"),
    [
        ("confirmed", 0, "completed", None),
        ("missing", 0, "failed", "shutdown validation"),
        ("unconfirmed", 0, "failed", "shutdown validation"),
        ("confirmed", 7, "failed", "wrapper exited with code 7"),
    ],
)
def test_authoritative_server_shutdown_receipt_is_required(
    tmp_path, mode, exit_code, expected_status, expected_reason
):
    runtime = _runtime(tmp_path)
    wrapper = _owned_wrapper(tmp_path)
    result = _authoritative_supervisor(tmp_path, runtime, wrapper, mode, exit_code).run()

    assert result.status == expected_status
    if expected_reason is None:
        assert result.failure_reason is None
    else:
        assert result.failure_reason and expected_reason in result.failure_reason
    stopped = _read(tmp_path / "run" / "server" / "SERVER_STOPPED.json")
    expected_confirmation = (
        True if mode == "confirmed" and exit_code == 0 else False if mode == "unconfirmed" else None
    )
    assert stopped["shutdown_confirmed"] is expected_confirmation
    assert _read(tmp_path / "run" / "SUPERVISOR_RESULT.json")["status"] == expected_status
