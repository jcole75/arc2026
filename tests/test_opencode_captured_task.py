from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import textwrap
import threading
import time

import pytest


try:
    from scripts.opencode_captured_task import (
        CapturedTaskConfigError,
        build_captured_wrapper_argv,
        run_captured_task,
        substitute_solver_base_url,
    )
    from scripts.opencode_shared_server_supervisor import RegisteredJob, SharedServerSupervisor
    from scripts.opencode_tail_backfill import wrap_registered_job_with_capture
except ModuleNotFoundError:
    from scripts.opencode_shared_server_supervisor import RegisteredJob, SharedServerSupervisor
    from scripts.opencode_tail_backfill import wrap_registered_job_with_capture

    from opencode_captured_task import (
        CapturedTaskConfigError,
        build_captured_wrapper_argv,
        run_captured_task,
        substitute_solver_base_url,
    )


_SSE_BODY = (
    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
    b"data: [DONE]\n\n"
)


class _SlowUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delay_seconds = 0.12

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(_SSE_BODY)))
        self.end_headers()
        split = len(_SSE_BODY) // 2
        self.wfile.write(_SSE_BODY[:split])
        self.wfile.flush()
        time.sleep(self.delay_seconds)
        self.wfile.write(_SSE_BODY[split:])
        self.wfile.flush()

    def log_message(self, *_args):
        return


def _solver_script(tmp_path: Path) -> Path:
    script = tmp_path / "solver.py"
    script.write_text(
        textwrap.dedent(
            """
            import json
            import sys
            import urllib.request
            from pathlib import Path

            base = sys.argv[sys.argv.index('--base-url') + 1]
            done = Path(sys.argv[sys.argv.index('--done') + 1])
            exit_code = int(sys.argv[sys.argv.index('--exit-code') + 1])
            ignore_errors = '--ignore-http-errors' in sys.argv
            request = urllib.request.Request(
                base + '/v1/chat/completions',
                data=json.dumps({'model': 'qwen38-nvfp4', 'stream': True, 'messages': []}).encode(),
                headers={'Content-Type': 'application/json'},
            )
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    while response.read(17):
                        pass
            except Exception:
                if not ignore_errors:
                    raise
            done.write_text('finished', encoding='utf-8')
            raise SystemExit(exit_code)
            """
        ),
        encoding="utf-8",
    )
    return script


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowUpstreamHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _command(script: Path, tmp_path: Path, *, exit_code: int) -> list[str]:
    return [
        sys.executable,
        str(script),
        "--base-url",
        "http://127.0.0.1:9",
        "--done",
        str(tmp_path / "solver.done"),
        "--exit-code",
        str(exit_code),
    ]


_SUPERVISOR_RUNTIME = textwrap.dedent(
    """
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import signal
    import sys
    import threading
    import time
    from pathlib import Path

    body = (
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\\n\\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\\n\\n'
        b'data: [DONE]\\n\\n'
    )
    mode = sys.argv[1]
    if mode == "server":
        port = int(sys.argv[2])
        ready = Path(sys.argv[3])
        stopped = Path(sys.argv[4])

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                task_id = str(payload.get("task_id", ""))
                delay = 0.35 if task_id == "slow" else 0.02
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                split = len(body) // 2
                self.wfile.write(body[:split])
                self.wfile.flush()
                time.sleep(delay)
                self.wfile.write(body[split:])
                self.wfile.flush()

            def log_message(self, *_args):
                return

        httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text("ready", encoding="utf-8")

        def stop(_signum, _frame):
            # shutdown must run outside the serve_forever thread.
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            httpd.serve_forever(poll_interval=0.01)
        finally:
            httpd.server_close()
            stopped.write_text("stopped", encoding="utf-8")
    elif mode == "solver":
        import urllib.request

        base = sys.argv[sys.argv.index("--base-url") + 1]
        task_id = sys.argv[sys.argv.index("--task-id") + 1]
        done = Path(sys.argv[sys.argv.index("--done") + 1])
        exit_code = int(sys.argv[sys.argv.index("--exit-code") + 1])
        print("SOLVER-START:" + task_id, flush=True)
        request = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"task_id": task_id, "model": "qwen38-nvfp4", "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            while response.read(17):
                pass
        done.write_text("finished", encoding="utf-8")
        raise SystemExit(exit_code)
    else:
        raise SystemExit("unknown fake mode")
    """
)


def _supervisor_runtime(tmp_path: Path) -> Path:
    script = tmp_path / "supervisor_runtime.py"
    script.write_text(_SUPERVISOR_RUNTIME, encoding="utf-8")
    return script


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wrapped_supervised_job(
    tmp_path: Path,
    runtime: Path,
    task_id: str,
    upstream: str,
    *,
    exit_code: int = 0,
) -> RegisteredJob:
    job_root = tmp_path / "jobs" / task_id
    solver = [
        sys.executable,
        str(runtime),
        "solver",
        "--base-url",
        "http://127.0.0.1:9",
        "--task-id",
        task_id,
        "--done",
        str(job_root / "solver.done"),
        "--exit-code",
        str(exit_code),
    ]
    job = RegisteredJob(
        job_id=f"job-{task_id}",
        experiment_id="capture-supervisor-experiment",
        arm="tail",
        task_id=task_id,
        model_identity="qwen38-nvfp4",
        server_fingerprint="capture-supervisor-test",
        argv=solver,
        output_root=job_root,
    )
    wrapper = tmp_path / "logging_capture_wrapper.py"
    wrapper.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
        "from scripts.opencode_captured_task import main\n"
        "print('WRAPPER-START', flush=True)\n"
        "code = main()\n"
        "print('WRAPPER-END', flush=True)\n"
        "raise SystemExit(code)\n",
        encoding="utf-8",
    )
    return wrap_registered_job_with_capture(
        job,
        upstream_base_url=upstream,
        wrapper_script=wrapper,
        python_executable=sys.executable,
    )


def _captured_supervisor(
    tmp_path: Path,
    runtime: Path,
    jobs: list[RegisteredJob],
    *,
    port: int,
    ready: Path,
    stopped: Path,
    capacity: int,
) -> SharedServerSupervisor:
    return SharedServerSupervisor(
        supervisor_id="capture-supervisor",
        pool_root=tmp_path / "pool",
        capacity=capacity,
        model_identity="qwen38-nvfp4",
        server_fingerprint="capture-supervisor-test",
        server_argv=[
            sys.executable,
            str(runtime),
            "server",
            str(port),
            str(ready),
            str(stopped),
        ],
        output_root=tmp_path / "run",
        jobs=jobs,
        server_ready_file=ready,
        poll_interval_seconds=0.01,
        server_stop_timeout_seconds=2,
    )


def test_substitute_requires_one_base_url():
    assert substitute_solver_base_url(["solver", "--base-url", "http://old"], "http://new") == [
        "solver",
        "--base-url",
        "http://new",
    ]
    with pytest.raises(CapturedTaskConfigError, match="exactly one"):
        substitute_solver_base_url(["solver", "--base-url", "http://a", "--base-url", "http://b"], "http://new")
    with pytest.raises(CapturedTaskConfigError, match="--base-urls"):
        substitute_solver_base_url(["solver", "--base-urls", "http://a,http://b"], "http://new")


def test_captured_task_waits_for_slow_final_stream_and_publishes_usage(tmp_path, upstream):
    script = _solver_script(tmp_path)
    capture_root = tmp_path / "http_capture"
    marker = tmp_path / "capture_drain.json"
    started = time.monotonic()
    result = run_captured_task(
        _command(script, tmp_path, exit_code=0),
        upstream_base_url=upstream,
        capture_root=capture_root,
        drain_marker=marker,
    )
    elapsed = time.monotonic() - started

    assert result.status == "completed"
    assert result.solver_exit_code == 0
    assert result.capture_drain_observed is True
    assert result.capture_count == 1
    assert result.capture_error_count == 0
    assert elapsed >= _SlowUpstreamHandler.delay_seconds
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_payload["status"] == "completed"
    capture_result = json.loads(next(capture_root.glob("*/result.json")).read_text(encoding="utf-8"))
    usage = json.loads(next(capture_root.glob("*/usage.json")).read_text(encoding="utf-8"))
    assert capture_result["complete"] is True
    assert capture_result["error"] is None
    assert usage["usage_observed"] is True
    assert usage["usage"]["total_tokens"] == 5
    assert (tmp_path / "solver.done").is_file()


def test_captured_task_marks_solver_failure_after_capture_drain(tmp_path, upstream):
    script = _solver_script(tmp_path)
    capture_root = tmp_path / "http_capture"
    marker = tmp_path / "capture_drain.json"
    result = run_captured_task(
        _command(script, tmp_path, exit_code=7),
        upstream_base_url=upstream,
        capture_root=capture_root,
        drain_marker=marker,
    )

    assert result.status == "failed"
    assert result.solver_exit_code == 7
    assert result.failure_kind == "solver_process_failure"
    assert result.capture_drain_observed is True
    assert json.loads(marker.read_text(encoding="utf-8"))["status"] == "failed"
    capture_result = json.loads(next(capture_root.glob("*/result.json")).read_text(encoding="utf-8"))
    assert capture_result["complete"] is True


def test_completed_solver_with_capture_observation_error_is_degraded(tmp_path):
    """A normal solver exit must not be turned into a task failure by one 502."""

    script = _solver_script(tmp_path)
    capture_root = tmp_path / "http_capture"
    marker = tmp_path / "capture_drain.json"
    command = _command(script, tmp_path, exit_code=0)
    command.append("--ignore-http-errors")
    result = run_captured_task(
        command,
        upstream_base_url="http://127.0.0.1:9",
        capture_root=capture_root,
        drain_marker=marker,
    )

    assert result.status == "completed"
    assert result.failure_kind == "capture_observation_error"
    assert result.solver_exit_code == 0
    assert result.capture_drain_observed is True
    assert result.capture_count == 1
    assert result.capture_error_count == 1
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_payload["status"] == "completed"
    assert marker_payload["failure_kind"] == "capture_observation_error"


def test_captured_wrapper_supervisor_waits_for_drain_and_backfills_tail(tmp_path):
    """One supervisor lease covers the wrapper, proxy, slow stream, and solver."""

    runtime = _supervisor_runtime(tmp_path)
    port = _free_port()
    ready = tmp_path / "run" / "server.ready"
    stopped = tmp_path / "run" / "server.stopped"
    upstream = f"http://127.0.0.1:{port}"
    jobs = [
        _wrapped_supervised_job(tmp_path, runtime, "slow", upstream),
        _wrapped_supervised_job(tmp_path, runtime, "fast", upstream),
        _wrapped_supervised_job(tmp_path, runtime, "backfill", upstream),
    ]
    result = _captured_supervisor(
        tmp_path,
        runtime,
        jobs,
        port=port,
        ready=ready,
        stopped=stopped,
        capacity=2,
    ).run()

    assert result.status == "completed"
    assert set(result.completed_job_ids) == {job.job_id for job in jobs}
    dispatch = {
        job.task_id: json.loads((job.output_root / "JOB_DISPATCH.json").read_text(encoding="utf-8"))
        for job in jobs
    }
    terminal = {
        job.task_id: json.loads((job.output_root / "JOB_TERMINAL.json").read_text(encoding="utf-8"))
        for job in jobs
    }
    # The short task releases a slot while the slow primary remains active;
    # this proves the adapter uses the supervisor's lease, not a serial loop.
    assert dispatch["backfill"]["solver_started_unix"] < terminal["slow"]["finished_unix"]
    assert all(row["status"] == "completed" for row in terminal.values())
    assert all(row["capture_drain_unix"] is not None for row in terminal.values())
    assert stopped.is_file()
    for job in jobs:
        marker = json.loads((job.output_root / "capture_drain.json").read_text(encoding="utf-8"))
        assert marker["capture_drain_observed"] is True
        assert marker["status"] == "completed"
        capture_results = list((job.output_root / "http_capture").glob("*/result.json"))
        assert len(capture_results) == 1
        assert json.loads(capture_results[0].read_text(encoding="utf-8"))["complete"] is True
        inner_log = (job.output_root / "captured_solver.log").read_text(encoding="utf-8")
        outer_log = (job.output_root / "solver.log").read_text(encoding="utf-8")
        assert inner_log == "SOLVER-START:" + job.task_id + "\n"
        assert "SOLVER-START:" not in outer_log
        assert outer_log == "WRAPPER-START\nWRAPPER-END\n"


def test_captured_wrapper_supervisor_preserves_solver_failure(tmp_path):
    runtime = _supervisor_runtime(tmp_path)
    port = _free_port()
    ready = tmp_path / "run" / "server.ready"
    stopped = tmp_path / "run" / "server.stopped"
    upstream = f"http://127.0.0.1:{port}"
    failed = _wrapped_supervised_job(tmp_path, runtime, "failed", upstream, exit_code=7)
    result = _captured_supervisor(
        tmp_path,
        runtime,
        [failed],
        port=port,
        ready=ready,
        stopped=stopped,
        capacity=1,
    ).run()

    assert result.status == "failed"
    assert result.failed_job_id == failed.job_id
    terminal = json.loads((failed.output_root / "JOB_TERMINAL.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "failed"
    assert terminal["solver_exit_code"] == 7
    marker = json.loads((failed.output_root / "capture_drain.json").read_text(encoding="utf-8"))
    assert marker["capture_drain_observed"] is True
    assert marker["status"] == "failed"


def test_captured_task_distinguishes_solver_launch_failure(tmp_path, upstream):
    capture_root = tmp_path / "http_capture"
    marker = tmp_path / "capture_drain.json"
    result = run_captured_task(
        [str(tmp_path / "missing-solver"), "--base-url", "http://127.0.0.1:9"],
        upstream_base_url=upstream,
        capture_root=capture_root,
        drain_marker=marker,
    )

    assert result.status == "failed"
    assert result.solver_exit_code is None
    assert result.failure_kind == "solver_launch_failure"
    assert json.loads(marker.read_text(encoding="utf-8"))["failure_kind"] == "solver_launch_failure"


def test_wrapper_argv_has_no_implicit_deadline(tmp_path):
    argv = build_captured_wrapper_argv(
        ["python", "solver.py", "--base-url", "http://old"],
        upstream_base_url="http://127.0.0.1:8000",
        capture_root=tmp_path / "capture",
        drain_marker=tmp_path / "drain.json",
        wrapper_script=tmp_path / "wrapper.py",
    )
    assert "--drain-timeout-seconds" not in argv
    assert argv[-4:] == ["python", "solver.py", "--base-url", "http://old"]
