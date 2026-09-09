from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import textwrap
import time

import pytest
from scripts.smoke_opencode_owned_tail_transport import (
    TransportCanaryError,
    build_transport_supervisor,
    run_transport_canary,
)


_FAKE_SERVER = textwrap.dedent(
    r'''
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import signal
    import sys
    import threading
    import time
    from pathlib import Path

    BODY = (
        b'data: {"choices":[{"delta":{"content":"synthetic transport ok"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":17,"completion_tokens":4,"total_tokens":21}}\n\n'
        b'data: [DONE]\n\n'
    )
    port = int(sys.argv[1])
    ready = Path(sys.argv[2])
    stopped = Path(sys.argv[3])
    response_delay = float(sys.argv[4])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            if response_delay:
                time.sleep(response_delay)
            self.wfile.write(BODY)
            self.wfile.flush()

        def log_message(self, *_args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text("ready", encoding="utf-8")

    def stop(_signum, _frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        httpd.serve_forever(poll_interval=0.01)
    finally:
        httpd.server_close()
        stopped.write_text(json.dumps({"status": "stopped", "shutdown_confirmed": True}), encoding="utf-8")
    '''
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _fake_server(
    tmp_path: Path, port: int, server_root: Path, *, response_delay: float = 0.0
) -> tuple[Path, list[str], Path, Path]:
    script = tmp_path / "fake_owned_server.py"
    script.write_text(_FAKE_SERVER, encoding="utf-8")
    ready = server_root / "READY.json"
    stopped = server_root / "STOPPED.json"
    argv = [sys.executable, str(script), str(port), str(ready), str(stopped), str(response_delay)]
    return script, argv, ready, stopped


def test_owned_tail_transport_canary_exercises_real_capture_and_shutdown(tmp_path):
    port = _free_port()
    output = tmp_path / "transport-canary"
    _script, server_argv, _ready, _stopped = _fake_server(tmp_path, port, output / "owned_server")
    receipt = run_transport_canary(
        server_spec={"model_id": "synthetic-model", "model_port": port},
        bundle=Path(__file__).resolve().parents[1],
        output_root=output,
        run_id="synthetic-owned-tail-pass",
        server_argv=server_argv,
    )

    assert receipt["status"] == "passed"
    assert receipt["synthetic_only"] is True
    assert {row["kind"] for row in receipt["checks"]} == {"text", "image"}
    assert all(row["finish_reason"] == "stop" for row in receipt["checks"])
    assert all(row["usage"] for row in receipt["checks"])
    assert json.loads((output / "owned_server" / "STOPPED.json").read_text(encoding="utf-8"))[
        "shutdown_confirmed"
    ] is True
    for kind in ("text", "image"):
        job = output / "jobs" / kind
        assert json.loads((job / "capture_drain.json").read_text(encoding="utf-8"))[
            "capture_drain_observed"
        ] is True
        capture = next((job / "http_capture").glob("*/result.json"))
        assert json.loads(capture.read_text(encoding="utf-8"))["complete"] is True


def test_transport_failure_preserves_job_evidence_and_stops_owned_server(tmp_path):
    port = _free_port()
    output = tmp_path / "transport-canary-failure"
    _script, server_argv, _ready, _stopped = _fake_server(tmp_path, port, output / "owned_server")
    receipt = run_transport_canary(
        server_spec={"model_id": "synthetic-model", "model_port": port},
        bundle=Path(__file__).resolve().parents[1],
        output_root=output,
        run_id="synthetic-owned-tail-failure",
        server_argv=server_argv,
        solver_exit_codes={"text": 7},
    )

    assert receipt["status"] == "failed"
    shutdown = json.loads((output / "owned_server" / "STOPPED.json").read_text(encoding="utf-8"))
    assert shutdown["shutdown_confirmed"] is True
    assert (output / "jobs" / "text" / "capture_drain.json").is_file()
    supervisor = json.loads((output / "supervisor" / "SUPERVISOR_RESULT.json").read_text(encoding="utf-8"))
    assert supervisor["status"] == "failed"


def test_transport_canary_subprocess_signal_drains_and_stops_owned_server(tmp_path):
    """A real controller SIGTERM must leave durable cleanup evidence."""

    port = _free_port()
    output = tmp_path / "transport-canary-interrupted"
    _script, server_argv, _ready, _stopped = _fake_server(
        tmp_path,
        port,
        output / "owned_server",
        response_delay=5.0,
    )
    repo_root = Path(__file__).resolve().parents[1]
    controller = tmp_path / "run_canary_controller.py"
    controller.write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path
            import sys

            from scripts.smoke_opencode_owned_tail_transport import run_transport_canary

            receipt = run_transport_canary(
                server_spec={{"model_id": "synthetic-model", "model_port": {port}}},
                bundle=Path({str(repo_root)!r}),
                output_root=Path({str(output)!r}),
                run_id="synthetic-owned-tail-interrupted",
                server_argv={server_argv!r},
            )
            raise SystemExit(0 if receipt.get("status") == "passed" else 1)
            """
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(repo_root), env.get("PYTHONPATH")) if value
    )
    process = subprocess.Popen(
        [sys.executable, str(controller)],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def wait_for(path: Path, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not path.exists():
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=2)
                raise AssertionError(
                    f"controller exited before {path}: rc={process.returncode}\n{stdout}\n{stderr}"
                )
            if time.monotonic() >= deadline:
                process.kill()
                process.wait(timeout=5)
                raise AssertionError(f"timed out waiting for {path}")
            time.sleep(0.02)

    wait_for(output / "owned_server" / "READY.json")
    wait_for(output / "jobs" / "text" / "JOB_DISPATCH.json")
    wait_for(output / "jobs" / "image" / "JOB_DISPATCH.json")

    def wait_for_capture_request(kind: str, timeout: float = 10.0) -> None:
        capture_root = output / "jobs" / kind / "http_capture"
        deadline = time.monotonic() + timeout
        while not any(capture_root.glob("*/request.json")):
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=2)
                raise AssertionError(
                    f"controller exited before {kind} capture request: "
                    f"rc={process.returncode}\n{stdout}\n{stderr}"
                )
            if time.monotonic() >= deadline:
                process.kill()
                process.wait(timeout=5)
                raise AssertionError(f"timed out waiting for {kind} capture request")
            time.sleep(0.02)

    wait_for_capture_request("text")
    wait_for_capture_request("image")
    process.send_signal(signal.SIGTERM)
    # The first signal enters supervisor cleanup.  A second signal during the
    # delayed synthetic response must be latched/ignored rather than bypassing
    # the owned wrapper and server teardown.
    time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    try:
        returncode = process.wait(timeout=20)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait(timeout=5)
        stdout, stderr = process.communicate()
        raise AssertionError(f"interrupted canary did not clean up\n{stdout}\n{stderr}") from exc
    stdout, stderr = process.communicate()

    assert returncode != 0, stdout + stderr
    receipt = json.loads((output / "TRANSPORT_CANARY_RECEIPT.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["interrupted"] is True
    assert json.loads((output / "owned_server" / "STOPPED.json").read_text(encoding="utf-8"))[
        "shutdown_confirmed"
    ] is True
    supervisor = json.loads((output / "supervisor" / "SUPERVISOR_RESULT.json").read_text(encoding="utf-8"))
    assert supervisor["status"] == "failed"
    for kind in ("text", "image"):
        job = output / "jobs" / kind
        assert (job / "capture_drain.json").is_file()
        assert (job / "JOB_ABORTED.json").is_file()


def test_transport_canary_requires_capture_wrapper_inside_bundle(tmp_path):
    bundle = tmp_path / "bundle-without-capture-wrapper"
    bundle.mkdir()
    with pytest.raises(TransportCanaryError, match="bundle capture wrapper"):
        build_transport_supervisor(
            server_spec={"model_id": "synthetic-model", "model_port": _free_port()},
            bundle=bundle,
            output_root=tmp_path / "output",
            server_argv=[sys.executable, "-c", "pass"],
        )
