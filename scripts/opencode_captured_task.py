#!/usr/bin/env python3
"""Run one solver behind an owned, draining OpenAI-compatible capture proxy.

The wrapper is a per-task process.  It starts a local ephemeral proxy, rewrites
the solver's existing ``--base-url`` to that proxy, runs exactly one solver
subprocess, then stops accepting new requests and waits for already accepted
handlers to finish writing their capture and usage sidecars.  A drain marker
is written only after that point, including for failed or interrupted jobs.

It owns only the solver process group and its in-process proxy.  It does not
acquire shared task slots; the caller's existing supervisor keeps one lease
for the wrapper for the entire task lifetime.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit


try:
    from capture_openai_http_traffic import CaptureHandler, CaptureServer, atomic_json
except ModuleNotFoundError:
    from scripts.capture_openai_http_traffic import CaptureHandler, CaptureServer, atomic_json


class CapturedTaskConfigError(ValueError):
    """Raised before a solver or proxy is started."""


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise CapturedTaskConfigError(f"{field} must be a nonempty string without NUL bytes")
    return value


def _argv(value: Sequence[str], field: str = "solver_argv") -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not value:
        raise CapturedTaskConfigError(f"{field} must be a nonempty argv sequence")
    result = tuple(value)
    if any(not isinstance(item, str) or "\x00" in item for item in result):
        raise CapturedTaskConfigError(f"{field} contains an invalid argument")
    return result


def _upstream_endpoint(value: str) -> tuple[str, int]:
    value = _text(value, "upstream_base_url")
    parsed = urlsplit(value)
    if parsed.scheme != "http" or not parsed.hostname or parsed.path not in ("", "/") or parsed.query:
        raise CapturedTaskConfigError("upstream_base_url must be an http origin without a path or query")
    try:
        port = parsed.port or 80
    except ValueError as exc:
        raise CapturedTaskConfigError("upstream_base_url has an invalid port") from exc
    if not 1 <= port <= 65535:
        raise CapturedTaskConfigError("upstream_base_url port must be between 1 and 65535")
    return parsed.hostname, port


def substitute_solver_base_url(solver_argv: Sequence[str], proxy_base_url: str) -> list[str]:
    """Replace exactly one solver ``--base-url`` without changing other flags."""

    argv = list(_argv(solver_argv))
    if "--base-urls" in argv:
        raise CapturedTaskConfigError("captured task requires one --base-url, not --base-urls")
    indexes = [index for index, value in enumerate(argv) if value == "--base-url"]
    if len(indexes) != 1 or indexes[0] + 1 >= len(argv):
        raise CapturedTaskConfigError("solver command must contain exactly one --base-url value")
    proxy_base_url = _text(proxy_base_url, "proxy_base_url")
    argv[indexes[0] + 1] = proxy_base_url
    return argv


def build_captured_wrapper_argv(
    solver_argv: Sequence[str],
    *,
    upstream_base_url: str,
    capture_root: Path,
    drain_marker: Path,
    wrapper_script: Path,
    python_executable: str = sys.executable,
    drain_timeout_seconds: float | None = None,
) -> list[str]:
    """Build a wrapper command while retaining the original solver argv."""

    _upstream_endpoint(upstream_base_url)
    _argv(solver_argv)
    _text(python_executable, "python_executable")
    if drain_timeout_seconds is not None and (
        isinstance(drain_timeout_seconds, bool) or drain_timeout_seconds <= 0
    ):
        raise CapturedTaskConfigError("drain_timeout_seconds must be positive or None")
    return [
        python_executable,
        str(Path(wrapper_script)),
        "--upstream-base-url",
        upstream_base_url,
        "--capture-root",
        str(Path(capture_root)),
        "--drain-marker",
        str(Path(drain_marker)),
        *(
            ["--drain-timeout-seconds", str(drain_timeout_seconds)]
            if drain_timeout_seconds is not None
            else []
        ),
        "--",
        *solver_argv,
    ]


class TaskCaptureServer(CaptureServer):
    """CaptureServer with explicit admission and active-handler accounting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._active_condition = threading.Condition()
        self._accepting = True

    def begin_request(self) -> bool:
        with self._active_condition:
            if not self._accepting:
                return False
            self._active_count = getattr(self, "_active_count", 0) + 1
            return True

    def end_request(self) -> None:
        with self._active_condition:
            self._active_count = max(0, getattr(self, "_active_count", 0) - 1)
            self._active_condition.notify_all()

    def stop_accepting(self) -> None:
        with self._active_condition:
            self._accepting = False
            self._active_condition.notify_all()

    def wait_for_drain(self, timeout_seconds: float | None = None) -> bool:
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        with self._active_condition:
            while getattr(self, "_active_count", 0):
                if deadline is None:
                    self._active_condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._active_condition.wait(timeout=remaining)
            return True

    def capture_results(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for path in sorted(self.capture_root.glob("*/result.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                results.append(payload)
        return results


class TaskCaptureHandler(CaptureHandler):
    """CaptureHandler that participates in the wrapper's drain barrier."""

    server: TaskCaptureServer

    def _proxy(self) -> None:
        if not self.server.begin_request():
            self.send_error(503, "task capture is draining")
            return
        try:
            super()._proxy()
        finally:
            self.server.end_request()

    do_DELETE = _proxy
    do_GET = _proxy
    do_HEAD = _proxy
    do_OPTIONS = _proxy
    do_PATCH = _proxy
    do_POST = _proxy
    do_PUT = _proxy


@dataclass(frozen=True)
class CapturedTaskResult:
    status: str
    solver_exit_code: int | None
    failure_kind: str | None
    capture_drain_observed: bool
    capture_drain_unix: float | None
    capture_count: int
    capture_error_count: int
    interrupted_signal: int | None
    result_path: Path
    drain_marker: Path

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "opencode-captured-task-result-v1",
            "status": self.status,
            "solver_exit_code": self.solver_exit_code,
            "failure_kind": self.failure_kind,
            "capture_drain_observed": self.capture_drain_observed,
            "capture_drain_unix": self.capture_drain_unix,
            "capture_count": self.capture_count,
            "capture_error_count": self.capture_error_count,
            "interrupted_signal": self.interrupted_signal,
            "result_path": str(self.result_path),
            "drain_marker": str(self.drain_marker),
        }


def _terminate_child(child: subprocess.Popen[str], sig: int = signal.SIGTERM) -> None:
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, sig)
    except (OSError, ProcessLookupError):
        with contextlib.suppress(OSError):
            child.send_signal(sig)


def run_captured_task(  # noqa: PLR0915
    solver_argv: Sequence[str],
    *,
    upstream_base_url: str,
    capture_root: Path,
    drain_marker: Path,
    result_path: Path | None = None,
    solver_cwd: Path | None = None,
    solver_env: Mapping[str, str] | None = None,
    drain_timeout_seconds: float | None = None,
) -> CapturedTaskResult:
    """Run one solver and durably publish capture-drain status."""

    upstream_host, upstream_port = _upstream_endpoint(upstream_base_url)
    solver_argv = _argv(solver_argv)
    capture_root = Path(capture_root)
    drain_marker = Path(drain_marker)
    result_path = Path(result_path or capture_root.parent / "CAPTURED_TASK_RESULT.json")
    # Fail closed on malformed task argv before opening a listening socket.
    substitute_solver_base_url(solver_argv, "http://127.0.0.1:1")
    capture_root.mkdir(parents=True, exist_ok=False)
    if drain_marker.exists() or result_path.exists():
        raise CapturedTaskConfigError("drain marker and result path must not already exist")

    proxy = TaskCaptureServer(
        ("127.0.0.1", 0),
        TaskCaptureHandler,
        upstream_host=upstream_host,
        upstream_port=upstream_port,
        capture_root=capture_root,
        connect_timeout=1800.0,
        include_usage=True,
        response_body_max_bytes=None,
    )
    proxy_started = threading.Event()

    def serve_proxy() -> None:
        proxy_started.set()
        proxy.serve_forever(poll_interval=0.01)

    proxy_thread = threading.Thread(target=serve_proxy, daemon=True)
    proxy_thread.start()
    proxy_started.wait()
    proxy_url = f"http://127.0.0.1:{proxy.server_port}"
    adapted_argv = substitute_solver_base_url(solver_argv, proxy_url)
    # The supervisor already owns solver.log for this wrapper's stdout.
    # A second independently positioned writer would overwrite its prefix.
    solver_log_path = capture_root.parent / "captured_solver.log"
    solver_log = solver_log_path.open("w", encoding="utf-8")
    try:
        child = subprocess.Popen(
            adapted_argv,
            cwd=str(solver_cwd) if solver_cwd is not None else None,
            env={**os.environ, **dict(solver_env or {})},
            stdin=subprocess.DEVNULL,
            stdout=solver_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
    except OSError as exc:
        solver_log.close()
        proxy.stop_accepting()
        proxy.shutdown()
        proxy_thread.join(timeout=10)
        proxy.server_close()
        result = CapturedTaskResult(
            status="failed",
            solver_exit_code=None,
            failure_kind="solver_launch_failure",
            capture_drain_observed=True,
            capture_drain_unix=time.time(),
            capture_count=0,
            capture_error_count=0,
            interrupted_signal=None,
            result_path=result_path,
            drain_marker=drain_marker,
        )
        atomic_json(
            drain_marker,
            {
                "schema": "opencode-captured-task-drain-v1",
                "status": "failed",
                "capture_drain_observed": True,
                "capture_drain_unix": result.capture_drain_unix,
                "capture_count": 0,
                "capture_error_count": 0,
                "failure_kind": "solver_launch_failure",
                "solver_exit_code": None,
                "interrupted_signal": None,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        atomic_json(result_path, result.as_dict())
        return result
    interrupted_signal: int | None = None
    previous_handlers: dict[int, Any] = {}

    def handle_interrupt(signum: int, _frame: Any) -> None:
        nonlocal interrupted_signal
        interrupted_signal = signum
        _terminate_child(child, signal.SIGTERM)

    can_install_handlers = threading.current_thread() is threading.main_thread()
    handlers_restored = False

    def restore_handlers() -> None:
        nonlocal handlers_restored
        if not can_install_handlers or handlers_restored:
            return
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        handlers_restored = True

    if can_install_handlers:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, handle_interrupt)
    try:
        solver_exit_code = child.wait()
        # Keep our signal handlers installed through proxy shutdown, active
        # handler draining, and durable marker publication.  A SIGTERM during
        # that interval must be recorded as an interruption and must not
        # restore the caller's handler before the marker exists.
        solver_log.close()
        proxy.stop_accepting()
        proxy.shutdown()
        proxy_thread.join(timeout=10)
        proxy.server_close()
        drained = proxy.wait_for_drain(drain_timeout_seconds)
        capture_results = proxy.capture_results()
        capture_errors = [
            row for row in capture_results if row.get("error") or row.get("complete") is not True
        ]
        if interrupted_signal is not None:
            status = "failed"
            failure_kind = "interrupted"
        elif solver_exit_code != 0:
            status = "failed"
            failure_kind = "solver_process_failure"
        elif not drained:
            status = "failed"
            failure_kind = "capture_drain_timeout"
        elif capture_errors:
            # The solver reached a normal terminal exit and every accepted
            # handler drained, so an individual proxy observation error is a
            # degraded capture record rather than a solver failure.  Preserve
            # the count and marker classification while allowing the
            # supervisor to release this task normally.
            status = "completed"
            failure_kind = "capture_observation_error"
        else:
            status = "completed"
            failure_kind = None
        drain_unix = time.time() if drained else None
        marker_payload = {
            "schema": "opencode-captured-task-drain-v1",
            "status": status,
            "capture_drain_observed": drained,
            "capture_drain_unix": drain_unix,
            "capture_count": len(capture_results),
            "capture_error_count": len(capture_errors),
            "failure_kind": failure_kind,
            "solver_exit_code": solver_exit_code,
            "interrupted_signal": interrupted_signal,
        }
        atomic_json(drain_marker, marker_payload)
        result = CapturedTaskResult(
            status=status,
            solver_exit_code=solver_exit_code,
            failure_kind=failure_kind,
            capture_drain_observed=drained,
            capture_drain_unix=drain_unix,
            capture_count=len(capture_results),
            capture_error_count=len(capture_errors),
            interrupted_signal=interrupted_signal,
            result_path=result_path,
            drain_marker=drain_marker,
        )
        atomic_json(result_path, result.as_dict())
        return result
    finally:
        if not solver_log.closed:
            solver_log.close()
        restore_handlers()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-base-url", required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--drain-marker", type=Path, required=True)
    parser.add_argument("--result-path", type=Path)
    parser.add_argument("--solver-cwd", type=Path)
    parser.add_argument("--drain-timeout-seconds", type=float, default=None)
    parser.add_argument("solver_argv", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    solver_argv = list(args.solver_argv)
    if solver_argv and solver_argv[0] == "--":
        solver_argv = solver_argv[1:]
    result = run_captured_task(
        solver_argv,
        upstream_base_url=args.upstream_base_url,
        capture_root=args.capture_root,
        drain_marker=args.drain_marker,
        result_path=args.result_path,
        solver_cwd=args.solver_cwd,
        drain_timeout_seconds=args.drain_timeout_seconds,
    )
    return 0 if result.status == "completed" else (result.solver_exit_code or 70)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CapturedTaskConfigError",
    "CapturedTaskResult",
    "TaskCaptureHandler",
    "TaskCaptureServer",
    "build_captured_wrapper_argv",
    "run_captured_task",
    "substitute_solver_base_url",
]
