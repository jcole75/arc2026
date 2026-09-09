#!/usr/bin/env python3
"""Run a synthetic transport canary through the owned tail supervisor.

The canary exercises the same owned-server supervisor and per-task capture
wrapper used by the tail runtime.  It sends one text request and one small
deterministic grid-image request, and checks the final streamed content,
finish reason, usage sidecar, capture drain, and authoritative server
shutdown receipt.  The solver prompts are synthetic and contain no ARC
queries or labels.

This module is also the solver executable used by the two registered jobs.
The normal CLI constructs the real ``run_opencode_owned_server.py`` command;
tests may inject a local fake server process without changing the supervisor
or capture path.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request
import zlib


_BUNDLE_ROOT = Path(__file__).resolve().parent.parent
if (_BUNDLE_ROOT / "scripts").is_dir() and str(_BUNDLE_ROOT) not in sys.path:
    # Direct execution from ``bundle/scripts`` otherwise leaves only that
    # directory on sys.path and can create duplicate top-level/package class
    # objects for RegisteredJob.
    sys.path.insert(0, str(_BUNDLE_ROOT))

try:
    from scripts.opencode_shared_server_supervisor import RegisteredJob, SharedServerSupervisor
    from scripts.opencode_tail_backfill import wrap_registered_job_with_capture
    from scripts.run_opencode_owned_server import fingerprint
except ModuleNotFoundError:
    from opencode_shared_server_supervisor import RegisteredJob, SharedServerSupervisor
    from opencode_tail_backfill import wrap_registered_job_with_capture
    from run_opencode_owned_server import fingerprint


SCHEMA = "opencode-owned-tail-transport-canary-v1"
DEFAULT_MAX_TOKENS = 32768
JOB_KINDS = ("text", "image")


class TransportCanaryError(RuntimeError):
    """Raised when the synthetic transport contract is not satisfied."""


class TransportCanaryInterrupted(KeyboardInterrupt):
    """First termination signal; supervisor catches it and cleans up."""


def _install_signal_handlers() -> tuple[dict[int, Any], dict[str, bool]]:
    """Latch the first termination request until owned cleanup is complete."""

    previous: dict[int, Any] = {}
    state = {"interrupted": False}

    def stop(signum: int, _frame: Any) -> None:
        # SharedServerSupervisor catches BaseException and performs its owned
        # job/proxy/server cleanup.  A second signal must not interrupt that
        # cleanup and strand a synthetic server or capture proxy.
        if state["interrupted"]:
            return
        state["interrupted"] = True
        raise TransportCanaryInterrupted(f"received signal {signal.Signals(signum).name}")

    if threading.current_thread() is not threading.main_thread():
        return previous, state
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, stop)
    return previous, state


def _restore_signal_handlers(previous: Mapping[int, Any]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _atomic_json(path: Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.set_inheritable(fd, False)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise TransportCanaryError(f"{label} must be a regular file: {path}")
    return path


def _load_object(path: Path, label: str) -> dict[str, Any]:
    _regular_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TransportCanaryError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise TransportCanaryError(f"{label} must contain an object")
    return value


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def small_grid_png_data_url() -> str:
    """Return a deterministic 4x4 RGB grid as a PNG data URL."""

    rows = [
        bytes((0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255)),
        bytes((255, 255, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0)),
        bytes((0, 255, 0, 0, 0, 255, 0, 255, 0, 0, 0, 255)),
        bytes((0, 0, 255, 255, 255, 0, 255, 0, 0, 0, 0, 255)),
    ]
    # The rows above contain RGB triples for four columns.  Keep the source
    # explicit and deterministic; no image library or external asset is
    # involved in this transport-only test.
    raw = b"".join(b"\x00" + row for row in rows)
    png = b"\x89PNG\r\n\x1a\n"
    png += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(raw, level=9))
    png += _png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _sse_events(raw: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw.replace(b"\r\n", b"\n").split(b"\n\n"):
        data_lines = [line[5:].lstrip() for line in block.split(b"\n") if line.startswith(b"data:")]
        if not data_lines:
            continue
        data = b"\n".join(data_lines).strip()
        if not data or data == b"[DONE]":
            continue
        try:
            event = json.loads(data)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise TransportCanaryError(f"malformed SSE event: {exc}") from exc
        if isinstance(event, dict):
            events.append(event)
    return events


def _parse_completion(raw: bytes, content_type: str) -> dict[str, Any]:  # noqa: PLR0912
    """Extract final content, finish reason, and usage from one response."""

    events: list[dict[str, Any]]
    if "event-stream" in content_type.lower() or b"data:" in raw:
        events = _sse_events(raw)
    else:
        try:
            value = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise TransportCanaryError(f"completion response is not JSON/SSE: {exc}") from exc
        events = [value] if isinstance(value, dict) else []
    content: list[str] = []
    finish_reasons: list[str] = []
    usage: dict[str, Any] | None = None
    for event in events:
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choices = event.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                finish_reasons.append(finish)
            delta = choice.get("delta")
            message = choice.get("message")
            for item in (delta, message):
                if isinstance(item, Mapping) and isinstance(item.get("content"), str):
                    content.append(item["content"])
    final_content = "".join(content).strip()
    finish_reason = finish_reasons[-1] if finish_reasons else None
    if not final_content:
        raise TransportCanaryError("completion had no nonempty final content")
    if not finish_reason:
        raise TransportCanaryError("completion had no finish_reason")
    if not isinstance(usage, dict) or not usage:
        raise TransportCanaryError("completion had no usage object")
    return {
        "final_content": final_content,
        "final_content_sha256": hashlib.sha256(final_content.encode()).hexdigest(),
        "finish_reason": finish_reason,
        "usage": usage,
        "usage_observed": True,
        "event_count": len(events),
    }


def _solver_payload(kind: str, model: str, max_tokens: int) -> dict[str, Any]:
    if kind == "text":
        content: Any = (
            "This is a synthetic transport canary. Reply with a short confirmation "
            "that the text request was received. Do not call tools."
        )
    elif kind == "image":
        content = [
            {"type": "text", "text": "Describe this synthetic 4x4 color grid in one short sentence."},
            {"type": "image_url", "image_url": {"url": small_grid_png_data_url()}},
        ]
    else:
        raise ValueError(f"unknown synthetic solver kind: {kind}")
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def solver_main(kind: str, base_url: str, model: str, result_path: Path, max_tokens: int, exit_code: int = 0) -> int:
    """Issue one synthetic request; used as the supervisor's real child."""

    started = time.time()
    payload = _solver_payload(kind, model, max_tokens)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            raw = response.read()
            parsed = _parse_completion(raw, response.headers.get("Content-Type", ""))
        result = {
            "schema": "opencode-owned-tail-transport-solver-v1",
            "status": "completed" if exit_code == 0 else "failed",
            "kind": kind,
            "synthetic_only": True,
            "started_unix": started,
            "finished_unix": time.time(),
            "request": payload,
            "response_bytes": len(raw),
            **parsed,
        }
        _atomic_json(result_path, result)
        return exit_code
    except Exception as exc:
        _atomic_json(
            result_path,
            {
                "schema": "opencode-owned-tail-transport-solver-v1",
                "status": "failed",
                "kind": kind,
                "synthetic_only": True,
                "started_unix": started,
                "finished_unix": time.time(),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        return 70


def _solver_argv(
    *,
    solver_script: Path,
    kind: str,
    model: str,
    model_port: int,
    result_path: Path,
    max_tokens: int,
    exit_code: int,
) -> list[str]:
    return [
        sys.executable,
        str(solver_script),
        "--solver-kind",
        kind,
        "--base-url",
        f"http://127.0.0.1:{model_port}",
        "--model",
        model,
        "--result",
        str(result_path),
        "--max-tokens",
        str(max_tokens),
        "--exit-code",
        str(exit_code),
    ]


def build_transport_supervisor(
    *,
    server_spec: Mapping[str, Any],
    bundle: Path,
    output_root: Path,
    run_id: str = "opencode-owned-tail-transport-canary",
    server_argv: Sequence[str] | None = None,
    server_spec_path: Path | None = None,
    solver_script: Path | None = None,
    solver_exit_codes: Mapping[str, int] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> SharedServerSupervisor:
    """Build the existing supervisor with only synthetic transport jobs."""

    if not isinstance(server_spec, Mapping):
        raise TransportCanaryError("server spec must be an object")
    model = server_spec.get("model_id")
    port = server_spec.get("model_port")
    if not isinstance(model, str) or not model:
        raise TransportCanaryError("server spec requires model_id")
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise TransportCanaryError("server spec requires a valid model_port")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 8192:
        raise TransportCanaryError("synthetic output budget must be at least 8192 tokens")
    bundle = Path(bundle).resolve()
    output_root = Path(output_root).resolve()
    solver_script = Path(solver_script or Path(__file__)).resolve()
    _regular_file(solver_script, "solver script")
    capture_script = bundle / "scripts" / "opencode_captured_task.py"
    _regular_file(capture_script, "bundle capture wrapper")
    server_root = output_root / "owned_server"
    server_fingerprint = fingerprint(dict(server_spec))
    if server_argv is None:
        wrapper = bundle / "scripts" / "run_opencode_owned_server.py"
        _regular_file(wrapper, "owned server wrapper")
        spec_path = Path(server_spec_path or bundle / "SERVER_SPEC.json").resolve()
        _regular_file(spec_path, "SERVER_SPEC.json")
        server_argv = [
            sys.executable,
            str(wrapper),
            "--spec",
            str(spec_path),
            "--expected-fingerprint",
            server_fingerprint,
            "--run-id",
            run_id,
            "--output",
            str(server_root),
        ]
    failures = dict(solver_exit_codes or {})
    jobs: list[RegisteredJob] = []
    for kind in JOB_KINDS:
        job_root = output_root / "jobs" / kind
        solver = _solver_argv(
            solver_script=solver_script,
            kind=kind,
            model=model,
            model_port=port,
            result_path=job_root / "solver_result.json",
            max_tokens=max_tokens,
            exit_code=int(failures.get(kind, 0)),
        )
        job = RegisteredJob(
            job_id=f"transport-{kind}",
            experiment_id=run_id,
            arm="synthetic_transport",
            task_id=f"synthetic-{kind}",
            model_identity=model,
            server_fingerprint=server_fingerprint,
            argv=solver,
            output_root=job_root,
        )
        jobs.append(
            wrap_registered_job_with_capture(
                job,
                upstream_base_url=f"http://127.0.0.1:{port}",
                wrapper_script=capture_script,
                python_executable=sys.executable,
                drain_timeout_seconds=None,
            )
        )
    return SharedServerSupervisor(
        supervisor_id=run_id,
        pool_root=output_root / "slots",
        capacity=len(JOB_KINDS),
        model_identity=model,
        server_fingerprint=server_fingerprint,
        server_argv=list(server_argv),
        output_root=output_root / "supervisor",
        jobs=jobs,
        server_ready_file=server_root / "READY.json",
        server_shutdown_file=server_root / "STOPPED.json",
        server_ready_timeout_seconds=None,
        server_stop_timeout_seconds=240,
        poll_interval_seconds=0.05,
    )


def _job_checks(output_root: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for kind in JOB_KINDS:
        root = output_root / "jobs" / kind
        solver = _load_object(root / "solver_result.json", f"{kind} solver result")
        if solver.get("status") != "completed":
            raise TransportCanaryError(f"{kind} solver did not complete")
        if not solver.get("final_content") or not solver.get("finish_reason"):
            raise TransportCanaryError(f"{kind} solver result lacks final content/finish")
        if solver.get("finish_reason") == "length":
            raise TransportCanaryError(f"{kind} solver response was truncated at its output limit")
        if not isinstance(solver.get("usage"), Mapping) or not solver.get("usage"):
            raise TransportCanaryError(f"{kind} solver result lacks usage")
        marker = _load_object(root / "capture_drain.json", f"{kind} capture drain")
        if marker.get("capture_drain_observed") is not True:
            raise TransportCanaryError(f"{kind} capture did not drain")
        captures = sorted((root / "http_capture").glob("*/result.json"))
        if len(captures) != 1:
            raise TransportCanaryError(f"{kind} expected one capture result, found {len(captures)}")
        capture = _load_object(captures[0], f"{kind} capture result")
        if capture.get("complete") is not True or capture.get("usage_observed") is not True:
            raise TransportCanaryError(f"{kind} capture is incomplete or lacks usage")
        if not isinstance(capture.get("usage"), Mapping) or capture["usage"] != solver["usage"]:
            raise TransportCanaryError(f"{kind} solver and capture usage differ")
        checks.append(
            {
                "kind": kind,
                "solver_result": str(root / "solver_result.json"),
                "capture_result": str(captures[0]),
                "capture_drain": str(root / "capture_drain.json"),
                "finish_reason": solver["finish_reason"],
                "usage": solver["usage"],
                "capture_usage": capture.get("usage"),
                "response_bytes": capture.get("upstream_response_bytes"),
            }
        )
    return checks


def run_transport_canary(
    *,
    server_spec: Mapping[str, Any],
    bundle: Path,
    output_root: Path,
    run_id: str = "opencode-owned-tail-transport-canary",
    server_argv: Sequence[str] | None = None,
    server_spec_path: Path | None = None,
    solver_script: Path | None = None,
    solver_exit_codes: Mapping[str, int] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Run and verify the canary, preserving failure evidence."""

    output_root = Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise TransportCanaryError(f"canary output must be new and empty: {output_root}")
    supervisor = build_transport_supervisor(
        server_spec=server_spec,
        bundle=bundle,
        output_root=output_root,
        run_id=run_id,
        server_argv=server_argv,
        server_spec_path=server_spec_path,
        solver_script=solver_script,
        solver_exit_codes=solver_exit_codes,
        max_tokens=max_tokens,
    )
    started = time.time()
    previous_handlers, signal_state = _install_signal_handlers()
    try:
        try:
            result = supervisor.run()
            supervisor_result = result.as_dict()
            receipt: dict[str, Any] = {
                "schema": SCHEMA,
                "status": "failed",
                "synthetic_only": True,
                "run_id": run_id,
                "started_unix": started,
                "finished_unix": time.time(),
                "supervisor_result": supervisor_result,
            }
            if signal_state["interrupted"]:
                receipt["error"] = "interrupted; owned supervisor cleanup completed"
                receipt["interrupted"] = True
            elif result.status != "completed":
                receipt["error"] = result.failure_reason or "owned supervisor failed"
            else:
                receipt["checks"] = _job_checks(output_root)
                stopped = _load_object(output_root / "owned_server" / "STOPPED.json", "owned server shutdown")
                if stopped.get("shutdown_confirmed") is not True:
                    raise TransportCanaryError("owned server shutdown was not confirmed")
                receipt["server_shutdown"] = stopped
                receipt["status"] = "passed"
            _atomic_json(output_root / "TRANSPORT_CANARY_RECEIPT.json", receipt)
            return receipt
        except TransportCanaryInterrupted as exc:
            receipt = {
                "schema": SCHEMA,
                "status": "failed",
                "synthetic_only": True,
                "run_id": run_id,
                "started_unix": started,
                "finished_unix": time.time(),
                "interrupted": True,
                "error": str(exc),
            }
            _atomic_json(output_root / "TRANSPORT_CANARY_RECEIPT.json", receipt)
            raise TransportCanaryError(str(exc)) from exc
        except Exception as exc:
            receipt = {
                "schema": SCHEMA,
                "status": "failed",
                "synthetic_only": True,
                "run_id": run_id,
                "started_unix": started,
                "finished_unix": time.time(),
                "error": f"{type(exc).__name__}: {exc}",
            }
            _atomic_json(output_root / "TRANSPORT_CANARY_RECEIPT.json", receipt)
            raise
    finally:
        _restore_signal_handlers(previous_handlers)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-spec", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default="opencode-owned-tail-transport-canary")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        spec = _load_object(args.server_spec, "SERVER_SPEC.json")
        receipt = run_transport_canary(
            server_spec=spec,
            bundle=args.bundle,
            output_root=args.output,
            run_id=args.run_id,
            server_spec_path=args.server_spec,
            max_tokens=args.max_tokens,
        )
    except (TransportCanaryError, OSError, ValueError) as exc:
        print(f"owned-tail transport canary failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt.get("status") == "passed" else 1


if __name__ == "__main__":
    if "--solver-kind" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--solver-kind", choices=JOB_KINDS, required=True)
        parser.add_argument("--base-url", required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--result", type=Path, required=True)
        parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
        parser.add_argument("--exit-code", type=int, default=0)
        solver_args = parser.parse_args()
        raise SystemExit(
            solver_main(
                solver_args.solver_kind,
                solver_args.base_url,
                solver_args.model,
                solver_args.result,
                solver_args.max_tokens,
                solver_args.exit_code,
            )
        )
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "JOB_KINDS",
    "SCHEMA",
    "TransportCanaryError",
    "build_transport_supervisor",
    "run_transport_canary",
    "small_grid_png_data_url",
    "solver_main",
]
