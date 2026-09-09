#!/usr/bin/env python3
"""Run a small, model-free probe of the frozen OpenCode PRoot runtime.

The probe is deliberately independent of ARC data and real model servers.  A
local fake OpenAI-compatible endpoint asks the frozen OpenCode binary to read an
existing ``solver.py`` with ``bash cat`` and then replace that same file with
the native ``write`` tool.  The resulting receipt records the exact frozen
runtime hashes, tool sequence, and before/after file hashes.  It is intended to
make the PRoot path observation reproducible without changing a GPU job.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output"
DEFAULT_RUNTIME = DEFAULT_ARCHIVE / "qwen38-runtime"
DEFAULT_TRACE = DEFAULT_ARCHIVE / "opencode-workspaces/scratch_16de56c4/.sandbox/solver.events.jsonl"
EXPECTED_REPLACEMENT = "def transform(grid):\n    return grid\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def version_output(path: Path, *args: str) -> dict[str, Any]:
    """Capture a small frozen-binary version probe without failing the receipt."""
    try:
        completed = subprocess.run(
            [str(path), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _sse_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "probe-completion",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "probe-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return ("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode()


def _tool_call(name: str, call_id: str, arguments: dict[str, Any]) -> bytes:
    return _sse_chunk(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
    ) + _sse_chunk({}, "tool_calls") + b"data: [DONE]\n\n"


def _final_text(text: str) -> bytes:
    return _sse_chunk({"role": "assistant", "content": text}) + _sse_chunk({}, "stop") + b"data: [DONE]\n\n"


class _FakeState:
    def __init__(self, *, native_tools_verified: bool = False) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.native_tools_verified = native_tools_verified


class _FakeHandler(http.server.BaseHTTPRequestHandler):
    state: _FakeState

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400, "invalid JSON")
            return
        self.state.requests.append({"headers": dict(self.headers), "payload": payload})
        with self.state.lock:
            number = len(self.state.requests)
        # Keep response sequencing separate so a retry cannot accidentally turn
        # into a write. The default branch preserves the historical diagnostic
        # (bash read -> native write); the opt-in branch exercises native read
        # before mutation and a final bash verification.
        if self.state.native_tools_verified and number == 1:
            body = _tool_call("read", "probe-read", {"filePath": "/workspace/solver.py"})
        elif self.state.native_tools_verified and number == 2:
            body = _tool_call(
                "write",
                "probe-write",
                {"filePath": "/workspace/solver.py", "content": EXPECTED_REPLACEMENT},
            )
        elif self.state.native_tools_verified and number == 3:
            body = _tool_call("bash", "probe-bash", {"command": "cat solver.py"})
        elif number == 1:
            body = _tool_call("bash", "probe-bash", {"command": "cat solver.py"})
        elif number == 2:
            body = _tool_call(
                "write",
                "probe-write",
                {"filePath": "/workspace/solver.py", "content": EXPECTED_REPLACEMENT},
            )
        else:
            body = _final_text("probe complete")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _start_fake_server(state: _FakeState) -> tuple[http.server.ThreadingHTTPServer, threading.Thread]:
    class Server(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    class Handler(_FakeHandler):
        pass

    Handler.state = state
    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, name="opencode-probe-fake-api", daemon=True)
    thread.start()
    return server, thread


def validate_replacement(
    *,
    before: str,
    after: str,
    tool_sequence: list[str],
    bash_output: str,
    write_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return strict evidence flags for an existing-file replacement."""
    metadata = (write_event or {}).get("state", {}).get("metadata", {})
    return {
        "bash_read_after_start": tool_sequence[:1] == ["bash"],
        "bash_read_observed_existing_content": before in bash_output,
        "native_write_followed_bash": tool_sequence[:2] == ["bash", "write"],
        "native_write_did_not_require_native_read": (
            tool_sequence[:2] == ["bash", "write"]
            and not any(tool in {"read", "edit"} for tool in tool_sequence)
        ),
        "native_write_replaced_existing_file": before != after and after == EXPECTED_REPLACEMENT,
        "native_write_metadata_exists": metadata.get("exists") is True,
        "native_read_or_edit_used": any(tool in {"read", "edit"} for tool in tool_sequence),
    }


def validate_native_tools_replacement(
    *,
    before: str,
    after: str,
    tool_sequence: list[str],
    read_output: str,
    bash_output: str,
    write_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return strict evidence for the opt-in native read/write/bash path."""
    metadata = (write_event or {}).get("state", {}).get("metadata", {})
    return {
        "native_read_after_start": tool_sequence[:1] == ["read"],
        "native_read_observed_existing_content": before in read_output,
        "native_write_followed_native_read": tool_sequence[:2] == ["read", "write"],
        "bash_verified_after_native_write": (
            tool_sequence[:3] == ["read", "write", "bash"]
            and after in bash_output
        ),
        "native_write_replaced_existing_file": before != after and after == EXPECTED_REPLACEMENT,
        "native_write_metadata_exists": metadata.get("exists") is True,
    }


def _parse_events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _tool_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("type") == "tool_use"]


def run_probe(
    *,
    opencode: Path,
    proot: Path,
    bwrap: Path | None = None,
    baseline_trace: Path | None = None,
    timeout_s: float = 45.0,
    native_tools_verified: bool = False,
) -> dict[str, Any]:
    """Run the PRoot probe and return a JSON-serializable evidence receipt."""
    from src.modules.opencode_arc_runner import (
        PROOT_HARDENED_SHELL_TOOL_NOTICE,
        PROOT_NATIVE_TOOLS_VERIFIED_NOTICE,
        PROOT_NETWORK_POLICY,
        build_proot_sandbox_command,
        enforce_proot_agent_permissions,
        proot_launcher_env,
    )

    for path in (opencode, proot):
        if not path.is_file():
            raise FileNotFoundError(path)
    state = _FakeState(native_tools_verified=native_tools_verified)
    server, _server_thread = _start_fake_server(state)
    scratch_parent = Path(tempfile.mkdtemp(prefix="opencode-proot-native-tools-"))
    # The production PRoot launcher drops the tracee to nobody and verifies
    # every parent directory's execute bit before binding the workspace.
    scratch_parent.chmod(0o755)
    scratch = scratch_parent / "workspace"
    scratch.mkdir()
    for relative in (".home", ".config", ".cache", ".local/share", ".tmp"):
        (scratch / relative).mkdir(parents=True)
    before = "stub solver before native write\n"
    (scratch / "solver.py").write_text(before, encoding="utf-8")
    (scratch / "README.md").write_text("PRoot native-tool probe\n", encoding="utf-8")
    port = server.server_address[1]
    (scratch / "opencode.json").write_text(
        json.dumps(
            {
                "model": "probe/test",
                "provider": {
                    "probe": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "offline probe fake endpoint",
                        "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                        "models": {"test": {"name": "probe", "limit": {"context": 8192, "output": 2048}}},
                    }
                },
                "permission": {
                    "*": "allow",
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "write": "allow",
                    "external_directory": "deny",
                    "webfetch": "deny",
                    "websearch": "deny",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    config_before = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
    shell_allowed = enforce_proot_agent_permissions(
        scratch,
        allow_hardened_shell=True,
        proot_native_tools_verified=native_tools_verified,
    )
    config_after = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
    # OpenCode 1.18.21 classifies its native write tool under the ``edit``
    # permission.  The production guard deliberately retains edit=allow so
    # write remains available while the prompt steers the model away from the
    # broken native edit operation.
    config_for_probe = json.loads(json.dumps(config_after))
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=[
            "/opt/opencode",
            "run",
            "--pure",
            "--dir",
            "/workspace",
            "--model",
            "probe/test",
            "--variant",
            "xhigh",
            "--auto",
            "--format",
            "json",
            "--title",
            "proot-native-tools-probe",
            (
                (
                    "Use the native read tool to inspect solver.py, then use the native write tool "
                    "to replace it, and finally use bash to print the resulting file.\n\n"
                    + PROOT_NATIVE_TOOLS_VERIFIED_NOTICE
                )
                if native_tools_verified
                else (
                    "Use bash to read solver.py, then replace that existing file with the write tool. "
                    "Do not use the native read or edit tools.\n\n" + PROOT_HARDENED_SHELL_TOOL_NOTICE
                )
            ),
        ],
        proot_bin=str(proot),
        extra_binds=((opencode, "/opt/opencode"),),
        network_policy=PROOT_NETWORK_POLICY,
        expose_host_proc_to_trusted_command=True,
    )
    start = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=scratch,
            env=proot_launcher_env(),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        completed = subprocess.CompletedProcess(command, 124, exc.stdout or "", exc.stderr or "")
        timed_out = True
    elapsed = time.monotonic() - start
    server.shutdown()
    after = (scratch / "solver.py").read_text(encoding="utf-8")
    events = _parse_events(completed.stdout)
    tool_events = _tool_events(events)
    tool_sequence = [str(event.get("part", {}).get("tool")) for event in tool_events]
    bash_outputs = [
        str(event.get("part", {}).get("state", {}).get("output", ""))
        for event in tool_events
        if event.get("part", {}).get("tool") == "bash"
    ]
    read_outputs = [
        str(event.get("part", {}).get("state", {}).get("output", ""))
        for event in tool_events
        if event.get("part", {}).get("tool") == "read"
    ]
    write_event = next(
        (event.get("part") for event in tool_events if event.get("part", {}).get("tool") == "write"),
        None,
    )
    receipt: dict[str, Any] = {
        "schema": "opencode_proot_native_tools_probe.v1",
        "created_unix": time.time(),
        "model_server": "local fake OpenAI-compatible SSE endpoint; no real model",
        "artifacts": {
            "opencode": {
                "path": str(opencode),
                "sha256": sha256_file(opencode),
                "version": version_output(opencode, "--version"),
            },
            "proot": {
                "path": str(proot),
                "sha256": sha256_file(proot),
                "version": version_output(proot, "--version"),
            },
        },
        "baseline_trace": None,
        "probe": {
            "sandbox": "PRoot",
            "returncode": completed.returncode,
            "timed_out": timed_out,
            "elapsed_seconds": elapsed,
            "command": command,
            "shell_allowed": shell_allowed,
            "native_tools_verified": native_tools_verified,
            "permission_before": config_before["permission"],
            "permission_after": config_after["permission"],
            "permission_for_probe": config_for_probe["permission"],
            "tool_sequence": tool_sequence,
            "fake_model_requests": len(state.requests),
            "solver_before": before,
            "solver_after": after,
            "solver_before_sha256": hashlib.sha256(before.encode()).hexdigest(),
            "solver_after_sha256": hashlib.sha256(after.encode()).hexdigest(),
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-4000:],
            "validation": (
                validate_native_tools_replacement(
                    before=before,
                    after=after,
                    tool_sequence=tool_sequence,
                    read_output="\n".join(read_outputs),
                    bash_output="\n".join(bash_outputs),
                    write_event=write_event,
                )
                if native_tools_verified
                else validate_replacement(
                    before=before,
                    after=after,
                    tool_sequence=tool_sequence,
                    bash_output="\n".join(bash_outputs),
                    write_event=write_event,
                )
            ),
        },
    }
    if bwrap is not None and bwrap.is_file():
        receipt["artifacts"]["bwrap"] = {
            "path": str(bwrap),
            "sha256": sha256_file(bwrap),
            "version": version_output(bwrap, "--version"),
            "used_by_probe": False,
        }
    if baseline_trace is not None and baseline_trace.is_file():
        raw = baseline_trace.read_text(encoding="utf-8", errors="replace")
        native_read_errors = [
            line for line in raw.splitlines() if '"tool":"read"' in line and '"status":"error"' in line
        ]
        receipt["baseline_trace"] = {
            "path": str(baseline_trace),
            "sha256": sha256_file(baseline_trace),
            "native_read_error_count": len(native_read_errors),
            "native_read_error_excerpt": native_read_errors[0][:500] if native_read_errors else None,
        }
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_RUNTIME / "opencode")
    parser.add_argument("--proot", type=Path, default=DEFAULT_RUNTIME / "proot")
    parser.add_argument("--bwrap", type=Path, default=DEFAULT_RUNTIME / "bwrap")
    parser.add_argument("--baseline-trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument(
        "--native-tools-verified",
        action="store_true",
        help="Run the opt-in native read -> write -> bash verifier after its runtime smoke passed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval_out/opencode_proot_native_tools_probe_20260907.json",
    )
    args = parser.parse_args()
    receipt = run_probe(
        opencode=args.opencode.resolve(),
        proot=args.proot.resolve(),
        bwrap=args.bwrap.resolve() if args.bwrap.is_file() else None,
        baseline_trace=args.baseline_trace.resolve() if args.baseline_trace.is_file() else None,
        native_tools_verified=args.native_tools_verified,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    validation = receipt["probe"]["validation"]
    return (
        0
        if validation["native_write_replaced_existing_file"]
        and (
            validation.get("bash_read_observed_existing_content", False)
            or validation.get("native_read_observed_existing_content", False)
        )
        and (
            not args.native_tools_verified
            or validation.get("bash_verified_after_native_write", False)
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
