#!/usr/bin/env python3
"""CPU-only native OpenCode canary for the persistent training REPL tool.

This is a transport and lifecycle test, not an ARC evaluation.  A real
OpenCode binary runs in the existing Bubblewrap/loopback-relay harness against
a deterministic streaming OpenAI-compatible endpoint.  The endpoint asks for
two calls to ``arc_training_repl``: the first stores a marker and the second
prints it.  The canary checks the tool advertisement, both dispatches, the
tool result in the following model request, and the final marker text.

Only a synthetic training-only workspace is used.  The script writes a
failure receipt as well as a success receipt; presence of a socket, journal,
or output file is never treated as proof that the tool ran.
"""

from __future__ import annotations

import argparse
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import tempfile
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import arc_opencode_repl_tool as repl_tool  # noqa: E402
from scripts.eval_opencode_precommit_reconcile_arc2 import (  # noqa: E402
    create_host_fixture,
    protected_fixture_mutations,
)
from src.modules import opencode_arc_runner as harness  # noqa: E402


SCHEMA = "opencode-native-repl-tool-canary-v1"
MODEL_ID = "native-repl-canary"
MARKER = "persistent-repl-marker-20260908"
FIRST_CODE = f"marker = {MARKER!r}"
SECOND_CODE = "print(marker)"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(payload)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text", item.get("content", ""))))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if value is None:
        return ""
    return str(value)


def _tool_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        return []
    return [message for message in messages if isinstance(message, dict) and message.get("role") == "tool"]


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    @property
    def fake(self) -> "_FakeOpenAIServer":
        return self.server  # type: ignore[return-value]

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, chunks: list[dict[str, Any]]) -> None:
        body = b"".join(
            b"data: " + json.dumps(chunk, separators=(",", ":")).encode("utf-8") + b"\n\n"
            for chunk in chunks
        ) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
            return
        self._json({"ok": True})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(max(0, length))
            payload = json.loads(raw or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self.fake.protocol_errors.append(f"invalid provider request: {type(exc).__name__}")
            self._json({"error": "invalid JSON"}, 400)
            return
        if not isinstance(payload, dict):
            self.fake.protocol_errors.append("provider request was not an object")
            self._json({"error": "request must be an object"}, 400)
            return
        self.fake.requests.append(payload)
        messages = payload.get("messages")
        tool_messages = _tool_messages(messages)
        advertised = {
            str(tool.get("function", {}).get("name"))
            for tool in (payload.get("tools") or [])
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
        }
        self.fake.advertised_tool_names.update(advertised)
        turn = len(tool_messages)
        if turn == 0:
            arguments = {"code": FIRST_CODE, "operation": "cell"}
            call_id = "call_repl_store_marker"
            self.fake.response_plan.append({"turn": turn, "kind": "tool", "arguments": arguments})
            self._sse(self._tool_call_chunks(call_id, arguments))
            return
        if turn == 1:
            if not tool_messages:
                self.fake.protocol_errors.append("missing first tool message")
            self.fake.first_tool_result_in_next_request = _content_text(tool_messages[0].get("content"))
            arguments = {"code": SECOND_CODE, "operation": "cell"}
            call_id = "call_repl_print_marker"
            self.fake.response_plan.append({"turn": turn, "kind": "tool", "arguments": arguments})
            self._sse(self._tool_call_chunks(call_id, arguments))
            return
        if turn == 2:
            self.fake.second_tool_result_in_next_request = _content_text(tool_messages[-1].get("content"))
            self.fake.response_plan.append({"turn": turn, "kind": "final"})
            self._sse(
                [
                    {
                        "id": "chatcmpl-repl-final",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": f"Observed {MARKER}."},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-repl-final",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                    },
                ]
            )
            return
        self.fake.protocol_errors.append(f"unexpected extra tool turn {turn}")
        self._json({"error": "unexpected extra turn"}, 400)

    def _tool_call_chunks(self, call_id: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": f"chatcmpl-repl-{call_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": repl_tool.TOOL_NAME,
                                        "arguments": json.dumps(arguments, separators=(",", ":")),
                                    },
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"chatcmpl-repl-{call_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
            },
        ]


class _FakeOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _FakeOpenAIHandler)
        self.requests: list[dict[str, Any]] = []
        self.response_plan: list[dict[str, Any]] = []
        self.protocol_errors: list[str] = []
        self.advertised_tool_names: set[str] = set()
        self.first_tool_result_in_next_request: str | None = None
        self.second_tool_result_in_next_request: str | None = None
        self.thread = threading.Thread(target=self.serve_forever, name="native-repl-canary-provider", daemon=True)

    def __enter__(self) -> "_FakeOpenAIServer":
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _matching_repl_processes(workspace: Path | None = None) -> set[int]:
    """Find REPL servers whose sandbox root contains this canary workspace.

    A global ``arc_training_repl.py --server`` scan would be unsafe when the
    workstation is running another training task.  Bubblewrap exposes the
    mounted workspace through ``/proc/<pid>/root/workspace`` even when the
    server uses a private PID namespace, so matching the synthetic
    ``arc_data.json`` hash gives us an owned-process boundary.
    """
    if workspace is None:
        return set()
    try:
        expected_data_sha256 = _sha256_file(workspace / "arc_data.json")
    except OSError:
        return set()
    found: set[int] = set()
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            continue
        if b"arc_training_repl.py" not in raw or b"--server" not in raw:
            continue
        try:
            candidate = entry / "root" / "workspace" / "arc_data.json"
            if _sha256_file(candidate) == expected_data_sha256:
                found.add(int(entry.name))
        except OSError:
            # A host-visible cwd is a safe fallback for non-Bubblewrap runs;
            # it remains exact to this workspace and never becomes global.
            with contextlib.suppress(OSError):
                cwd = Path(os.readlink(entry / "cwd")).resolve()
                if cwd == workspace.resolve():
                    found.add(int(entry.name))
    return found


def _cleanup_repl_servers(workspace: Path, before: set[int]) -> dict[str, Any]:
    after = _matching_repl_processes(workspace)
    owned = sorted(after - before)
    terminated: list[int] = []
    failures: list[str] = []
    for pid in owned:
        try:
            os.kill(pid, signal.SIGTERM)
            terminated.append(pid)
        except ProcessLookupError:
            terminated.append(pid)
        except OSError as exc:
            failures.append(f"pid {pid}: {type(exc).__name__}")
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not (set(owned) & _matching_repl_processes(workspace)):
            break
        time.sleep(0.05)
    remaining = sorted(set(owned) & _matching_repl_processes(workspace))
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            failures.append(f"pid {pid} kill: {type(exc).__name__}")
    return {"before": sorted(before), "owned": owned, "terminated": terminated, "remaining": remaining, "errors": failures}


def _workspace_training_only(workspace: Path) -> dict[str, Any]:
    data_path = workspace / "arc_data.json"
    try:
        data = json.loads(data_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"arc_data: {type(exc).__name__}"}
    if not isinstance(data, dict) or set(data) != {"train"} or not isinstance(data.get("train"), list):
        return {"ok": False, "keys": sorted(data) if isinstance(data, dict) else None}
    return {
        "ok": True,
        "keys": sorted(data),
        "training_pair_count": len(data["train"]),
        "arc_data_sha256": _sha256_file(data_path),
        "query_inputs_present": any(key.startswith("test") for key in data),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode-bin", type=Path, default=Path("/home/jcole75/.opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", type=Path, default=Path("/usr/bin/bwrap"))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval_out/opencode_native_repl_tool_20260908/RECEIPT.json",
    )
    parser.add_argument("--workspace", type=Path, help="Existing empty workspace path to retain for inspection")
    parser.add_argument("--keep-workspace", action="store_true", help="Retain an auto-created temporary workspace")
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument(
        "--sandbox-network-mode",
        choices=("landlock", "isolated"),
        default="isolated",
        help="Native sandbox route; Landlock uses the existing host loopback bridge",
    )
    return parser.parse_args()


def main() -> int:  # noqa: PLR0915
    args = _parse_args()
    output = args.output.expanduser().resolve()
    output_dir = output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    before_repl: set[int] = set()
    workspace: Path | None = None
    temporary_workspace_path: Path | None = None
    provider: _FakeOpenAIServer | None = None
    result: dict[str, Any] | None = None
    content = ""
    trace: list[dict[str, Any]] = []
    errors: list[str] = []
    seed_receipt: dict[str, Any] | None = None
    host_fixture: dict[str, Any] | None = None
    fixture_mutations_after: list[dict[str, Any]] = []
    try:
        if not args.opencode_bin.is_file():
            raise FileNotFoundError(f"OpenCode binary not found: {args.opencode_bin}")
        if not args.bwrap_bin.is_file():
            raise FileNotFoundError(f"Bubblewrap binary not found: {args.bwrap_bin}")
        if args.workspace is None:
            temporary_workspace_path = Path(
                tempfile.mkdtemp(prefix="opencode-native-repl-canary-", dir=str(output_dir))
            )
            workspace = temporary_workspace_path
        else:
            workspace = args.workspace.expanduser().resolve()
            workspace.mkdir(parents=True, exist_ok=False)
        with _FakeOpenAIServer() as provider:
            base_url = f"http://127.0.0.1:{provider.server_address[1]}"
            task = {"train": [{"input": [[1]], "output": [[1]]}, {"input": [[2]], "output": [[2]]}]}
            harness.seed_task_code_workspace(
                task,
                workspace,
                base_url=base_url,
                model_id=MODEL_ID,
                include_test_inputs=False,
            )
            # The evaluator's protected-fixture preflight seeds the schema
            # before the Landlock bridge temporarily rewrites provider URLs.
            # Keep this canary on the same normal native path; without it,
            # OpenCode may try to mutate the protected config during startup.
            config_path = workspace / "opencode.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.setdefault("$schema", "https://opencode.ai/config.json")
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            repl_source = ROOT / "scripts/arc_training_repl.py"
            target_source = workspace / repl_source.name
            target_source.write_bytes(repl_source.read_bytes())
            rlm_source = ROOT / "scripts/arc_rlm_support.py"
            (workspace / rlm_source.name).write_bytes(rlm_source.read_bytes())
            (workspace / "rlm_config.json").write_text(
                json.dumps(
                    {
                        "base_url": base_url,
                        "model_id": MODEL_ID,
                        "deadline_unix": None,
                        "native_repl_tool": True,
                        "repl_state_ledger": False,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            seed_receipt = repl_tool.seed_native_repl_tool(workspace)
            host_fixture = create_host_fixture(workspace)
            before_repl = _matching_repl_processes(workspace)
            # Landlock keeps the host environment rather than Bubblewrap's
            # --clearenv. Pin OpenCode's config directory to the mounted
            # fixture and disable its optional online model catalog so a host
            # ~/.opencode config cannot divert this offline canary.
            env_keys = ("OPENCODE_CONFIG_DIR", "OPENCODE_DISABLE_MODELS_FETCH")
            env_before = {key: os.environ.get(key) for key in env_keys}
            os.environ["OPENCODE_CONFIG_DIR"] = str(workspace / ".config" / "opencode")
            os.environ["OPENCODE_DISABLE_MODELS_FETCH"] = "1"
            try:
                result, content, trace = harness.run_opencode_agent(
                    workspace,
                    base_url=base_url,
                    model=f"llama.cpp/{MODEL_ID}",
                    timeout_s=max(1.0, float(args.timeout_seconds)),
                    opencode_bin=str(args.opencode_bin),
                    sandbox=True,
                    bwrap_bin=str(args.bwrap_bin),
                    prompt=(
                        repl_tool.TOOL_INSTRUCTION
                        + "\nCall the custom tool exactly twice. First use operation=cell with code "
                        + repr(FIRST_CODE)
                        + "; then use operation=cell with code "
                        + repr(SECOND_CODE)
                        + ". After the second result, answer with the marker. Do not use other tools."
                    ),
                    variant="xhigh",
                    sandbox_network_mode=args.sandbox_network_mode,
                    landlock_rlm_bridge=(args.sandbox_network_mode == "landlock"),
                    rlm_budget_path=workspace / ".rlm-call-count",
                    rlm_deadline_unix=float("inf"),
                )
            finally:
                for key, value in env_before.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            fixture_mutations_after = protected_fixture_mutations(workspace, host_fixture)
            if fixture_mutations_after:
                errors.append("protected fixture changed during native OpenCode run")
            # run_opencode_agent kills its OpenCode process group on timeout,
            # but a normal OpenCode exit does not own the persistent REPL
            # server's lifecycle.  Clean up only new matching server shapes.
            cleanup = _cleanup_repl_servers(workspace, before_repl)
            if cleanup["errors"] or cleanup["remaining"]:
                errors.append("persistent REPL server cleanup was incomplete")
        training_only = _workspace_training_only(workspace)
        if not training_only.get("ok"):
            errors.append("workspace is not training-only")
        if repl_tool.TOOL_NAME not in provider.advertised_tool_names:  # type: ignore[union-attr]
            errors.append("custom REPL tool was not advertised by the provider request")
        if len(provider.response_plan) < 3:  # type: ignore[union-attr]
            errors.append("provider did not observe two tool turns and a final turn")
        if provider.first_tool_result_in_next_request is None:  # type: ignore[union-attr]
            errors.append("first tool output did not reach the next model request")
        if provider.second_tool_result_in_next_request is None:  # type: ignore[union-attr]
            errors.append("second tool output did not reach the final model request")
        if MARKER not in (provider.second_tool_result_in_next_request or ""):  # type: ignore[union-attr]
            errors.append("second REPL result did not contain the persisted marker")
        if MARKER not in content:
            errors.append("final OpenCode content did not contain the persisted marker")
        tool_trace_names = [str(item.get("name")) for item in trace if isinstance(item, dict)]
        if tool_trace_names.count(repl_tool.TOOL_NAME) < 2:
            errors.append("native OpenCode trace did not contain two REPL tool calls")
        if provider.protocol_errors:  # type: ignore[union-attr]
            errors.extend(provider.protocol_errors)  # type: ignore[union-attr]
    except Exception as exc:  # always publish an honest receipt
        errors.append(f"{type(exc).__name__}: {exc}")
        training_only = _workspace_training_only(workspace) if workspace is not None else {"ok": False}
        if workspace is not None:
            cleanup = _cleanup_repl_servers(workspace, before_repl)
        else:
            cleanup = {"before": [], "owned": [], "terminated": [], "remaining": [], "errors": []}
    finally:
        if provider is not None:
            # The context manager normally shuts it down before this point.
            with contextlib.suppress(Exception):
                provider.shutdown()
        if temporary_workspace_path is not None and not args.keep_workspace:
            shutil.rmtree(temporary_workspace_path, ignore_errors=True)
    finished = time.time()
    if workspace is None:
        workspace_display = None
    else:
        workspace_display = str(workspace)
    if "cleanup" not in locals():
        cleanup = (
            _cleanup_repl_servers(workspace, before_repl)
            if workspace is not None
            else {"before": [], "owned": [], "terminated": [], "remaining": [], "errors": []}
        )
    requests = provider.requests if provider is not None else []
    request_path = output_dir / "REQUESTS.json"
    result_path = output_dir / "MODEL_RESULT.json"
    _atomic_json(request_path, requests)
    _atomic_json(result_path, {"result": result, "content": content, "trace": trace})
    receipt = {
        "schema": SCHEMA,
        "status": "PASS" if not errors else "FAIL",
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": round(finished - started, 3),
        "cpu_only": True,
        "gpu_requests": 0,
        "opencode": {
            "path": str(args.opencode_bin),
            "sha256": _sha256_file(args.opencode_bin) if args.opencode_bin.is_file() else None,
        },
        "bubblewrap": {
            "path": str(args.bwrap_bin),
            "sha256": _sha256_file(args.bwrap_bin) if args.bwrap_bin.is_file() else None,
        },
            "sandbox": {
                "enabled": True,
                "network_mode": args.sandbox_network_mode,
                "runner": "Bubblewrap + host loopback relay",
                "landlock_rlm_bridge": args.sandbox_network_mode == "landlock",
            },
        "repl_tool": {
            "name": repl_tool.TOOL_NAME,
            "source_sha256": _sha256_bytes(repl_tool.TOOL_SOURCE.encode("utf-8")),
            "instruction_sha256": _sha256_bytes(repl_tool.TOOL_INSTRUCTION.encode("utf-8")),
            "seed_receipt": seed_receipt,
        },
        "workspace": {
            "path": workspace_display,
            "retained": bool(workspace is not None and workspace.exists()),
            "training_only": training_only,
        },
        "provider": {
            "requests": len(requests),
            "advertised_tool_names": sorted(provider.advertised_tool_names) if provider is not None else [],
            "response_plan": provider.response_plan if provider is not None else [],
            "first_tool_result_in_next_request": provider.first_tool_result_in_next_request if provider else None,
            "second_tool_result_in_next_request": provider.second_tool_result_in_next_request if provider else None,
            "protocol_errors": provider.protocol_errors if provider is not None else [],
            "requests_artifact": str(request_path),
        },
        "execution": {
            "marker": MARKER,
            "first_code": FIRST_CODE,
            "second_code": SECOND_CODE,
            "tool_trace_names": [str(item.get("name")) for item in trace if isinstance(item, dict)],
            "model_result_artifact": str(result_path),
            "model_result": result,
            "final_content": content,
            "trace": trace,
        },
        "repl_cleanup": cleanup,
        "protected_fixture": {
            "created": host_fixture is not None,
            "host_fixture_dir": host_fixture.get("host_fixture_dir") if host_fixture else None,
            "protected_files": host_fixture.get("protected_files", []) if host_fixture else [],
            "mutations_after_run": fixture_mutations_after,
        },
        "errors": errors,
    }
    _atomic_json(output, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
