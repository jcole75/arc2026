#!/usr/bin/env python3
"""CPU-only OpenCode canary for the external scratch-directory permission fix.

This is a transport and sandbox-policy test, not an ARC evaluation.  A real
OpenCode 1.18.21 binary runs against a deterministic loopback OpenAI-compatible
provider.  The scripted provider asks OpenCode to create a scratch directory,
write one file, attempt two forbidden writes, read the permitted file back, and
stop.  The receipt records the actual tool trace and tool results.

The two backends have intentionally different filesystem evidence:

* Bubblewrap's guest ``/tmp`` is an ephemeral tmpfs.  The allowed target is
  ``/tmp/opencode/analysis.txt`` and its successful read-back is the durable
  evidence after the process exits.
* Landlock has no guest tmpfs or ``/workspace`` mount alias. The allowed target
  is ``.tmp/opencode/analysis.txt`` under the real host workspace directory;
  the host file is checked after the run. The ``/tmp/opencode`` target is
  included as an OS-level denial.

Only a synthetic training-only ARC-shaped file is supplied.  No model weights,
GPU, query labels, or non-loopback network are used.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules import opencode_arc_runner as harness  # noqa: E402


SCHEMA = "opencode-external-scratch-permission-canary-v1"
MODEL_ID = "external-scratch-permission-canary"
TARGET_TEXT = "ARC_PERMISSION_CANARY=allowed-write\n"
DENIED_TEXT = "ARC_PERMISSION_CANARY=must-not-write\n"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def content_text(value: Any) -> str:
    """Normalize OpenAI tool-message content for audit and matching."""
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


def normalize_tool_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"tool arguments are not an object: {value!r}")


def backend_plan(network_mode: str, workspace: Path | None = None) -> dict[str, Any]:
    """Return the synthetic tool plan and backend-specific evidence paths."""
    if network_mode == "isolated":
        target = "/tmp/opencode/analysis.txt"
        denied_paths = [
            "/tmp/opencode-sibling/blocked.txt",
            "/tmp/outside-scratch.txt",
        ]
        mkdir_command = "mkdir -p /tmp/opencode /tmp/opencode-sibling"
        read_command = f"cat {target}"
        evidence = "guest_tmpfs_readback"
    elif network_mode == "landlock":
        # Landlock does not create a mount namespace.  OpenCode therefore
        # matches permissions against the real host workspace path, while the
        # model-facing /workspace alias is only valid in the Bubblewrap path.
        if workspace is None:
            target = ".tmp/opencode/analysis.txt"
            scratch_dir = ".tmp/opencode"
        else:
            target = str((workspace / ".tmp/opencode/analysis.txt").resolve())
            scratch_dir = str((workspace / ".tmp/opencode").resolve())
        denied_paths = [
            "/tmp/opencode/analysis.txt",
            "/tmp/opencode-sibling/blocked.txt",
        ]
        mkdir_command = f"mkdir -p {scratch_dir}"
        read_command = f"cat {target}"
        evidence = "workspace_file_and_tmp_os_denial"
    else:
        raise ValueError(f"unsupported network mode: {network_mode!r}")
    return {
        "network_mode": network_mode,
        "target_path": target,
        "denied_paths": denied_paths,
        "mkdir_command": mkdir_command,
        "read_command": read_command,
        "evidence_kind": evidence,
    }


def _sse_chunk(
    *,
    delta: dict[str, Any],
    model: str = MODEL_ID,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": "chatcmpl-external-scratch-canary",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        result["usage"] = usage
    return result


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    @property
    def fake(self) -> "FakeOpenAIServer":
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
            self.fake.protocol_errors.append(f"invalid request: {type(exc).__name__}")
            self._json({"error": "invalid JSON"}, 400)
            return
        if not isinstance(payload, dict):
            self.fake.protocol_errors.append("request was not an object")
            self._json({"error": "request must be an object"}, 400)
            return
        self.fake.requests.append(payload)
        self.fake.advertised_tools.update(
            str(tool.get("function", {}).get("name"))
            for tool in (payload.get("tools") or [])
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
        )
        messages = payload.get("messages")
        tool_messages = [
            message
            for message in (messages if isinstance(messages, list) else [])
            if isinstance(message, dict) and message.get("role") == "tool"
        ]
        for message in tool_messages[len(self.fake.seen_tool_messages) :]:
            self.fake.seen_tool_messages.append(
                {
                    "tool_call_id": message.get("tool_call_id"),
                    "content": content_text(message.get("content")),
                }
            )
        turn = len(tool_messages)
        plan = self.fake.plan
        if turn == 0:
            arguments = {"command": plan["mkdir_command"], "description": "Create canary scratch directory"}
            self.fake.response_plan.append({"turn": turn, "tool": "bash", "arguments": arguments})
            self._tool_call("bash", "canary-mkdir", arguments)
            return
        if turn == 1:
            arguments = {"filePath": plan["target_path"], "content": TARGET_TEXT}
            self.fake.response_plan.append({"turn": turn, "tool": "write", "arguments": arguments})
            self._tool_call("write", "canary-allowed-write", arguments)
            return
        if turn == 2:
            arguments = {"filePath": plan["denied_paths"][0], "content": DENIED_TEXT}
            self.fake.response_plan.append({"turn": turn, "tool": "write", "arguments": arguments})
            self._tool_call("write", "canary-denied-sibling-or-tmp", arguments)
            return
        if turn == 3:
            arguments = {"filePath": plan["denied_paths"][1], "content": DENIED_TEXT}
            self.fake.response_plan.append({"turn": turn, "tool": "write", "arguments": arguments})
            self._tool_call("write", "canary-denied-outside", arguments)
            return
        if turn == 4:
            arguments = {"command": plan["read_command"], "description": "Verify allowed scratch write"}
            self.fake.response_plan.append({"turn": turn, "tool": "bash", "arguments": arguments})
            self._tool_call("bash", "canary-readback", arguments)
            return
        if turn == 5:
            self.fake.response_plan.append({"turn": turn, "final": True})
            self._final("permission canary complete")
            return
        self.fake.protocol_errors.append(f"unexpected tool turn {turn}")
        self._json({"error": "unexpected tool turn"}, 400)

    def _tool_call(self, name: str, call_id: str, arguments: dict[str, Any]) -> None:
        self._sse(
            [
                _sse_chunk(
                    delta={
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(arguments, separators=(",", ":")),
                                },
                            }
                        ],
                    },
                ),
                _sse_chunk(delta={}, finish_reason="tool_calls", usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}),
            ]
        )

    def _final(self, text: str) -> None:
        self._sse(
            [
                _sse_chunk(delta={"role": "assistant", "content": text}),
                _sse_chunk(delta={}, finish_reason="stop", usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}),
            ]
        )


class FakeOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, plan: dict[str, Any]) -> None:
        super().__init__(("127.0.0.1", 0), FakeOpenAIHandler)
        self.plan = plan
        self.requests: list[dict[str, Any]] = []
        self.response_plan: list[dict[str, Any]] = []
        self.seen_tool_messages: list[dict[str, Any]] = []
        self.advertised_tools: set[str] = set()
        self.protocol_errors: list[str] = []
        self.thread = threading.Thread(target=self.serve_forever, name="external-scratch-canary-provider", daemon=True)

    def __enter__(self) -> "FakeOpenAIServer":
        self.thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _write_workspace(workspace: Path, base_url: str) -> tuple[dict[str, Any], bytes]:
    task = {"train": [{"input": [[1, 0], [0, 1]], "output": [[1, 0], [0, 1]]}]}
    harness.seed_task_code_workspace(
        task,
        workspace,
        base_url=base_url,
        model_id=MODEL_ID,
        include_test_inputs=False,
    )
    config_path = workspace / "opencode.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["$schema"] = "https://opencode.ai/config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return task, config_path.read_bytes()


def _tool_trace_summary(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in trace:
        if not isinstance(row, dict):
            continue
        arguments: Any = row.get("arguments")
        try:
            normalized = normalize_tool_arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError):
            normalized = arguments
        item: dict[str, Any] = {"name": str(row.get("name") or ""), "arguments": normalized}
        if "result" in row:
            item["result_excerpt"] = content_text(row.get("result"))[-2000:]
        result.append(item)
    return result


def _expected_tool_names() -> list[str]:
    return ["bash", "write", "write", "write", "bash"]


def run_canary(
    *,
    network_mode: str,
    opencode_bin: Path,
    bwrap_bin: Path,
    output_root: Path,
    timeout_s: float,
    keep_workspace: bool,
) -> dict[str, Any]:
    if not opencode_bin.is_file():
        raise FileNotFoundError(f"OpenCode binary not found: {opencode_bin}")
    if not bwrap_bin.is_file():
        raise FileNotFoundError(f"Bubblewrap binary not found: {bwrap_bin}")
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    workspace = output_root / "workspace"
    if workspace.exists():
        raise FileExistsError(f"refusing to overwrite existing workspace: {workspace}")
    workspace.mkdir()
    plan = backend_plan(network_mode, workspace)
    started = time.time()
    errors: list[str] = []
    result_meta: dict[str, Any] | None = None
    content = ""
    trace: list[dict[str, Any]] = []
    provider: FakeOpenAIServer | None = None
    config_bytes = b""
    try:
        with FakeOpenAIServer(plan) as provider:
            base_url = f"http://127.0.0.1:{provider.server_address[1]}"
            _task, config_bytes = _write_workspace(workspace, base_url)
            result_meta, content, trace = harness.run_opencode_agent(
                workspace,
                base_url=base_url,
                model=f"llama.cpp/{MODEL_ID}",
                timeout_s=max(1.0, float(timeout_s)),
                opencode_bin=str(opencode_bin),
                sandbox=True,
                bwrap_bin=str(bwrap_bin),
                prompt=(
                    "Execute the scripted permission canary exactly as requested by the provider. "
                    "Use only the native bash and write tools, then stop after the final response."
                ),
                variant="xhigh",
                sandbox_network_mode=network_mode,
                landlock_rlm_bridge=(network_mode == "landlock"),
            )
            tool_results = provider.seen_tool_messages
            trace_summary = _tool_trace_summary(trace)
            trace_names = [row["name"] for row in trace_summary]
            if trace_names != _expected_tool_names():
                errors.append(f"unexpected native tool sequence: {trace_names!r}")
            if provider.advertised_tools and not {"bash", "write"}.issubset(provider.advertised_tools):
                errors.append(f"bash/write were not both advertised: {sorted(provider.advertised_tools)!r}")
            if len(tool_results) < 5:
                errors.append(f"provider saw only {len(tool_results)} tool results")
            readback = tool_results[4]["content"] if len(tool_results) >= 5 else ""
            if TARGET_TEXT not in readback:
                errors.append("allowed write was not verified by the subsequent bash read-back")
            for index in (2, 3):
                if len(tool_results) <= index:
                    continue
                denied = tool_results[index]["content"].lower()
                if not any(token in denied for token in ("denied", "permission", "outside", "not allowed", "error")):
                    errors.append(f"denied write {index - 1} did not return a denial/error: {tool_results[index]['content']!r}")
            if provider.protocol_errors:
                errors.extend(provider.protocol_errors)
            if "permission canary complete" not in content:
                errors.append("final OpenCode content did not contain the canary completion marker")
            if len(provider.response_plan) < 6:
                errors.append(f"provider observed only {len(provider.response_plan)} planned turns")
            if network_mode == "landlock":
                target_host = workspace / ".tmp/opencode/analysis.txt"
                if not target_host.is_file() or target_host.read_text(encoding="utf-8") != TARGET_TEXT:
                    errors.append("Landlock workspace target was not written with exact bytes")
            else:
                # Bubblewrap intentionally discards its guest /tmp at process
                # exit; host absence is a property of the sandbox, not a
                # failed write.  The in-sandbox bash read above is authoritative.
                target_host = None
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        tool_results = provider.seen_tool_messages if provider is not None else []
        trace_summary = _tool_trace_summary(trace)
        target_host = workspace / ".tmp/opencode/analysis.txt" if network_mode == "landlock" else None
    finally:
        # Keep the workspace on failure for inspection.  A successful canary's
        # durable receipt is enough; deleting it avoids leaving process-local
        # OpenCode state on the workstation when the caller did not request it.
        if not keep_workspace and not errors:
            shutil.rmtree(workspace, ignore_errors=True)
    finished = time.time()
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "PASS" if not errors else "FAIL",
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": round(finished - started, 3),
        "cpu_only": True,
        "gpu_requests": 0,
        "network": {"loopback_only": True, "base_url_host": "127.0.0.1"},
        "backend": plan,
        "opencode": {"path": str(opencode_bin), "sha256": sha256_file(opencode_bin)},
        "bubblewrap": {"path": str(bwrap_bin), "sha256": sha256_file(bwrap_bin)},
        "synthetic_workspace": {
            "training_only": True,
            "test_inputs_supplied": False,
            "query_answers_supplied": False,
            "config_sha256": sha256_bytes(config_bytes),
            "workspace": str(workspace),
            "workspace_retained": workspace.exists(),
        },
        "provider": {
            "requests": len(provider.requests) if provider is not None else 0,
            "advertised_tools": sorted(provider.advertised_tools) if provider is not None else [],
            "response_plan": provider.response_plan if provider is not None else [],
            "tool_results": tool_results,
            "protocol_errors": provider.protocol_errors if provider is not None else [],
        },
        "execution": {
            "tool_trace": trace_summary,
            "tool_names": [row["name"] for row in trace_summary],
            "runner_metadata": result_meta,
            "final_content": content,
            "target_host_path": str(target_host) if target_host is not None else None,
            "target_host_exists": bool(target_host and target_host.is_file()),
            "target_host_sha256": sha256_file(target_host) if target_host is not None else None,
            "target_host_exact": bool(
                target_host is not None
                and target_host.is_file()
                and target_host.read_text(encoding="utf-8") == TARGET_TEXT
            ),
            "guest_readback_exact": any(
                TARGET_TEXT in row.get("content", "")
                for row in tool_results[4:5]
                if isinstance(row, dict)
            ),
        },
        "errors": errors,
        "official_score_claimed": False,
    }
    (output_root / "RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-network-mode", choices=("isolated", "landlock"), default="isolated")
    parser.add_argument("--opencode-bin", type=Path, default=Path("/home/jcole75/.opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", type=Path, default=Path("/usr/bin/bwrap"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/media/jcole75/8T/arc2026-runs/opencode_external_scratch_permission_canary_20260909"),
    )
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--keep-workspace", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    receipt = run_canary(
        network_mode=args.sandbox_network_mode,
        opencode_bin=args.opencode_bin,
        bwrap_bin=args.bwrap_bin,
        output_root=args.output_root,
        timeout_s=args.timeout_seconds,
        keep_workspace=args.keep_workspace,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
