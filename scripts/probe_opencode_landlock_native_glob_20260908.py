#!/usr/bin/env python3
"""Run a model-free native OpenCode Landlock glob probe."""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

from src.modules.opencode_arc_runner import resolve_landlock_ripgrep, run_opencode_agent


EXPECTED_REPLACEMENT = "def transform(grid):\n    return grid\n"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sse_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "landlock-glob-probe",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "probe-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return ("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode()


def _tool_call(name: str, call_id: str, arguments: dict[str, Any]) -> bytes:
    return (
        _sse_chunk(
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
        )
        + _sse_chunk({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )


def _final_text(text: str) -> bytes:
    return _sse_chunk({"role": "assistant", "content": text}) + _sse_chunk({}, "stop") + b"data: [DONE]\n\n"


class _State:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []


class _Handler(http.server.BaseHTTPRequestHandler):
    state: _State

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
        solver = str(self.state.workspace / "solver.py")
        if number == 1:
            body = _tool_call("read", "probe-read", {"filePath": solver})
        elif number == 2:
            body = _tool_call("glob", "probe-glob", {"pattern": "*.py", "path": str(self.state.workspace)})
        elif number == 3:
            body = _tool_call(
                "write",
                "probe-write",
                {"filePath": solver, "content": EXPECTED_REPLACEMENT},
            )
        elif number == 4:
            body = _tool_call("bash", "probe-bash", {"command": "cat solver.py"})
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode-bin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rg_path = resolve_landlock_ripgrep()
    if rg_path is None:
        raise RuntimeError("host ripgrep is required for the Landlock glob probe")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="opencode-landlock-glob-", dir=output.parent))
    workspace = root / "workspace"
    workspace.mkdir()
    (workspace / "solver.py").write_text("stub solver before native write\n", encoding="utf-8")
    (workspace / "README.md").write_text("native glob probe\n", encoding="utf-8")

    class Server(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    state = _State(workspace)

    class Handler(_Handler):
        pass
    Handler.state = state
    server = Server(("127.0.0.1", 0), Handler)
    (workspace / "opencode.json").write_text(
        json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "model": "llama.cpp/probe",
                "provider": {
                    "llama.cpp": {
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {
                            "baseURL": f"http://127.0.0.1:{server.server_address[1]}/v1"
                        },
                        "models": {"probe": {"name": "probe", "limit": {"context": 8192, "output": 2048}}},
                    }
                },
                "permission": {"*": "allow", "external_directory": "deny", "webfetch": "deny", "websearch": "deny"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    before = (workspace / "solver.py").read_bytes()
    try:
        result, _content, trace = run_opencode_agent(
            workspace,
            base_url=f"http://127.0.0.1:{server.server_address[1]}",
            model="llama.cpp/probe",
            timeout_s=45,
            opencode_bin=str(args.opencode_bin.resolve()),
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="Use read, then glob, then write, then bash to verify this workspace probe.",
            variant="xhigh",
            sandbox_network_mode="landlock",
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
    after = (workspace / "solver.py").read_bytes()
    trace_names = [str(item.get("name") or "") for item in trace]
    glob_outputs = [str(item.get("output") or "") for item in trace if item.get("name") == "glob"]
    receipt = {
        "schema": "opencode-landlock-native-glob-probe.v1",
        "status": "passed" if (
            result.get("returncode") == 0
            and trace_names[:4] == ["read", "glob", "write", "bash"]
            and any("solver.py" in value for value in glob_outputs)
            and after == EXPECTED_REPLACEMENT.encode()
        ) else "failed",
        "model_requests": len(state.requests),
        "query_labels_used": False,
        "arc_data_used": False,
        "opencode": {"path": str(args.opencode_bin.resolve()), "sha256": sha256_file(args.opencode_bin.resolve())},
        "ripgrep": {"path": str(rg_path), "sha256": sha256_file(rg_path), "version_path_parent": str(rg_path.parent)},
        "result": {
            "returncode": result.get("returncode"),
            "stderr": result.get("stderr"),
            "landlock_ripgrep_path": result.get("landlock_ripgrep_path"),
            "trace_names": trace_names,
            "glob_output_sha256": [hashlib.sha256(value.encode()).hexdigest() for value in glob_outputs],
            "solver_before_sha256": hashlib.sha256(before).hexdigest(),
            "solver_after_sha256": hashlib.sha256(after).hexdigest(),
        },
    }
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "trace_names": trace_names, "rg": str(rg_path)}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
