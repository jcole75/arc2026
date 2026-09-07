#!/usr/bin/env python3
"""CPU-only end-to-end smoke for OpenCode custom commit_solver dispatch."""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules import opencode_arc_runner as harness  # noqa: E402


SOLVER_SOURCE = "def transform(grid):\n    return [list(row) for row in grid]\n"


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def do_GET(self) -> None:
        self.server.hits.append({"method": "GET", "path": self.path})  # type: ignore[attr-defined]
        if self.path.rstrip("/").endswith("/models"):
            self._json(
                {
                    "object": "list",
                    "data": [{"id": "atomic-smoke", "object": "model"}],
                }
            )
            return
        self.send_error(404)

    def do_POST(self) -> None:
        self.server.hits.append({"method": "POST", "path": self.path})  # type: ignore[attr-defined]
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.server.requests.append(payload)  # type: ignore[attr-defined]
        messages = payload.get("messages") or []
        has_tool_result = any(message.get("role") == "tool" for message in messages)
        if has_tool_result:
            chunks = [
                {
                    "id": "chatcmpl-atomic-2",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "atomic-smoke",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "Committed."},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-atomic-2",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "atomic-smoke",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
        else:
            solver_source = getattr(self.server, "solver_source", SOLVER_SOURCE)
            arguments = json.dumps({"source": solver_source}, separators=(",", ":"))
            chunks = [
                {
                    "id": "chatcmpl-atomic-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "atomic-smoke",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_commit_1",
                                        "type": "function",
                                        "function": {
                                            "name": "commit_solver",
                                            "arguments": arguments,
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl-atomic-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "atomic-smoke",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                },
            ]
        body = (
            b"".join(b"data: " + json.dumps(chunk, separators=(",", ":")).encode() + b"\n\n" for chunk in chunks)
            + b"data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--opencode-bin", type=Path, required=True)
    parser.add_argument("--bwrap-bin", type=Path, default=Path("/usr/bin/bwrap"))
    parser.add_argument("--provider-debug-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.workspace.mkdir(parents=True, exist_ok=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    server.requests = []  # type: ignore[attr-defined]
    server.hits = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    task = {
        "train": [{"input": [[1]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    harness.seed_task_code_workspace(
        task,
        args.workspace,
        base_url=base_url,
        model_id="atomic-smoke",
        include_test_inputs=False,
    )
    harness.seed_atomic_commit_tool(args.workspace)
    commits: list[bytes] = []

    def verify(source: bytes) -> dict[str, Any]:
        commits.append(source)
        return {
            "status": "FULL_PASS",
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "compile_ok": True,
            "exact_pairs": 1,
            "total_pairs": 1,
            "full_pass": True,
            "training_only": True,
            "test_inputs_executed": False,
        }

    started = time.time()
    try:
        result, _content, trace = harness.run_opencode_agent(
            args.workspace,
            base_url=base_url,
            model="llama.cpp/atomic-smoke",
            timeout_s=30,
            opencode_bin=str(args.opencode_bin),
            sandbox=not args.provider_debug_only,
            bwrap_bin=str(args.bwrap_bin),
            prompt="Read the task and call commit_solver once.",
            variant="xhigh",
            sandbox_network_mode="isolated",
            atomic_commit_handler=(None if args.provider_debug_only else verify),
        )
    finally:
        server.shutdown()
        server.server_close()
    source = (args.workspace / "solver.py").read_text()
    report = {
        "status": "PASS",
        "seconds": round(time.time() - started, 3),
        "requests": len(server.requests),  # type: ignore[attr-defined]
        "request_tool_names": sorted(
            {
                tool["function"]["name"]
                for request in server.requests  # type: ignore[attr-defined]
                for tool in request.get("tools") or []
            }
        ),
        "commit_count": len(commits),
        "solver_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "expected_solver_sha256": hashlib.sha256(SOLVER_SOURCE.encode()).hexdigest(),
        "tool_trace_names": [row.get("name") for row in trace],
        "model_result": result,
    }
    (args.workspace / "SMOKE_DEBUG.json").write_text(
        json.dumps(
            {
                "report": report,
                "requests": server.requests,  # type: ignore[attr-defined]
                "hits": server.hits,  # type: ignore[attr-defined]
                "commits": [source.decode(errors="replace") for source in commits],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if commits != [SOLVER_SOURCE.encode()]:
        raise SystemExit(f"unexpected commits: {commits!r}")
    if source != SOLVER_SOURCE:
        raise SystemExit("commit_solver did not atomically replace solver.py")
    if "commit_solver" not in report["request_tool_names"]:
        raise SystemExit("OpenCode did not expose commit_solver to the model")
    if "commit_solver" not in report["tool_trace_names"]:
        raise SystemExit("OpenCode did not dispatch commit_solver")
    (args.workspace / "SMOKE_RESULT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
