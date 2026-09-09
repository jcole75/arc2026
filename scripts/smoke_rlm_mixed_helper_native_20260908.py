#!/usr/bin/env python3
"""CPU-only native OpenCode smoke for a distinct RLM helper endpoint.

This is an integration check for the host-owned relay, Landlock bridge, and
persistent training REPL.  The two upstreams are scripted loopback servers;
no model weights, ARC query labels, or GPU requests are involved.
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.opencode_arc_runner import LocalModelRelay, run_opencode_agent  # noqa: E402


ROOT_MODEL = "synthetic-root-27b"
HELPER_MODEL = "synthetic-helper-9b"
HELPER_ANSWER = "synthetic-helper-answer-9b"
TRAINING = {"train": [{"input": [[1, 0]], "output": [[0, 1]]}]}


def _sse_response(server: ScriptedServer, delta: dict[str, Any], finish: str, index: int) -> bytes:
    chunk = {
        "id": f"synthetic-{server.role}-{index}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": server.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    terminal = {
        **chunk,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
    }
    return (
        f"data: {json.dumps(chunk)}\n\n"
        f"data: {json.dumps(terminal)}\n\n"
        "data: [DONE]\n\n"
    ).encode()


class ScriptedHandler(BaseHTTPRequestHandler):
    server: ScriptedServer

    def log_message(self, *_args: object) -> None:
        return

    def do_GET(self) -> None:
        self.server.get_paths.append(self.path)
        body = json.dumps(
            {"object": "list", "data": [{"id": self.server.model, "owned_by": self.server.role}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            self.send_error(400, "invalid JSON")
            return
        self.server.paths.append(self.path)
        self.server.requests.append(payload)
        index = len(self.server.requests)
        (self.server.capture_dir / f"request-{index}.json").write_text(
            json.dumps(
                {
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "payload": payload,
                },
                indent=2,
            )
            + "\n"
        )

        if self.server.role == "helper":
            self.server.helper_model_values.append(payload.get("model"))
            if payload.get("model") != HELPER_MODEL:
                self.server.model_mismatch = payload.get("model")
            response = _sse_response(
                self.server,
                {"role": "assistant", "content": HELPER_ANSWER},
                "stop",
                index,
            )
        else:
            self.server.root_model_values.append(payload.get("model"))
            self.server.root_payloads.append(payload)
            if len(self.server.requests) == 1:
                command = self.server.repl_command
                response = _sse_response(
                    self.server,
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_root_repl",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps(
                                        {
                                            "command": command,
                                            "description": "Inspect the supplied training pair and ask the helper.",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                    "tool_calls",
                    index,
                )
            else:
                serialized = json.dumps(payload, ensure_ascii=False)
                if HELPER_ANSWER in serialized:
                    self.server.helper_answer_seen_in_root_request = True
                response = _sse_response(
                    self.server,
                    {"role": "assistant", "content": "Root consumed the helper answer and stopped."},
                    "stop",
                    index,
                )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(response)


class ScriptedServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, role: str, model: str, capture_dir: Path):
        super().__init__(("127.0.0.1", 0), ScriptedHandler)
        self.role = role
        self.model = model
        self.capture_dir = capture_dir
        self.capture_dir.mkdir(parents=True, exist_ok=False)
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.get_paths: list[str] = []
        self.root_payloads: list[dict[str, Any]] = []
        self.root_model_values: list[Any] = []
        self.helper_model_values: list[Any] = []
        self.model_mismatch: Any = None
        self.helper_answer_seen_in_root_request = False
        self.repl_command = ""
        self.thread = threading.Thread(target=self.serve_forever, name=f"{role}-scripted-server", daemon=True)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self) -> ScriptedServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _workspace(
    path: Path,
    root_endpoint: str,
    helper_endpoint: str,
    root_port: int,
    helper_port: int,
) -> tuple[bytes, bytes, str]:
    opencode = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"llama.cpp/{ROOT_MODEL}",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": root_endpoint + "/v1"},
                "models": {
                    ROOT_MODEL: {
                        "name": ROOT_MODEL,
                        "limit": {"context": 8192, "output": 1024},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "bash": "allow",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
        },
    }
    rlm = {
        "base_url": root_endpoint,
        "model_id": ROOT_MODEL,
        "helper_base_url": helper_endpoint,
        "helper_model_id": HELPER_MODEL,
        "deadline_unix": time.time() + 100,
        "seed": 73,
        "repl_state_ledger": True,
    }
    opencode_bytes = (json.dumps(opencode, indent=2) + "\n").encode()
    rlm_bytes = (json.dumps(rlm, indent=2) + "\n").encode()
    (path / "opencode.json").write_bytes(opencode_bytes)
    (path / "rlm_config.json").write_bytes(rlm_bytes)
    (path / "arc_data.json").write_text(json.dumps(TRAINING) + "\n")
    (path / "README.md").write_text("Synthetic training-only smoke workspace.\n")
    (path / "arc_training_repl.py").write_text((ROOT / "scripts/arc_training_repl.py").read_text())
    (path / "arc_rlm_support.py").write_text((ROOT / "scripts/arc_rlm_support.py").read_text())
    (path / "tests.py").write_text(
        "import json\n"
        "data=json.load(open('arc_data.json'))\n"
        "assert data['train'][0]['output'] == [[0, 1]]\n"
        "print('TRAINING_ONLY_VERIFICATION=true')\n"
    )
    (path / "solver.py").write_text("def transform(grid):\n    return grid\n")
    (path / ".tmp").mkdir()
    (path / ".home").mkdir()
    (path / ".cache").mkdir()
    (path / ".local/share").mkdir(parents=True)
    (path / ".config").mkdir()
    # Keep these values in the command only as connection targets.  The child
    # may use the bridge, but Landlock must deny both direct upstream sockets.
    probe = f"""
import json
import socket

def denied(port):
    s = socket.socket()
    try:
        s.settimeout(1)
        s.connect(('127.0.0.1', {root_port}))
    except OSError:
        return 'denied'
    finally:
        s.close()
    return 'allowed'

def direct(port):
    s = socket.socket()
    try:
        s.settimeout(1)
        s.connect(('127.0.0.1', port))
    except OSError:
        return 'denied'
    finally:
        s.close()
    return 'allowed'

answer = llm_query('Describe the supplied training transformation in one sentence.', train[0])
print(json.dumps({{
    'answer': answer,
    'direct_root': direct({root_port}),
    'direct_helper': direct({helper_port}),
}}))
"""
    command = "python3 arc_training_repl.py <<'PY'\n" + probe.strip() + "\nPY"
    return opencode_bytes, rlm_bytes, command


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_repl_output(workspace: Path) -> dict[str, Any] | None:
    journal = workspace / "training_repl_journal.jsonl"
    if not journal.is_file():
        return None
    for line in reversed(journal.read_text().splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("error") is None and row.get("stdout"):
            for candidate in reversed(row["stdout"].splitlines()):
                try:
                    value = json.loads(candidate)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and "answer" in value:
                    return value
    return None


def _kill_repl_server(workspace: Path) -> None:
    pid_path = workspace / ".training-repl.pid"
    if not pid_path.is_file():
        return
    try:
        pid = int(pid_path.read_text().strip())
        os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        pass


def run(root: Path, opencode_bin: str, bwrap_bin: str) -> dict[str, Any]:
    # The experiment directory may already contain its immutable implementation
    # note.  Add the smoke evidence without replacing that provenance file.
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / "workspace"
    if workspace.exists():
        raise FileExistsError(f"refusing to reuse smoke workspace: {workspace}")
    workspace.mkdir()
    host_budget = root / "host-budget" / "rlm_call_budget"
    receipt: dict[str, Any] = {
        "schema": "opencode-rlm-mixed-helper-native-smoke-v1",
        "status": "failed",
        "passed": False,
        "scripted_cpu_endpoints": True,
        "gpu_requests": 0,
        "official_score_claimed": False,
        "workspace": str(workspace),
        "host_budget": str(host_budget),
        "root_model": ROOT_MODEL,
        "helper_model": HELPER_MODEL,
        "helper_route_path": "/v1/arc-rlm/chat/completions",
        "source_hashes": {
            "smoke_script": _sha256(Path(__file__).resolve()),
            "opencode_arc_runner": _sha256(ROOT / "src/modules/opencode_arc_runner.py"),
            "landlock_bridge": _sha256(ROOT / "src/modules/landlock_rlm_relay_20260908.py"),
            "arc_training_repl": _sha256(ROOT / "scripts/arc_training_repl.py"),
            "arc_rlm_support": _sha256(ROOT / "scripts/arc_rlm_support.py"),
        },
        "opencode_binary": str(Path(opencode_bin).resolve()),
        "opencode_sha256": _sha256(Path(opencode_bin).resolve()),
    }
    with (
        ScriptedServer("root", ROOT_MODEL, root / "root-http") as root_server,
        ScriptedServer("helper", HELPER_MODEL, root / "helper-http") as helper_server,
    ):
        opencode_bytes, rlm_bytes, repl_command = _workspace(
            workspace,
            root_server.endpoint,
            helper_server.endpoint,
            root_server.server_address[1],
            helper_server.server_address[1],
        )
        root_server.repl_command = repl_command
        started = time.time()
        try:
            with LocalModelRelay(
                root_server.endpoint,
                rlm_budget_path=host_budget,
                rlm_deadline_unix=time.time() + 100,
                helper_base_url=helper_server.endpoint,
                helper_model_id=HELPER_MODEL,
            ):
                result, content, trace = run_opencode_agent(
                    workspace,
                    base_url=root_server.endpoint,
                    model=f"llama.cpp/{ROOT_MODEL}",
                    timeout_s=75,
                    opencode_bin=opencode_bin,
                    sandbox=True,
                    bwrap_bin=bwrap_bin,
                    prompt=(
                        "Use the persistent training REPL. Ask the helper exactly once "
                        "about the supplied training pair, then stop."
                    ),
                    sandbox_network_mode="landlock",
                    landlock_rlm_bridge=True,
                    rlm_budget_path=host_budget,
                    rlm_deadline_unix=time.time() + 100,
                )
                receipt["run_result"] = result
                receipt["tool_trace"] = trace
                receipt["model_content"] = content
        except Exception as exc:  # Preserve all evidence for diagnosis.
            receipt["exception"] = f"{type(exc).__name__}: {exc}"
        finally:
            _kill_repl_server(workspace)

        repl_output = _find_repl_output(workspace)
        config_restored = (
            workspace.joinpath("opencode.json").read_bytes() == opencode_bytes
            and workspace.joinpath("rlm_config.json").read_bytes() == rlm_bytes
        )
        budget_value = host_budget.read_text(encoding="ascii").strip() if host_budget.is_file() else "0"
        receipt.update(
            {
                "elapsed_seconds": time.time() - started,
                "root_request_count": len(root_server.requests),
                "helper_request_count": len(helper_server.requests),
                "root_paths": root_server.paths,
                "helper_paths": helper_server.paths,
                "root_model_values": root_server.root_model_values,
                "helper_model_values": helper_server.helper_model_values,
                "helper_model_mismatch": helper_server.model_mismatch,
                "helper_answer_seen_in_root_request": root_server.helper_answer_seen_in_root_request,
                "repl_output": repl_output,
                "host_budget_value": budget_value,
                "config_restored": config_restored,
                "opencode_config_sha256": _sha256(workspace / "opencode.json"),
                "rlm_config_sha256": _sha256(workspace / "rlm_config.json"),
            }
        )

        policy_ok = bool(
            repl_output
            and repl_output.get("answer", {}).get("content") == HELPER_ANSWER
            and repl_output.get("answer", {}).get("finish_reason") == "stop"
            and repl_output.get("direct_root") == "denied"
            and repl_output.get("direct_helper") == "denied"
        )
        runtime_result = receipt.get("run_result", {})
        tools = [item.get("name") for item in receipt.get("tool_trace", []) if isinstance(item, dict)]
        receipt["checks"] = {
            "native_opencode_completed": runtime_result.get("returncode") == 0,
            "landlock_bridge_used": runtime_result.get("landlock_rlm_bridge") is True,
            "temporary_relay_config_used_and_restored": bool(
                runtime_result.get("landlock_rlm_bridge")
                and runtime_result.get("landlock_relay_port")
                and len(root_server.requests) >= 2
                and config_restored
            ),
            "root_routed_to_root_server": len(root_server.requests) >= 2 and all(
                path == "/v1/chat/completions" for path in root_server.paths
            ),
            "helper_routed_to_helper_server": len(helper_server.requests) == 1
            and helper_server.paths == ["/v1/chat/completions"],
            "helper_model_enforced_9b": helper_server.helper_model_values == [HELPER_MODEL]
            and helper_server.model_mismatch is None,
            "repl_consumed_helper_answer": policy_ok and root_server.helper_answer_seen_in_root_request,
            "host_budget_incremented_once": budget_value == "1",
            "direct_upstreams_denied": policy_ok,
            "temporary_configs_restored": config_restored,
            "native_tool_trace_present": "bash" in tools,
        }
        receipt["passed"] = all(receipt["checks"].values())
        receipt["status"] = "passed" if receipt["passed"] else "failed"
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--opencode-bin", required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    args = parser.parse_args()
    signal.alarm(120)
    try:
        receipt = run(args.root.resolve(), args.opencode_bin, args.bwrap_bin)
    finally:
        signal.alarm(0)
    (args.root / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
