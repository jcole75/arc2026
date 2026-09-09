#!/usr/bin/env python3
"""Prove the autonomous contract on a synthetic native OpenCode endpoint.

The smoke runs three isolated projects against a loopback fake provider:

* the untouched built-in ``build`` agent;
* an explicit ``agent.build.prompt`` override, which demonstrates replacement;
* the safe additive ``instructions`` route, including a summarize/follow-up.

It records only request metadata and boolean marker checks.  No ARC grids,
query labels, model weights, or GPU calls are used.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from arc_opencode_autonomous_contract import (
    AUTONOMOUS_ARTIFACT_CONTRACT,
    add_autonomous_instruction_reference,
    append_autonomous_artifact_contract,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPENCODE = Path("/home/jcole75/.opencode/bin/opencode")
DEFAULT_OUT = ROOT / "eval_out/opencode_autonomous_contract_native_20260908/RECEIPT.json"
DEFAULT_MODEL = "synthetic-contract-model"
DEFAULT_COMPACT_MODEL = "synthetic-contract-compact"
DEFAULT_SYSTEM_MARKER = "You are opencode, an interactive CLI tool"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    base: str,
    path: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    encoded = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        base + path,
        data=encoded,
        method=method,
        headers={"Content-Type": "application/json"} if encoded is not None else {},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read() or b"null")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", part.get("content", ""))
            if isinstance(part, dict)
            else str(part)
            for part in content
        )
    return str(content)


def _message_flags(messages: Any) -> dict[str, Any]:
    items = messages if isinstance(messages, list) else []
    texts = [_content_text(item.get("content", "")) for item in items if isinstance(item, dict)]
    return {
        "message_count": len(items),
        "roles": [item.get("role") for item in items if isinstance(item, dict)],
        "contract_seen": any(AUTONOMOUS_ARTIFACT_CONTRACT in text for text in texts),
        "default_system_seen": any(DEFAULT_SYSTEM_MARKER in text for text in texts),
        "content_lengths": [len(text) for text in texts],
    }


class _FakeHandler(BaseHTTPRequestHandler):
    server: _FakeServer

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_json(self, body: dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {"id": DEFAULT_MODEL, "object": "model", "owned_by": "synthetic"},
                        {"id": DEFAULT_COMPACT_MODEL, "object": "model", "owned_by": "synthetic"},
                    ],
                }
            )
            return
        self._send_json({"ok": True})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        if self.path.rstrip("/").endswith("/chat/completions") and isinstance(body, dict):
            model = str(body.get("model", ""))
            self.server.requests.append(
                {
                    "model": model,
                    "path": self.path,
                    "stream": body.get("stream"),
                    "max_tokens": body.get("max_tokens"),
                    "messages": _message_flags(body.get("messages")),
                }
            )
            text = "Synthetic compaction summary." if model == DEFAULT_COMPACT_MODEL else "Synthetic native completion."
            first = {
                "id": "synthetic-contract",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
            }
            terminal = {
                "id": "synthetic-contract",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }
            payload = (
                f"data: {json.dumps(first)}\n\n"
                f"data: {json.dumps(terminal)}\n\n"
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return
        self._send_json({"ok": True})


class _FakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _FakeHandler)
        self.requests: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self.serve_forever, name="autonomous-contract-provider", daemon=True)

    def __enter__(self) -> _FakeServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _config(provider_port: int, case: str, project: Path) -> dict[str, Any]:
    config: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"fake/{DEFAULT_MODEL}",
        "small_model": f"fake/{DEFAULT_COMPACT_MODEL}",
        "provider": {
            "fake": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": f"http://127.0.0.1:{provider_port}/v1"},
                "models": {
                    DEFAULT_MODEL: {
                        "id": DEFAULT_MODEL,
                        "name": DEFAULT_MODEL,
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": False,
                        "limit": {"context": 8192, "output": 512},
                        "variants": {"xhigh": {"reasoningEffort": "xhigh"}},
                    },
                    DEFAULT_COMPACT_MODEL: {
                        "id": DEFAULT_COMPACT_MODEL,
                        "name": DEFAULT_COMPACT_MODEL,
                        "reasoning": False,
                        "temperature": True,
                        "tool_call": False,
                        "limit": {"context": 8192, "output": 512},
                        "variants": {"none": {"reasoningEffort": "none"}},
                    },
                },
            }
        },
        "agent": {
            "build": {"model": f"fake/{DEFAULT_MODEL}", "variant": "xhigh"},
            "compaction": {"model": f"fake/{DEFAULT_COMPACT_MODEL}", "variant": "none"},
        },
        "compaction": {"auto": True, "reserved": 256},
    }
    if case == "override":
        configured = dict(config["agent"]["build"])
        configured["prompt"] = "Existing custom build policy."
        config["agent"]["build"] = configured
        return append_autonomous_artifact_contract(config)
    if case == "instructions":
        config = add_autonomous_instruction_reference(config, "./autonomous-contract.txt")
        (project / "autonomous-contract.txt").write_text(AUTONOMOUS_ARTIFACT_CONTRACT + "\n", encoding="utf-8")
        return config
    if case != "baseline":
        raise ValueError(f"unknown case {case}")
    return config


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _run_case(case: str, provider_port: int, temp_root: Path, opencode: Path) -> dict[str, Any]:  # noqa: PLR0912
    project = temp_root / case
    project.mkdir()
    for name in ("xdg", "data", "cache", "state"):
        (temp_root / f"{case}-{name}").mkdir()
    config = _config(provider_port, case, project)
    (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "XDG_CONFIG_HOME": str(temp_root / f"{case}-xdg"),
            "XDG_DATA_HOME": str(temp_root / f"{case}-data"),
            "XDG_CACHE_HOME": str(temp_root / f"{case}-cache"),
            "XDG_STATE_HOME": str(temp_root / f"{case}-state"),
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "NO_COLOR": "1",
        }
    )
    op_port = _reserve_port()
    process = subprocess.Popen(
        [str(opencode), "serve", "--pure", "--port", str(op_port), "--hostname", "127.0.0.1", "--log-level", "WARN"],
        cwd=project,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    base = f"http://127.0.0.1:{op_port}"
    query = "?directory=" + urllib.parse.quote(str(project), safe="")
    requests_start = 0
    try:
        config_response: Any = None
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            try:
                status, candidate = _http_json(base, "/config" + query, timeout=2)
                if status == 200 and isinstance(candidate, dict):
                    config_response = candidate
                    break
            except (OSError, urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        if config_response is None:
            raise RuntimeError(f"native server did not expose /config for {case}")
        status, created = _http_json(base, "/session" + query, "POST", {"title": f"synthetic {case}"})
        if status != 200 or not isinstance(created, dict) or not created.get("id"):
            raise RuntimeError(f"session creation failed for {case}: HTTP {status}")
        session_id = str(created["id"])
        requests_start = len(_ACTIVE_PROVIDER.requests)
        status, response = _http_json(
            base,
            f"/session/{session_id}/message{query}",
            "POST",
            {"agent": "build", "parts": [{"type": "text", "text": "Synthetic autonomous contract turn."}]},
        )
        if status != 200:
            raise RuntimeError(f"first message failed for {case}: HTTP {status}")
        if case == "instructions":
            status, summarized = _http_json(
                base,
                f"/session/{session_id}/summarize{query}",
                "POST",
                {"providerID": "fake", "modelID": DEFAULT_MODEL},
            )
            if status != 200 or summarized is not True:
                raise RuntimeError(f"summarize failed for {case}: HTTP {status} {summarized!r}")
            status, _followup = _http_json(
                base,
                f"/session/{session_id}/message{query}",
                "POST",
                {"agent": "build", "parts": [{"type": "text", "text": "Synthetic post-compaction turn."}]},
            )
            if status != 200:
                raise RuntimeError(f"post-compaction message failed: HTTP {status}")
        time.sleep(0.2)
        # The provider is shared only within this process.  Slice from the
        # request index observed before this case's first message.
        chats = _ACTIVE_PROVIDER.requests[requests_start:]
        root_chats = [item for item in chats if item["model"] == DEFAULT_MODEL]
        compact_chats = [item for item in chats if item["model"] == DEFAULT_COMPACT_MODEL]
        observations = {
            "root_request_seen": bool(root_chats),
            "root_path_chat_completions": all(item["path"].endswith("/chat/completions") for item in root_chats),
            "native_returned_completion": (
                isinstance(response, dict) and response.get("info", {}).get("finish") == "stop"
            ),
            "default_system_seen": all(item["messages"]["default_system_seen"] for item in root_chats),
            "contract_seen": all(item["messages"]["contract_seen"] for item in root_chats),
            "compaction_request_seen": bool(compact_chats),
            "post_compaction_contract_seen": (
                len(root_chats) >= 2 and all(item["messages"]["contract_seen"] for item in root_chats[-1:])
            ),
        }
        if case == "baseline":
            checks = {
                "root_request_seen": observations["root_request_seen"],
                "root_path_chat_completions": observations["root_path_chat_completions"],
                "native_returned_completion": observations["native_returned_completion"],
                "built_in_default_present": observations["default_system_seen"],
                "no_contract_without_opt_in": not observations["contract_seen"],
            }
        elif case == "override":
            checks = {
                "root_request_seen": observations["root_request_seen"],
                "root_path_chat_completions": observations["root_path_chat_completions"],
                "native_returned_completion": observations["native_returned_completion"],
                "configured_contract_seen": observations["contract_seen"],
                "override_replaces_default": not observations["default_system_seen"],
            }
        else:
            checks = {
                "root_request_seen": observations["root_request_seen"],
                "root_path_chat_completions": observations["root_path_chat_completions"],
                "native_returned_completion": observations["native_returned_completion"],
                "additive_route_retains_default": observations["default_system_seen"],
                "additive_contract_seen": observations["contract_seen"],
                "compaction_request_seen": observations["compaction_request_seen"],
                "post_compaction_contract_seen": observations["post_compaction_contract_seen"],
            }
        return {
            "case": case,
            "config": {
                "agent_build_prompt_present": "prompt" in config["agent"]["build"],
                "instructions": config.get("instructions", []),
                "effective_agent_build_prompt_present": "prompt" in config_response.get("agent", {}).get("build", {}),
            },
            "root_requests": root_chats,
            "compaction_requests": compact_chats,
            "observations": observations,
            "checks": checks,
        }
    finally:
        _terminate(process)


_ACTIVE_PROVIDER: _FakeServer


def run(opencode: Path = DEFAULT_OPENCODE, out: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Run the isolated three-case native smoke and write a metadata receipt."""

    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="opencode-autonomous-contract-"))
    receipt: dict[str, Any] = {
        "schema": "opencode-autonomous-contract-native-smoke-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "failed",
        "synthetic_only": True,
        "arc_data_loaded": False,
        "query_labels_loaded": False,
        "gpu_requests": 0,
        "opencode": {"path": str(opencode.resolve()), "sha256": _sha256(opencode.resolve())},
        "cases": [],
    }
    global _ACTIVE_PROVIDER
    try:
        with _FakeServer() as provider:
            _ACTIVE_PROVIDER = provider
            for case in ("baseline", "override", "instructions"):
                receipt["cases"].append(_run_case(case, provider.server_address[1], temp_root, opencode))
            receipt["provider_request_count"] = len(provider.requests)
        # Explicit prompt is intentionally a replacement, while the additive
        # instruction route retains the built-in OpenCode system prompt.
        all_checks = [check for item in receipt["cases"] for check in item["checks"].values()]
        receipt["passed"] = bool(all_checks) and all(bool(value) for value in all_checks)
        receipt["status"] = "passed" if receipt["passed"] else "failed"
        receipt["interpretation"] = {
            "agent_build_prompt": (
                "A non-empty agent.build.prompt replaces the provider-specific built-in "
                "system prompt in OpenCode 1.18.21."
            ),
            "safe_opt_in": (
                "When the built-in build prompt is in use, an instructions file is "
                "additive and survives explicit summarize/follow-up."
            ),
            "contract_scope": "The contract is synthetic metadata only; no ARC task or query label was loaded.",
        }
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    receipt = run(args.opencode, args.out)
    print(json.dumps({"status": receipt["status"], "out": str(args.out.resolve())}, sort_keys=True))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
