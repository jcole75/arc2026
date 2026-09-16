#!/usr/bin/env python3
"""Probe native OpenCode compaction routing with a synthetic local provider.

This is deliberately an isolated transport probe.  It does not load an ARC
task, call a real model, or change the user's OpenCode configuration.  The
fake provider records request metadata and message shapes, but never stores
prompt text.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs/experiments/opencode_native_compaction_probe_20260908.json"
DEFAULT_OPENCODE = Path("/home/jcole75/.local/bin/opencode")

ROOT_RESPONSE = "Synthetic solver response."
COMPACTION_RESPONSE = """## Objective
- Synthetic compaction transport probe.

## Important Details
- The probe has no ARC data or labels.

## Work State
### Completed
- Synthetic request routing was observed.

### Active
- (none)

### Blocked
- (none)

## Next Move
1. (none)

## Relevant Files
- (none)
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_line(value: bytes) -> str:
    return value.decode("utf-8", "replace").strip().splitlines()[0] if value.strip() else ""


def http_json(base: str, path: str, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = urllib.request.Request(base + path, data=payload, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        return response.status, json.loads(raw or b"null")


def reserve_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def content_length(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                total += len(str(part.get("text", "")))
                total += len(str(part.get("content", "")))
            else:
                total += len(str(part))
        return total
    return len(str(content))


def message_summary(messages: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return result
    for message in messages:
        if not isinstance(message, dict):
            result.append({"role": None, "content_len": len(str(message))})
            continue
        content = message.get("content", "")
        marker_text = str(content)
        result.append(
            {
                "role": message.get("role"),
                "content_len": content_length(content),
                "markers": {
                    "conversation": "<conversation>" in marker_text,
                    "template": "<template>" in marker_text,
                    "prior_summary": "<prior-summary>" in marker_text,
                },
            }
        )
    return result


class FakeProviderHandler(http.server.BaseHTTPRequestHandler):
    server: "FakeProviderServer"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_json(self, body: dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    def _safe_headers(self) -> dict[str, str]:
        keep = {"authorization", "content-type", "user-agent"}
        result: dict[str, str] = {}
        for key, value in self.headers.items():
            lowered = key.lower()
            if lowered in keep:
                result[lowered] = "<bearer redacted>" if lowered == "authorization" else value
        return result

    def do_GET(self) -> None:  # noqa: N802 (stdlib handler API)
        if self.path.rstrip("/").endswith("/models"):
            body = {
                "object": "list",
                "data": [
                    {"id": "solver", "object": "model", "owned_by": "synthetic"},
                    {"id": "compact", "object": "model", "owned_by": "synthetic"},
                    {"id": "options", "object": "model", "owned_by": "synthetic"},
                ],
            }
        else:
            body = {"ok": True}
        self._send_json(body)

    def do_POST(self) -> None:  # noqa: N802 (stdlib handler API)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        raw = self.rfile.read(size)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"_malformed": True}

        if self.path.rstrip("/").endswith("/chat/completions") and isinstance(body, dict):
            model = str(body.get("model", "unknown"))
            selected = {
                key: body[key]
                for key in (
                    "model",
                    "stream",
                    "stream_options",
                    "max_tokens",
                    "max_completion_tokens",
                    "reasoning_effort",
                    "chat_template_kwargs",
                    "temperature",
                    "top_p",
                )
                if key in body
            }
            self.server.chats.append(
                {
                    "path": self.path,
                    "headers": self._safe_headers(),
                    "request": selected,
                    "messages": message_summary(body.get("messages")),
                }
            )
            text = (COMPACTION_RESPONSE
                    if model == "compact" or body.get("chat_template_kwargs", {}).get("enable_thinking") is False
                    else ROOT_RESPONSE)
            usage = self.server.next_usage(model)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                first = {
                    "id": "synthetic-probe",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                }
                second = {
                    "id": "synthetic-probe",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": usage,
                }
                self.wfile.write(("data: " + json.dumps(first) + "\n\n").encode("utf-8"))
                self.wfile.write(("data: " + json.dumps(second) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._send_json(
                {
                    "id": "synthetic-probe",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": usage,
                }
            )
            return

        self._send_json({"ok": True})


class FakeProviderServer(http.server.ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeProviderHandler)
        self.chats: list[dict[str, Any]] = []
        self.usage_sequence: list[dict[str, int]] = []

    def next_usage(self, _model: str) -> dict[str, int]:
        if self.usage_sequence:
            return self.usage_sequence.pop(0)
        return {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}


def compact_config(fake_port: int) -> dict[str, Any]:
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": "fake/solver",
        "small_model": "fake/compact",
        "provider": {
            "fake": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Synthetic loopback provider",
                "options": {"baseURL": f"http://127.0.0.1:{fake_port}/v1", "apiKey": "probe-key"},
                "models": {
                    "solver": {
                        "id": "solver",
                        "name": "Synthetic solver",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": True,
                        "limit": {"context": 65536, "output": 32768},
                        "variants": {"xhigh": {"reasoningEffort": "xhigh"}},
                        "cost": {"input": 0, "output": 0},
                    },
                    "compact": {
                        "id": "compact",
                        "name": "Synthetic compact summarizer",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": False,
                        "limit": {"context": 65536, "output": 512},
                        "variants": {"none": {"reasoningEffort": "none"}},
                        "cost": {"input": 0, "output": 0},
                    },
                    "options": {
                        "id": "options",
                        "name": "Synthetic options control",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": False,
                        "limit": {"context": 65536, "output": 1234},
                        "cost": {"input": 0, "output": 0},
                    },
                },
            }
        },
        "agent": {
            "build": {"model": "fake/solver", "variant": "xhigh", "options": {"reasoningEffort": "xhigh", "max_tokens": 32768}},
            "compaction": {"model": "fake/compact", "variant": "none", "options": {"reasoningEffort": "none", "max_tokens": 512}},
            "options_probe": {
                "model": "fake/options",
                "options": {"reasoning_effort": "xhigh", "max_tokens": 1234},
            },
            "title": {"disable": True},
            "summary": {"disable": True},
        },
        "compaction": {"auto": True, "reserved": 256},
    }


def public_config_view(config: dict[str, Any]) -> dict[str, Any]:
    provider = config.get("provider", {}).get("fake", {})
    models = provider.get("models", {})
    return {
        "model": config.get("model"),
        "small_model": config.get("small_model"),
        "compaction": config.get("compaction"),
        "agent": {
            name: {
                key: value
                for key, value in agent.items()
                if key in {"model", "variant", "disable", "options"}
            }
            for name, agent in config.get("agent", {}).items()
            if name in {"build", "compaction", "options_probe"}
        },
        "provider": {
            "fake": {
                "npm": provider.get("npm"),
                "models": {
                    name: {
                        key: value
                        for key, value in model.items()
                        if key in {"id", "limit", "reasoning", "tool_call", "variants"}
                    }
                    for name, model in models.items()
                },
            }
        },
    }


def terminate_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def select_chat(chats: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    return [chat for chat in chats if chat.get("request", {}).get("model") == model]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    parser.add_argument("--keep-temp", action="store_true", help="Keep the isolated temporary probe directory")
    args = parser.parse_args()
    out_path: Path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="opencode-native-compaction-probe-"))
    project = temp_root / "project"
    project.mkdir()
    for name in ("xdg", "data", "cache", "state"):
        (temp_root / name).mkdir()
    fake = FakeProviderServer()
    fake_thread = threading.Thread(target=fake.serve_forever, name="synthetic-provider", daemon=True)
    fake_thread.start()
    opencode_process: subprocess.Popen[str] | None = None
    log_handle: Any = None
    receipt: dict[str, Any] = {
        "schema": "opencode-native-compaction-probe/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "FAIL",
        "synthetic_only": True,
        "arc_data_loaded": False,
        "query_labels_loaded": False,
        "gpu_calls": False,
        "network_calls": False,
        "opencode": {"path": str(args.opencode.resolve())},
        "temporary_directory": str(temp_root),
    }

    try:
        config = compact_config(fake.server_address[1])
        (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "XDG_CONFIG_HOME": str(temp_root / "xdg"),
                "XDG_DATA_HOME": str(temp_root / "data"),
                "XDG_CACHE_HOME": str(temp_root / "cache"),
                "XDG_STATE_HOME": str(temp_root / "state"),
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
                "NO_COLOR": "1",
            }
        )
        version_run = subprocess.run([str(args.opencode), "--version"], capture_output=True, timeout=20, check=False)
        receipt["opencode"]["version"] = first_line(version_run.stdout or version_run.stderr)
        receipt["opencode"]["binary_sha256"] = sha256_file(args.opencode.resolve())

        op_port = reserve_port()
        log_handle = (temp_root / "opencode.log").open("w", encoding="utf-8")
        opencode_process = subprocess.Popen(
            [
                str(args.opencode),
                "serve",
                "--pure",
                "--port",
                str(op_port),
                "--hostname",
                "127.0.0.1",
                "--log-level",
                "WARN",
            ],
            cwd=project,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        op_base = f"http://127.0.0.1:{op_port}"
        directory_query = "?directory=" + urllib.parse.quote(str(project), safe="")
        config_response: dict[str, Any] | None = None
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            try:
                status, candidate = http_json(op_base, "/config" + directory_query, timeout=2)
                if status == 200 and isinstance(candidate, dict):
                    config_response = candidate
                    break
            except (OSError, urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        if config_response is None:
            raise RuntimeError("native OpenCode server did not expose /config")
        receipt["effective_config"] = public_config_view(config_response)

        status, created = http_json(op_base, "/session" + directory_query, "POST", {"title": "synthetic compaction probe"})
        if status != 200 or not isinstance(created, dict) or not created.get("id"):
            raise RuntimeError(f"session creation failed: HTTP {status}")
        session_id = str(created["id"])
        prompt_path = f"/session/{session_id}/message{directory_query}"
        status, prompt_response = http_json(
            op_base,
            prompt_path,
            "POST",
            {
                "agent": "build",
                "parts": [{"type": "text", "text": "Synthetic solver turn. Reply briefly."}],
            },
            timeout=30,
        )
        receipt["solver_prompt"] = {
            "http_status": status,
            "modelID": prompt_response.get("info", {}).get("modelID") if isinstance(prompt_response, dict) else None,
            "providerID": prompt_response.get("info", {}).get("providerID") if isinstance(prompt_response, dict) else None,
            "variant": prompt_response.get("info", {}).get("variant") if isinstance(prompt_response, dict) else None,
        }
        summarize_path = f"/session/{session_id}/summarize{directory_query}"
        status, summarize_response = http_json(
            op_base,
            summarize_path,
            "POST",
            {"providerID": "fake", "modelID": "solver"},
            timeout=30,
        )
        receipt["explicit_summarize"] = {
            "http_status": status,
            "response_boolean": summarize_response if isinstance(summarize_response, bool) else None,
            "requested_model": "fake/solver",
            "expected_hidden_agent_model": "fake/compact",
        }

        options_status, options_created = http_json(
            op_base,
            "/session" + directory_query,
            "POST",
            {"title": "synthetic options control"},
        )
        if options_status != 200 or not isinstance(options_created, dict) or not options_created.get("id"):
            raise RuntimeError(f"options-control session creation failed: HTTP {options_status}")
        options_id = str(options_created["id"])
        options_status, options_response = http_json(
            op_base,
            f"/session/{options_id}/message{directory_query}",
            "POST",
            {
                "agent": "options_probe",
                "parts": [{"type": "text", "text": "Synthetic options control turn. Reply briefly."}],
            },
            timeout=30,
        )
        receipt["agent_options_control"] = {
            "http_status": options_status,
            "configured_agent_option": "reasoning_effort=xhigh",
            "modelID": options_response.get("info", {}).get("modelID") if isinstance(options_response, dict) else None,
            "variant": options_response.get("info", {}).get("variant") if isinstance(options_response, dict) else None,
        }
        time.sleep(0.25)

        root_chats = select_chat(fake.chats, "solver")
        compact_chats = select_chat(fake.chats, "compact")
        options_chats = select_chat(fake.chats, "options")
        root_requests = [chat.get("request", {}) for chat in root_chats]
        compact_requests = [chat.get("request", {}) for chat in compact_chats]
        options_requests = [chat.get("request", {}) for chat in options_chats]
        checks = {
            "root_request_seen": bool(root_requests),
            "compaction_request_seen": bool(compact_requests),
            "root_endpoint_is_chat_completions": all(chat.get("path") == "/v1/chat/completions" for chat in root_chats),
            "compaction_endpoint_is_chat_completions": all(chat.get("path") == "/v1/chat/completions" for chat in compact_chats),
            "root_reasoning_effort_xhigh": any(request.get("reasoning_effort") == "xhigh" for request in root_requests),
            "compaction_reasoning_effort_none": any(request.get("reasoning_effort") == "none" for request in compact_requests),
            "root_max_tokens_32768": any(request.get("max_tokens") == 32768 for request in root_requests),
            "compaction_max_tokens_512": any(request.get("max_tokens") == 512 for request in compact_requests),
            "root_and_compaction_use_distinct_models": bool(root_requests)
            and bool(compact_requests)
            and {request.get("model") for request in root_requests} != {request.get("model") for request in compact_requests},
            "agent_options_reasoning_effort_not_emitted_without_variant": bool(options_requests)
            and all("reasoning_effort" not in request for request in options_requests),
            "all_chat_authorizations_redacted": all(
                chat.get("headers", {}).get("authorization") == "<bearer redacted>" for chat in fake.chats
            ),
        }
        receipt["captured_requests"] = {
            "total_chat_requests": len(fake.chats),
            "solver": root_chats,
            "compaction": compact_chats,
            "options_control": options_chats,
        }
        receipt["checks"] = checks
        receipt["status"] = "PASS" if all(checks.values()) else "FAIL"
        receipt["interpretation"] = {
            "supported_route": "provider.models.<model>.variants.<variant>.reasoningEffort, selected by agent.<name>.variant",
            "solver_route": "agent.build.model=fake/solver, variant=xhigh -> reasoning_effort=xhigh, max_tokens=32768",
            "compaction_route": "agent.compaction.model=fake/compact, variant=none -> reasoning_effort=none, max_tokens=512",
            "api_payload_precedence": "The explicit summarize body requested fake/solver; the hidden compaction agent routed the actual request to fake/compact.",
            "agent_options_control": "An agent.options.reasoning_effort value alone was tested on a separate synthetic agent; it was not serialized by the OpenAI-compatible body in this build. Use a model variant for this transport.",
        }
    except Exception as exc:  # receipt is useful even when a local binary changes
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if fake.chats:
            receipt["captured_requests"] = {"total_chat_requests": len(fake.chats), "all": fake.chats}
    finally:
        terminate_process(opencode_process)
        if log_handle is not None:
            log_handle.close()
        fake.shutdown()
        fake.server_close()
        if not args.keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)

    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt.get("status"), "out": str(out_path), "checks": receipt.get("checks", {})}, sort_keys=True))
    return 0 if receipt.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
