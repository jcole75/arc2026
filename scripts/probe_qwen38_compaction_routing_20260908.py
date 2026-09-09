#!/usr/bin/env python3
"""Prove Qwen3.8 thinking routing for an isolated native OpenCode config.

The probe has two independent parts:

* the saved teacher tokenizer is rendered with its exact embedded Qwen chat
  template, using synthetic messages only; and
* native OpenCode 1.18.21 talks to a local fake OpenAI-compatible provider.

The fake provider records request metadata, never prompt text.  No ARC data,
labels, GPU, model weights, or external network are used.  This is a transport
and template proof, not a quality or throughput measurement.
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
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping

from qwen38_compaction_routing import (
    COMPACTION_MAX_TOKENS,
    SERVED_MODEL_ID,
    SOLVER_MAX_TOKENS,
    RoutingIdentityError,
    apply_compaction_policy,
    build_opencode_config,
    build_vllm_payload,
    effective_vllm_template_kwargs,
    routes,
    validate_completion_model,
    validate_opencode_alias_config,
    validate_served_model_ids,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROVENANCE = Path(
    "/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/"
    "distillation_archive/TEACHER_RUNTIME_PROVENANCE.json"
)
DEFAULT_OUT = ROOT / "docs/experiments/qwen38_compaction_routing_probe_20260908.json"
DEFAULT_REPORT = ROOT / "docs/experiments/qwen38_compaction_routing_probe_20260908.md"
DEFAULT_OPENCODE = Path("/home/jcole75/.local/bin/opencode")
SYNTHETIC_MESSAGES = [
    {"role": "system", "content": "Synthetic system message."},
    {"role": "user", "content": "Synthetic user message."},
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def first_line(value: bytes) -> str:
    return value.decode("utf-8", "replace").strip().splitlines()[0] if value.strip() else ""


def reserve_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def http_json(
    base: str,
    path: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = urllib.request.Request(base + path, data=payload, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        return response.status, json.loads(raw or b"null")


def content_length(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, Mapping):
                total += len(str(part.get("text", "")))
                total += len(str(part.get("content", "")))
            else:
                total += len(str(part))
        return total
    return len(str(content))


def message_summary(messages: Any) -> list[dict[str, Any]]:
    """Record shape and lengths only; deliberately omit message content."""
    result: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return result
    for message in messages:
        if not isinstance(message, Mapping):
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
        if self.path.split("?", 1)[0].rstrip("/").endswith("/models"):
            body = {
                "object": "list",
                "data": [{"id": SERVED_MODEL_ID, "object": "model", "owned_by": "synthetic"}],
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

        if self.path.split("?", 1)[0].rstrip("/").endswith("/chat/completions") and isinstance(body, Mapping):
            selected = {
                key: body[key]
                for key in (
                    "model",
                    "stream",
                    "stream_options",
                    "max_tokens",
                    "max_completion_tokens",
                    "reasoning_effort",
                    "temperature",
                    "top_p",
                    "chat_template_kwargs",
                )
                if key in body
            }
            entry = {
                "path": self.path.split("?", 1)[0],
                "headers": self._safe_headers(),
                "request": selected,
                "messages": message_summary(body.get("messages")),
            }
            self.server.chats.append(entry)
            kwargs = body.get("chat_template_kwargs")
            is_compaction = isinstance(kwargs, Mapping) and kwargs.get("enable_thinking") is False
            text = self.server.compaction_response if is_compaction else self.server.solver_response
            response_model = SERVED_MODEL_ID
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                first = {
                    "id": "synthetic-qwen-routing",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": response_model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}
                    ],
                }
                second = {
                    "id": "synthetic-qwen-routing",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": response_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                }
                self.wfile.write(("data: " + json.dumps(first) + "\n\n").encode("utf-8"))
                self.wfile.write(("data: " + json.dumps(second) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._send_json(
                {
                    "id": "synthetic-qwen-routing",
                    "object": "chat.completion",
                    "model": response_model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                }
            )
            return

        self._send_json({"ok": True})


class FakeProviderServer(http.server.ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeProviderHandler)
        self.chats: list[dict[str, Any]] = []
        self.solver_response = "Synthetic solver response."
        self.compaction_response = "Synthetic compact summary."


def terminate_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def public_config_view(config: Mapping[str, Any], provider_id: str = "vllm") -> dict[str, Any]:
    """Keep the receipt to routing fields and omit provider secrets/URLs."""
    provider = config.get("provider", {})
    provider_cfg = provider.get(provider_id, {}) if isinstance(provider, Mapping) else {}
    models = provider_cfg.get("models", {}) if isinstance(provider_cfg, Mapping) else {}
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
            for name, agent in (config.get("agent", {}) or {}).items()
            if name in {"build", "compaction"} and isinstance(agent, Mapping)
        },
        "provider": {
            provider_id: {
                "npm": provider_cfg.get("npm") if isinstance(provider_cfg, Mapping) else None,
                "models": {
                    name: {
                        key: value
                        for key, value in model.items()
                        if key in {"id", "limit", "reasoning", "tool_call", "variants"}
                    }
                    for name, model in models.items()
                    if isinstance(model, Mapping)
                },
            }
        },
    }


def load_exact_tokenizer(provenance_path: Path, work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render synthetic messages with the exact saved teacher tokenizer/template."""
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    files = provenance["small_model_files"]
    tokenizer_source = provenance_path.parent / "teacher_tokenizer.json"
    expected_tokenizer = files["tokenizer.json"]
    if not tokenizer_source.is_file():
        raise FileNotFoundError(tokenizer_source)
    actual_tokenizer_sha = sha256_file(tokenizer_source)
    if actual_tokenizer_sha != expected_tokenizer["sha256"]:
        raise RuntimeError("saved teacher tokenizer hash does not match provenance")

    tokenizer_dir = work_dir / "exact-tokenizer"
    tokenizer_dir.mkdir(parents=True)
    shutil.copyfile(tokenizer_source, tokenizer_dir / "tokenizer.json")
    for filename in ("config.json", "generation_config.json", "tokenizer_config.json", "model.safetensors.index.json"):
        (tokenizer_dir / filename).write_text(files[filename]["text"], encoding="utf-8")
    template = files["chat_template.jinja"]["text"]
    (tokenizer_dir / "chat_template.jinja").write_text(template, encoding="utf-8")

    from transformers import Qwen2TokenizerFast, __version__ as transformers_version

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    tokenizer.chat_template = template

    rendered: dict[str, Any] = {
        "tokenizer_sha256": actual_tokenizer_sha,
        "tokenizer_size_bytes": tokenizer_source.stat().st_size,
        "template_sha256": sha256_text(template),
        "template_size_bytes": len(template.encode("utf-8")),
        "transformers_version": transformers_version,
        "tokenizer_class": type(tokenizer).__name__,
        "synthetic_message_roles": [message["role"] for message in SYNTHETIC_MESSAGES],
        "modes": {},
    }

    for mode, kwargs in (
        ("thinking_xhigh", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
        ("thinking_low", {"enable_thinking": True, "reasoning_effort": "low"}),
        ("no_thinking", {"enable_thinking": False}),
    ):
        text = tokenizer.apply_chat_template(
            SYNTHETIC_MESSAGES,
            add_generation_prompt=True,
            tokenize=False,
            **kwargs,
        )
        encoded = tokenizer.apply_chat_template(
            SYNTHETIC_MESSAGES,
            add_generation_prompt=True,
            tokenize=True,
            **kwargs,
        )
        ids = encoded[0] if encoded and isinstance(encoded[0], list) else encoded
        rendered["modes"][mode] = {
            "rendered_chars": len(text),
            "rendered_sha256": sha256_text(text),
            "token_count": len(ids),
            "contains_reasoning_effort_instruction": "Reasoning effort is set to" in text,
            "ends_with_open_think": text.endswith("<think>\n"),
            "ends_with_empty_think": text.endswith("<think>\n\n</think>\n\n"),
        }

    errors: dict[str, str] = {}
    try:
        tokenizer.apply_chat_template(
            SYNTHETIC_MESSAGES,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
            reasoning_effort="none",
        )
    except Exception as exc:  # template-level fail closed behavior is evidence
        errors["thinking_true_reasoning_none"] = f"{type(exc).__name__}: {exc}"
    rendered["expected_rejections"] = errors
    return rendered, {
        "container": provenance.get("container"),
        "docker_image_id": provenance.get("docker_image_id"),
        "model_host_path": provenance.get("model_host_path"),
        "command": provenance.get("command"),
        "served_model_id": SERVED_MODEL_ID,
        "weight_payload_hashed": provenance.get("weight_payload_hashed"),
        "pretraining_contents": provenance.get("pretraining_contents"),
    }


def classify_chats(chats: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {"solver": [], "compaction": [], "other": []}
    for chat in chats:
        request = chat.get("request", {})
        kwargs = request.get("chat_template_kwargs")
        if isinstance(kwargs, Mapping) and kwargs.get("enable_thinking") is False:
            groups["compaction"].append(chat)
        elif isinstance(kwargs, Mapping) and kwargs.get("enable_thinking") is True:
            groups["solver"].append(chat)
        else:
            groups["other"].append(chat)
    return groups


def run_native_probe(opencode_path: Path, temp_root: Path) -> dict[str, Any]:
    fake = FakeProviderServer()
    fake_thread = threading.Thread(target=fake.serve_forever, name="synthetic-qwen-provider", daemon=True)
    fake_thread.start()
    process: subprocess.Popen[str] | None = None
    log_handle: Any = None
    result: dict[str, Any] = {"fake_provider": {"served_model_id": SERVED_MODEL_ID}}
    project = temp_root / "opencode-project"
    project.mkdir()
    config = build_opencode_config(f"http://127.0.0.1:{fake.server_address[1]}")
    validate_opencode_alias_config(config)
    (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    try:
        fake_base = f"http://127.0.0.1:{fake.server_address[1]}"
        status, models_payload = http_json(fake_base, "/v1/models")
        if status != 200:
            raise RuntimeError(f"synthetic /v1/models failed: HTTP {status}")
        validate_served_model_ids(models_payload)
        result["fake_provider"]["models_status"] = status
        result["fake_provider"]["models_ids"] = [item.get("id") for item in models_payload.get("data", [])]

        env = os.environ.copy()
        for name in ("xdg", "data", "cache", "state"):
            (temp_root / name).mkdir()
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
        version_run = subprocess.run([str(opencode_path), "--version"], capture_output=True, timeout=20, check=False)
        result["opencode"] = {
            "path": str(opencode_path.resolve()),
            "version": first_line(version_run.stdout or version_run.stderr),
            "binary_sha256": sha256_file(opencode_path.resolve()),
        }
        op_port = reserve_port()
        log_handle = (temp_root / "opencode.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [
                str(opencode_path),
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
                config_status, candidate = http_json(op_base, "/config" + directory_query, timeout=2)
                if config_status == 200 and isinstance(candidate, dict):
                    config_response = candidate
                    break
            except (OSError, urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        if config_response is None:
            raise RuntimeError("native OpenCode server did not expose /config")
        validate_opencode_alias_config(config_response)
        result["effective_config"] = public_config_view(config_response, "vllm")

        status, created = http_json(op_base, "/session" + directory_query, "POST", {"title": "synthetic Qwen routing"})
        if status != 200 or not isinstance(created, Mapping) or not created.get("id"):
            raise RuntimeError(f"session creation failed: HTTP {status}")
        session_id = str(created["id"])
        status, prompt_response = http_json(
            op_base,
            f"/session/{session_id}/message{directory_query}",
            "POST",
            {"agent": "build", "parts": [{"type": "text", "text": "Synthetic solver turn. Reply briefly."}]},
            timeout=30,
        )
        result["solver_prompt"] = {
            "http_status": status,
            "modelID": prompt_response.get("info", {}).get("modelID") if isinstance(prompt_response, Mapping) else None,
            "providerID": prompt_response.get("info", {}).get("providerID") if isinstance(prompt_response, Mapping) else None,
            "variant": prompt_response.get("info", {}).get("variant") if isinstance(prompt_response, Mapping) else None,
        }
        status, summarize_response = http_json(
            op_base,
            f"/session/{session_id}/summarize{directory_query}",
            "POST",
            {"providerID": "vllm", "modelID": SERVED_MODEL_ID},
            timeout=30,
        )
        result["explicit_summarize"] = {
            "http_status": status,
            "response_boolean": summarize_response if isinstance(summarize_response, bool) else None,
            "requested_model": f"vllm/{SERVED_MODEL_ID}",
            "expected_hidden_agent_model": "vllm/qwen38-nvfp4-compact",
        }
        time.sleep(0.25)
        groups = classify_chats(fake.chats)
        result["captured_requests"] = {
            "total_chat_requests": len(fake.chats),
            "solver": groups["solver"],
            "compaction": groups["compaction"],
            "other": groups["other"],
        }
        solver_requests = [chat["request"] for chat in groups["solver"]]
        compact_requests = [chat["request"] for chat in groups["compaction"]]
        checks = {
            "models_identity_valid": True,
            "config_aliases_valid": True,
            "solver_request_seen": bool(solver_requests),
            "compaction_request_seen": bool(compact_requests),
            "solver_endpoint_is_chat_completions": all(chat["path"] == "/v1/chat/completions" for chat in groups["solver"]),
            "compaction_endpoint_is_chat_completions": all(chat["path"] == "/v1/chat/completions" for chat in groups["compaction"]),
            "solver_uses_one_served_id": all(request.get("model") == SERVED_MODEL_ID for request in solver_requests),
            "compaction_uses_one_served_id": all(request.get("model") == SERVED_MODEL_ID for request in compact_requests),
            "solver_reasoning_effort_xhigh": any(request.get("reasoning_effort") == "xhigh" for request in solver_requests),
            "compaction_reasoning_effort_none": any(request.get("reasoning_effort") == "none" for request in compact_requests),
            "solver_thinking_explicit_true": any(
                request.get("chat_template_kwargs") == {"enable_thinking": True} for request in solver_requests
            ),
            "compaction_thinking_explicit_false": any(
                request.get("chat_template_kwargs") == {"enable_thinking": False} for request in compact_requests
            ),
            "solver_max_tokens_32768": any(request.get("max_tokens") == SOLVER_MAX_TOKENS for request in solver_requests),
            "compaction_max_tokens_8192": any(request.get("max_tokens") == COMPACTION_MAX_TOKENS for request in compact_requests),
            "same_remote_model_for_both_aliases": bool(solver_requests)
            and bool(compact_requests)
            and {request.get("model") for request in solver_requests + compact_requests} == {SERVED_MODEL_ID},
            "authorization_headers_redacted": all(
                chat.get("headers", {}).get("authorization") in (None, "<bearer redacted>") for chat in fake.chats
            ),
        }
        result["checks"] = checks
    finally:
        terminate_process(process)
        if log_handle is not None:
            log_handle.close()
        fake.shutdown()
        fake.server_close()
    return result


def harness_shaped_config(fake_port: int) -> dict[str, Any]:
    """Build the current runner's minimal config, then apply only the policy."""
    baseline = {
        "model": f"llama.cpp/{SERVED_MODEL_ID}",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "local OpenAI-compatible ARC model",
                "options": {"baseURL": f"http://127.0.0.1:{fake_port}/v1"},
                "models": {
                    SERVED_MODEL_ID: {
                        "name": "Qwen3.8-27B ARC fallback",
                        "limit": {"context": 65536, "output": SOLVER_MAX_TOKENS},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
        },
    }
    # There is intentionally no small_model, top-level compaction override, or
    # root build-agent override in this fixture: those belong to the caller.
    return apply_compaction_policy(baseline, provider_id="llama.cpp")


def run_harness_shaped_native_probe(opencode_path: Path, temp_root: Path) -> dict[str, Any]:
    """Run the policy against the exact minimal ARC runner config shape."""
    fake = FakeProviderServer()
    fake_thread = threading.Thread(target=fake.serve_forever, name="synthetic-harness-provider", daemon=True)
    fake_thread.start()
    process: subprocess.Popen[str] | None = None
    log_handle: Any = None
    project = temp_root / "harness-shaped-project"
    project.mkdir()
    result: dict[str, Any] = {"provider_id": "llama.cpp", "baseline_shape": {"implicit_model_id": True}}
    try:
        config = harness_shaped_config(fake.server_address[1])
        applied_models = config["provider"]["llama.cpp"]["models"]
        applied_agent = config["agent"]["compaction"]
        result["policy_view"] = {
            "model": config.get("model"),
            "has_small_model": "small_model" in config,
            "has_top_level_compaction": "compaction" in config,
            "root_model_id_field_present": "id" in applied_models[SERVED_MODEL_ID],
            "root_context": applied_models[SERVED_MODEL_ID]["limit"]["context"],
            "root_output": applied_models[SERVED_MODEL_ID]["limit"]["output"],
            "compact_alias_id": applied_models["qwen38-nvfp4-compact"]["id"],
            "compact_context": applied_models["qwen38-nvfp4-compact"]["limit"]["context"],
            "compact_output": applied_models["qwen38-nvfp4-compact"]["limit"]["output"],
            "compact_agent_model": applied_agent["model"],
            "compact_agent_options": applied_agent["options"],
        }
        (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        fake_base = f"http://127.0.0.1:{fake.server_address[1]}"
        status, models_payload = http_json(fake_base, "/v1/models")
        validate_served_model_ids(models_payload)
        result["models_status"] = status
        env = os.environ.copy()
        for name in ("xdg", "data", "cache", "state"):
            (temp_root / f"harness-{name}").mkdir()
        env.update(
            {
                "XDG_CONFIG_HOME": str(temp_root / "harness-xdg"),
                "XDG_DATA_HOME": str(temp_root / "harness-data"),
                "XDG_CACHE_HOME": str(temp_root / "harness-cache"),
                "XDG_STATE_HOME": str(temp_root / "harness-state"),
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
                "NO_COLOR": "1",
            }
        )
        version_run = subprocess.run([str(opencode_path), "--version"], capture_output=True, timeout=20, check=False)
        result["opencode"] = {
            "path": str(opencode_path.resolve()),
            "version": first_line(version_run.stdout or version_run.stderr),
            "binary_sha256": sha256_file(opencode_path.resolve()),
        }
        op_port = reserve_port()
        log_handle = (temp_root / "harness-opencode.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [
                str(opencode_path),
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
                config_status, candidate = http_json(op_base, "/config" + directory_query, timeout=2)
                if config_status == 200 and isinstance(candidate, dict):
                    config_response = candidate
                    break
            except (OSError, urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        if config_response is None:
            raise RuntimeError("native OpenCode server did not expose harness-shaped /config")
        effective_provider = config_response.get("provider", {}).get("llama.cpp", {})
        effective_models = effective_provider.get("models", {}) if isinstance(effective_provider, Mapping) else {}
        effective_agents = config_response.get("agent", {})
        result["effective_config"] = public_config_view(config_response, "llama.cpp")

        status, created = http_json(op_base, "/session" + directory_query, "POST", {"title": "synthetic harness shape"})
        if status != 200 or not isinstance(created, Mapping) or not created.get("id"):
            raise RuntimeError(f"harness-shaped session creation failed: HTTP {status}")
        session_id = str(created["id"])
        status, solver_response = http_json(
            op_base,
            f"/session/{session_id}/message{directory_query}",
            "POST",
            {"agent": "build", "parts": [{"type": "text", "text": "Synthetic harness-shaped solver turn."}]},
            timeout=30,
        )
        status_summary, summarize_response = http_json(
            op_base,
            f"/session/{session_id}/summarize{directory_query}",
            "POST",
            {"providerID": "llama.cpp", "modelID": SERVED_MODEL_ID},
            timeout=30,
        )
        result["solver_prompt"] = {
            "http_status": status,
            "modelID": solver_response.get("info", {}).get("modelID") if isinstance(solver_response, Mapping) else None,
            "providerID": solver_response.get("info", {}).get("providerID") if isinstance(solver_response, Mapping) else None,
        }
        result["explicit_summarize"] = {
            "http_status": status_summary,
            "response_boolean": summarize_response if isinstance(summarize_response, bool) else None,
            "requested_model": f"llama.cpp/{SERVED_MODEL_ID}",
            "expected_hidden_agent_model": "llama.cpp/qwen38-nvfp4-compact",
        }
        time.sleep(0.25)
        groups = classify_chats(fake.chats)
        result["captured_requests"] = {
            "total_chat_requests": len(fake.chats),
            "solver_default": groups["other"],
            "compaction": groups["compaction"],
        }
        solver_requests = [chat["request"] for chat in groups["other"]]
        compact_requests = [chat["request"] for chat in groups["compaction"]]
        checks = {
            "effective_root_alias_implicit_id": isinstance(effective_models, Mapping)
            and effective_models.get(SERVED_MODEL_ID, {}).get("id") is None,
            "effective_compact_alias_bound": isinstance(effective_models, Mapping)
            and effective_models.get("qwen38-nvfp4-compact", {}).get("id") == SERVED_MODEL_ID,
            "effective_compaction_agent_bound": isinstance(effective_agents, Mapping)
            and effective_agents.get("compaction", {}).get("model") == "llama.cpp/qwen38-nvfp4-compact",
            "no_small_model_added": "small_model" not in config_response,
            "no_top_level_compaction_added": "compaction" not in config_response,
            "solver_default_request_seen": bool(solver_requests),
            "compaction_request_seen": bool(compact_requests),
            "solver_default_uses_served_id": all(request.get("model") == SERVED_MODEL_ID for request in solver_requests),
            "compaction_uses_served_id": all(request.get("model") == SERVED_MODEL_ID for request in compact_requests),
            "compaction_reasoning_effort_none": any(request.get("reasoning_effort") == "none" for request in compact_requests),
            "compaction_thinking_explicit_false": any(
                request.get("chat_template_kwargs") == {"enable_thinking": False} for request in compact_requests
            ),
            "compaction_max_tokens_8192": any(request.get("max_tokens") == COMPACTION_MAX_TOKENS for request in compact_requests),
            "authorization_headers_redacted": all(
                chat.get("headers", {}).get("authorization") in (None, "<bearer redacted>") for chat in fake.chats
            ),
        }
        result["checks"] = checks
    finally:
        terminate_process(process)
        if log_handle is not None:
            log_handle.close()
        fake.shutdown()
        fake.server_close()
    return result


def fail_closed_tests(config: Mapping[str, Any]) -> dict[str, Any]:
    tests: dict[str, Any] = {}
    validate_opencode_alias_config(config)
    tests["valid_config_accepts"] = True
    valid_models = {"data": [{"id": SERVED_MODEL_ID}]}
    validate_served_model_ids(valid_models)
    tests["valid_models_accept"] = True
    validate_completion_model({"model": SERVED_MODEL_ID})
    tests["valid_completion_accepts"] = True
    for name, action in (
        ("missing_served_model_rejects", lambda: validate_served_model_ids({"data": [{"id": "wrong"}]})),
        ("wrong_completion_model_rejects", lambda: validate_completion_model({"model": "wrong"})),
    ):
        try:
            action()
        except RoutingIdentityError:
            tests[name] = True
        else:
            tests[name] = False
    mutated = json.loads(json.dumps(config))
    mutated["provider"]["vllm"]["models"]["qwen38-nvfp4-compact"]["id"] = "wrong"
    try:
        validate_opencode_alias_config(mutated)
    except RoutingIdentityError:
        tests["wrong_alias_binding_rejects"] = True
    else:
        tests["wrong_alias_binding_rejects"] = False
    return tests


def integration_policy_test() -> dict[str, Any]:
    """Exercise the production integration interface on a synthetic config."""
    baseline: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "model": "vllm/qwen38-nvfp4",
        "small_model": "vllm/qwen38-nvfp4",
        "provider": {
            "vllm": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": "http://synthetic.invalid/v1", "apiKey": "synthetic-secret"},
                "models": {
                    "qwen38-nvfp4": {
                        "id": SERVED_MODEL_ID,
                        "name": "existing solver",
                        "reasoning": True,
                        "limit": {"context": 65536, "output": SOLVER_MAX_TOKENS},
                        "variants": {"xhigh": {"reasoningEffort": "xhigh"}},
                    }
                },
            }
        },
        "agent": {
            "build": {
                "model": "vllm/qwen38-nvfp4",
                "variant": "xhigh",
                "options": {
                    "reasoningEffort": "xhigh",
                    "max_tokens": SOLVER_MAX_TOKENS,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            },
            "review": {"model": "vllm/qwen38-nvfp4"},
        },
        "permission": {"*": "deny", "read": "allow"},
        "compaction": {"auto": False, "reserved": 123},
    }
    applied = apply_compaction_policy(baseline)
    validate_opencode_alias_config(applied)
    protected_paths = (
        ("model", baseline.get("model"), applied.get("model")),
        ("small_model", baseline.get("small_model"), applied.get("small_model")),
        ("provider.npm", baseline["provider"]["vllm"]["npm"], applied["provider"]["vllm"]["npm"]),
        ("provider.options", baseline["provider"]["vllm"]["options"], applied["provider"]["vllm"]["options"]),
        ("agent.build", baseline["agent"]["build"], applied["agent"]["build"]),
        ("agent.review", baseline["agent"]["review"], applied["agent"]["review"]),
        ("permission", baseline["permission"], applied["permission"]),
        ("compaction", baseline["compaction"], applied["compaction"]),
    )
    return {
        "interface": "apply_compaction_policy(existing_config, provider_id='vllm', served_model_id='qwen38-nvfp4')",
        "matched_context_limit": applied["provider"]["vllm"]["models"]["qwen38-nvfp4-compact"]["limit"]["context"],
        "compact_output_limit": applied["provider"]["vllm"]["models"]["qwen38-nvfp4-compact"]["limit"]["output"],
        "compact_alias_added": "qwen38-nvfp4-compact" in applied["provider"]["vllm"]["models"],
        "hidden_compaction_agent_added": applied["agent"]["compaction"]["model"] == "vllm/qwen38-nvfp4-compact",
        "protected_fields_unchanged": all(before == after for _path, before, after in protected_paths),
        "protected_field_names": [path for path, _before, _after in protected_paths],
        "secret_value_recorded": False,
    }


def build_report(receipt: Mapping[str, Any]) -> str:
    checks = receipt.get("checks", {})
    template = receipt.get("tokenizer", {})
    modes = template.get("modes", {})
    native = receipt.get("native_opencode", {})
    harness = receipt.get("harness_shaped_native", {})
    return f"""# Qwen3.8 native compaction routing probe — 2026-09-08

Status: **{receipt.get('status')}**.  This is a synthetic, label-free transport
and tokenizer proof.  It does not measure ARC accuracy, latency, throughput, or
the quality of a compact summary.

## Finding

The saved Qwen chat template requires an explicit `enable_thinking=false` for a
no-thinking compaction request.  `reasoning_effort=none` by itself is unsafe:
when thinking remains enabled, the template rejects `none`.  With thinking
disabled, the template emits an empty `<think>` block and no reasoning-effort
instruction.  The initial compact-summary output budget is **8,192 tokens**;
this is a tunable starting point, not an experimentally optimized value.

The native OpenCode proof uses two local aliases bound to the same vLLM served
ID `{SERVED_MODEL_ID}`.  The solver alias sends `reasoning_effort=xhigh`,
`chat_template_kwargs={{"enable_thinking": true}}`, and `max_tokens=32768`.
The hidden compaction agent sends `reasoning_effort=none`,
`chat_template_kwargs={{"enable_thinking": false}}`, and `max_tokens=8192`.
The fake provider saw both requests at `/v1/chat/completions` with the same
remote model ID, so local aliasing does not imply a second model or a second
weight set.

## Template evidence

The probe reconstructed the tokenizer from the saved teacher provenance and
verified the content hashes.  It rendered only two synthetic messages; no ARC
grid or solution text was loaded.  The relevant mode summaries are:

| Mode | Characters | Tokens | Reasoning instruction | Suffix |
|---|---:|---:|---|---|
| thinking / xhigh | {modes.get('thinking_xhigh', {}).get('rendered_chars')} | {modes.get('thinking_xhigh', {}).get('token_count')} | {modes.get('thinking_xhigh', {}).get('contains_reasoning_effort_instruction')} | open `<think>` |
| thinking / low | {modes.get('thinking_low', {}).get('rendered_chars')} | {modes.get('thinking_low', {}).get('token_count')} | {modes.get('thinking_low', {}).get('contains_reasoning_effort_instruction')} | open `<think>` |
| no thinking | {modes.get('no_thinking', {}).get('rendered_chars')} | {modes.get('no_thinking', {}).get('token_count')} | {modes.get('no_thinking', {}).get('contains_reasoning_effort_instruction')} | empty `<think>` |

The expected rejection for `enable_thinking=true, reasoning_effort=none` is
recorded in the JSON receipt without storing the rendered prompt.

## Routing evidence

The native OpenCode binary was run in a temporary project/config and a local
loopback fake provider.  The effective config and request captures are in the
JSON receipt; message contents are replaced by roles, lengths, and marker
booleans.  The compaction call was initiated through `/session/{{id}}/summarize`;
the request body named the normal model, while OpenCode's hidden compaction
agent selected the compact alias.

The route is safe to admit only after two checks: `/v1/models` must advertise
the exact served ID, and completion responses must identify that same ID.
Unknown alias bindings and mismatched completion/model-list IDs are rejected
by the helper before generation.

The implementation is isolated in
`scripts/qwen38_compaction_routing.py`; it does not edit the shared ARC runner
or global OpenCode configuration.

The production integration entry point is
`apply_compaction_policy(existing_config, provider_id, served_model_id)`.  Its
synthetic contract test adds only the compact provider alias and hidden
compaction agent, keeps the existing root model, provider options, permissions,
build agent, and top-level compaction settings unchanged, and retains the
matched **65,536-token context**.  The standalone full-config builder in the
probe is only a transport fixture; it is not the production experiment config.

The same policy was also run against the current ARC runner's minimal config
shape: provider `llama.cpp`, root model key `{SERVED_MODEL_ID}` with its remote
`id` omitted (OpenCode uses the key as the implicit ID), no `small_model`, no
top-level `compaction` block, and no root build-agent override.  The resulting
native capture is in `harness_shaped_native`.  This is separate from the full
transport fixture above and confirms that applying the policy does not
introduce those caller-owned settings.

## Validation

All native routing checks: `{all(checks.values()) if checks else False}`.
Harness-shaped native checks: `{all(harness.get('checks', {}).values()) if harness.get('checks') else False}`.
All fail-closed identity checks: `{all(receipt.get('fail_closed_tests', {}).values()) if receipt.get('fail_closed_tests') else False}`.

For the provider-side merge rule, vLLM's official protocol documentation says
request-level `chat_template_kwargs` are merged with the automatically derived
thinking setting and the explicit request value takes precedence:

* <https://docs.vllm.ai/en/latest/features/reasoning_outputs/>
* <https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/chat_completion/protocol/>
* <https://docs.vllm.ai/en/latest/api/vllm/entrypoints/launchers/cli_args/>

The next live test should use the existing Qwen vLLM server and compare the
8,192-token compact route against the current solver route while checking
that the solver still has its full 32,768-token allowance.  This probe itself
made no GPU or external network call.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    parser.add_argument("--keep-temp", action="store_true", help="Keep isolated temporary probe files")
    args = parser.parse_args()
    out_path = args.out.resolve()
    report_path = args.report.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="qwen38-compaction-routing-"))
    receipt: dict[str, Any] = {
        "schema": "qwen38-compaction-routing-probe/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "FAIL",
        "synthetic_only": True,
        "arc_data_loaded": False,
        "query_labels_loaded": False,
        "gpu_calls": False,
        "external_network_calls": False,
        "loopback_network_calls": True,
        "provenance_path": str(args.provenance.resolve()),
    }
    try:
        receipt["provenance_sha256"] = sha256_file(args.provenance.resolve())
        tokenizer, model_provenance = load_exact_tokenizer(args.provenance.resolve(), temp_root)
        receipt["tokenizer"] = tokenizer
        receipt["model_provenance"] = model_provenance
        config = build_opencode_config("http://127.0.0.1:1")
        receipt["payload_semantics"] = {
            role: {
                "model": route.served_model_id,
                "max_tokens": route.max_tokens,
                "reasoning_effort": route.reasoning_effort,
                "chat_template_kwargs": route.chat_template_kwargs,
                "effective_template_kwargs": effective_vllm_template_kwargs(
                    build_vllm_payload(route, SYNTHETIC_MESSAGES)
                ),
            }
            for role, route in ((route.role, route) for route in routes())
        }
        receipt["fail_closed_tests"] = fail_closed_tests(config)
        receipt["integration_policy"] = integration_policy_test()
        receipt["native_opencode"] = run_native_probe(args.opencode.resolve(), temp_root)
        receipt["harness_shaped_native"] = run_harness_shaped_native_probe(args.opencode.resolve(), temp_root)
        native_checks = receipt["native_opencode"].get("checks", {})
        all_checks = {f"native.{key}": value for key, value in native_checks.items()}
        harness_checks = receipt["harness_shaped_native"].get("checks", {})
        all_checks.update({f"harness.{key}": value for key, value in harness_checks.items()})
        all_checks.update({f"fail_closed.{key}": value for key, value in receipt["fail_closed_tests"].items()})
        all_checks.update(
            {
                "integration.protected_fields_unchanged": receipt["integration_policy"]["protected_fields_unchanged"],
                "integration.compact_alias_added": receipt["integration_policy"]["compact_alias_added"],
                "integration.hidden_compaction_agent_added": receipt["integration_policy"]["hidden_compaction_agent_added"],
                "integration.matched_context_65536": receipt["integration_policy"]["matched_context_limit"] == 65536,
            }
        )
        all_checks["template.no_thinking_empty_suffix"] = tokenizer["modes"]["no_thinking"]["ends_with_empty_think"]
        all_checks["template.thinking_open_suffix"] = tokenizer["modes"]["thinking_xhigh"]["ends_with_open_think"]
        all_checks["template.none_rejected_when_thinking"] = "thinking_true_reasoning_none" in tokenizer["expected_rejections"]
        receipt["checks"] = all_checks
        receipt["status"] = "PASS" if all(all_checks.values()) else "FAIL"
    except Exception as exc:  # preserve useful local failure evidence
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if args.keep_temp:
            receipt["temporary_directory"] = str(temp_root)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(build_report(receipt), encoding="utf-8")
    print(json.dumps({"status": receipt.get("status"), "out": str(out_path), "report": str(report_path)}, sort_keys=True))
    return 0 if receipt.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
