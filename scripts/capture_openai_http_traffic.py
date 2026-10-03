#!/usr/bin/env python3
"""Capture OpenAI-compatible HTTP entity bodies while transparently proxying.

The proxy deliberately records the exact request body bytes received from the
client and the exact response entity bytes returned by the upstream HTTP
library.  By default it forwards JSON/SSE payloads without rewriting them;
usage metadata is parsed separately into a sidecar.  The
opt-in ``--include-usage`` mode adds the OpenAI streaming usage request field
without changing the original captured request and writes a usage sidecar
while the response is streamed.  Usage parsing is independent of the
retained-response byte limit.  Hop-by-hop headers are removed and downstream
responses are emitted with HTTP/1.1 chunked transfer encoding so streaming
clients receive data as it arrives.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, ClassVar


HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
STREAM_READ_BYTES = 64 * 1024
# A capture is evidence for later audit, while the downstream stream still
# needs to flush every chunk for token latency.  Batching the file flushes
# avoids one syscall per model token without allowing more than this much
# completed response data to remain buffered in a worker process.
RESPONSE_FILE_FLUSH_BYTES = 1024 * 1024
RESPONSE_FILE_FLUSH_INTERVAL_SECONDS = 0.25
USAGE_CAPTURE_PATHS = {"/v1/chat/completions", "/v1/responses"}
CHAT_USAGE_REQUEST_PATH = "/v1/chat/completions"
JSON_USAGE_BUFFER_BYTES = 8 * 1024 * 1024
SSE_BUFFER_MAX_BYTES = 8 * 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_usage_request(
    request_body: bytes,
    *,
    method: str,
    path: str,
    enabled: bool,
) -> tuple[bytes, dict[str, Any]]:
    """Add streaming usage opt-in while preserving the original request body.

    The original bytes are always retained as ``request.body``.  Only the
    forwarded copy is changed only for streaming Chat Completions requests.
    Responses requests are captured unchanged because their usage is emitted
    in ``response.completed.response.usage`` events rather than through the
    Chat Completions ``stream_options`` field. All existing JSON fields,
    including prompt/messages, model, sampling and thinking fields, are copied
    unchanged; ``stream_options.include_usage`` is the only field written by
    this function.
    """
    info: dict[str, Any] = {
        "requested": bool(enabled),
        "eligible": method.upper() == "POST" and path.split("?", 1)[0] in USAGE_CAPTURE_PATHS,
        "injected": False,
        "reason": "disabled" if not enabled else None,
        "preserved_fields": [],
    }
    if not enabled:
        return request_body, info
    if not info["eligible"]:
        info["reason"] = "path_not_eligible"
        return request_body, info
    if path.split("?", 1)[0] != CHAT_USAGE_REQUEST_PATH:
        info["reason"] = "responses_nested_usage"
        return request_body, info
    try:
        payload = json.loads(request_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        info["reason"] = "request_body_not_json"
        return request_body, info
    if not isinstance(payload, dict):
        info["reason"] = "request_body_not_object"
        return request_body, info
    if payload.get("stream") is not True:
        info["reason"] = "streaming_not_requested"
        return request_body, info
    options = payload.get("stream_options")
    if options is None:
        options = {}
    elif not isinstance(options, dict):
        info["reason"] = "stream_options_not_object"
        return request_body, info
    options["include_usage"] = True
    payload["stream_options"] = options
    forwarded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    info.update(
        {
            "injected": True,
            "reason": "injected",
            "preserved_fields": [
                key
                for key in (
                    "messages",
                    "prompt",
                    "input",
                    "model",
                    "seed",
                    "temperature",
                    "top_p",
                    "top_k",
                    "reasoning_effort",
                    "thinking",
                    "max_tokens",
                    "max_completion_tokens",
                )
                if key in payload
            ],
        }
    )
    return forwarded, info


def route_request_model(
    request_body: bytes,
    *,
    method: str,
    path: str,
    client_model_id: str | None,
    upstream_model_id: str | None,
) -> tuple[bytes, dict[str, Any]]:
    """Route one admitted client model ID to a vLLM LoRA model ID.

    The original client bytes remain in ``request.body`` and the routed bytes
    are retained in ``forwarded_request.body``. Unknown model IDs fail closed.
    Non-generation endpoints pass through unchanged.
    """
    info: dict[str, Any] = {
        "requested": bool(upstream_model_id),
        "routed": False,
        "client_model_id": client_model_id,
        "upstream_model_id": upstream_model_id,
    }
    if not upstream_model_id:
        return request_body, info
    if method.upper() != "POST" or path.split("?", 1)[0] not in USAGE_CAPTURE_PATHS:
        info["reason"] = "path_not_generation"
        return request_body, info
    payload = json.loads(request_body)
    if not isinstance(payload, dict):
        raise ValueError("model routing requires a JSON object")
    observed = payload.get("model")
    if client_model_id is not None and observed != client_model_id:
        raise ValueError(
            f"model routing expected {client_model_id!r}, received {observed!r}"
        )
    payload["model"] = upstream_model_id
    info.update({"routed": True, "observed_model_id": observed, "reason": "routed"})
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(), info


def strip_opencode_boilerplate(request_body: bytes, *, enabled: bool) -> tuple[bytes, dict[str, Any]]:
    """Remove only the pinned OpenCode model/env/skill suffix from chat system text.

    This is an explicit model-facing ablation. The original client bytes remain
    in request.body; forwarded_request.body and request.json bind the rewrite.
    Unknown suffixes fail closed instead of silently dropping instructions.
    """
    info: dict[str, Any] = {"requested": bool(enabled), "stripped": False}
    if not enabled:
        return request_body, info
    payload = json.loads(request_body)
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("boilerplate ablation requires chat messages")
    systems = [message for message in messages if isinstance(message, dict)
               and message.get("role") == "system"]
    if len(systems) != 1 or not isinstance(systems[0].get("content"), str):
        raise ValueError("boilerplate ablation requires exactly one text system message")
    original = systems[0]["content"]
    marker = "\nYou are powered by the model named "
    if original.count(marker) != 1:
        raise ValueError("unrecognized OpenCode model/environment suffix")
    kept, suffix = original.split(marker, 1)
    if ("Here is some useful information about the environment you are running in:" not in suffix
            or suffix.count("<env>") != 1 or suffix.count("</env>") != 1):
        raise ValueError("unrecognized OpenCode environment suffix")
    tail = suffix.split("</env>", 1)[1].strip()
    if tail and not (tail.startswith("Skills provide specialized instructions and workflows")
                     and tail.endswith("</available_skills>")):
        raise ValueError("unknown instructions after OpenCode environment suffix")
    kept = kept.rstrip()
    if not kept:
        raise ValueError("boilerplate ablation would remove the entire system prompt")
    systems[0]["content"] = kept
    forwarded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    info.update({"stripped": True, "removed_characters": len(original) - len(kept),
                 "original_system_sha256": sha256_bytes(original.encode()),
                 "forwarded_system_sha256": sha256_bytes(kept.encode())})
    return forwarded, info


class UsageCapture:
    """Parse usage events from a streamed response without retaining its body."""

    def __init__(self) -> None:
        self._sse_buffer = bytearray()
        self._json_buffer = bytearray()
        self._event_index = 0
        self._response_bytes = 0
        self._content_type = ""
        self._usage_events: list[dict[str, Any]] = []
        self._parse_errors: list[str] = []
        self._sse_buffer_truncated = False

    @staticmethod
    def _event_usage(event: Any) -> dict[str, Any] | None:
        if not isinstance(event, dict):
            return None
        usage = event.get("usage")
        if isinstance(usage, dict):
            return usage
        response = event.get("response")
        if isinstance(response, dict) and isinstance(response.get("usage"), dict):
            return response["usage"]
        return None

    def _consume_sse_event(self, raw_event: bytes) -> None:
        lines = raw_event.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
        data_lines = [line[5:].lstrip() for line in lines if line.startswith(b"data:")]
        if not data_lines:
            return
        data = b"\n".join(data_lines).strip()
        if not data or data == b"[DONE]":
            return
        try:
            event = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._parse_errors.append(f"sse_event_{self._event_index}: {type(exc).__name__}")
            self._event_index += 1
            return
        self._event_index += 1
        usage = self._event_usage(event)
        if isinstance(usage, dict):
            self._usage_events.append(
                {
                    "event_index": self._event_index,
                    "response_bytes": self._response_bytes,
                    "observed_unix": time.time(),
                    "usage": usage,
                }
            )

    def feed(self, chunk: bytes) -> None:
        self._response_bytes += len(chunk)
        self._sse_buffer.extend(chunk)
        if len(self._sse_buffer) > SSE_BUFFER_MAX_BYTES:
            del self._sse_buffer[: len(self._sse_buffer) - SSE_BUFFER_MAX_BYTES]
            if not self._sse_buffer_truncated:
                self._parse_errors.append("sse_buffer_limit_exceeded")
            self._sse_buffer_truncated = True
        if len(self._json_buffer) < JSON_USAGE_BUFFER_BYTES:
            self._json_buffer.extend(chunk[: JSON_USAGE_BUFFER_BYTES - len(self._json_buffer)])
        while True:
            candidates = [
                (self._sse_buffer.find(b"\n\n"), 2),
                (self._sse_buffer.find(b"\r\n\r\n"), 4),
            ]
            candidates = [(offset, width) for offset, width in candidates if offset >= 0]
            if not candidates:
                return
            offset, width = min(candidates)
            event = bytes(self._sse_buffer[:offset])
            del self._sse_buffer[: offset + width]
            self._consume_sse_event(event)

    def finalize(self, content_type: str | None = None) -> None:
        self._content_type = content_type or ""
        if self._sse_buffer.strip():
            self._consume_sse_event(bytes(self._sse_buffer))
            self._sse_buffer.clear()
        if self._usage_events or "event-stream" in self._content_type.lower():
            return
        try:
            payload = json.loads(bytes(self._json_buffer))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        usage = self._event_usage(payload)
        if isinstance(usage, dict):
            self._usage_events.append(
                {
                    "event_index": None,
                    "response_bytes": self._response_bytes,
                    "observed_unix": time.time(),
                    "usage": usage,
                }
            )

    def snapshot(self) -> dict[str, Any]:
        latest = self._usage_events[-1]["usage"] if self._usage_events else None
        return {
            "schema": "opencode-http-usage.v1",
            "content_type": self._content_type,
            "response_bytes_seen": self._response_bytes,
            "events_seen": self._event_index,
            "usage_events": self._usage_events,
            "usage": latest,
            "usage_observed": latest is not None,
            "parse_errors": self._parse_errors,
            "sse_buffer_truncated": self._sse_buffer_truncated,
        }


def atomic_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


class CaptureServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        upstream_host: str,
        upstream_port: int,
        capture_root: Path,
        connect_timeout: float,
        include_usage: bool = False,
        client_model_id: str | None = None,
        upstream_model_id: str | None = None,
        strip_opencode_boilerplate: bool = False,
        response_body_max_bytes: int | None = None,
    ) -> None:
        super().__init__(address, handler)
        if response_body_max_bytes is not None and response_body_max_bytes < 0:
            raise ValueError("response_body_max_bytes must be non-negative or None")
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.capture_root = capture_root
        self.connect_timeout = connect_timeout
        self.include_usage = bool(include_usage)
        self.client_model_id = client_model_id
        self.upstream_model_id = upstream_model_id
        self.strip_opencode_boilerplate = bool(strip_opencode_boilerplate)
        self.response_body_max_bytes = response_body_max_bytes
        self._sequence = 0
        self._sequence_lock = threading.Lock()

    def next_capture_dir(self, method: str, path: str) -> tuple[int, Path]:
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        digest = hashlib.sha256(path.encode()).hexdigest()[:10]
        target = self.capture_root / f"{sequence:06d}_{method.lower()}_{digest}"
        target.mkdir(parents=False, exist_ok=False)
        return sequence, target


class CaptureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ArcCaptureProxy/1"
    sys_version = ""

    server: ClassVar[CaptureServer]

    def log_message(self, fmt: str, *args: object) -> None:
        print(
            json.dumps(
                {
                    "utc_unix": time.time(),
                    "client": self.client_address[0],
                    "message": fmt % args,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    def _read_request_body(self) -> bytes:
        transfer_encoding = self.headers.get("Transfer-Encoding", "").lower()
        if transfer_encoding:
            raise ValueError(f"unsupported client transfer encoding: {transfer_encoding}")
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            return b""
        size = int(content_length)
        if size < 0:
            raise ValueError("negative Content-Length")
        return self.rfile.read(size)

    def _proxy(self) -> None:  # noqa: PLR0912, PLR0915
        started = time.time()
        sequence, capture_dir = self.server.next_capture_dir(self.command, self.path)
        response_tmp = capture_dir / "response.body.partial"
        request_body = b""
        forwarded_body = b""
        usage_injection: dict[str, Any] = {}
        prompt_filter: dict[str, Any] = {}
        model_route: dict[str, Any] = {}
        upstream_status: int | None = None
        upstream_reason: str | None = None
        content_type = ""
        response_body_bytes = 0
        upstream_response_bytes = 0
        response_hash = hashlib.sha256()
        complete = False
        error: str | None = None
        connection: http.client.HTTPConnection | None = None
        upstream: http.client.HTTPResponse | None = None
        usage_capture = UsageCapture()

        try:
            request_body = self._read_request_body()
            forwarded_body, usage_injection = prepare_usage_request(
                request_body,
                method=self.command,
                path=self.path,
                enabled=getattr(self.server, "include_usage", False),
            )
            forwarded_body, model_route = route_request_model(
                forwarded_body,
                method=self.command,
                path=self.path,
                client_model_id=getattr(self.server, "client_model_id", None),
                upstream_model_id=getattr(self.server, "upstream_model_id", None),
            )
            if (getattr(self.server, "strip_opencode_boilerplate", False) and self.command == "POST"
                    and self.path.split("?", 1)[0] == CHAT_USAGE_REQUEST_PATH):
                try:
                    forwarded_body, prompt_filter = strip_opencode_boilerplate(
                        forwarded_body, enabled=True)
                except (ValueError, TypeError, KeyError) as exc:
                    # An unfamiliar OpenCode request must not break a solve.
                    # Preserve it verbatim and record why the filter skipped it.
                    prompt_filter = {"requested": True, "stripped": False,
                                     "reason": f"unrecognized_request: {type(exc).__name__}: {exc}"}
            (capture_dir / "request.body").write_bytes(request_body)
            if forwarded_body != request_body:
                (capture_dir / "forwarded_request.body").write_bytes(forwarded_body)
            atomic_json(
                capture_dir / "request.json",
                {
                    "sequence": sequence,
                    "started_unix": started,
                    "method": self.command,
                    "path": self.path,
                    "request_line": self.requestline,
                    "headers": list(self.headers.raw_items()),
                    "body_bytes": len(request_body),
                    "body_sha256": sha256_bytes(request_body),
                    "forwarded_body_bytes": len(forwarded_body),
                    "forwarded_body_sha256": sha256_bytes(forwarded_body),
                    "usage_injection": usage_injection,
                    "prompt_filter": prompt_filter,
                    "model_route": model_route,
                },
            )

            forwarded_headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in HOP_BY_HOP and key.lower() not in {"host", "content-length"}
            }
            forwarded_headers["Host"] = f"{self.server.upstream_host}:{self.server.upstream_port}"
            if forwarded_body:
                forwarded_headers["Content-Length"] = str(len(forwarded_body))

            connection = http.client.HTTPConnection(
                self.server.upstream_host,
                self.server.upstream_port,
                timeout=self.server.connect_timeout,
            )
            connection.request(
                self.command,
                self.path,
                body=forwarded_body if forwarded_body else None,
                headers=forwarded_headers,
            )
            upstream = connection.getresponse()
            upstream_status = upstream.status
            upstream_reason = upstream.reason
            content_type = upstream.getheader("Content-Type", "") or ""

            self.send_response_only(upstream.status, upstream.reason)
            for key, value in upstream.getheaders():
                if key.lower() not in HOP_BY_HOP and key.lower() != "content-length":
                    self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            with response_tmp.open("wb") as response_file:
                # ``HTTPResponse.read(n)`` on a chunked response keeps reading
                # complete upstream chunks until it has collected ``n`` bytes
                # (or sees EOF).  SSE responses often emit a few hundred bytes
                # and then pause, so that behavior can hold every event behind
                # the next model token.  ``read1`` returns after one underlying
                # socket read while still honoring HTTPResponse framing.  Keep
                # the old method as a compatibility fallback for test doubles
                # and older response implementations without read1.
                read1 = getattr(upstream, "read1", None)
                bytes_since_flush = 0
                last_file_flush = time.monotonic()
                while True:
                    chunk = (
                        read1(STREAM_READ_BYTES)
                        if callable(read1)
                        else upstream.read(STREAM_READ_BYTES)
                    )
                    if not chunk:
                        break
                    upstream_response_bytes += len(chunk)
                    usage_capture.feed(chunk)
                    retained = chunk
                    if self.server.response_body_max_bytes is not None:
                        remaining = self.server.response_body_max_bytes - response_body_bytes
                        retained = chunk[: max(0, remaining)]
                    if retained:
                        response_file.write(retained)
                        response_hash.update(retained)
                        response_body_bytes += len(retained)
                        bytes_since_flush += len(retained)
                        now = time.monotonic()
                        if (bytes_since_flush >= RESPONSE_FILE_FLUSH_BYTES
                                or now - last_file_flush >= RESPONSE_FILE_FLUSH_INTERVAL_SECONDS):
                            response_file.flush()
                            bytes_since_flush = 0
                            last_file_flush = now
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                response_file.flush()
                os.fsync(response_file.fileno())
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            os.replace(response_tmp, capture_dir / "response.body")
            complete = True
        except Exception as exc:  # preserve partial evidence and fail visibly
            error = f"{type(exc).__name__}: {exc}"
            if not self.wfile.closed:
                with contextlib.suppress(Exception):
                    self.send_error(502, error)
        finally:
            usage_capture.finalize(content_type)
            usage_snapshot = usage_capture.snapshot()
            atomic_json(capture_dir / "usage.json", usage_snapshot)
            # Closing the upstream response and socket is essential when the
            # downstream client abandons a timed-out generation. vLLM observes
            # the disconnect and can cancel that request instead of spending a
            # sequence slot on output nobody will consume.
            if upstream is not None:
                with contextlib.suppress(Exception):
                    upstream.close()
            if connection is not None:
                with contextlib.suppress(Exception):
                    connection.close()
            atomic_json(
                capture_dir / "result.json",
                {
                    "sequence": sequence,
                    "started_unix": started,
                    "finished_unix": time.time(),
                    "duration_seconds": time.time() - started,
                    "method": self.command,
                    "path": self.path,
                    "request_body_bytes": len(request_body),
                    "request_body_sha256": sha256_bytes(request_body),
                    "forwarded_body_bytes": len(forwarded_body),
                    "forwarded_body_sha256": sha256_bytes(forwarded_body),
                    "usage_injection": usage_injection,
                    "prompt_filter": prompt_filter,
                    "upstream_status": upstream_status,
                    "upstream_reason": upstream_reason,
                    "response_body_bytes": response_body_bytes,
                    "response_body_sha256": response_hash.hexdigest(),
                    "upstream_response_bytes": upstream_response_bytes,
                    "response_body_retention_limit_bytes": self.server.response_body_max_bytes,
                    "response_body_truncated": (
                        self.server.response_body_max_bytes is not None
                        and upstream_response_bytes > response_body_bytes
                    ),
                    "usage_path": str(capture_dir / "usage.json"),
                    "usage": usage_snapshot.get("usage"),
                    "usage_events": len(usage_snapshot.get("usage_events") or []),
                    "usage_observed": bool(usage_snapshot.get("usage_observed")),
                    "complete": complete,
                    "error": error,
                },
            )

    do_DELETE = _proxy
    do_GET = _proxy
    do_HEAD = _proxy
    do_OPTIONS = _proxy
    do_PATCH = _proxy
    do_POST = _proxy
    do_PUT = _proxy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8001)
    parser.add_argument("--upstream-host", default="127.0.0.1")
    parser.add_argument("--upstream-port", type=int, default=8000)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--connect-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--strip-opencode-boilerplate",
        action="store_true",
        help="ablate only the pinned OpenCode model/environment/skill suffix; preserve both request bodies",
    )
    parser.add_argument(
        "--include-usage",
        action="store_true",
        help="request stream_options.include_usage=true and capture parsed usage sidecars",
    )
    parser.add_argument("--client-model-id", default=None)
    parser.add_argument("--upstream-model-id", default=None)
    parser.add_argument(
        "--response-body-max-bytes",
        type=int,
        default=None,
        help="optional retained response-body limit; usage parsing still sees the full stream",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.capture_root.mkdir(parents=True, exist_ok=False)
    atomic_json(
        args.capture_root / "proxy_identity.json",
        {
            "listen_host": args.listen_host,
            "listen_port": args.listen_port,
            "upstream_host": args.upstream_host,
            "upstream_port": args.upstream_port,
            "started_unix": time.time(),
            "pid": os.getpid(),
            "include_usage": bool(args.include_usage),
            "client_model_id": args.client_model_id,
            "upstream_model_id": args.upstream_model_id,
            "strip_opencode_boilerplate": bool(args.strip_opencode_boilerplate),
            "response_body_max_bytes": args.response_body_max_bytes,
        },
    )
    server = CaptureServer(
        (args.listen_host, args.listen_port),
        CaptureHandler,
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        capture_root=args.capture_root,
        connect_timeout=args.connect_timeout,
        include_usage=args.include_usage,
        client_model_id=args.client_model_id,
        upstream_model_id=args.upstream_model_id,
        strip_opencode_boilerplate=args.strip_opencode_boilerplate,
        response_body_max_bytes=args.response_body_max_bytes,
    )
    print(
        json.dumps(
            {
                "event": "capture_proxy_ready",
                "listen": f"{args.listen_host}:{args.listen_port}",
                "upstream": f"{args.upstream_host}:{args.upstream_port}",
                "capture_root": str(args.capture_root),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    server.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()
