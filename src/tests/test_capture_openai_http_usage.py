from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from scripts.capture_openai_http_traffic import (
    CaptureHandler,
    CaptureServer,
    UsageCapture,
    prepare_usage_request,
)


USAGE = {"prompt_tokens": 321, "completion_tokens": 17, "total_tokens": 338}


class _UsageUpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.server.request_body = body  # type: ignore[attr-defined]
        if self.path.split("?", 1)[0] == "/v1/responses":
            first = {"type": "response.output_text.delta", "delta": "ok"}
            final = {"type": "response.completed", "response": {"usage": USAGE}}
        else:
            first = {
                "id": "usage-probe",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
            }
            final = {
                "id": "usage-probe",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": USAGE,
            }
        response = (
            b"data: "
            + json.dumps(first, separators=(",", ":")).encode()
            + b"\n\n"
            + b"data: "
            + json.dumps(final, separators=(",", ":")).encode()
            + b"\n\n"
            + b"data: [DONE]\n\n"
        )
        self.server.response_body = response  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        # Deliberately fragment the SSE stream at arbitrary byte boundaries.
        for start in range(0, len(response), 7):
            self.wfile.write(response[start : start + 7])
            self.wfile.flush()


class _UsageUpstream(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _UsageUpstreamHandler)
        self.request_body = b""
        self.response_body = b""


def test_prepare_usage_request_preserves_prompt_model_sampling_and_thinking() -> None:
    original = {
        "messages": [{"role": "user", "content": "training-only prompt"}],
        "model": "qwen-test",
        "stream": True,
        "stream_options": {"custom": "preserve", "include_usage": False},
        "seed": 73,
        "temperature": 0.2,
        "top_p": 0.91,
        "reasoning_effort": "xhigh",
        "thinking": True,
        "max_tokens": 32000,
    }
    original_bytes = json.dumps(original, separators=(",", ":")).encode()
    forwarded, info = prepare_usage_request(
        original_bytes,
        method="POST",
        path="/v1/chat/completions",
        enabled=True,
    )
    forwarded_payload = json.loads(forwarded)
    assert info["injected"] is True
    assert forwarded_payload["stream_options"] == {"custom": "preserve", "include_usage": True}
    for field in ("messages", "model", "seed", "temperature", "top_p", "reasoning_effort", "thinking", "max_tokens"):
        assert forwarded_payload[field] == original[field]
    assert original_bytes == json.dumps(original, separators=(",", ":")).encode()
    unchanged, disabled_info = prepare_usage_request(
        original_bytes,
        method="POST",
        path="/v1/chat/completions",
        enabled=False,
    )
    assert unchanged == original_bytes
    assert disabled_info["injected"] is False
    assert disabled_info["reason"] == "disabled"


def test_responses_request_is_unchanged_and_nested_usage_is_parsed() -> None:
    original = json.dumps(
        {
            "model": "responses-test",
            "stream": True,
            "input": [{"role": "user", "content": "native compaction"}],
            "reasoning": {"effort": "high"},
        },
        separators=(",", ":"),
    ).encode()
    forwarded, info = prepare_usage_request(
        original,
        method="POST",
        path="/v1/responses",
        enabled=True,
    )
    assert forwarded == original
    assert info["eligible"] is True
    assert info["injected"] is False
    assert info["reason"] == "responses_nested_usage"

    parser = UsageCapture()
    event = {
        "type": "response.completed",
        "response": {"id": "response-probe", "usage": USAGE},
    }
    encoded = ("data: " + json.dumps(event, separators=(",", ":")) + "\n\n").encode()
    for offset in range(0, len(encoded), 3):
        parser.feed(encoded[offset : offset + 3])
    parser.finalize("text/event-stream")
    snapshot = parser.snapshot()
    assert snapshot["usage_observed"] is True
    assert snapshot["usage"] == USAGE


def test_usage_capture_bounds_non_sse_buffer() -> None:
    parser = UsageCapture()
    parser.feed(b"x" * (8 * 1024 * 1024 + 123))
    parser.finalize("text/plain")
    snapshot = parser.snapshot()
    assert snapshot["response_bytes_seen"] == 8 * 1024 * 1024 + 123
    assert snapshot["usage_observed"] is False
    assert snapshot["sse_buffer_truncated"] is True
    assert "sse_buffer_limit_exceeded" in snapshot["parse_errors"]


def test_proxy_observes_usage_when_retained_response_is_capped(tmp_path: Path) -> None:
    capture_root = tmp_path / "capture"
    capture_root.mkdir()
    original = {
        "messages": [{"role": "user", "content": "prompt preserved"}],
        "model": "qwen-test",
        "stream": True,
        "stream_options": {"custom": "preserve"},
        "seed": 73,
        "temperature": 0.2,
        "top_p": 0.91,
        "reasoning_effort": "xhigh",
        "thinking": True,
        "max_tokens": 32000,
    }
    original_bytes = json.dumps(original, separators=(",", ":")).encode()
    with _UsageUpstream() as upstream:
        try:
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            proxy = CaptureServer(
                ("127.0.0.1", 0),
                CaptureHandler,
                upstream_host="127.0.0.1",
                upstream_port=upstream.server_address[1],
                capture_root=capture_root,
                connect_timeout=10.0,
                include_usage=True,
                response_body_max_bytes=32,
            )
            proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            proxy_thread.start()
            connection = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
            try:
                connection.request(
                    "POST",
                    "/v1/chat/completions",
                    body=original_bytes,
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                downstream = response.read()
                assert response.status == 200
            finally:
                connection.close()
                proxy.shutdown()
                proxy.server_close()
                proxy_thread.join(timeout=5)
        finally:
            upstream.shutdown()
            upstream.server_close()
            upstream_thread.join(timeout=5)

        capture_dir = next(path for path in capture_root.iterdir() if path.is_dir())
        request_meta = json.loads((capture_dir / "request.json").read_text())
        forwarded = json.loads((capture_dir / "forwarded_request.body").read_text())
        usage = json.loads((capture_dir / "usage.json").read_text())
        result = json.loads((capture_dir / "result.json").read_text())

        assert (capture_dir / "request.body").read_bytes() == original_bytes
        assert request_meta["body_bytes"] == len(original_bytes)
        assert request_meta["forwarded_body_bytes"] == len((capture_dir / "forwarded_request.body").read_bytes())
        assert upstream.request_body
        assert forwarded["stream_options"] == {"custom": "preserve", "include_usage": True}
        for field in (
            "messages",
            "model",
            "seed",
            "temperature",
            "top_p",
            "reasoning_effort",
            "thinking",
            "max_tokens",
        ):
            assert forwarded[field] == original[field]
        assert json.loads(upstream.request_body) == forwarded
        assert downstream == upstream.response_body
        assert usage["usage_observed"] is True
        assert usage["usage"] == USAGE
        assert usage["response_bytes_seen"] == result["upstream_response_bytes"]
        assert result["response_body_truncated"] is True
        assert result["response_body_bytes"] == 32
        assert result["usage"] == USAGE
        assert result["usage_events"] == 1


def test_proxy_keeps_responses_request_unchanged_and_records_nested_usage(tmp_path: Path) -> None:
    capture_root = tmp_path / "capture"
    capture_root.mkdir()
    original_bytes = json.dumps(
        {
            "model": "responses-test",
            "stream": True,
            "input": [{"role": "user", "content": "compaction summary"}],
            "reasoning": {"effort": "none"},
        },
        separators=(",", ":"),
    ).encode()
    with _UsageUpstream() as upstream:
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        proxy = CaptureServer(
            ("127.0.0.1", 0),
            CaptureHandler,
            upstream_host="127.0.0.1",
            upstream_port=upstream.server_address[1],
            capture_root=capture_root,
            connect_timeout=10.0,
            include_usage=True,
        )
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
        try:
            connection.request(
                "POST",
                "/v1/responses",
                body=original_bytes,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            assert response.status == 200
            response.read()
        finally:
            connection.close()
            proxy.shutdown()
            proxy.server_close()
            proxy_thread.join(timeout=5)
            upstream.shutdown()
            upstream.server_close()
            upstream_thread.join(timeout=5)

    capture_dir = next(path for path in capture_root.iterdir() if path.is_dir())
    request_meta = json.loads((capture_dir / "request.json").read_text())
    usage = json.loads((capture_dir / "usage.json").read_text())
    result = json.loads((capture_dir / "result.json").read_text())
    assert (capture_dir / "request.body").read_bytes() == original_bytes
    assert not (capture_dir / "forwarded_request.body").exists()
    assert upstream.request_body == original_bytes
    assert request_meta["usage_injection"]["reason"] == "responses_nested_usage"
    assert usage["usage"] == USAGE
    assert result["usage"] == USAGE
