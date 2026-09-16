import io
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import scripts.capture_openai_http_traffic as capture
import pytest


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_boilerplate_ablation_preserves_solver_and_user_messages():
    solver = 'Solve ARC with training verification.'
    suffix = ('\nYou are powered by the model named qwen. The exact model ID is llama.cpp/qwen\n'
              'Here is some useful information about the environment you are running in:\n'
              '<env>\n  Working directory: /workspace\n</env>\n'
              'Skills provide specialized instructions and workflows for specific tasks.\n'
              'Use the skill tool to load a skill when a task matches its description.\n'
              '<available_skills><skill>irrelevant</skill></available_skills>')
    request = {'model': 'qwen', 'temperature': 1, 'messages': [
        {'role': 'system', 'content': solver + suffix},
        {'role': 'user', 'content': 'Run python3 tests.py on training only.'}]}
    forwarded, receipt = capture.strip_opencode_boilerplate(
        json.dumps(request).encode(), enabled=True)
    observed = json.loads(forwarded)
    assert observed['messages'][0]['content'] == solver
    assert observed['messages'][1] == request['messages'][1]
    assert observed['temperature'] == request['temperature']
    assert receipt['stripped'] and receipt['removed_characters'] == len(suffix)
    with pytest.raises(ValueError, match='unknown instructions'):
        capture.strip_opencode_boilerplate(json.dumps({**request, 'messages': [
            {'role': 'system', 'content': solver + suffix + '\nIMPORTANT EXTRA INSTRUCTION'}]}).encode(),
            enabled=True)


def test_downstream_disconnect_closes_upstream(monkeypatch, tmp_path: Path):
    class FakeResponse:
        status = 200
        reason = "OK"

        def __init__(self):
            self.closed = False
            self.reads = 0

        def getheaders(self):
            return []

        def getheader(self, _name, default=None):
            return default

        def read(self, _size):
            self.reads += 1
            return b"partial generation" if self.reads == 1 else b""

        def close(self):
            self.closed = True

    response = FakeResponse()

    class FakeConnection:
        def __init__(self, *_args, **_kwargs):
            self.closed = False

        def request(self, *_args, **_kwargs):
            pass

        def getresponse(self):
            return response

        def close(self):
            self.closed = True

    connection = FakeConnection()
    monkeypatch.setattr(capture.http.client, "HTTPConnection", lambda *_a, **_k: connection)

    class BrokenDownstream:
        closed = False

        def write(self, _value):
            self.closed = True
            raise BrokenPipeError("client left")

        def flush(self):
            pass

    capture_dir = tmp_path / "capture"
    def next_capture_dir(_method, _path):
        capture_dir.mkdir()
        return 1, capture_dir

    server = SimpleNamespace(
        upstream_host="127.0.0.1",
        upstream_port=8000,
        connect_timeout=1.0,
        include_usage=False,
        response_body_max_bytes=None,
        next_capture_dir=next_capture_dir,
    )
    handler = object.__new__(capture.CaptureHandler)
    handler.server = server
    handler.command = "GET"
    handler.path = "/v1/chat/completions"
    handler.requestline = "GET /v1/chat/completions HTTP/1.1"
    handler.client_address = ("127.0.0.1", 1)
    handler.rfile = io.BytesIO()
    handler.wfile = BrokenDownstream()
    handler.headers = Message()
    handler.send_response_only = lambda *_a, **_k: None
    handler.send_header = lambda *_a, **_k: None
    handler.end_headers = lambda: None

    handler._proxy()

    assert response.closed is True
    assert connection.closed is True
    result = json.loads((capture_dir / "result.json").read_text())
    assert result["complete"] is False
    assert result["error"].startswith("BrokenPipeError:")


def test_chunked_sse_event_is_forwarded_before_upstream_eof(tmp_path: Path):
    first_sent = threading.Event()
    release_second = threading.Event()

    class DelayedSSE(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            first = b"data: first\n\n"
            self.wfile.write(f"{len(first):X}\r\n".encode() + first + b"\r\n")
            self.wfile.flush()
            first_sent.set()
            # Keep the response open.  A proxy using read(64 KiB) on this
            # chunked response waits here instead of forwarding `first`.
            release_second.wait(timeout=2.0)
            second = b"data: second\n\n"
            self.wfile.write(f"{len(second):X}\r\n".encode() + second + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    upstream = ThreadingHTTPServer(("127.0.0.1", _free_port()), DelayedSSE)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    capture_root = tmp_path / "capture"
    capture_root.mkdir()
    proxy = capture.CaptureServer(
        ("127.0.0.1", _free_port()),
        capture.CaptureHandler,
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        capture_root=capture_root,
        connect_timeout=2.0,
    )
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()
    client = None
    try:
        client = socket.create_connection(proxy.server_address, timeout=2.0)
        client.settimeout(0.5)
        client.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Length: 2\r\n"
            b"Connection: close\r\n\r\n{}"
        )
        headers = b""
        while b"\r\n\r\n" not in headers:
            headers += client.recv(4096)
        _headers, body = headers.split(b"\r\n\r\n", 1)
        assert first_sent.wait(timeout=1.0)
        first_read_started = time.monotonic()
        deadline = first_read_started + 0.45
        while b"data: first\n\n" not in body and time.monotonic() < deadline:
            try:
                body += client.recv(4096)
            except socket.timeout:
                break
        first_read_seconds = time.monotonic() - first_read_started
        # Release the upstream only after the first forwarding window.  This
        # makes the assertion independent of the exact model or network speed.
        release_second.set()
        assert b"data: first\n\n" in body
        assert first_read_seconds < 0.45
        client.settimeout(1.0)
        while b"0\r\n\r\n" not in body:
            body += client.recv(4096)
    finally:
        release_second.set()
        if client is not None:
            client.close()
        proxy.shutdown()
        upstream.shutdown()
        proxy.server_close()
        upstream.server_close()
