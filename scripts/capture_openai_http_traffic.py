#!/usr/bin/env python3
"""Capture OpenAI-compatible HTTP entity bodies while transparently proxying.

The proxy deliberately records the exact request body bytes received from the
client and the exact response entity bytes returned by the upstream HTTP
library.  It does not parse or rewrite JSON/SSE payloads.  Hop-by-hop headers
are removed and downstream responses are emitted with HTTP/1.1 chunked
transfer encoding so streaming clients receive data as it arrives.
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
from typing import ClassVar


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    ) -> None:
        super().__init__(address, handler)
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.capture_root = capture_root
        self.connect_timeout = connect_timeout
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

    def _proxy(self) -> None:
        started = time.time()
        sequence, capture_dir = self.server.next_capture_dir(self.command, self.path)
        response_tmp = capture_dir / "response.body.partial"
        request_body = b""
        upstream_status: int | None = None
        upstream_reason: str | None = None
        response_bytes = 0
        response_hash = hashlib.sha256()
        complete = False
        error: str | None = None

        try:
            request_body = self._read_request_body()
            (capture_dir / "request.body").write_bytes(request_body)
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
                },
            )

            forwarded_headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in HOP_BY_HOP and key.lower() not in {"host", "content-length"}
            }
            forwarded_headers["Host"] = f"{self.server.upstream_host}:{self.server.upstream_port}"
            if request_body:
                forwarded_headers["Content-Length"] = str(len(request_body))

            connection = http.client.HTTPConnection(
                self.server.upstream_host,
                self.server.upstream_port,
                timeout=self.server.connect_timeout,
            )
            connection.request(
                self.command,
                self.path,
                body=request_body if request_body else None,
                headers=forwarded_headers,
            )
            upstream = connection.getresponse()
            upstream_status = upstream.status
            upstream_reason = upstream.reason

            self.send_response_only(upstream.status, upstream.reason)
            for key, value in upstream.getheaders():
                if key.lower() not in HOP_BY_HOP and key.lower() != "content-length":
                    self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            with response_tmp.open("wb") as response_file:
                while True:
                    chunk = upstream.read(64 * 1024)
                    if not chunk:
                        break
                    response_file.write(chunk)
                    response_file.flush()
                    response_hash.update(chunk)
                    response_bytes += len(chunk)
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                os.fsync(response_file.fileno())
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            os.replace(response_tmp, capture_dir / "response.body")
            complete = True
            connection.close()
        except Exception as exc:  # preserve partial evidence and fail visibly
            error = f"{type(exc).__name__}: {exc}"
            if not self.wfile.closed:
                with contextlib.suppress(Exception):
                    self.send_error(502, error)
        finally:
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
                    "upstream_status": upstream_status,
                    "upstream_reason": upstream_reason,
                    "response_body_bytes": response_bytes,
                    "response_body_sha256": response_hash.hexdigest(),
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
        },
    )
    server = CaptureServer(
        (args.listen_host, args.listen_port),
        CaptureHandler,
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        capture_root=args.capture_root,
        connect_timeout=args.connect_timeout,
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
