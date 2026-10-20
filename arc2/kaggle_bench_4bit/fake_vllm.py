"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Test double for bench4_cell.py: a tiny vLLM look-alike on 127.0.0.1:8000 with /v1/models, /tokenize
    (one token per 4 characters), /metrics (Prometheus counters that grow with the open streams), and streamed
    /v1/chat/completions that send a chunk every 50 ms until the client hangs up. It prints the engine's KV
    capacity lines like vLLM does, larger for a 4-bit cache, and exits on SIGTERM. Test use only.
SRP/DRY check: Pass - fake server only.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"open": 0, "gen": 0.0, "drafts": 0.0, "acc": 0.0, "prompt": 0.0, "t": time.time()}
LOCK = threading.Lock()


def tick():
    with LOCK:
        now = time.time()
        dt = now - STATE["t"]
        STATE["t"] = now
        steps = dt * 5 * STATE["open"]          # five steps a second per open stream
        STATE["drafts"] += steps
        STATE["acc"] += steps * 3
        STATE["gen"] += steps * 4


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._send(200, json.dumps({"data": [{"id": "qwen3.8-27b"}]}))
        if self.path == "/metrics":
            tick()
            m = [f'vllm:generation_tokens_total{{model_name="q"}} {STATE["gen"]}',
                 f'vllm:spec_decode_num_drafts_total{{model_name="q"}} {STATE["drafts"]}',
                 f'vllm:spec_decode_num_accepted_tokens_total{{model_name="q"}} {STATE["acc"]}',
                 f'vllm:prompt_tokens_total{{model_name="q"}} {STATE["prompt"]}',
                 f'vllm:num_requests_running{{model_name="q"}} {STATE["open"]}',
                 'vllm:num_requests_waiting{model_name="q"} 0',
                 f'vllm:kv_cache_usage_perc{{model_name="q"}} {min(1.0, 0.03 * STATE["open"])}']
            return self._send(200, "\n".join(m) + "\n", "text/plain")
        self._send(404, "{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._send(200, json.dumps({"count": max(1, len(body["prompt"]) // 4)}))
        if self.path != "/v1/chat/completions":
            return self._send(404, "{}")
        with LOCK:
            STATE["prompt"] += len(body["messages"][0]["content"]) // 4
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        tick()
        with LOCK:
            STATE["open"] += 1
        try:
            while True:
                chunk = {"choices": [{"delta": {"reasoning_content": "abcd"}, "index": 0}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            tick()
            with LOCK:
                STATE["open"] -= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default="fp8")
    ap.add_argument("--fail", action="store_true")
    a = ap.parse_args()
    if a.fail or a.kv == "broken":
        print("ValueError: fake failure for the test", flush=True)
        raise SystemExit(1)
    if a.kv == "dies":                           # comes up, then dies like an OOM on the first streams
        threading.Timer(4.0, lambda: os._exit(1)).start()
    pool = 2_000_000 if "int4" in a.kv else 1_000_000
    print(f"INFO [kv_cache_utils.py] GPU KV cache size: {pool:,} tokens", flush=True)
    print(f"INFO [kv_cache_utils.py] Maximum concurrency for 131,072 tokens per request: {pool / 131072:.2f}x", flush=True)
    print("INFO Using AttentionBackendEnum.TRITON_ATTN backend", flush=True)
    print(f"ENV NCCL_SHM_USE_CUDA_MEMCPY={os.environ.get('NCCL_SHM_USE_CUDA_MEMCPY')}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 8000), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
