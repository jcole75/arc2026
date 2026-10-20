"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: A fake OpenAI-compatible /v1/completions server for testing the program-writing solver and
    the notebook shell with zero GPU time. It reads the raw prompt, finds which scripted task it is
    (by a marker grid row) and which round it is in (by counting checker replies), and answers like
    Qwen3.8 would: thinking, </think>, then an arc_python_executor tool call. Behaviours: right first
    time, wrong then fixed, endless thinking (forces the budget close), no code, slow, and a crash
    switch that makes every later request fail like a dead server.
    Run standalone: python3 -m arc2.synth.fake_server --port 8799
SRP/DRY check: Pass - test double only.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FLIP = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
WRONG = "def transform(grid):\n    return [row[:] for row in grid]\n"
ROT = "import numpy as np\n\ndef transform(grid):\n    return np.rot90(np.array(grid), -1).tolist()\n"
CRASH_ON_TEST = ("def transform(grid):\n    if len(grid) > 3:\n        raise ValueError('too big')\n"
                 "    return [row[::-1] for row in grid]\n")


def tool_call(code: str, fenced: bool = True) -> str:
    body = f"```python\n{code}```" if fenced else code
    return ("The rule mirrors each row.\n\n<tool_call>\n<function=arc_python_executor>\n<parameter=code>\n"
            f"{body}\n</parameter>\n</function>\n</tool_call>")


# marker row (as it appears in the prompt) -> behaviour name
SCRIPTS = {
    "1 2 3 4": "right_first",
    "5 6 7 8": "wrong_then_fixed",
    "3 1 4 1": "think_forever",
    "2 7 1 8": "no_code_then_right",
    "9 9 1 2": "slow",
    "6 5 4 3": "crash_on_test_then_fixed",
    "8 1 8 1": "rotate_right",
}


class State:
    crashed = False
    requests = 0
    lock = threading.Lock()


def respond(prompt: str, max_tokens: int) -> tuple[str, str, int]:
    behaviour = next((b for m, b in SCRIPTS.items() if m in prompt.split("<|im_start|>user", 1)[-1]), "right_first")
    rnd = prompt.count("<tool_response>")
    forced_continuation = prompt.rstrip().endswith("</think>")
    if forced_continuation:
        return tool_call(FLIP), "stop", 60
    think = "Let me look at the examples. Each output row is the input row reversed.\n"
    if behaviour == "right_first":
        return think + "</think>\n\n" + tool_call(FLIP), "stop", 200
    if behaviour == "wrong_then_fixed":
        return think + "</think>\n\n" + tool_call(WRONG if rnd == 0 else FLIP), "stop", 220
    if behaviour == "think_forever":
        return "hmm " * max_tokens, "length", max_tokens
    if behaviour == "no_code_then_right":
        if rnd == 0:
            return think + "</think>\n\nThe answer is to mirror the rows.", "stop", 120
        return think + "</think>\n\n" + tool_call(FLIP, fenced=False), "stop", 150
    if behaviour == "slow":
        time.sleep(3)
        return think + "</think>\n\n" + tool_call(FLIP), "stop", 200
    if behaviour == "crash_on_test_then_fixed":
        return think + "</think>\n\n" + tool_call(CRASH_ON_TEST if rnd == 0 else FLIP), "stop", 200
    if behaviour == "rotate_right":
        return think + "</think>\n\n" + tool_call(ROT), "stop", 180
    return think + "</think>\n\n" + tool_call(FLIP), "stop", 200


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, obj) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if State.crashed:
            self._send(503, {"error": "dead"})
        elif self.path.startswith("/v1/models"):
            self._send(200, {"data": [{"id": "fake"}]})
        else:
            self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        with State.lock:
            State.requests += 1
        if self.path == "/crash":
            State.crashed = True
            return self._send(200, {"ok": True})
        if State.crashed:
            return self._send(503, {"error": "dead"})
        if not self.path.startswith("/v1/completions"):
            return self._send(404, {})
        text, fin, toks = respond(body.get("prompt", ""), int(body.get("max_tokens", 100)))
        self._send(200, {"choices": [{"text": text, "finish_reason": fin}],
                         "usage": {"completion_tokens": toks}})


def serve(port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    a = ap.parse_args()
    srv, port = serve(a.port)
    print(f"fake server on http://127.0.0.1:{port}", flush=True)
    while True:
        time.sleep(3600)
