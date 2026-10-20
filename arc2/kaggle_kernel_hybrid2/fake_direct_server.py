"""
Author: Claude Opus 5.5 (Dr. Opus); program-writing prompts routed to synth's fake by Claude Fable 5.1 Medium
Date: 13-October-2026, 16-October-2026
PURPOSE: A fake vLLM /v1/completions server for testing the hybrid's direct-thinking Qwen stage (qwen_direct.py
    and the long-thinking notebook's cells) with zero GPU time. A program-writing prompt (it carries the
    arc_python_executor tool) is handed to synth/fake_server.py's scripts, so one server serves the qwen_only plan. It finds the task id in the raw prompt (the answer
    example the pipeline's prompt carries) and answers as scripted in FAKE_DIRECT_PLAN, a JSON file
    {task: {"mode": "natural" | "forced", "grid": grid}}: "natural" thinks, closes </think> and answers; "forced"
    thinks until the token limit, and answers only once the client closes the thinking by hand. Every task it is
    asked about is appended to FAKE_DIRECT_LOG (the order the client asked in).
    Run: python3 fake_direct_server.py --port 8799
SRP/DRY check: Pass - test double only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = json.load(open(os.environ["FAKE_DIRECT_PLAN"])) if os.environ.get("FAKE_DIRECT_PLAN") else {}
LOG = os.environ.get("FAKE_DIRECT_LOG")
LOCK = threading.Lock()


def respond(prompt: str) -> tuple[str, str]:
    if "arc_python_executor" in prompt:
        # A program-writing prompt (the qwen_only plan's first phase): the synth fake decides, by marker row.
        from synth.fake_server import respond as synth_respond
        text, fin, _ = synth_respond(prompt, 400)
        return text, fin
    m = re.search(r'\{"([^"]+)":\{"attempt_1"', prompt)
    tid = m.group(1) if m else "?"
    spec = PLAN.get(tid, {"mode": "natural", "grid": [[0]]})
    answer = json.dumps({tid: {"attempt_1": spec["grid"], "attempt_2": spec["grid"]}})
    closed_by_hand = "out of thinking time" in prompt
    if not closed_by_hand and LOG:
        with LOCK, open(LOG, "a") as fh:
            fh.write(tid + "\n")
    if closed_by_hand:
        return answer, "stop"
    if spec["mode"] == "forced":
        return "Let me look again at the colours. " * 20, "length"
    return "The rule mirrors each row.\n</think>\n\n" + answer, "stop"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, obj) -> None:
        b = json.dumps(obj).encode() if not isinstance(obj, str) else obj.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, {"data": [{"id": "qwen3.8-27b"}]})
        elif self.path.startswith("/metrics"):
            self._send(200, "")
        else:
            self._send(200, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.path.startswith("/v1/completions"):
            return self._send(404, {"error": "not found"})
        text, fin = respond(body.get("prompt", ""))
        self._send(200, {"choices": [{"text": text, "finish_reason": fin}],
                         "usage": {"completion_tokens": max(1, len(text) // 4)}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
