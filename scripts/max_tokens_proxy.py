#!/usr/bin/env python3
"""Loopback proxy that rewrites `max_tokens` (and optionally strips capped-turn reasoning) on /v1/chat/completions.

OpenCode clamps max_tokens at 32,000 regardless of the model's configured output limit; this proxy lets an
experiment raise the per-request cap without touching the OpenCode binary. Everything else is passed
through unchanged (streaming SSE included). Logs one line per request with the original and rewritten
max_tokens and the reply's finish_reason/usage when visible.

Usage: max_tokens_proxy.py --listen 8043 --upstream http://127.0.0.1:8042 --max-tokens 65536 --log proxy.jsonl
"""
import argparse
import http.server
import json
import socketserver
import time
import urllib.request


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    args = None

    def log_message(self, *a):
        pass

    def _forward(self, body):
        url = self.args.upstream + self.path
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "transfer-encoding")}
        req = urllib.request.Request(url, data=body, headers=headers, method=self.command)
        return urllib.request.urlopen(req, timeout=86400)

    def do_GET(self):
        self._proxy(None)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self._proxy(self.rfile.read(n) if n else b"")

    def _proxy(self, body):
        rec = {"t": time.time(), "path": self.path}
        if body and self.path.endswith("/chat/completions"):
            try:
                j = json.loads(body)
                rec["max_tokens_in"] = j.get("max_tokens")
                changed = False
                if self.args.max_tokens and (j.get("max_tokens") or 0) < self.args.max_tokens:
                    j["max_tokens"] = self.args.max_tokens
                    rec["max_tokens_out"] = self.args.max_tokens
                    changed = True
                if self.args.strip_capped_reasoning:
                    # An assistant turn that carries reasoning but produced no content and no tool call is a
                    # think that hit the output cap; drop its reasoning so the next turn does not resume it.
                    n = 0
                    for m in j.get("messages") or []:
                        if m.get("role") != "assistant" or m.get("tool_calls"):
                            continue
                        content = m.get("content")
                        if content if not isinstance(content, str) else content.strip():
                            continue
                        for k in ("reasoning_content", "reasoning"):
                            if m.get(k):
                                del m[k]
                                n += 1
                    if n:
                        rec["stripped_capped_reasoning"] = n
                        changed = True
                if self.args.reasoning_effort:
                    # The harness's --variant never reaches vLLM; set the template's reasoning_effort here.
                    kw = dict(j.get("chat_template_kwargs") or {})
                    kw["reasoning_effort"] = self.args.reasoning_effort
                    j["chat_template_kwargs"] = kw
                    rec["reasoning_effort"] = self.args.reasoning_effort
                    changed = True
                if changed:
                    body = json.dumps(j).encode()
            except ValueError:
                pass
        try:
            up = self._forward(body)
        except urllib.error.HTTPError as e:
            up = e
        self.send_response(up.status if hasattr(up, "status") else up.code)
        for k, v in up.headers.items():
            if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        finish, usage = None, None
        while True:
            chunk = up.read(65536)
            if not chunk:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
            for line in chunk.split(b"\n"):
                if line.startswith(b"data: {"):
                    try:
                        ev = json.loads(line[6:])
                        for ch in ev.get("choices") or []:
                            finish = ch.get("finish_reason") or finish
                        usage = ev.get("usage") or usage
                    except ValueError:
                        pass
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        rec.update(finish=finish, usage=usage, seconds=round(time.time() - rec["t"], 1))
        with open(self.args.log, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=8043)
    ap.add_argument("--upstream", default="http://127.0.0.1:8042")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--log", default="proxy.jsonl")
    ap.add_argument("--strip-capped-reasoning", action="store_true")
    ap.add_argument("--reasoning-effort", default=None, help="xhigh|medium|low, injected as chat_template_kwargs")
    Handler.args = ap.parse_args()
    Server(("127.0.0.1", Handler.args.listen), Handler).serve_forever()


if __name__ == "__main__":
    main()
