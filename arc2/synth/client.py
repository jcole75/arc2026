"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: A small client for an OpenAI-compatible /v1/completions endpoint (vLLM on Kaggle or Jethro,
    LM Studio on the Mac): one raw completion per call, the sampling the Qwen3.8 model card gives for
    thinking mode, a per-request timeout that never runs past the caller's deadline, and a short retry
    on transport errors. Returns the text, why it stopped and the tokens it cost.
SRP/DRY check: Pass - transport only; prompts are qwen_render.py, the loop is solver.py.
"""
from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request


class ServerGone(RuntimeError):
    """The server did not answer within the retries; the caller should stop starting new work."""


class ContextFull(RuntimeError):
    """The server refused the request because prompt plus completion exceed its context window."""


class Client:
    def __init__(self, base: str, model: str, temperature: float = 1.0, top_p: float = 0.95, top_k: int = 20,
                 request_timeout: float = 3600.0, retries: int = 3):
        self.base, self.model = base.rstrip("/"), model
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.request_timeout, self.retries = request_timeout, retries
        self._tokenize = None  # unknown until tried; False after the server shows it has no /tokenize

    def complete(self, prompt: str, max_tokens: int, seed: int | None = None, deadline: float | None = None,
                 stop: list[str] | None = None) -> tuple[str, str, int]:
        body = {"model": self.model, "prompt": prompt, "max_tokens": int(max(1, max_tokens)),
                "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
                "skip_special_tokens": False}
        if seed is not None:
            body["seed"] = int(seed)
        if stop:
            body["stop"] = stop
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries + 1):
            timeout = self.request_timeout
            if deadline is not None:
                timeout = min(timeout, deadline - time.time())
                if timeout <= 5:
                    raise TimeoutError("deadline reached before the request could start")
            req = urllib.request.Request(self.base + "/v1/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.load(r)
                ch = resp["choices"][0]
                toks = (resp.get("usage") or {}).get("completion_tokens") or 0
                return ch.get("text") or "", ch.get("finish_reason") or "", int(toks)
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    detail = e.read()[:400].decode(errors="replace")
                    if e.code == 400 and any(w in detail.lower() for w in ("context", "max_tokens", "maximum", "length")):
                        raise ContextFull(f"HTTP 400: {detail}") from e
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from e
                last = e
            except (urllib.error.URLError, ConnectionError, http.client.HTTPException, socket.timeout,
                    TimeoutError) as e:
                if isinstance(e, (socket.timeout, TimeoutError)) and deadline is not None and \
                        deadline - time.time() < 10:
                    raise TimeoutError("request ran into the deadline") from e
                last = e
            time.sleep(min(30, 5 * (attempt + 1)))
        raise ServerGone(f"server did not answer after {self.retries + 1} tries: {last!r}")

    def count_tokens(self, prompt: str) -> int:
        """Prompt length in tokens: the server's /tokenize when it has one (vLLM), else one token per
        character, which over-counts English and is about right for ARC grids (Qwen splits digits and
        spaces into single tokens), so the clamp errs on the safe side."""
        if self._tokenize is not False:
            try:
                req = urllib.request.Request(self.base + "/tokenize", headers={"Content-Type": "application/json"},
                                             data=json.dumps({"model": self.model, "prompt": prompt}).encode())
                with urllib.request.urlopen(req, timeout=60) as r:
                    out = json.load(r)
                self._tokenize = True
                return int(out.get("count") or len(out.get("tokens", [])))
            except Exception:
                if self._tokenize is None:
                    self._tokenize = False
        return len(prompt)

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False
