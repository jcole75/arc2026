"""Sample vLLM's Prometheus /metrics into JSONL and summarize throughput windows (wall clock, counter deltas)."""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from pathlib import Path

KEEP = ("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_requests_running",
        "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
        "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total", "vllm:request_success_total",
        "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total", "vllm:external_prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total")
LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")


def scrape(base_url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(base_url + "/metrics", timeout=timeout) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m and m.group(1) in KEEP:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


class Sampler(threading.Thread):
    def __init__(self, base_url: str, path: Path, every: float = 5.0):
        super().__init__(daemon=True)
        self.base_url, self.path, self.every = base_url, path, every
        self.stop_event = threading.Event()
        self.samples = []

    def run(self):
        with open(self.path, "a") as fh:
            while not self.stop_event.is_set():
                t = time.time()
                try:
                    s = {"t": round(t, 2), **scrape(self.base_url)}
                    self.samples.append(s)
                    fh.write(json.dumps(s) + "\n")
                    fh.flush()
                except Exception as exc:  # noqa: BLE001 - keep sampling through server hiccups
                    fh.write(json.dumps({"t": round(t, 2), "error": repr(exc)[:200]}) + "\n")
                self.stop_event.wait(max(0.0, self.every - (time.time() - t)))

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)


def window(samples: list[dict], t0: float, t1: float) -> dict:
    """Wall-clock rates between the samples nearest t0 and t1 (counters include in-flight requests)."""
    ok = [s for s in samples if "vllm:generation_tokens_total" in s]
    if len(ok) < 2:
        return {}
    a = min(ok, key=lambda s: abs(s["t"] - t0))
    b = min(ok, key=lambda s: abs(s["t"] - t1))
    dt = b["t"] - a["t"]
    if dt <= 0:
        return {}
    inside = [s for s in ok if a["t"] <= s["t"] <= b["t"]]

    def d(k):
        return b.get(k, 0.0) - a.get(k, 0.0)

    res = {"seconds": round(dt, 1), "gen_tok_s": round(d("vllm:generation_tokens_total") / dt, 1),
           "prompt_tok_s": round(d("vllm:prompt_tokens_total") / dt, 1),
           "preemptions": d("vllm:num_preemptions_total"),
           "running_mean": round(sum(s.get("vllm:num_requests_running", 0) for s in inside) / len(inside), 2),
           "waiting_mean": round(sum(s.get("vllm:num_requests_waiting", 0) for s in inside) / len(inside), 2),
           "kv_usage_max": round(max(s.get("vllm:kv_cache_usage_perc", 0) for s in inside), 3),
           "kv_usage_mean": round(sum(s.get("vllm:kv_cache_usage_perc", 0) for s in inside) / len(inside), 3)}
    q, h = d("vllm:prefix_cache_queries_total"), d("vllm:prefix_cache_hits_total")
    if q:
        res["prefix_hit_rate"] = round(h / q, 3)
    drafts, acc = d("vllm:spec_decode_num_drafts_total"), d("vllm:spec_decode_num_accepted_tokens_total")
    if drafts:
        res["spec_accept_len"] = round(1 + acc / drafts, 3)  # tokens per verify step incl. the bonus token
        dt_tok = d("vllm:spec_decode_num_draft_tokens_total")
        if dt_tok:
            res["spec_accept_rate"] = round(acc / dt_tok, 3)
    return res
