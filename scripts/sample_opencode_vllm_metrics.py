#!/usr/bin/env python3
"""Sample vLLM's read-only Prometheus endpoint for one active frozen run."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path


KEEP = {
    "num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
    "num_preemptions_total", "prompt_tokens_total", "generation_tokens_total",
    "request_success_total", "request_queue_time_seconds_sum",
}
METRIC = re.compile(r"^vllm:([a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([^\s]+)$")


def parse_metrics(body: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in body.splitlines():
        match = METRIC.match(line)
        if match and match.group(1) in KEEP:
            try:
                values[match.group(1)] = float(match.group(2))
            except ValueError:
                continue
    return values


def sample(url: str) -> dict[str, object]:
    row: dict[str, object] = {"observed_unix": time.time()}
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            row["metrics"] = parse_metrics(response.read().decode("utf-8"))
            row["http_status"] = response.status
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8042/metrics")
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.interval < 5:
        parser.error("interval must be at least five seconds")
    if not (root / "QUEUED").exists() or not (root / "STARTED").exists():
        parser.error("the requested run must have QUEUED and STARTED markers")
    out = root / "VLLM_METRICS_15S.jsonl"
    if out.exists():
        parser.error(f"refusing a second sampler for {out}")
    with out.open("x", encoding="utf-8", buffering=1) as handle:
        while True:
            row = sample(args.url)
            row["run_id"] = root.name
            row["run_terminal_observed"] = (root / "TERMINAL").exists()
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if row["run_terminal_observed"]:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
