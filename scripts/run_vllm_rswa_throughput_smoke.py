#!/usr/bin/env python3
"""Run a bounded, label-free concurrent decode smoke against a vLLM endpoint."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.request


PROMPT = (
    "Continue this deterministic sequence, writing only comma-separated integers "
    "and no explanation: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
)


def fetch(url: str, *, payload: dict[str, Any] | None = None, timeout: int = 30) -> bytes:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def parse_metric(text: str, name: str) -> float | None:
    prefix = f"{name}{{"
    for line in text.splitlines():
        if line.startswith(prefix):
            try:
                return float(line.rsplit(" ", 1)[1])
            except (IndexError, ValueError):
                return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    models = json.loads(fetch(f"{args.base_url}/v1/models", timeout=30))
    served_ids = [item.get("id") for item in models.get("data", [])]
    if args.model not in served_ids:
        raise RuntimeError(f"expected model {args.model!r}, got {served_ids!r}")

    stop_sampling = threading.Event()
    samples: list[dict[str, Any]] = []

    def sample_metrics() -> None:
        while not stop_sampling.wait(1.0):
            try:
                text = fetch(f"{args.base_url}/metrics", timeout=10).decode("utf-8")
                samples.append(
                    {
                        "unix": time.time(),
                        "running": parse_metric(text, "vllm:num_requests_running"),
                        "waiting": parse_metric(text, "vllm:num_requests_waiting"),
                        "kv_cache_usage_perc": parse_metric(
                            text, "vllm:kv_cache_usage_perc"
                        ),
                        "prompt_tokens_total": parse_metric(
                            text, "vllm:prompt_tokens_total"
                        ),
                        "generation_tokens_total": parse_metric(
                            text, "vllm:generation_tokens_total"
                        ),
                    }
                )
            except Exception as exc:
                samples.append({"unix": time.time(), "metrics_error": repr(exc)})

    barrier = threading.Barrier(args.concurrency)

    def run_one(index: int) -> dict[str, Any]:
        payload = {
            "model": args.model,
            "prompt": PROMPT,
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "ignore_eos": True,
        }
        barrier.wait(timeout=30)
        started = time.time()
        try:
            response = json.loads(
                fetch(
                    f"{args.base_url}/v1/completions",
                    payload=payload,
                    timeout=args.timeout,
                )
            )
            choice = response["choices"][0]
            text = str(choice.get("text", ""))
            return {
                "index": index,
                "status": "ok",
                "started_unix": started,
                "finished_unix": time.time(),
                "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage", {}),
                "response_model": response.get("model"),
                "text_chars": len(text),
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            return {
                "index": index,
                "status": "error",
                "started_unix": started,
                "finished_unix": time.time(),
                "error": repr(exc),
            }

    sampler = threading.Thread(target=sample_metrics, daemon=True)
    sampler.start()
    wall_started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(run_one, range(args.concurrency)))
    wall_finished = time.time()
    stop_sampling.set()
    sampler.join(timeout=5)

    with (args.output_dir / "responses.jsonl").open("w", encoding="utf-8") as handle:
        for result in sorted(results, key=lambda item: item["index"]):
            handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    (args.output_dir / "metrics_samples.json").write_text(
        json.dumps(samples, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    successes = [item for item in results if item["status"] == "ok"]
    completion_tokens = sum(
        int(item.get("usage", {}).get("completion_tokens", 0)) for item in successes
    )
    prompt_tokens = sum(
        int(item.get("usage", {}).get("prompt_tokens", 0)) for item in successes
    )
    kv_samples = [
        float(item["kv_cache_usage_perc"])
        for item in samples
        if item.get("kv_cache_usage_perc") is not None
    ]
    summary = {
        "schema_version": "vllm-rswa-throughput-smoke-v1",
        "status": "PASS" if len(successes) == args.concurrency else "FAIL",
        "model": args.model,
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
        "wall_started_unix": wall_started,
        "wall_finished_unix": wall_finished,
        "wall_seconds": wall_finished - wall_started,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens_per_second": completion_tokens / (wall_finished - wall_started),
        "request_errors": args.concurrency - len(successes),
        "finish_reasons": sorted(
            str(item.get("finish_reason")) for item in successes
        ),
        "text_sha256": sorted(str(item.get("text_sha256")) for item in successes),
        "max_sampled_kv_cache_usage_perc": max(kv_samples) if kv_samples else None,
        "metrics_samples": len(samples),
        "test_labels_accessed": False,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
