#!/usr/bin/env python3
"""Matched OpenAI-compatible throughput smoke test for Qwen3.8 servers."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any
from urllib import request


DEFAULT_PROMPT = """You are checking a candidate ARC rule. Think carefully and enumerate
possible geometric and object-level transformations. Continue the analysis until you are
confident, then finish with the single word READY. This is a throughput smoke test; do not
call tools and do not emit an ARC grid."""


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    encoded = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def completion_tokens(payload: dict[str, Any]) -> int:
    usage = payload.get("usage") or {}
    for key in ("completion_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            return value
    choices = payload.get("choices") or []
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        content = str(message.get("reasoning_content") or "") + str(message.get("content") or "")
        return len(content.split())
    return 0


def response_text(payload: dict[str, Any]) -> str:
    """Return the exact assistant reasoning+answer text for equivalence checks."""
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("reasoning_content") or "") + str(message.get("content") or "")


def run_one(
    *,
    endpoint: str,
    model: str,
    max_tokens: int,
    timeout: float,
    prompt: str,
    request_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    started = time.perf_counter()
    try:
        response = request_fn(endpoint.rstrip("/") + "/v1/chat/completions", body, timeout)
        elapsed = time.perf_counter() - started
        choices = response.get("choices") or []
        finish_reason = choices[0].get("finish_reason") if choices else None
        tokens = completion_tokens(response)
        exact_text = response_text(response)
        return {
            "ok": True,
            "elapsed_seconds": round(elapsed, 4),
            "completion_tokens": tokens,
            "completion_tokens_per_second": round(tokens / elapsed, 3) if elapsed else None,
            "finish_reason": finish_reason,
            "response_sha256": hashlib.sha256(exact_text.encode("utf-8")).hexdigest(),
            "response_bytes": len(exact_text.encode("utf-8")),
            "usage": response.get("usage") or {},
        }
    except Exception as exc:
        return {
            "ok": False,
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "completion_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_concurrency_trial(
    *,
    endpoint: str,
    model: str,
    concurrency: int,
    requests_per_worker: int,
    max_tokens: int,
    timeout: float,
    prompt: str,
    request_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
) -> dict[str, Any]:
    total_requests = max(1, concurrency) * max(1, requests_per_worker)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = [
            executor.submit(
                run_one,
                endpoint=endpoint,
                model=model,
                max_tokens=max_tokens,
                timeout=timeout,
                prompt=prompt,
                request_fn=request_fn,
            )
            for _ in range(total_requests)
        ]
        records = [future.result() for future in futures]
    wall = time.perf_counter() - started
    successful = [record for record in records if record.get("ok")]
    total_tokens = sum(int(record.get("completion_tokens") or 0) for record in successful)
    elapsed_values = [float(record["elapsed_seconds"]) for record in successful]
    response_hashes = [str(record["response_sha256"]) for record in successful]
    return {
        "concurrency": concurrency,
        "request_count": total_requests,
        "successful_requests": len(successful),
        "wall_seconds": round(wall, 4),
        "total_completion_tokens": total_tokens,
        "aggregate_completion_tokens_per_second": round(total_tokens / wall, 3) if wall else None,
        "median_request_seconds": round(statistics.median(elapsed_values), 4) if elapsed_values else None,
        "max_request_seconds": round(max(elapsed_values), 4) if elapsed_values else None,
        "response_sha256s": response_hashes,
        "records": records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8085")
    parser.add_argument("--model", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--requests-per-worker", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    concurrency_values = [int(value) for value in args.concurrency.split(",") if value.strip()]
    if not concurrency_values or any(value <= 0 for value in concurrency_values):
        raise SystemExit("--concurrency must contain positive integers")
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else DEFAULT_PROMPT
    trials = []
    for concurrency in concurrency_values:
        trial = run_concurrency_trial(
            endpoint=args.endpoint,
            model=args.model,
            concurrency=concurrency,
            requests_per_worker=args.requests_per_worker,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            prompt=prompt,
        )
        trials.append(trial)
        print(
            f"{args.label} c={concurrency} ok={trial['successful_requests']}/{trial['request_count']} "
            f"wall={trial['wall_seconds']}s aggregate={trial['aggregate_completion_tokens_per_second']} tok/s",
            flush=True,
        )
    payload = {
        "format_version": 1,
        "label": args.label,
        "endpoint": args.endpoint,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "requests_per_worker": args.requests_per_worker,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output, flush=True)
    return 0 if all(trial["successful_requests"] == trial["request_count"] for trial in trials) else 1


if __name__ == "__main__":
    raise SystemExit(main())
