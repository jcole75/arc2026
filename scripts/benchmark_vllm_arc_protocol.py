#!/usr/bin/env python3
"""Small label-free vLLM throughput and OpenCode protocol screen.

The prompts are synthetic and do not come from the ARC holdout.  The tool arm
checks Qwen tool-call and reasoning parsing; the direct arm supplies the main
batched-generation throughput measurement.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import statistics
import time
import urllib.request


SYNTHETIC_PROMPT = """You are solving a synthetic grid transformation task.
Training example 1 input: [[0,1,0],[0,0,0],[0,0,0]]
Training example 1 output: [[0,0,0],[0,1,0],[0,0,0]]
Training example 2 input: [[2,0],[0,0]]
Training example 2 output: [[0,0],[2,0]]
Infer the rule. Explain it briefly, then provide a Python function
`transform(grid)` that handles rectangular grids. Do not mention ARC datasets.
"""


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    }
]


def post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def one_request(
    url: str,
    model: str,
    index: int,
    max_tokens: int,
    thinking_budget: int,
    timeout: float,
    tool_arm: bool,
) -> dict:
    prompt = SYNTHETIC_PROMPT
    if tool_arm:
        prompt += " You must call write_file exactly once to save solver.py."
    else:
        prompt += f" Return candidate variant {index % 4} directly in the response."
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": 12000 + index,
        "thinking_token_budget": thinking_budget,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tool_arm:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "auto"
    started = time.perf_counter()
    result = post_json(url, payload, timeout)
    elapsed = time.perf_counter() - started
    choice = result["choices"][0]
    message = choice["message"]
    usage = result.get("usage") or {}
    content = message.get("content") or ""
    # Qwen's vLLM parser has used both keys across runtime versions.  The
    # production evaluator accepts either, so the protocol screen must too.
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    tool_calls = message.get("tool_calls") or []
    return {
        "index": index,
        "elapsed_seconds": elapsed,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "finish_reason": choice.get("finish_reason"),
        "content_bytes": len(content.encode("utf-8")),
        "reasoning_bytes": len(reasoning.encode("utf-8")),
        "tool_calls": len(tool_calls),
        "tool_names": [call.get("function", {}).get("name") for call in tool_calls],
        "response_sha256": hashlib.sha256(
            json.dumps(message, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def run_arm(args: argparse.Namespace, concurrency: int, tool_arm: bool) -> dict:
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    started = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                one_request,
                url,
                args.model,
                index,
                args.max_tokens,
                args.thinking_budget,
                args.timeout,
                tool_arm,
            )
            for index in range(concurrency)
        ]
        for future in as_completed(futures):
            rows.append(future.result())
    wall = time.perf_counter() - started
    rows.sort(key=lambda row: row["index"])
    completion_tokens = sum(row["completion_tokens"] for row in rows)
    return {
        "arm": "tool" if tool_arm else "direct",
        "concurrency": concurrency,
        "wall_seconds": wall,
        "aggregate_completion_tokens_per_second": completion_tokens / wall,
        "median_request_seconds": statistics.median(
            row["elapsed_seconds"] for row in rows
        ),
        "all_tool_calls_parsed": bool(tool_arm)
        and all(row["tool_calls"] == 1 for row in rows),
        "requests": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen38-27b-fp8")
    parser.add_argument("--concurrencies", default="1,4,8,12")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--thinking-budget", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--skip-tool", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    health_url = args.base_url.rstrip("/") + "/health"
    with urllib.request.urlopen(health_url, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"health returned {response.status}")

    results = []
    if not args.skip_tool:
        results.append(run_arm(args, 1, tool_arm=True))
    # Discard one direct warm-up from the measured rows but keep it in evidence.
    warmup = None if args.skip_warmup else run_arm(args, 1, tool_arm=False)
    for concurrency in [int(value) for value in args.concurrencies.split(",")]:
        results.append(run_arm(args, concurrency, tool_arm=False))

    document = {
        "format_version": 1,
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "thinking_budget": args.thinking_budget,
        "synthetic_prompt_sha256": hashlib.sha256(
            SYNTHETIC_PROMPT.encode("utf-8")
        ).hexdigest(),
        "warmup": warmup,
        "results": results,
    }
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
