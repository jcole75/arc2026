#!/usr/bin/env python3
"""Benchmark speculative decoding on repeated, concurrent ARC-shaped tool turns.

The task is synthetic and contains no holdout labels.  Each session appends
assistant tool calls and deterministic verifier feedback, which exposes the
prompt-reprocessing cost that one-shot decode benchmarks miss.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any
from urllib import request


SYSTEM_PROMPT = """You solve synthetic grid transformations by writing and
verifying executable Python. Use the tools, revise after verifier feedback,
and never access files, networks, datasets, or answer labels."""

TASK_PROMPT = """Training pair 1:
input=[[0,1,0],[0,0,0],[0,0,0]]
output=[[0,0,0],[0,1,0],[0,0,0]]
Training pair 2:
input=[[2,0],[0,0]]
output=[[0,0],[2,0]]
Infer one general transform(grid). First call arc_python_executor with a
candidate implementation. After feedback, revise if needed and eventually
call commit_candidate. This is synthetic; no external data is permitted."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "arc_python_executor",
            "description": "Run a candidate on the supplied synthetic training pairs.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "commit_candidate",
            "description": "Commit two candidate outputs after training verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "attempt_1": {"type": "array"},
                    "attempt_2": {"type": "array"},
                },
                "required": ["attempt_1"],
            },
        },
    },
]

TOOL_OUTPUTS = {
    "arc_python_executor": (
        "TRAIN_0_EXACT=true\nTRAIN_1_EXACT=false\n"
        "VERIFIER_HINT=the displacement must preserve direction for rectangular grids; revise"
    ),
    "commit_candidate": (
        "CANDIDATE_BASE_OK=true\nCANDIDATE_SHAPE_OK=true\n"
        "COMMIT_ACCEPTED=true\nDo not emit another tool call."
    ),
}


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_text(url: str, timeout: float) -> str:
    req = request.Request(url, headers={"Authorization": "Bearer local"})
    with request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8")


def parse_prometheus(text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 2:
            continue
        name = fields[0].split("{", 1)[0]
        try:
            value = float(fields[-1])
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + value
    return totals


def metric_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {
        name: round(value - before.get(name, 0.0), 6)
        for name, value in after.items()
        if "spec" in name.lower() or "draft" in name.lower()
    }


def assistant_message(response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    choice = response["choices"][0]
    raw = choice.get("message") or {}
    message: dict[str, Any] = {
        "role": "assistant",
        "content": raw.get("content") or "",
    }
    tool_calls = raw.get("tool_calls") or []
    if tool_calls:
        message["tool_calls"] = tool_calls
    reasoning = raw.get("reasoning_content") or raw.get("reasoning") or ""
    exact = {
        "content": message["content"],
        "reasoning": reasoning,
        "tool_calls": tool_calls,
    }
    # OpenAI-compatible servers generate a fresh opaque tool-call id on every
    # request.  It is transport metadata, not model output, and made otherwise
    # identical speculative-decoding arms compare unequal.  Preserve the raw
    # response hash for forensics and add a semantic form that retains the
    # function name and exact arguments while excluding only that random id.
    semantic = {
        "content": message["content"],
        "reasoning": reasoning,
        "tool_calls": [
            {
                "type": call.get("type"),
                "function": {
                    "name": (call.get("function") or {}).get("name"),
                    "arguments": (call.get("function") or {}).get("arguments"),
                },
            }
            for call in tool_calls
        ],
    }
    return message, {"raw": exact, "semantic": semantic}


def append_tool_feedback(messages: list[dict[str, Any]], assistant: dict[str, Any]) -> int:
    calls = assistant.get("tool_calls") or []
    for index, call in enumerate(calls):
        function = call.get("function") or {}
        name = str(function.get("name") or "unknown")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id") or f"synthetic-{index}",
                "name": name,
                "content": TOOL_OUTPUTS.get(name, "TOOL_ERROR=unknown tool; revise without it"),
            }
        )
    if not calls:
        messages.append(
            {
                "role": "user",
                "content": (
                    "No tool call was parsed. Continue the same solution and call "
                    "arc_python_executor or commit_candidate now."
                ),
            }
        )
    return len(calls)


def run_session(args: argparse.Namespace, session_index: int) -> dict[str, Any]:
    endpoint = args.endpoint.rstrip("/") + "/v1/chat/completions"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TASK_PROMPT},
    ]
    rounds = []
    for round_index in range(args.rounds):
        body = {
            "model": args.model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": args.temperature,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "seed": args.seed + session_index,
            "max_tokens": args.max_tokens,
            "thinking_token_budget": args.thinking_budget,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        started = time.perf_counter()
        response = post_json(endpoint, body, args.timeout)
        elapsed = time.perf_counter() - started
        assistant, fingerprints = assistant_message(response)
        usage = response.get("usage") or {}
        messages.append(assistant)
        tool_calls = append_tool_feedback(messages, assistant)
        rounds.append(
            {
                "round": round_index,
                "elapsed_seconds": round(elapsed, 4),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "tool_calls": tool_calls,
                "finish_reason": response["choices"][0].get("finish_reason"),
                "response_sha256": hashlib.sha256(
                    json.dumps(fingerprints["raw"], sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "semantic_response_sha256": hashlib.sha256(
                    json.dumps(fingerprints["semantic"], sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
        )
    return {"session": session_index, "rounds": rounds}


def run_repetition(args: argparse.Namespace, repetition: int) -> dict[str, Any]:
    metrics_url = args.metrics_url or args.endpoint.rstrip("/") + "/metrics"
    before = parse_prometheus(fetch_text(metrics_url, 20))
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        sessions = list(
            executor.map(lambda index: run_session(args, index), range(args.concurrency))
        )
    wall = time.perf_counter() - started
    after = parse_prometheus(fetch_text(metrics_url, 20))
    rows = [row for session in sessions for row in session["rounds"]]
    completion_tokens = sum(row["completion_tokens"] for row in rows)
    return {
        "repetition": repetition,
        "wall_seconds": round(wall, 4),
        "sessions": sessions,
        "requests": len(rows),
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "completion_tokens": completion_tokens,
        "aggregate_completion_tokens_per_second": round(completion_tokens / wall, 3),
        "median_request_seconds": round(
            statistics.median(row["elapsed_seconds"] for row in rows), 4
        ),
        "tool_calls": sum(row["tool_calls"] for row in rows),
        "speculative_metric_delta": metric_delta(before, after),
    }


def contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "concurrency": args.concurrency,
        "rounds": args.rounds,
        "repetitions": args.repetitions,
        "max_tokens": args.max_tokens,
        "thinking_budget": args.thinking_budget,
        "temperature": args.temperature,
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "task_prompt_sha256": hashlib.sha256(TASK_PROMPT.encode()).hexdigest(),
        "tools_sha256": hashlib.sha256(
            json.dumps(TOOLS, sort_keys=True).encode()
        ).hexdigest(),
        "tool_outputs_sha256": hashlib.sha256(
            json.dumps(TOOL_OUTPUTS, sort_keys=True).encode()
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--metrics-url")
    parser.add_argument("--model", default="qwen38-27b-fp8")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=260828)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.concurrency, args.rounds, args.repetitions, args.max_tokens) <= 0:
        raise SystemExit("concurrency, rounds, repetitions, and max_tokens must be positive")

    repetitions = [run_repetition(args, index) for index in range(args.repetitions)]
    payload = {
        "format_version": 1,
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint": args.endpoint,
        "contract": contract(args),
        "repetitions": repetitions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
