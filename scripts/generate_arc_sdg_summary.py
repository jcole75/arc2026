#!/usr/bin/env python3
"""Generate and validate one NVARC-style puzzle summary from a solved ARC task."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import urllib.request


REQUIRED_TAGS = (
    "rules_summary",
    "input_generation",
    "solution_steps",
    "key_insight",
    "puzzle_concepts",
)


def solved_task(challenge: dict[str, Any], solutions: list[Any]) -> dict[str, Any]:
    task = json.loads(json.dumps(challenge))
    tests = task.get("test")
    if not isinstance(tests, list) or len(tests) != len(solutions):
        raise ValueError("challenge test count does not match solutions")
    for test, output in zip(tests, solutions, strict=True):
        test["output"] = output
    return task


def build_prompt(task: dict[str, Any]) -> str:
    puzzle = json.dumps(task, ensure_ascii=True, separators=(",", ":"))
    intro = (
        "Analyze this solved ARC-AGI-2 training puzzle and describe a reusable "
        "puzzle generator and solution rule."
    )
    instructions = (
        "Use only colors 0-9 and grids no larger than 30x30. Your response must "
        "contain exactly these five XML sections and no additional sections:"
    )
    closing = (
        "The input-generation description must support at least 30 distinct grids. "
        "The solution rule must be deterministic and must explain every provided pair."
    )
    return f"""{intro}

<puzzle>{puzzle}</puzzle>

{instructions}

<rules_summary>concise transformation rule</rules_summary>
<input_generation>numbered steps that generate varied valid input grids</input_generation>
<solution_steps>numbered steps that transform any generated input into its output</solution_steps>
<key_insight>the central invariant</key_insight>
<puzzle_concepts>short comma-separated concept list</puzzle_concepts>

{closing}"""


def validate_summary(text: str) -> dict[str, Any]:
    missing = [tag for tag in REQUIRED_TAGS if f"<{tag}>" not in text or f"</{tag}>" not in text]
    return {
        "valid": not missing,
        "missing_tags": missing,
        "required_tags": list(REQUIRED_TAGS),
    }


def request_summary(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    extra_body: dict[str, Any] = {}
    if args.thinking != "omit":
        extra_body["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
    payload = {
        "model": args.model_name,
        "messages": [
            {
                "role": "system",
                "content": "You design precise, executable ARC puzzle specifications from solved examples.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        **extra_body,
    }
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=args.timeout_s) as response:
        result = json.loads(response.read().decode("utf-8"))
    result["request_seconds"] = time.time() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thinking", choices=("omit", "on", "off"), default="off")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--timeout-s", type=float, default=900)
    args = parser.parse_args()

    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    if args.task_id not in challenges or args.task_id not in solutions:
        raise KeyError(f"task not present in both inputs: {args.task_id}")
    task = solved_task(challenges[args.task_id], solutions[args.task_id])
    prompt = build_prompt(task)
    result = request_summary(args, prompt)
    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    record = {
        "task_id": args.task_id,
        "source_split": "arc-agi-2_training",
        "model": args.model_name,
        "thinking": args.thinking,
        "model_response": content,
        "reasoning": str(message.get("reasoning_content") or message.get("reasoning") or ""),
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage") or {},
        "request_seconds": result.get("request_seconds"),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "solved_task_sha256": hashlib.sha256(
            json.dumps(task, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "validation": validate_summary(content),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    summary_keys = (
        "task_id",
        "model",
        "finish_reason",
        "usage",
        "request_seconds",
        "validation",
    )
    print(json.dumps({key: record[key] for key in summary_keys}, indent=2))


if __name__ == "__main__":
    main()
