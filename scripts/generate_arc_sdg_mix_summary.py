#!/usr/bin/env python3
"""Mix two validated ARC summaries into one novel NVARC-style specification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

from scripts.generate_arc_sdg_summary import validate_summary


def build_mix_prompt(summary_a: str, summary_b: str) -> str:
    return f"""Design one coherent, solvable ARC puzzle by compositionally mixing the two specifications below.
Use both source concepts materially; do not merely choose one.

<source_a>
{summary_a}
</source_a>

<source_b>
{summary_b}
</source_b>

The mixed puzzle must admit at least 30 varied input grids, have a deterministic transformation,
use colors 0-9, and keep every input and output within 30x30. Return exactly these five XML sections
and no other sections:

<rules_summary>concise composed transformation rule</rules_summary>
<input_generation>numbered steps for varied valid input grids</input_generation>
<solution_steps>numbered deterministic transformation steps</solution_steps>
<key_insight>the composed invariant</key_insight>
<puzzle_concepts>short comma-separated concept list drawing from both sources</puzzle_concepts>"""


def request_mix(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    payload = {
        "model": args.model_name,
        "messages": [
            {
                "role": "system",
                "content": "You design coherent synthetic ARC puzzles for later executable-program verification.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "chat_template_kwargs": {"enable_thinking": args.thinking == "on"},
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


def record_id(source_a: dict[str, Any], source_b: dict[str, Any], prompt: str) -> str:
    prefix = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:10]
    return f"mix_{source_a['task_id']}_{source_b['task_id']}_{prefix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-a", type=Path, required=True)
    parser.add_argument("--summary-b", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thinking", choices=("on", "off"), default="off")
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--timeout-s", type=float, default=900)
    args = parser.parse_args()

    source_a = json.loads(args.summary_a.read_text(encoding="utf-8"))
    source_b = json.loads(args.summary_b.read_text(encoding="utf-8"))
    summary_a = str(source_a["model_response"])
    summary_b = str(source_b["model_response"])
    prompt = build_mix_prompt(summary_a, summary_b)
    response = request_mix(args, prompt)
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    record = {
        "task_id": record_id(source_a, source_b, prompt),
        "source_task_ids": [str(source_a["task_id"]), str(source_b["task_id"])],
        "source_summary_paths": [str(args.summary_a), str(args.summary_b)],
        "source_summary_sha256": [
            hashlib.sha256(summary_a.encode("utf-8")).hexdigest(),
            hashlib.sha256(summary_b.encode("utf-8")).hexdigest(),
        ],
        "model": args.model_name,
        "thinking": args.thinking,
        "model_response": content,
        "reasoning": str(message.get("reasoning_content") or message.get("reasoning") or ""),
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage") or {},
        "request_seconds": response.get("request_seconds"),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "validation": validate_summary(content),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    compact_keys = (
        "task_id",
        "source_task_ids",
        "model",
        "finish_reason",
        "usage",
        "request_seconds",
        "validation",
    )
    print(json.dumps({key: record[key] for key in compact_keys}, indent=2))


if __name__ == "__main__":
    main()
