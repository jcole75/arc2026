#!/usr/bin/env python3
"""Audit exact Qwen3.8 tokenization for full-context OpenCode AWBC rows.

The corpus preserves OpenAI-compatible tool-call arguments as their byte-exact
JSON strings.  Qwen's chat template receives parsed argument objects inside
vLLM, so this audit validates and converts only that representation on a deep
copy before rendering.  The archived corpus itself is never normalized.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any


TOKENIZER_FILES = {
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa",
    "chat_template.jinja": "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
}
MAX_CONTEXT = 65536


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object row at {path}:{line_number}")
        rows.append(value)
    if not rows:
        raise ValueError(f"empty corpus split: {path}")
    return rows


def parsed_tool_messages(
    messages: list[dict[str, Any]],
    *,
    request_preprocessing: bool,
) -> list[dict[str, Any]]:
    rendered = copy.deepcopy(messages)
    for message in rendered:
        if request_preprocessing and message.get("role") == "assistant":
            # vLLM 0.27.1 reads the OpenAI extension key `reasoning`, not the
            # response-side `reasoning_content` key, when reparsing history.
            reasoning = message.get("reasoning")
            message.pop("reasoning_content", None)
            if isinstance(reasoning, str):
                message["reasoning_content"] = reasoning
        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise ValueError("tool_calls is not a list")
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                raise ValueError("tool call lacks function object")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool-call arguments are not a JSON object")
            function["arguments"] = arguments
    return rendered


def server_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror the stable Pydantic key order used by vLLM's chat endpoint."""
    result = []
    for tool in copy.deepcopy(tools):
        function = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise ValueError("unsupported OpenAI tool schema")
        if set(function) != {"name", "description", "parameters"}:
            raise ValueError("unexpected function-tool fields")
        result.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": function["parameters"],
                },
            }
        )
    return result


def action_hashes(message: dict[str, Any]) -> list[str]:
    result = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(function.get("name"), str) or not isinstance(arguments, dict):
            raise ValueError("invalid target tool call")
        result.append(canonical_sha256({"tool": function["name"], "arguments": arguments}))
    return result


def render_chat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    from jinja2 import Environment

    environment = Environment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    def tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    environment.globals["raise_exception"] = raise_exception
    environment.filters["items"] = lambda value: value.items()
    environment.filters["tojson"] = tojson
    template = environment.from_string(tokenizer.chat_template)
    return template.render(
        messages=messages,
        tools=tools,
        enable_thinking=True,
        reasoning_effort="xhigh",
        preserve_thinking=True,
        add_generation_prompt=add_generation_prompt,
        add_vision_id=False,
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
    )


def percentile_nearest_rank(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-context", type=int, default=MAX_CONTEXT)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    for relative, expected in TOKENIZER_FILES.items():
        actual = sha256_file(args.tokenizer_path / relative)
        if actual != expected:
            raise SystemExit(f"tokenizer identity mismatch for {relative}: {actual}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    sources = [("train", args.train_jsonl)]
    if args.validation_jsonl is not None:
        sources.append(("validation", args.validation_jsonl))
    details = []
    tasks_by_split: dict[str, set[str]] = {}
    for split, path in sources:
        tasks_by_split[split] = set()
        for index, row in enumerate(load_jsonl(path)):
            messages = row.get("messages")
            tools = row.get("tools")
            metadata = row.get("metadata") or {}
            task_id = metadata.get("task_id")
            if (
                not isinstance(messages, list)
                or len(messages) < 3
                or not isinstance(tools, list)
                or not isinstance(task_id, str)
                or messages[-1].get("role") != "assistant"
            ):
                raise ValueError(f"invalid full-context row: {split}[{index}]")
            if task_id in json.dumps(messages, ensure_ascii=False, sort_keys=True):
                raise ValueError(f"task ID leaked into messages: {split}[{index}]")
            if canonical_sha256({"messages": messages, "tools": tools}) != metadata.get("example_sha256"):
                raise ValueError(f"example identity mismatch: {split}[{index}]")
            if Counter(action_hashes(messages[-1])) != Counter(metadata.get("action_sha256s") or []):
                raise ValueError(f"target action mismatch: {split}[{index}]")

            normalized_tools = server_tools(tools)
            normalized_prefix_messages = parsed_tool_messages(messages[:-1], request_preprocessing=False)
            normalized_target = parsed_tool_messages([messages[-1]], request_preprocessing=False)[0]
            normalized = [*normalized_prefix_messages, normalized_target]
            prefix = render_chat(
                tokenizer,
                normalized_prefix_messages,
                normalized_tools,
                add_generation_prompt=True,
            )
            full = render_chat(
                tokenizer,
                normalized,
                normalized_tools,
                add_generation_prompt=False,
            )
            if not full.startswith(prefix):
                raise ValueError(f"target does not preserve rendered prefix: {split}[{index}]")
            prefix_ids = list(tokenizer(prefix, add_special_tokens=False).input_ids)
            full_ids = list(tokenizer(full, add_special_tokens=False).input_ids)
            if full_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(f"target does not preserve token prefix: {split}[{index}]")
            target_tokens = len(full_ids) - len(prefix_ids)
            if target_tokens <= 0:
                raise ValueError(f"empty assistant target: {split}[{index}]")
            usage = metadata.get("usage") or {}
            reported_prompt_tokens = int(usage.get("prompt_tokens") or -1)
            reported_completion_tokens = int(usage.get("completion_tokens") or -1)
            if len(prefix_ids) != reported_prompt_tokens:
                raise ValueError(
                    f"rendered prompt token mismatch: {split}[{index}] {len(prefix_ids)} != {reported_prompt_tokens}"
                )
            if target_tokens != reported_completion_tokens + 1:
                raise ValueError(
                    f"assistant token mismatch including terminal token: {split}[{index}] "
                    f"{target_tokens} != {reported_completion_tokens} + 1"
                )
            tasks_by_split[split].add(task_id)
            details.append(
                {
                    "split": split,
                    "row_index": index,
                    "task_id": task_id,
                    "capture_sequence": metadata.get("capture_sequence"),
                    "messages": len(messages),
                    "prompt_tokens": len(prefix_ids),
                    "assistant_tokens": target_tokens,
                    "reported_completion_tokens": reported_completion_tokens,
                    "total_tokens": len(full_ids),
                    "within_context": len(full_ids) <= args.max_context,
                    "rendered_prefix_sha256": sha256_bytes(prefix.encode()),
                    "rendered_full_sha256": sha256_bytes(full.encode()),
                    "example_sha256": metadata["example_sha256"],
                }
            )
    if tasks_by_split.get("train", set()) & tasks_by_split.get("validation", set()):
        raise ValueError("train/validation task overlap")

    lengths = [row["total_tokens"] for row in details]
    assistant_lengths = [row["assistant_tokens"] for row in details]
    over_context = [row for row in details if not row["within_context"]]
    result = {
        "format_version": 1,
        "protocol": "qwen38-opencode-full-context-awbc-tokenization-audit-v1",
        "status": "PASS" if not over_context else "OVER_CONTEXT",
        "tokenizer_path": str(args.tokenizer_path),
        "tokenizer_files": TOKENIZER_FILES,
        "render_contract": {
            "tool_argument_transport": "byte-exact JSON string parsed to object on a deep copy",
            "request_reasoning_transport": (
                "retain captured reasoning_content and require exact equality with response usage.prompt_tokens"
            ),
            "tool_schema_transport": "stable vLLM Pydantic type/function/name/description/parameters order",
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
            "preserve_thinking": True,
            "assistant_only_loss_boundary": "render messages[:-1] with generation prompt",
            "corpus_rows_modified": False,
        },
        "max_context": args.max_context,
        "counts": {
            "rows": len(details),
            "train_rows": sum(row["split"] == "train" for row in details),
            "validation_rows": sum(row["split"] == "validation" for row in details),
            "train_tasks": len(tasks_by_split.get("train", set())),
            "validation_tasks": len(tasks_by_split.get("validation", set())),
            "over_context_rows": len(over_context),
        },
        "token_lengths": {
            "minimum": min(lengths),
            "median_nearest_rank": percentile_nearest_rank(lengths, 0.5),
            "p95_nearest_rank": percentile_nearest_rank(lengths, 0.95),
            "maximum": max(lengths),
            "assistant_minimum": min(assistant_lengths),
            "assistant_median_nearest_rank": percentile_nearest_rank(assistant_lengths, 0.5),
            "assistant_p95_nearest_rank": percentile_nearest_rank(assistant_lengths, 0.95),
            "assistant_maximum": max(assistant_lengths),
        },
        "sources": {str(path): sha256_file(path) for _, path in sources},
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], **result["counts"], **result["token_lengths"]}, sort_keys=True))
    return 0 if not over_context else 2


if __name__ == "__main__":
    raise SystemExit(main())
