#!/usr/bin/env python3
"""Audit action-only targets derived from exact OpenCode production contexts.

The immutable corpus retains the complete assistant response for provenance.
This audit removes only the final response's free-form content/reasoning on a
deep copy, preserving its native write/edit tool calls and terminal boundary.
Earlier messages and all tool schemas remain byte-identical inputs to the
Qwen3.8 chat template.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path

import audit_opencode_full_context_awbc_tokenization as base


PROTOCOL = "qwen38-opencode-full-context-action-only-tokenization-audit-v1"


def action_only_message(message: dict) -> dict:
    """Return a deep-copied assistant message containing only native calls."""
    result = copy.deepcopy(message)
    if result.get("role") != "assistant" or not result.get("tool_calls"):
        raise ValueError("final assistant message must contain native tool calls")
    result["content"] = ""
    result.pop("reasoning", None)
    result.pop("reasoning_content", None)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-context", type=int, default=base.MAX_CONTEXT)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    for relative, expected in base.TOKENIZER_FILES.items():
        actual = base.sha256_file(args.tokenizer_path / relative)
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
        for index, row in enumerate(base.load_jsonl(path)):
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
            if base.canonical_sha256({"messages": messages, "tools": tools}) != metadata.get("example_sha256"):
                raise ValueError(f"example identity mismatch: {split}[{index}]")
            if Counter(base.action_hashes(messages[-1])) != Counter(metadata.get("action_sha256s") or []):
                raise ValueError(f"target action mismatch: {split}[{index}]")

            normalized_tools = base.server_tools(tools)
            prefix_messages = base.parsed_tool_messages(messages[:-1], request_preprocessing=False)
            target = base.parsed_tool_messages([action_only_message(messages[-1])], request_preprocessing=False)[0]
            prefix = base.render_chat(
                tokenizer,
                prefix_messages,
                normalized_tools,
                add_generation_prompt=True,
            )
            full = base.render_chat(
                tokenizer,
                [*prefix_messages, target],
                normalized_tools,
                add_generation_prompt=False,
            )
            if not full.startswith(prefix):
                raise ValueError(f"target does not preserve rendered prefix: {split}[{index}]")
            suffix = full[len(prefix) :]
            prefix_ids = list(tokenizer(prefix, add_special_tokens=False).input_ids)
            action_ids = list(tokenizer(suffix, add_special_tokens=False).input_ids)
            combined_ids = [*prefix_ids, *action_ids]
            if tokenizer.decode(combined_ids, skip_special_tokens=False) != full:
                raise ValueError(f"separate prompt/action encoding drift: {split}[{index}]")
            action_tokens = len(action_ids)
            if action_tokens <= 1:
                raise ValueError(f"empty action-only target: {split}[{index}]")
            reported_prompt_tokens = int((metadata.get("usage") or {}).get("prompt_tokens") or -1)
            if len(prefix_ids) != reported_prompt_tokens:
                raise ValueError(
                    f"rendered prompt token mismatch: {split}[{index}] {len(prefix_ids)} != {reported_prompt_tokens}"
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
                    "action_tokens": action_tokens,
                    "total_tokens": len(combined_ids),
                    "within_context": len(combined_ids) <= args.max_context,
                    "rendered_prefix_sha256": base.sha256_bytes(prefix.encode()),
                    "rendered_action_only_full_sha256": base.sha256_bytes(full.encode()),
                    "action_sha256s": metadata["action_sha256s"],
                    "example_sha256": metadata["example_sha256"],
                }
            )
    if tasks_by_split["train"] & tasks_by_split.get("validation", set()):
        raise ValueError("train/validation task overlap")

    lengths = [row["total_tokens"] for row in details]
    action_lengths = [row["action_tokens"] for row in details]
    over_context = [row for row in details if not row["within_context"]]
    result = {
        "format_version": 1,
        "protocol": PROTOCOL,
        "status": "PASS" if not over_context else "OVER_CONTEXT",
        "tokenizer_path": str(args.tokenizer_path),
        "tokenizer_files": base.TOKENIZER_FILES,
        "target_contract": {
            "immutable_corpus_modified": False,
            "context_messages": "exact production messages except captured final assistant response",
            "target": "native final write/edit tool calls plus terminal boundary only",
            "final_content_removed": True,
            "final_reasoning_removed": True,
            "tool_call_ids_supervised": False,
            "tool_arguments": "parsed from captured byte-exact JSON on a deep copy",
        },
        "render_contract": {
            "tool_schema_transport": "stable vLLM Pydantic field order",
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
            "preserve_thinking": True,
            "assistant_loss_boundary": "render messages[:-1] with generation prompt",
            "token_boundary": "prompt and action suffix encoded separately to match serving",
        },
        "max_context": args.max_context,
        "counts": {
            "rows": len(details),
            "train_rows": sum(row["split"] == "train" for row in details),
            "validation_rows": sum(row["split"] == "validation" for row in details),
            "train_tasks": len(tasks_by_split["train"]),
            "validation_tasks": len(tasks_by_split.get("validation", set())),
            "over_context_rows": len(over_context),
        },
        "token_lengths": {
            "minimum": min(lengths),
            "median_nearest_rank": base.percentile_nearest_rank(lengths, 0.5),
            "p95_nearest_rank": base.percentile_nearest_rank(lengths, 0.95),
            "maximum": max(lengths),
            "action_minimum": min(action_lengths),
            "action_median_nearest_rank": base.percentile_nearest_rank(action_lengths, 0.5),
            "action_p95_nearest_rank": base.percentile_nearest_rank(action_lengths, 0.95),
            "action_maximum": max(action_lengths),
        },
        "sources": {str(path): base.sha256_file(path) for _, path in sources},
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": result["status"], **result["counts"], **result["token_lengths"]},
            sort_keys=True,
        )
    )
    return 0 if not over_context else 2


if __name__ == "__main__":
    raise SystemExit(main())
