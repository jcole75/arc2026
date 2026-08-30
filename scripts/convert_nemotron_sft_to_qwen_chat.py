#!/usr/bin/env python3
"""Convert single-turn Nemotron ARC SFT rows to Qwen notebook-trainer JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_row(row: dict[str, Any]) -> dict[str, Any] | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return None
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if roles != ["system", "user", "assistant"]:
        return None
    if row.get("tools"):
        return None
    system, user, assistant = (message.get("content") for message in messages)
    if not all(isinstance(value, str) for value in (system, user, assistant)):
        return None
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return {
        "task_id": str(row.get("uuid") or ""),
        "prompt": prompt,
        "correct_answer": f"{assistant}<|im_end|>\n",
        "source_uuid": row.get("uuid"),
        "source_used_in": row.get("used_in") or [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    rows_seen = 0
    rows_written = 0
    rejected = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as source, args.output.open("w") as target:
        for line in source:
            rows_seen += 1
            converted = convert_row(json.loads(line))
            if converted is None:
                rejected += 1
                continue
            target.write(json.dumps(converted, ensure_ascii=False) + "\n")
            rows_written += 1
            if args.max_rows is not None and rows_written >= args.max_rows:
                break

    manifest = {
        "input": str(args.input),
        "input_sha256": _sha256(args.input),
        "output": str(args.output),
        "output_sha256": _sha256(args.output),
        "rows_seen": rows_seen,
        "rows_written": rows_written,
        "rows_rejected": rejected,
        "selection": "ordered single-turn system-user-assistant rows with no tools",
        "label_policy": "only the assistant span is labeled by the downstream trainer",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
