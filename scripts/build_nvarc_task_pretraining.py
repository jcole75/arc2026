#!/usr/bin/env python3
"""Convert raw ARC/NVARC task JSONL into prompt/completion pretraining rows."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any, TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.grid_utils import (  # noqa: E402
    grid_to_nvarc_string,
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    prompt_style_uses_compact_suffix,
)


def _open_text(path: Path, mode: str, *, gzip_output: bool | None = None) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gzip_output is None:
        gzip_output = path.name.endswith(".gz") or ".gz." in path.name
    if gzip_output:
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _target_for_grid(grid: list[list[int]], prompt_format: str) -> str:
    if prompt_format == "nvarc_chat":
        return f"{grid_to_nvarc_string(grid)}<|im_end|>"
    return f" {output_prefix(grid)}{grid_to_string(grid)}."


def _task_to_record(task: dict[str, Any], prompt_format: str) -> dict[str, Any] | None:
    train = task.get("train")
    test = task.get("test")
    if not isinstance(train, list) or not train:
        return None
    if not isinstance(test, list) or not test:
        return None

    test0 = test[0]
    if not isinstance(test0, dict):
        return None
    test_input = test0.get("input")
    test_output = test0.get("output")
    if not is_grid(test_input) or not is_grid(test_output):
        return None

    prompt_task = {
        "train": train,
        "test": [{"input": test_input}],
    }
    prompt_base = makeprompt(prompt_task, style=prompt_format)
    prompt = prompt_base if prompt_format == "nvarc_chat" else prompt_base.rstrip()
    if not prompt_style_uses_compact_suffix(prompt_format):
        prompt = f"{prompt} "
    if prompt.startswith("[") or not prompt.strip():
        return None

    return {
        "prompt": prompt,
        "correct_answer": _target_for_grid(test_output, prompt_format),
        "task_id": task.get("id"),
        "metadata": {
            "source_format": "arc_task_jsonl",
            "prompt_format": prompt_format,
            "num_train_pairs": len(train),
            "source_metadata": task.get("metadata"),
        },
    }


def build_pretraining_jsonl(
    *,
    input_path: Path,
    output_path: Path,
    prompt_format: str,
    limit: int | None,
) -> dict[str, Any]:
    rows_seen = 0
    rows_written = 0
    rows_skipped = 0
    temp_output_path = output_path.with_name(output_path.name + ".tmp")
    if temp_output_path.exists():
        temp_output_path.unlink()

    gzip_output = output_path.name.endswith(".gz")
    with input_path.open("r", encoding="utf-8") as source, _open_text(
        temp_output_path,
        "wt",
        gzip_output=gzip_output,
    ) as dest:
        for line in source:
            if limit is not None and rows_written >= limit:
                break
            if not line.strip():
                continue
            rows_seen += 1
            try:
                task = json.loads(line)
            except json.JSONDecodeError:
                rows_skipped += 1
                continue
            if not isinstance(task, dict):
                rows_skipped += 1
                continue
            record = _task_to_record(task, prompt_format)
            if record is None:
                rows_skipped += 1
                continue
            dest.write(json.dumps(record, ensure_ascii=True) + "\n")
            rows_written += 1

    temp_output_path.replace(output_path)
    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "prompt_format": prompt_format,
        "limit": limit,
        "rows_seen": rows_seen,
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw task JSONL with train/test ARC task records.")
    parser.add_argument("--output", required=True, help="Output .jsonl or .jsonl.gz prompt/completion file.")
    parser.add_argument(
        "--prompt-format",
        choices=["legacy", "nvarc_chat"],
        default="nvarc_chat",
        help="Prompt/completion format to generate.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max records to write; 0 means all.")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    limit = args.limit if args.limit > 0 else None
    summary = build_pretraining_jsonl(
        input_path=input_path,
        output_path=output_path,
        prompt_format=args.prompt_format,
        limit=limit,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
