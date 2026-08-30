#!/usr/bin/env python3
"""Stream-audit Nemotron ARC SFT JSONL files and fixed-holdout prompt overlap."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import re
from typing import Any


GRID_HEADING = re.compile(r"^(?:Input|Output|Test Input):\s*$")
GRID_ROW = re.compile(r"^\s*[0-9](?:\s+[0-9])*\s*$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_grid_signature(text: str) -> tuple[tuple[tuple[int, ...], ...], ...] | None:
    """Return the ordered grids in an NVIDIA-formatted ARC user prompt."""
    lines = text.splitlines()
    grids: list[tuple[tuple[int, ...], ...]] = []
    index = 0
    while index < len(lines):
        if not GRID_HEADING.match(lines[index].strip()):
            index += 1
            continue
        index += 1
        rows: list[tuple[int, ...]] = []
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                if rows:
                    break
                index += 1
                continue
            if not GRID_ROW.match(line):
                break
            row = tuple(int(value) for value in line.split())
            if rows and len(row) != len(rows[0]):
                return None
            rows.append(row)
            index += 1
        if not rows:
            return None
        grids.append(tuple(rows))
    return tuple(grids) if grids else None


def task_query_signature(task: dict[str, Any], test_index: int) -> tuple[Any, ...]:
    grids: list[tuple[tuple[int, ...], ...]] = []
    for pair in task.get("train", []):
        grids.extend((_grid_tuple(pair["input"]), _grid_tuple(pair["output"])))
    grids.append(_grid_tuple(task["test"][test_index]["input"]))
    return tuple(grids)


def _grid_tuple(grid: Iterable[Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(value) for value in row) for row in grid)


def _tool_name(tool: Any) -> str | None:
    if not isinstance(tool, dict):
        return None
    function = tool.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    return str(tool["name"]) if tool.get("name") else None


def audit_file(  # noqa: PLR0912
    path: Path,
    holdout_signatures: dict[tuple[Any, ...], tuple[str, int]],
) -> dict[str, Any]:
    rows = 0
    malformed_json = 0
    prompt_parse_failures = 0
    role_counts: Counter[str] = Counter()
    schema_tools: Counter[str] = Counter()
    called_tools: Counter[str] = Counter()
    used_in: Counter[str] = Counter()
    metadata_shapes: Counter[str] = Counter()
    overlap: Counter[tuple[str, int]] = Counter()
    uuids: set[str] = set()
    assistant_chars = 0
    assistant_messages = 0

    with path.open() as handle:
        for line in handle:
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed_json += 1
                continue

            if row.get("uuid"):
                uuids.add(str(row["uuid"]))
            for blend in row.get("used_in") or []:
                used_in[str(blend)] += 1
            metadata = row.get("metadata")
            metadata_shapes[type(metadata).__name__] += 1

            for tool in row.get("tools") or []:
                name = _tool_name(tool)
                if name:
                    schema_tools[name] += 1

            user_prompt: str | None = None
            for message in row.get("messages") or []:
                role = str(message.get("role") or "")
                role_counts[role] += 1
                content = message.get("content")
                if role == "user" and user_prompt is None and isinstance(content, str):
                    user_prompt = content
                if role == "assistant":
                    assistant_messages += 1
                    assistant_chars += len(content) if isinstance(content, str) else 0
                    assistant_chars += len(str(message.get("reasoning_content") or ""))
                    for call in message.get("tool_calls") or []:
                        name = _tool_name(call)
                        if name:
                            called_tools[name] += 1

            if user_prompt is None:
                prompt_parse_failures += 1
                continue
            signature = prompt_grid_signature(user_prompt)
            if signature is None:
                prompt_parse_failures += 1
            elif signature in holdout_signatures:
                overlap[holdout_signatures[signature]] += 1

    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "rows": rows,
        "unique_uuid_count": len(uuids),
        "malformed_json_rows": malformed_json,
        "prompt_parse_failures": prompt_parse_failures,
        "message_role_counts": dict(role_counts.most_common()),
        "top_level_tool_schema_counts": dict(schema_tools.most_common()),
        "assistant_tool_call_counts": dict(called_tools.most_common()),
        "used_in_counts": dict(used_in.most_common()),
        "metadata_value_type_counts": dict(metadata_shapes.most_common()),
        "assistant_message_count": assistant_messages,
        "mean_assistant_content_and_reasoning_chars": (
            assistant_chars / assistant_messages if assistant_messages else 0.0
        ),
        "exact_unaugmented_holdout_prompt_rows": sum(overlap.values()),
        "exact_unaugmented_holdout_prompt_matches": [
            {"task_id": task_id, "test_index": test_index, "rows": count}
            for (task_id, test_index), count in sorted(overlap.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    challenges = json.loads(args.challenges.read_text())
    holdout_signatures = {
        task_query_signature(task, test_index): (task_id, test_index)
        for task_id, task in challenges.items()
        for test_index in range(len(task.get("test", [])))
    }
    reports = [
        {"config": path.parent.name, **audit_file(path, holdout_signatures)}
        for path in sorted((args.dataset_root / "data").glob("*/data.jsonl"))
    ]
    report = {
        "scope": {
            "dataset_root": str(args.dataset_root),
            "dataset_readme_sha256": _sha256(args.dataset_root / "README.md"),
            "challenge_path": str(args.challenges),
            "challenge_sha256": _sha256(args.challenges),
            "holdout_tasks": len(challenges),
            "holdout_queries": len(holdout_signatures),
        },
        "configs": reports,
        "totals": {
            "files": len(reports),
            "bytes": sum(item["bytes"] for item in reports),
            "rows": sum(item["rows"] for item in reports),
            "exact_unaugmented_holdout_prompt_rows": sum(
                item["exact_unaugmented_holdout_prompt_rows"] for item in reports
            ),
        },
        "interpretation_boundary": (
            "The overlap check detects exact, unaugmented prompt grid sequences for the fixed "
            "holdout queries. It does not prove absence of semantic, transformed, generated, or "
            "description-level leakage. Dataset-card filtering claims are provenance claims and "
            "are not independently established by this structural audit."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **report["totals"]}, indent=2))


if __name__ == "__main__":
    main()
