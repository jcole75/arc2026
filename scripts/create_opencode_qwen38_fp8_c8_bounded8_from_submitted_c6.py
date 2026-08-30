#!/usr/bin/env python3
"""Derive the bounded c8 gate from the exact submitted c6 Kaggle source.

This intentionally does not rebuild from the moving notebook generator.  It
pins the semantic source of submitted kernel version 1 and changes only the
visible panel, task concurrency, vLLM slot count, and explanatory intro text.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SUBMITTED_C6_NOTEBOOK = (
    ROOT
    / "notebooks"
    / "arc2026-opencode-qwen38-fp8-tp2x2-65k-c6-fp8kv-production-kaggle.ipynb"
)
OUTPUT_NOTEBOOK = (
    ROOT
    / "notebooks"
    / "arc2026-opencode-qwen38-fp8-tp2x2-65k-c8-bounded8-fp8kv-production-kaggle.ipynb"
)
SUBMITTED_C6_SEMANTIC_SHA256 = (
    "b2394f5e4701db86d161c46efcc5b6b3e9e4010f4f200c644c50afd45576d2bf"
)


def _text(value: Any) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def _lines(value: str) -> list[str]:
    return value.splitlines(keepends=True)


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(
            f"expected exactly one submitted-source fragment, found {source.count(old)}: {old}"
        )
    return source.replace(old, new, 1)


def semantic_sha256(notebook: dict[str, Any]) -> str:
    normalized = json.loads(json.dumps(notebook))
    for cell in normalized.get("cells", []):
        cell["source"] = _text(cell.get("source", ""))
    payload = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _bounded_eval_block(settings: str, limit: int) -> str:
    if limit <= 0:
        raise ValueError("visible task limit must be positive")
    match = re.search(
        r"EVAL_ONLY_KEYS = (\[.*?\])\n\nCOMPETITION_DIR",
        settings,
        re.DOTALL,
    )
    if match is None:
        raise RuntimeError("submitted c6 visible task panel is missing")
    task_ids = ast.literal_eval(match.group(1))
    if limit > len(task_ids):
        raise ValueError(f"visible task limit {limit} exceeds submitted panel size {len(task_ids)}")
    rendered = ",\n    ".join(json.dumps(task_id) for task_id in task_ids[:limit])
    return f"EVAL_ONLY_KEYS = [\n    {rendered},\n]\n\nCOMPETITION_DIR"


def build_challenger(
    submitted: dict[str, Any],
    *,
    visible_task_limit: int = 8,
) -> dict[str, Any]:
    actual_sha = semantic_sha256(submitted)
    if actual_sha != SUBMITTED_C6_SEMANTIC_SHA256:
        raise RuntimeError(
            "c6 base is not the exact submitted version-1 source: "
            f"{actual_sha} != {SUBMITTED_C6_SEMANTIC_SHA256}"
        )
    notebook = json.loads(json.dumps(submitted))
    if len(notebook.get("cells", [])) != 5:
        raise RuntimeError("submitted c6 notebook must contain exactly five cells")

    intro = _text(notebook["cells"][0]["source"])
    intro = _replace_once(
        intro,
        "up to three admitted sequences; six task workers fill the six measured KV-cache slots",
        "up to four admitted sequences; eight task workers fill the eight measured KV-cache slots",
    )
    notebook["cells"][0]["source"] = _lines(intro)

    settings = _text(notebook["cells"][1]["source"])
    full_panel = re.search(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        settings,
        re.DOTALL,
    )
    if full_panel is None:
        raise RuntimeError("submitted c6 visible task panel is missing")
    settings = _replace_once(
        settings,
        full_panel.group(0),
        _bounded_eval_block(settings, visible_task_limit),
    )
    settings = _replace_once(
        settings,
        "ENSEMBLE_OPENCODE_CONCURRENCY = 6",
        "ENSEMBLE_OPENCODE_CONCURRENCY = 8",
    )
    notebook["cells"][1]["source"] = _lines(settings)

    runtime = _text(notebook["cells"][4]["source"])
    runtime = _replace_once(
        runtime,
        '"--max-num-seqs", "3",',
        '"--max-num-seqs", "4",',
    )
    notebook["cells"][4]["source"] = _lines(runtime)

    whole = "\n".join(_text(cell.get("source", "")) for cell in notebook["cells"])
    required = (
        "ENSEMBLE_OPENCODE_CONCURRENCY = 8",
        "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768",
        "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288",
        'ENSEMBLE_OPENCODE_VARIANT = "medium"',
        "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = True",
        '"--max-model-len", "65536"',
        '"--max-num-seqs", "4"',
        '"--max-num-batched-tokens", "8192"',
        '"--kv-cache-dtype", "fp8_e4m3"',
    )
    missing = [fragment for fragment in required if fragment not in whole]
    if missing:
        raise RuntimeError(f"challenger contract is incomplete: {missing}")
    if '"--enable-prefix-caching"' in whole or '"--speculative-config"' in whole:
        raise RuntimeError("challenger unexpectedly enables prefix caching or MTP")
    return notebook


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=SUBMITTED_C6_NOTEBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT_NOTEBOOK)
    parser.add_argument("--visible-task-limit", type=int, default=8)
    args = parser.parse_args()

    submitted = json.loads(args.base.read_text(encoding="utf-8"))
    notebook = build_challenger(
        submitted,
        visible_task_limit=args.visible_task_limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
