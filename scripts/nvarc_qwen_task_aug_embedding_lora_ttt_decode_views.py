#!/usr/bin/env python3
"""Run fixed-view TTT while allowing a larger, decode-only AIRV pool."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
from typing import Any

import nvarc_qwen_task_aug_embedding_lora_ttt as evaluator


TRAINING_STREAM_CONTRACT = (
    "TTT uses only the deterministic prefix of train views; all requested views "
    "are used for decode"
)


def fixed_training_stream(
    pairs: list[dict[str, Any]],
    views: list[dict[str, Any]],
    examples: int,
    train_view_count: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if train_view_count < 1 or train_view_count > len(views):
        raise ValueError("train views must be between one and decode views")
    return evaluator.matched_training_stream(pairs, views[:train_view_count], examples)


def training_stream_sha256(
    stream: list[tuple[dict[str, Any], dict[str, Any]]],
) -> str:
    payload = json.dumps(stream, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pop_option(argv: list[str], name: str) -> str:
    try:
        index = argv.index(name)
    except ValueError as error:
        raise ValueError(f"missing required {name}") from error
    if index + 1 >= len(argv):
        raise ValueError(f"missing value for {name}")
    value = argv[index + 1]
    del argv[index : index + 2]
    return value


def option_value(argv: list[str], name: str) -> str:
    try:
        return argv[argv.index(name) + 1]
    except (ValueError, IndexError) as error:
        raise ValueError(f"missing required {name}") from error


def annotate_receipts(
    run_dir: Path,
    train_view_count: int,
    stream_hashes: list[str],
) -> None:
    marker = run_dir / "COMPLETE"
    marker.unlink(missing_ok=True)
    result_path = run_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    reports = result.get("task_reports", [])
    if len(reports) != len(stream_hashes):
        raise ValueError("training stream receipt count does not match task reports")
    stream_by_task = {}
    for report, stream_hash in zip(reports, stream_hashes, strict=True):
        report["training_stream_sha256"] = stream_hash
        stream_by_task[report["task_id"]] = stream_hash
    views = result.get("views", [])
    annotations = {
        "training_view_count": train_view_count,
        "decode_view_count": len(views),
        "training_views": views[:train_view_count],
        "training_stream_contract": TRAINING_STREAM_CONTRACT,
        "training_stream_sha256_by_task": stream_by_task,
    }
    result.update(annotations)
    evaluator.atomic_json(result_path, result)
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(annotations)
    evaluator.atomic_json(config_path, config)
    marker.touch()


def main() -> int:
    argv = list(sys.argv)
    train_view_count = int(pop_option(argv, "--train-views"))
    run_dir = Path(option_value(argv, "--run-dir")).resolve()
    sys.argv = argv
    original = evaluator.matched_training_stream
    stream_hashes: list[str] = []

    def controlled_stream(
        pairs: list[dict[str, Any]],
        views: list[dict[str, Any]],
        examples: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if train_view_count < 1 or train_view_count > len(views):
            raise ValueError("train views must be between one and decode views")
        stream = original(pairs, views[:train_view_count], examples)
        stream_hashes.append(training_stream_sha256(stream))
        return stream

    evaluator.matched_training_stream = controlled_stream
    status = evaluator.main()
    if status == 0:
        annotate_receipts(run_dir, train_view_count, stream_hashes)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
