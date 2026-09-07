#!/usr/bin/env python3
"""Freeze a prompt-token rank slice of ARC-2 tasks for a marginal-yield run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--ranking-analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank-start", type=int, default=31)
    parser.add_argument("--rank-end", type=int, default=60)
    parser.add_argument("--stage-timeout", type=int, default=1200)
    parser.add_argument("--deadline-seconds", type=int, default=8400)
    parser.add_argument("--no-write-rescue-seconds", type=int, default=600)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    challenges = load(args.challenges)
    analysis = load(args.ranking_analysis)
    ranked = analysis["tasks"]
    if len(challenges) != 120 or len(ranked) != 120:
        raise ValueError("expected exact 120-task challenge and ranking")
    if not (1 <= args.rank_start <= args.rank_end <= len(ranked)):
        raise ValueError("rank bounds must be an inclusive one-based slice of ranking")
    if min(
        args.stage_timeout,
        args.deadline_seconds,
        args.no_write_rescue_seconds,
    ) <= 0:
        raise ValueError("timeouts and deadline must be positive")
    selected = ranked[args.rank_start - 1 : args.rank_end]
    task_ids = [row["task_id"] for row in selected]
    expected_count = args.rank_end - args.rank_start + 1
    if len(task_ids) != expected_count or len(set(task_ids)) != expected_count:
        raise ValueError("rank panel must contain the requested number of distinct tasks")
    if any(task_id not in challenges for task_id in task_ids):
        raise ValueError("ranked task missing from challenges")

    baseline = {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in challenges[task_id]["test"]
        ]
        for task_id in task_ids
    }
    manifest = {
        "format_version": 1,
        "protocol": (
            f"qwen38-opencode-prompt-ranks{args.rank_start}-{args.rank_end}-v1"
        ),
        "status": "frozen_label_free",
        "source": {"path": str(args.challenges), "sha256": sha256(args.challenges)},
        "ranking_analysis": {
            "path": str(args.ranking_analysis),
            "sha256": sha256(args.ranking_analysis),
        },
        "selection": (
            "exact served-tokenizer task-dependent OpenCode prompt ranks "
            f"{args.rank_start}-{args.rank_end}, "
            "ties by task ID"
        ),
        "selection_used_solution_labels": False,
        "rank_start_one_based": args.rank_start,
        "rank_end_one_based": args.rank_end,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(challenges[task_id]["test"]) for task_id in task_ids),
        "mean_task_dependent_prompt_tokens": sum(
            row["task_dependent_prompt_tokens"] for row in selected
        )
        / len(selected),
        "test_query_distribution": {
            str(count): sum(row["test_queries"] == count for row in selected)
            for count in sorted({row["test_queries"] for row in selected})
        },
        "generation": {
            "model": "qwen38-nvfp4",
            "context_size": 65536,
            "output_limit": 32768,
            "reasoning": "xhigh",
            "concurrency": 8,
            "stage_timeout_seconds": args.stage_timeout,
            "deadline_seconds": args.deadline_seconds,
            "max_unmodified_solver_steps": 6,
            "no_write_rescue_seconds": args.no_write_rescue_seconds,
            "no_write_rescue_steps": 8,
            "job_order": "visible-sjf",
            "prompt_only_test_inputs": True,
            "sandbox_network_mode": "isolated",
        },
        "purpose": (
            "Measure marginal official points, exact solves, wall time, and solves/hour "
            "after the already-completed shortest30 pass; not an unbiased score estimate."
        ),
    }
    args.output_dir.mkdir(parents=True)
    write(args.output_dir / "panel.json", manifest)
    write(args.output_dir / "empty_baseline.json", baseline)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
