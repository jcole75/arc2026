#!/usr/bin/env python3
"""Analyze label-free OpenCode turn and mutation efficiency from a sealed journal."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def verify_manifest(root: Path) -> None:
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError("journal SHA256SUMS is missing")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"journal checksum mismatch: {relative}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def turn_order(row: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(row["stage_index"]),
        int(row["timestamp_ms"]),
        int(row["event_index"]),
    )


def category(row: dict[str, Any]) -> str:
    if not row["completed_actions"]:
        return "no_action"
    if row["solver_mutations"]:
        return "mutation"
    return "action_without_mutation"


def task_summary(task_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=turn_order)
    first_mutation = next(
        (index for index, row in enumerate(ordered) if row["solver_mutations"]), None
    )
    first_pass = next(
        (
            index
            for index, row in enumerate(ordered)
            if row.get("state_after")
            and row["state_after"]["verifier"].get("passed") is True
        ),
        None,
    )
    pre_mutation_end = first_mutation if first_mutation is not None else len(ordered)
    return {
        "task_id": task_id,
        "turns": len(ordered),
        "first_mutation_turn": first_mutation + 1 if first_mutation is not None else None,
        "first_training_pass_turn": first_pass + 1 if first_pass is not None else None,
        "ever_mutated": first_mutation is not None,
        "ever_training_passed": first_pass is not None,
        "input_tokens": sum(row["tokens"]["input_tokens"] for row in ordered),
        "output_tokens": sum(row["tokens"]["output_tokens"] for row in ordered),
        "output_tokens_before_first_mutation": sum(
            row["tokens"]["output_tokens"] for row in ordered[:pre_mutation_end]
        ),
        "output_tokens_after_first_training_pass": (
            sum(row["tokens"]["output_tokens"] for row in ordered[first_pass + 1 :])
            if first_pass is not None
            else None
        ),
        "turns_without_actions": sum(not row["completed_actions"] for row in ordered),
        "mutation_turns": sum(bool(row["solver_mutations"]) for row in ordered),
    }


def threshold_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    maximum = max(int(row["turns"]) for row in tasks)
    passing = [row for row in tasks if row["ever_training_passed"]]
    mutated = [row for row in tasks if row["ever_mutated"]]
    result = []
    for threshold in range(1, maximum + 1):
        mutations_by_threshold = sum(
            int(row["first_mutation_turn"]) <= threshold for row in mutated
        )
        passes_preserved = sum(
            int(row["first_mutation_turn"]) <= threshold for row in passing
        )
        result.append(
            {
                "turn_threshold": threshold,
                "tasks_mutated_by_threshold": mutations_by_threshold,
                "eventually_mutated_tasks": len(mutated),
                "mutation_recall": mutations_by_threshold / max(1, len(mutated)),
                "training_pass_tasks_with_mutation_by_threshold": passes_preserved,
                "eventual_training_pass_tasks": len(passing),
                "training_pass_recall": passes_preserved / max(1, len(passing)),
            }
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output exists: {args.output}")
    verify_manifest(args.journal_root)
    summary = load(args.journal_root / "summary.json")
    if summary.get("status") != "PASS":
        raise SystemExit("journal status is not PASS")
    turns = read_jsonl(args.journal_root / "turns.jsonl")
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"turns": 0, "input_tokens": 0, "output_tokens": 0}
    )
    for row in turns:
        by_task[str(row["task_id"])].append(row)
        bucket = by_category[category(row)]
        bucket["turns"] += 1
        bucket["input_tokens"] += int(row["tokens"]["input_tokens"])
        bucket["output_tokens"] += int(row["tokens"]["output_tokens"])
    tasks = [task_summary(task_id, rows) for task_id, rows in sorted(by_task.items())]
    total_output = sum(row["output_tokens"] for row in tasks)
    total_input = sum(row["input_tokens"] for row in tasks)
    for bucket in by_category.values():
        bucket["output_token_fraction"] = bucket["output_tokens"] / total_output
        bucket["input_token_fraction"] = bucket["input_tokens"] / total_input
    never_write = [row for row in tasks if not row["ever_mutated"]]
    mutated = [row for row in tasks if row["ever_mutated"]]
    passed = [row for row in tasks if row["ever_training_passed"]]
    pre_mutation_tokens = sum(
        row["output_tokens_before_first_mutation"] for row in tasks
    )
    post_pass_tokens = sum(
        int(row["output_tokens_after_first_training_pass"] or 0) for row in passed
    )
    result = {
        "format_version": 1,
        "status": "PASS",
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_used": False,
            "metrics": "tool events, token accounting, and training-only verifier states",
            "policy_feedback": "none; offline analysis",
        },
        "inputs": {
            "journal_root": str(args.journal_root),
            "journal_sha256sums_sha256": sha256_file(
                args.journal_root / "SHA256SUMS"
            ),
            "journal_summary_sha256": sha256_file(args.journal_root / "summary.json"),
            "turns_sha256": sha256_file(args.journal_root / "turns.jsonl"),
            "analyzer_sha256": sha256_file(Path(__file__).resolve()),
        },
        "summary": {
            "tasks": len(tasks),
            "model_turns": len(turns),
            "input_tokens": total_input,
            "output_tokens": total_output,
            "tasks_ever_mutated": len(mutated),
            "tasks_never_mutated": len(never_write),
            "tasks_ever_training_passed": len(passed),
            "output_tokens_before_first_mutation_or_on_never_write_tasks": pre_mutation_tokens,
            "pre_mutation_output_token_fraction": pre_mutation_tokens / total_output,
            "never_write_output_tokens": sum(row["output_tokens"] for row in never_write),
            "never_write_output_token_fraction": sum(
                row["output_tokens"] for row in never_write
            )
            / total_output,
            "output_tokens_after_first_training_pass": post_pass_tokens,
            "post_pass_output_token_fraction": post_pass_tokens / total_output,
            "median_first_mutation_turn_among_mutated": statistics.median(
                int(row["first_mutation_turn"]) for row in mutated
            ),
        },
        "turn_categories": dict(sorted(by_category.items())),
        "mutation_thresholds": threshold_rows(tasks),
        "tasks": tasks,
        "decision": {
            "finding": "Use the measured category and pre-mutation token fractions above; this analysis does not establish a causal speedup.",
            "do_not_do": (
                "Do not infer that reasoning before the first mutation is disposable. "
                f"{sum(int(row['first_mutation_turn']) > 6 for row in passed)} of "
                f"{len(passed)} eventual training-pass tasks first mutated after turn six. "
                "A turn threshold alone does not identify the rescue stage."
            ),
            "next_gate": (
                "Freeze a disjoint panel by task-ID hash before any scoring. Compare "
                "candidate policies with the same total budget; assess query quality "
                "host-side after predictions freeze."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
