#!/usr/bin/env python3
"""Freeze shortest OpenCode panels using the served model's exact tokenizer."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any
from urllib import request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modules.opencode_arc_runner import build_task_user_prompt  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def token_count(endpoint: str, model: str, prompt: str) -> int:
    payload = json.dumps({"model": model, "prompt": prompt}).encode()
    query = request.Request(
        endpoint.rstrip("/") + "/tokenize",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(query, timeout=30) as response:
        parsed = json.load(response)
    count = parsed.get("count")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("tokenizer endpoint returned an invalid count")
    return count


def rank(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average = (cursor + 1 + end) / 2
        for index, _ in indexed[cursor:end]:
            result[index] = average
        cursor = end
    return result


def correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_rank = rank(left)
    right_rank = rank(right)
    left_mean = statistics.mean(left_rank)
    right_mean = statistics.mean(right_rank)
    numerator = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_rank, right_rank, strict=True)
    )
    denominator = math.sqrt(
        sum((value - left_mean) ** 2 for value in left_rank)
        * sum((value - right_mean) ** 2 for value in right_rank)
    )
    return None if denominator == 0 else numerator / denominator


def distribution(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p25_nearest_rank": ordered[len(ordered) // 4],
        "p75_nearest_rank": ordered[(3 * len(ordered)) // 4],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--tokenizer-endpoint", required=True)
    parser.add_argument("--model", default="qwen38-nvfp4")
    parser.add_argument("--historical-records", type=Path)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-baseline", type=Path, required=True)
    parser.add_argument("--output-analysis", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    challenges = load(args.challenges)
    if not isinstance(challenges, dict) or len(challenges) != 120:
        raise SystemExit("expected the exact full 120-task evaluation challenge")

    rows: list[dict[str, Any]] = []
    for task_id, task in challenges.items():
        prompt = build_task_user_prompt(task)
        rows.append(
            {
                "task_id": task_id,
                "task_dependent_prompt_tokens": token_count(
                    args.tokenizer_endpoint, args.model, prompt
                ),
                "task_dependent_prompt_chars": len(prompt),
                "train_pairs": len(task["train"]),
                "test_queries": len(task["test"]),
            }
        )
    rows.sort(key=lambda row: (row["task_dependent_prompt_tokens"], row["task_id"]))
    overall = rows[:30]
    single = [row for row in rows if row["test_queries"] == 1][:30]
    if len(single) != 30:
        raise SystemExit("fewer than 30 single-query tasks")
    overall_ids = [row["task_id"] for row in overall]
    single_ids = [row["task_id"] for row in single]

    historical: dict[str, Any] | None = None
    if args.historical_records:
        records = load(args.historical_records)
        task_seconds: dict[str, float] = {}
        for row in records.get("records") or []:
            task_seconds.setdefault(str(row["task_id"]), float(row["seconds"]))
        matched = [row for row in rows if row["task_id"] in task_seconds]
        if len(matched) != 30:
            raise SystemExit("historical reference did not match exactly 30 full120 tasks")
        singles = [task_seconds[row["task_id"]] for row in matched if row["test_queries"] == 1]
        multis = [task_seconds[row["task_id"]] for row in matched if row["test_queries"] > 1]
        historical = {
            "source": str(args.historical_records),
            "source_sha256": sha256(args.historical_records),
            "task_count": len(matched),
            "single_query_seconds": distribution(singles),
            "multi_query_seconds": distribution(multis),
            "single_vs_multi_mean_ratio": statistics.mean(singles) / statistics.mean(multis),
            "single_vs_multi_median_ratio": statistics.median(singles) / statistics.median(multis),
            "spearman_prompt_tokens_vs_seconds": correlation(
                [float(row["task_dependent_prompt_tokens"]) for row in matched],
                [task_seconds[row["task_id"]] for row in matched],
            ),
            "spearman_test_queries_vs_seconds": correlation(
                [float(row["test_queries"]) for row in matched],
                [task_seconds[row["task_id"]] for row in matched],
            ),
        }

    source = {
        "path": str(args.challenges),
        "sha256": sha256(args.challenges),
        "task_count": 120,
    }
    manifest = {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v2",
        "source": source,
        "dev_task_ids": overall_ids,
        "confirm_task_ids": single_ids,
        "task_count": 30,
        "query_count": sum(len(challenges[task_id]["test"]) for task_id in overall_ids),
        "selection": "30 lowest exact served-tokenizer counts of task-dependent OpenCode prompt",
        "selection_contract": (
            "Label-free deterministic task-dependent prompt-token ordering; ties by task ID. "
            "dev=shortest overall; confirm=shortest single-query."
        ),
        "selection_used_solution_labels": False,
        "selection_used_solution_labels_for_live_generation": False,
        "unbiased_holdout_estimate": False,
        "panel_aliases": {
            "dev": "shortest30_overall",
            "confirm": "shortest30_single_query",
        },
    }
    union = sorted(set(overall_ids) | set(single_ids))
    baseline = {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in challenges[task_id]["test"]
        ]
        for task_id in union
    }
    analysis = {
        "format_version": 1,
        "status": "prepared_label_free",
        "model": args.model,
        "tokenizer_endpoint_used": args.tokenizer_endpoint,
        "source": source,
        "selection_metric": "exact served tokenizer count of build_task_user_prompt(task)",
        "constant_opencode_instruction_prefix_excluded": True,
        "full120": {
            "single_query_tasks": sum(row["test_queries"] == 1 for row in rows),
            "multi_query_tasks": sum(row["test_queries"] > 1 for row in rows),
        },
        "shortest30_overall": {
            "task_ids": overall_ids,
            "token_distribution": distribution(
                [float(row["task_dependent_prompt_tokens"]) for row in overall]
            ),
            "character_distribution": distribution(
                [float(row["task_dependent_prompt_chars"]) for row in overall]
            ),
            "test_query_distribution": dict(Counter(row["test_queries"] for row in overall)),
            "query_count": sum(row["test_queries"] for row in overall),
        },
        "shortest30_single_query": {
            "task_ids": single_ids,
            "token_distribution": distribution(
                [float(row["task_dependent_prompt_tokens"]) for row in single]
            ),
            "character_distribution": distribution(
                [float(row["task_dependent_prompt_chars"]) for row in single]
            ),
            "query_count": 30,
        },
        "panel_overlap_tasks": len(set(overall_ids) & set(single_ids)),
        "panel_union_tasks": len(union),
        "historical_full30_reference": historical,
        "tasks": rows,
    }
    write(args.output_manifest, manifest)
    write(args.output_baseline, baseline)
    write(args.output_analysis, analysis)
    print(
        json.dumps(
            {
                "overlap": analysis["panel_overlap_tasks"],
                "overall_queries": analysis["shortest30_overall"]["query_count"],
                "single_queries": 30,
                "union": analysis["panel_union_tasks"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
