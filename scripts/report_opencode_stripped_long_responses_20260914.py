#!/usr/bin/env python3
"""Offline census of long HTTP responses in the sealed stripped-prompt run.

This is retrospective research only. Host scores must never enter a solver,
prospective scheduler, or model-facing prompt.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = "opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1"
METRICS = ROOT / "docs/experiments/opencode_stripped_http_tool_calls_20260914.json"
SCORE = ROOT / "eval_out" / RUN / "HOST_SCORE.json"
OUT = ROOT / "docs/experiments/opencode_stripped_long_responses_20260914.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    metrics = json.loads(METRICS.read_text())
    score = json.loads(SCORE.read_text())
    assert metrics["run_id"] == score["run_id"] == RUN
    assert len(metrics["response_metrics"]) == metrics["request_directories"] == 1612
    assert score["task_count"] == len(score["task_rows"]) == 30
    assert score["query_count"] == 43 and score["top2_hits"] == 8
    assert score["labels_used_only_in_local_host_scorer"] is True
    rows = {row["task_id"]: row for row in score["task_rows"]}
    assert len(rows) == 30
    grouped: dict[str, list[dict]] = defaultdict(list)
    for response in metrics["response_metrics"]:
        if response["task_id"] is not None:
            grouped[response["task_id"]].append(response)

    task_census = []
    for task_id, row in sorted(rows.items()):
        responses = grouped[task_id]
        lengths = [r for r in responses if r["finish_reason"] == "length"]
        task_census.append(
            {
                "task_id": task_id,
                "request_count": len(responses),
                "complete": row["complete"],
                "top2_hits": row["top2_hits"] if row["complete"] else None,
                "query_count": row["query_count"],
                "length_response_count": len(lengths),
                "length_response_duration_seconds_sum": round(
                    sum(r["duration_seconds"] or 0 for r in lengths), 3
                ),
                "length_response_sequences": [r["sequence"] for r in lengths],
                "length_response_reasoning_characters_sum": sum(
                    r["reasoning_characters"] for r in lengths
                ),
            }
        )

    all_responses = metrics["response_metrics"]
    lengths = [r for r in all_responses if r["finish_reason"] == "length"]
    complete_lengths = [r for r in lengths if r["duration_seconds"] is not None]
    no_terminal = [r for r in all_responses if r["finish_reason"] is None]
    with_length = [r for r in task_census if r["length_response_count"]]
    without_length = [r for r in task_census if not r["length_response_count"]]
    result = {
        "schema": "opencode-stripped-long-responses-v1",
        "run_id": RUN,
        "scope": "retrospective host-only audit of sealed HTTP responses; never model-facing",
        "input_sha256": {str(METRICS.relative_to(ROOT)): sha256(METRICS), str(SCORE.relative_to(ROOT)): sha256(SCORE)},
        "request_count": len(all_responses),
        "task_attributed_request_count": sum(len(v) for v in grouped.values()),
        "length_response_count": len(lengths),
        "length_response_duration_seconds_sum": round(
            sum(r["duration_seconds"] for r in complete_lengths), 3
        ),
        "all_response_duration_seconds_sum": round(
            sum(r["duration_seconds"] or 0 for r in all_responses), 3
        ),
        "responses_without_terminal_finish_reason": len(no_terminal),
        "tasks_with_length": len(with_length),
        "tasks_with_length_returned": sum(r["complete"] for r in with_length),
        "tasks_with_length_top2_hits": sum(r["top2_hits"] or 0 for r in with_length),
        "tasks_without_length": len(without_length),
        "tasks_without_length_returned": sum(r["complete"] for r in without_length),
        "tasks_without_length_top2_hits": sum(r["top2_hits"] or 0 for r in without_length),
        "task_rows": task_census,
        "caveats": [
            "Request durations overlap under concurrency; sums are not run wall time or recoverable time.",
            "Length means the HTTP response ended at its configured output limit, not that its reasoning was useless.",
            "Incomplete responses and four task-unassigned requests limit task-level classification.",
            "Completed-task scores are retrospective host labels; no causal cutoff effect follows from these groups.",
            "No-start and censored tasks remain in the 30-task denominator and are not proven unsolvable.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in (
        "request_count", "length_response_count", "length_response_duration_seconds_sum",
        "tasks_with_length", "tasks_with_length_returned", "tasks_with_length_top2_hits",
        "tasks_without_length", "tasks_without_length_returned", "tasks_without_length_top2_hits",
    )}, indent=2))


if __name__ == "__main__":
    main()
