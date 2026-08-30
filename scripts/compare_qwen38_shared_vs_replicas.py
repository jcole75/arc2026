#!/usr/bin/env python3
"""Compare terminal score and llama.cpp telemetry for shared and replica arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


COUNTERS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
    "llamacpp:prompt_seconds_total",
    "llamacpp:tokens_predicted_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:spec_decode_num_draft_tokens_total",
    "llamacpp:spec_decode_num_accepted_tokens_total",
)


def parse_metrics(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2 or "{" in fields[0]:
            continue
        try:
            result[fields[0]] = float(fields[1])
        except ValueError:
            continue
    return result


def aggregate_metrics(paths: list[Path]) -> dict[str, float]:
    totals = {name: 0.0 for name in COUNTERS}
    for path in paths:
        parsed = parse_metrics(path.read_text())
        for name in COUNTERS:
            totals[name] += parsed.get(name, 0.0)
    return totals


def summarize(
    score: dict[str, Any], metric_paths: list[Path], process_count: int
) -> dict[str, Any]:
    totals = aggregate_metrics(metric_paths)
    wall = float(score.get("orchestrator_wall_seconds") or 0.0)
    predicted = totals["llamacpp:tokens_predicted_total"]
    prompt = totals["llamacpp:prompt_tokens_total"]
    cached = totals["llamacpp:prompt_tokens_cached_total"]
    drafted = totals["llamacpp:spec_decode_num_draft_tokens_total"]
    accepted = totals["llamacpp:spec_decode_num_accepted_tokens_total"]
    official = float(score["official_top2_points"])
    strict = float(score["strict_top2_points"])
    return {
        "process_count": process_count,
        "task_count": int(score["task_count"]),
        "query_count": int(score["query_count"]),
        "official_top2_points": official,
        "strict_top2_points": strict,
        "fully_solved_tasks_top2": int(score["fully_solved_tasks_top2"]),
        "wall_seconds": wall,
        "official_points_per_hour": official * 3600.0 / wall if wall else None,
        "predicted_tokens": predicted,
        "prompt_tokens_uncached": prompt,
        "prompt_tokens_cached": cached,
        "predicted_tokens_per_wall_second": predicted / wall if wall else None,
        "prompt_tokens_per_wall_second": (prompt + cached) / wall if wall else None,
        "speculative_draft_tokens": drafted,
        "speculative_accepted_tokens": accepted,
        "speculative_acceptance": accepted / drafted if drafted else None,
    }


def compare(
    shared_score: dict[str, Any],
    shared_metrics: list[Path],
    replica_score: dict[str, Any],
    replica_metrics: list[Path],
) -> dict[str, Any]:
    shared = summarize(shared_score, shared_metrics, 1)
    replicas = summarize(replica_score, replica_metrics, len(replica_metrics))
    shared_rate = shared["predicted_tokens_per_wall_second"]
    replica_rate = replicas["predicted_tokens_per_wall_second"]
    return {
        "format_version": 1,
        "protocol": "qwen38-q4-q8kv-65k-shared-c4-vs-four-replica-c4-v1",
        "shared_c4": shared,
        "four_replicas_c4": replicas,
        "replica_over_shared_predicted_token_rate": (
            replica_rate / shared_rate if shared_rate and replica_rate else None
        ),
        "replica_minus_shared_official_points": (
            replicas["official_top2_points"] - shared["official_top2_points"]
        ),
        "replica_minus_shared_strict_points": (
            replicas["strict_top2_points"] - shared["strict_top2_points"]
        ),
        "interpretation": {
            "shared_c4_is_not_single_l4_feasible": True,
            "four_replicas_map_to_four_l4s": True,
            "score_is_primary": True,
            "token_rate_is_secondary": True,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    a = report["shared_c4"]
    b = report["four_replicas_c4"]
    ratio = report["replica_over_shared_predicted_token_rate"]
    return "\n".join(
        [
            "# Qwen3.8 Q4 65K c4 topology comparison",
            "",
            "| Arm | Official | Strict | Solved tasks | Wall h | Predicted tok/s (wall) | MTP acceptance |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Shared c4 | {a['official_top2_points']:.3f} | {a['strict_top2_points']:.3f} | {a['fully_solved_tasks_top2']} | {a['wall_seconds']/3600:.3f} | {a['predicted_tokens_per_wall_second']:.2f} | {a['speculative_acceptance']:.3f} |",
            f"| Four replicas | {b['official_top2_points']:.3f} | {b['strict_top2_points']:.3f} | {b['fully_solved_tasks_top2']} | {b['wall_seconds']/3600:.3f} | {b['predicted_tokens_per_wall_second']:.2f} | {b['speculative_acceptance']:.3f} |",
            "",
            f"Replica/shared wall-token-rate ratio: {ratio:.3f}." if ratio is not None else "Replica/shared wall-token-rate ratio unavailable.",
            "",
            "The shared arm is a GH200 batching reference and does not fit one L4. The four-replica arm is the direct four-L4 topology. Official task-macro score remains the primary selection metric.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-score", type=Path, required=True)
    parser.add_argument("--shared-metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--replica-score", type=Path, required=True)
    parser.add_argument("--replica-metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.shared_score.read_text()),
        args.shared_metrics,
        json.loads(args.replica_score.read_text()),
        args.replica_metrics,
    )
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.output_md.write_text(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
