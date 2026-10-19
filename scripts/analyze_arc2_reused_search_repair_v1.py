#!/usr/bin/env python3
"""Account for a repair arm that reuses a previously scored search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-root", type=Path, required=True)
    parser.add_argument("--repair-root", type=Path, required=True)
    args = parser.parse_args()
    search_root = args.search_root.resolve()
    repair_root = args.repair_root.resolve()
    challenges = json.loads((search_root / "challenges.json").read_text())
    selection = json.loads((repair_root / "selection.json").read_text())
    search = {
        (row["task_id"], row["sample_index"]): row["normalized"]["verification"]
        for row in rows(search_root / "search/scored_attempts.jsonl")
    }
    repairs = {
        row["task_id"]: row["normalized"]["verification"]
        for row in rows(repair_root / "reasoning_repair/scored_attempts.jsonl")
    }
    details = []
    for selected_row in selection["selections"]:
        task_id = selected_row["task_id"]
        selected = selected_row.get("selected")
        base = search.get((task_id, selected["sample_index"])) if selected else None
        repair = repairs.get(task_id)
        candidates = [base, repair] if base and base.get("demo_exact") else [repair, base]
        candidates = [candidate for candidate in candidates if candidate is not None]
        output_count = len(challenges[task_id]["test"])
        top1 = list(candidates[0]["test_query_exact"]) if candidates else [False] * output_count
        top2 = [
            any(candidate["test_query_exact"][index] for candidate in candidates)
            for index in range(output_count)
        ]
        details.append({
            "task_id": task_id,
            "outputs": output_count,
            "top1_hits": sum(top1),
            "top2_hits": sum(top2),
            "base_training_pass": bool(base and base.get("demo_exact")),
            "repair_training_pass": bool(repair and repair.get("demo_exact")),
            "repair_exact_pairs": sum(repair.get("train_pair_exact") or []) if repair else 0,
        })
    search_summary = json.loads((search_root / "search/summary.json").read_text())
    repair_summary = json.loads((repair_root / "reasoning_repair/summary.json").read_text())
    inherited_seconds = (
        float((search_root / "CLEANUP_CONFIRMED_UNIX").read_text())
        - float((search_root / "STARTED_UNIX").read_text())
    )
    repair_seconds = (
        float((repair_root / "CLEANUP_CONFIRMED_UNIX").read_text())
        - float((repair_root / "STARTED_UNIX").read_text())
    )
    top2_hits = sum(row["top2_hits"] for row in details)
    combined_seconds = inherited_seconds + repair_seconds
    result = {
        "status": "complete",
        "scope": "reused-search diagnostic repair; excluded from fresh-run leaderboard",
        "policy": "training-perfect base first; otherwise repair first and selected base second",
        "task_count": len(challenges),
        "query_count": sum(len(task["test"]) for task in challenges.values()),
        "top1_hits": sum(row["top1_hits"] for row in details),
        "top2_hits": top2_hits,
        "official_top1_points": sum(row["top1_hits"] / row["outputs"] for row in details),
        "official_top2_points": sum(row["top2_hits"] / row["outputs"] for row in details),
        "training_verified_repairs": sum(row["repair_training_pass"] for row in details),
        "repairs_passing_any_exact_pair": sum(row["repair_exact_pairs"] > 0 for row in details),
        "inherited_search_seconds": inherited_seconds,
        "incremental_repair_seconds": repair_seconds,
        "composite_charged_seconds": combined_seconds,
        "composite_top2_outputs_per_hour": top2_hits * 3600 / combined_seconds,
        "search_completion_tokens": search_summary["generation"]["completion_tokens"],
        "repair_completion_tokens": repair_summary["generation"]["completion_tokens"],
        "composite_completion_tokens": (
            search_summary["generation"]["completion_tokens"]
            + repair_summary["generation"]["completion_tokens"]
        ),
        "selection_uses_query_labels": False,
        "details": details,
    }
    (repair_root / "REUSED_SEARCH_POLICY_RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
