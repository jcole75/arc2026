#!/usr/bin/env python3
"""Seal the fresh YES/NO admission pair after both local observers finish."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
TREATMENT = "opencode_rlm27_quickconclusion_yesno8_admission_n30_c15_1200_seed32_20260919_v1"
CONTROL = "opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1"
SCREEN = "qwen27_selfassess_yesno8_fresh30_seed33_20260919_v1"
OUTPUT = ROOT / "docs/experiments/qwen27_yesno8_admission_pair_result_20260919.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_points(score: dict) -> float:
    return sum(
        float(row.get("top2_hits") or 0) / int(row["query_count"])
        for row in score.get("task_rows") or []
        if isinstance(row.get("query_count"), int) and row["query_count"] > 0
    )


def arm(run_id: str) -> dict:
    root = ROOT / "eval_out" / run_id
    score_path = root / "HOST_SCORE.json"
    budget_path = root / "BUDGET_RESULT.json"
    score = read(score_path)
    budget = read(budget_path)
    seconds = float(budget["actual_elapsed_seconds"])
    hits = int(score["top2_hits"])
    return {
        "run_id": run_id,
        "top2_hits": hits,
        "query_count": int(score["query_count"]),
        "complete_tasks": int(score["complete_tasks"]),
        "official_top2_points": official_points(score),
        "startup_through_cleanup_seconds": seconds,
        "top2_outputs_per_hour": hits * 3600 / seconds,
        "host_score_sha256": sha(score_path),
        "budget_result_sha256": sha(budget_path),
    }


def main() -> int:
    while True:
        roots = [ROOT / "eval_out" / run_id for run_id in (TREATMENT, CONTROL)]
        if all((root / "OBSERVER_TERMINAL.json").exists() for root in roots):
            break
        time.sleep(15)
    treatment = arm(TREATMENT)
    control = arm(CONTROL)
    screen_root = ROOT / "eval_out" / SCREEN
    screen_summary = read(screen_root / "screen/SUMMARY.json")
    observed_screen_seconds = (
        float((screen_root / "CLEANUP_UNIX").read_text())
        - float((screen_root / "STARTED_UNIX").read_text())
    )
    generation_screen_seconds = float(screen_summary["wall_seconds"])
    observed_composite_seconds = observed_screen_seconds + treatment["startup_through_cleanup_seconds"]
    optimized_composite_seconds = generation_screen_seconds + treatment["startup_through_cleanup_seconds"]
    treatment["observed_composite_seconds_with_screen"] = observed_composite_seconds
    treatment["observed_composite_outputs_per_hour"] = (
        treatment["top2_hits"] * 3600 / observed_composite_seconds
    )
    treatment["integrated_server_projection_seconds"] = optimized_composite_seconds
    treatment["integrated_server_projection_outputs_per_hour"] = (
        treatment["top2_hits"] * 3600 / optimized_composite_seconds
    )
    promote = (
        treatment["observed_composite_outputs_per_hour"] > control["top2_outputs_per_hour"]
        and treatment["official_top2_points"] >= control["official_top2_points"]
    )
    payload = {
        "schema": "qwen27-yesno8-admission-pair-result-v1",
        "status": "complete",
        "panel": "third task-disjoint public-evaluation 30-task/43-output panel",
        "screen": {
            "run_id": SCREEN,
            "startup_through_cleanup_seconds": observed_screen_seconds,
            "generation_seconds": generation_screen_seconds,
            "request_count": int(screen_summary["request_count"]),
            "valid_votes": int(screen_summary["valid_votes"]),
            "prompt_tokens": int(screen_summary["prompt_tokens"]),
            "completion_tokens": int(screen_summary["completion_tokens"]),
            "summary_sha256": sha(screen_root / "screen/SUMMARY.json"),
        },
        "treatment": treatment,
        "control": control,
        "decision": (
            "promote_yesno8_admission_for_replication" if promote
            else "do_not_promote_yesno8_admission"
        ),
        "promotion_gate": (
            "Observed composite treatment outputs/hour must exceed control and official points "
            "must not decrease. Integrated-server projection is diagnostic only."
        ),
        "query_labels_deployed": False,
        "finished_unix": time.time(),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
