#!/usr/bin/env python3
"""Audit frozen final-panel routing against the already sealed control score."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "eval_out/qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1/screen/SUMMARY.json"
DISPATCH = ROOT / "docs/experiments/qwen27_outpututility_final30_treatment_dispatch_20260919.json"
CONTROL = ROOT / "eval_out/opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2/HOST_SCORE.json"
OUTPUT = ROOT / "docs/experiments/qwen27_outpututility_finalcontrol_postfreeze_audit_20260919.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    screen = json.loads(SCREEN.read_text())
    dispatch = json.loads(DISPATCH.read_text())
    control = json.loads(CONTROL.read_text())
    selected = list(dispatch["first_wave"])
    selected_set = set(selected)
    scores = {row["task_id"]: row for row in control["task_rows"]}
    ranked = sorted(
        screen["tasks"],
        key=lambda row: (
            -(float(row["yes_fraction"]) * int(scores[row["task_id"]]["query_count"])),
            -float(row["yes_fraction"]),
            row["task_id"],
        ),
    )
    rows = []
    for rank, vote in enumerate(ranked, 1):
        score = scores[vote["task_id"]]
        rows.append({
            "task_id": vote["task_id"],
            "utility_rank": rank,
            "yes_fraction": vote["yes_fraction"],
            "query_count": score["query_count"],
            "screen_utility": vote["yes_fraction"] * score["query_count"],
            "selected_first_wave": vote["task_id"] in selected_set,
            "control_complete": score["complete"],
            "control_top2_hits": score["top2_hits"],
        })
    hit_rows = [row for row in rows if row["control_top2_hits"]]
    selected_rows = [row for row in rows if row["selected_first_wave"]]
    payload = {
        "schema": "qwen27-outpututility-finalcontrol-postfreeze-audit-v1",
        "status": "complete_postfreeze_diagnostic",
        "generated_unix": time.time(),
        "order_frozen_unix": dispatch["dispatched_unix"],
        "query_labels_deployed": False,
        "causal_limit": (
            "Control labels were opened only for this host-side analysis after the treatment "
            "order and bundle were frozen and dispatched. They did not affect routing."
        ),
        "input_sha256": {
            "screen_summary": sha(SCREEN),
            "treatment_dispatch": sha(DISPATCH),
            "control_host_score": sha(CONTROL),
        },
        "selected_task_count": len(selected_rows),
        "selected_query_opportunities": sum(row["query_count"] for row in selected_rows),
        "control_top2_hits_total": int(control["top2_hits"]),
        "control_top2_hits_captured_by_selected_tasks": sum(
            row["control_top2_hits"] for row in selected_rows
        ),
        "control_hit_tasks": hit_rows,
        "all_control_hit_tasks_selected": all(row["selected_first_wave"] for row in hit_rows),
        "tasks_ranked": rows,
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps({
        "selected_query_opportunities": payload["selected_query_opportunities"],
        "control_top2_hits_total": payload["control_top2_hits_total"],
        "control_top2_hits_captured_by_selected_tasks": payload[
            "control_top2_hits_captured_by_selected_tasks"
        ],
        "all_control_hit_tasks_selected": payload["all_control_hit_tasks_selected"],
        "control_hit_tasks": hit_rows,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
