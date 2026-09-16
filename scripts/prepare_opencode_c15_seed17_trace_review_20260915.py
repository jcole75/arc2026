#!/usr/bin/env python3
"""Freeze a bounded, result-independent trace-review sample for allocation seed 17."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_selection_20260915.json"
CHALLENGE_MANIFEST = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1_prepared/"
    "bundle/task_order_manifest.json"
)
RANDOM_MANIFEST = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1_prepared/"
    "bundle/task_order_manifest.json"
)
RECORDS = {
    "challenge": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1/text/pilot/records.json",
    "random": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1/text/pilot/records.json",
}
DRAW_SEED = 202609150617
TARGETED = [
    {
        "task_id": "269e22fb",
        "reason": "early in challenge order and late in random order; tests the intended admission-order mechanism",
    },
    {
        "task_id": "f931b4a8",
        "reason": "early enough to return in random and near the challenge tail; tests the reverse admission contrast",
    },
    {
        "task_id": "d35bdbdc",
        "reason": "three-query task; tests whether task-level overhead amortizes across additional official outputs",
    },
    {
        "task_id": "53fb4810",
        "reason": "returned in both arms; tests within-task stochastic divergence under matched payloads",
    },
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    challenge = json.loads(CHALLENGE_MANIFEST.read_text())
    random_order = json.loads(RANDOM_MANIFEST.read_text())
    panel = sorted(challenge["task_ids"])
    assert set(panel) == set(random_order["task_ids"])
    assert len(panel) == 30
    targeted_ids = {row["task_id"] for row in TARGETED}
    draw_pool = [task_id for task_id in panel if task_id not in targeted_ids]
    draw = random.Random(DRAW_SEED).sample(draw_pool, 2)
    receipt = {
        "schema": "opencode-c15-bounded-trace-selection-v1",
        "status": "selection_frozen_before_selected_trace_content_review",
        "created_unix": time.time(),
        "comparison": "allocation seed 20260917 challenge order versus random order",
        "selection_size": 6,
        "targeted_cases": TARGETED,
        "outcome_independent_draw": {
            "algorithm": "Python random.Random(seed).sample(sorted(panel minus targeted), 2)",
            "seed": DRAW_SEED,
            "pool": draw_pool,
            "selected_task_ids": draw,
            "scores_or_query_labels_used": False,
            "trace_content_used": False,
        },
        "selected_task_ids": [row["task_id"] for row in TARGETED] + draw,
        "source": {
            "challenge_manifest": str(CHALLENGE_MANIFEST),
            "challenge_manifest_sha256": sha256(CHALLENGE_MANIFEST),
            "random_manifest": str(RANDOM_MANIFEST),
            "random_manifest_sha256": sha256(RANDOM_MANIFEST),
            "records": {
                arm: {"path": str(path), "sha256": sha256(path)}
                for arm, path in RECORDS.items()
            },
        },
        "review_contract": {
            "read_each_available_selected_unique_trajectory_fully": True,
            "declare_missing_or_censored_arm_task_trajectories": True,
            "first_pass_withholds_host_scores_and_prior_reviewer_narratives": True,
            "required_evidence": [
                "actual prompt",
                "chronological raw content and tool trace",
                "initial and final solver source",
                "verifier feedback",
                "settings and relevant caller/source versions",
            ],
        },
    }
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(OUT)
    print("selected", receipt["selected_task_ids"])


if __name__ == "__main__":
    main()
