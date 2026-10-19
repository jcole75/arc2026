#!/usr/bin/env python3
"""Freeze the final disjoint public30 eight-vote screen without dispatching it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
RUN_ID = "qwen27_selfassess_yesno8_final30_seed34_20260919_v1"
PREPARED = RUNS / f"{RUN_ID}_prepared" / "bundle"
RECEIPT = ROOT / "docs/experiments/qwen27_yesno8_final30_preparation_20260919.json"
ALL_CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"
PRIOR_PANELS = (
    RUNS / "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1_prepared/bundle/challenges.json",
    RUNS / "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1_prepared/bundle/challenges.json",
    RUNS / "opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1_prepared/bundle/challenges.json",
)
FILES = {
    "run_arc2_self_assess_votes_v1.py": ROOT / "scripts/run_arc2_self_assess_votes_v1.py",
    "serve_gh200_qwen27_yesno8_final30_20260919.sh": ROOT / "scripts/serve_gh200_qwen27_yesno8_final30_20260919.sh",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    if PREPARED.parent.exists() or RECEIPT.exists():
        raise FileExistsError("prepared bundle or receipt already exists")
    all_challenges = json.loads(ALL_CHALLENGES.read_text())
    prior_sets = [set(json.loads(path.read_text())) for path in PRIOR_PANELS]
    if any(len(panel) != 30 for panel in prior_sets):
        raise RuntimeError("each prior panel must contain 30 tasks")
    if any(prior_sets[i] & prior_sets[j] for i in range(3) for j in range(i)):
        raise RuntimeError("prior panels overlap")
    used = set().union(*prior_sets)
    remaining = sorted(set(all_challenges) - used)
    if len(used) != 90 or len(remaining) != 30:
        raise RuntimeError("expected three disjoint public30 panels and an exact 30-task remainder")
    challenges = {task_id: all_challenges[task_id] for task_id in remaining}
    if sum(len(task["test"]) for task in challenges.values()) != 43:
        raise RuntimeError("expected final 30-task/43-output panel")
    if any(set(pair) != {"input"} for task in challenges.values() for pair in task["test"]):
        raise RuntimeError("query output leaked into screen bundle")

    PREPARED.mkdir(parents=True)
    write_json(PREPARED / "challenges.json", challenges)
    for name, source in FILES.items():
        shutil.copy2(source, PREPARED / name)
    plan = {
        "schema": "qwen27-selfassess-yesno8-final30-plan-v1",
        "status": "conditional_prepared_not_dispatched",
        "dispatch_gate": (
            "The third-panel observed composite treatment outputs/hour must exceed its matched "
            "control and treatment official task points must be at least control."
        ),
        "run_id": RUN_ID,
        "predecessor": "opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1",
        "task_count": 30,
        "query_count": 43,
        "task_ids": remaining,
        "views": ["identity", "r90"],
        "samples_per_view": 4,
        "votes_per_task": 8,
        "concurrency": 30,
        "seed": 20260934,
        "strict_output": ["YES", "NO"],
        "historical_outcomes_deployed": False,
        "query_outputs_deployed": False,
        "selection": "exact remainder after three mutually disjoint public30 panels",
        "prior_panel_sha256": [digest(path) for path in PRIOR_PANELS],
        "prepared_unix": time.time(),
    }
    write_json(PREPARED / "PLAN.json", plan)
    names = ["challenges.json", *FILES, "PLAN.json"]
    (PREPARED / "SHA256SUMS").write_text("".join(
        f"{digest(PREPARED / name)}  {name}\n" for name in names
    ))
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=PREPARED, check=True)
    receipt = {
        **plan,
        "bundle": str(PREPARED),
        "challenge_sha256": digest(PREPARED / "challenges.json"),
        "bundle_manifest_sha256": digest(PREPARED / "SHA256SUMS"),
        "preregistration": "docs/experiments/qwen27_yesno8_final30_confirmation_preregistration_20260919.md",
    }
    write_json(RECEIPT, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
