#!/usr/bin/env python3
"""Freeze the fresh-panel eight-vote routing screen without dispatching it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "qwen27_selfassess_yesno8_fresh30_seed33_20260919_v1"
SOURCE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1_prepared/bundle/challenges.json")
PREPARED = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
RECEIPT = ROOT / "docs/experiments/qwen27_yesno8_fresh30_preparation_20260919.json"
FILES = {
    "challenges.json": SOURCE,
    "run_arc2_self_assess_votes_v1.py": ROOT / "scripts/run_arc2_self_assess_votes_v1.py",
    "serve_gh200_qwen27_yesno8_fresh30_20260919.sh": ROOT / "scripts/serve_gh200_qwen27_yesno8_fresh30_20260919.sh",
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
    PREPARED.mkdir(parents=True)
    for name, source in FILES.items():
        shutil.copy2(source, PREPARED / name)
    challenges = json.loads((PREPARED / "challenges.json").read_text())
    if len(challenges) != 30 or sum(len(task["test"]) for task in challenges.values()) != 43:
        raise RuntimeError("expected fresh 30-task/43-output panel")
    for task in challenges.values():
        if any(set(pair) != {"input"} for pair in task["test"]):
            raise RuntimeError("query output leaked into screen bundle")
    plan = {
        "schema": "qwen27-selfassess-yesno8-fresh30-plan-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "predecessor": "opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2",
        "task_count": 30,
        "query_count": 43,
        "task_ids": list(challenges),
        "views": ["identity", "r90"],
        "samples_per_view": 4,
        "votes_per_task": 8,
        "concurrency": 30,
        "seed": 20260933,
        "strict_output": ["YES", "NO"],
        "historical_outcomes_deployed": False,
        "query_outputs_deployed": False,
        "prepared_unix": time.time(),
    }
    write_json(PREPARED / "PLAN.json", plan)
    names = [*FILES, "PLAN.json"]
    (PREPARED / "SHA256SUMS").write_text("".join(
        f"{digest(PREPARED / name)}  {name}\n" for name in names
    ))
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=PREPARED, check=True)
    receipt = {
        **plan,
        "bundle": str(PREPARED),
        "bundle_manifest_sha256": digest(PREPARED / "SHA256SUMS"),
        "preregistration": "docs/experiments/qwen27_yesno8_fresh30_admission_preregistration_20260919.md",
    }
    write_json(RECEIPT, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
