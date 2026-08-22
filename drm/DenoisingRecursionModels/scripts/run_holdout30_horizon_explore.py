#!/usr/bin/env python3
"""Adaptive holdout-30 group-size / horizon experiments.

Discriminates:
- shorter horizon is general (g30 also peaks near 3000), vs only padded mixes
- a 15-task group wants more than matched exposure (3500+ steps/cohort)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = Path(os.environ.get("DRM_PYTHON", "/home/jcole75/arc2026/.venv/bin/python"))
LAUNCHER = ROOT / "scripts" / "run_local_w1280_holdout30_group_size_pad_screen.sh"
SCORER = ROOT / "scripts" / "score_holdout30_official.py"
BASE = Path(
    os.environ.get(
        "DRM_RUN_ROOT",
        "/media/jcole75/8T/arc2026-runs/drm_w1280_holdout30_horizon_explore_20260817",
    )
)
PRIOR = {
    "g15_1750": {
        "points": 3.5,
        "steps_per_cohort": 1750,
        "group": 15,
        "note": "prior pad-screen, two cohorts, matched visits/pair",
        "submission": "/media/jcole75/8T/arc2026-runs/drm_w1280_holdout30_group_size_pad_20260817/g15/submission.json",
    },
    "g30_3500": {
        "points": 3.8333,
        "steps_per_cohort": 3500,
        "group": 30,
        "note": "prior pad-screen holdout-only",
        "submission": "/media/jcole75/8T/arc2026-runs/drm_w1280_holdout30_group_size_pad_20260817/g30/submission.json",
    },
    "g40_2500": {"points": 2.6667, "steps_per_cohort": 2500, "group": 40},
    "g40_3000": {"points": 2.8333, "steps_per_cohort": 3000, "group": 40},
    "g40_3500": {"points": 2.3333, "steps_per_cohort": 3500, "group": 40},
    "g40_4667": {"points": 2.0, "steps_per_cohort": 4667, "group": 40},
}


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def score_submission(path: Path) -> dict:
    output = path.parent / "official_score.json"
    subprocess.run(
        [
            str(PY),
            str(SCORER),
            "--submission",
            str(path),
            "--output",
            str(output),
        ],
        check=True,
        cwd=str(ROOT),
    )
    return json.loads(output.read_text())


def run_arm(label: str, group: int, extra: int, steps_per_cohort: int) -> dict:
    task_count = 30 + extra
    cohorts = max(1, math.ceil(task_count / group))
    total = steps_per_cohort * cohorts
    arm_dir = BASE / label
    submission = arm_dir / "submission.json"
    if (arm_dir / "COMPLETE").is_file() and submission.is_file():
        log(f"reuse {label}")
        report = score_submission(submission)
        return {
            "label": label,
            "group": group,
            "extra": extra,
            "steps_per_cohort": steps_per_cohort,
            "cohorts": cohorts,
            "points": report["points"],
            "official": report["official"],
            "parts": report["parts"],
            "reused": True,
        }
    env = os.environ.copy()
    env.update(
        {
            "DRM_RUN_ROOT": str(BASE),
            "DRM_GROUP_ARMS": f"{label}:{group}:{extra}",
            "DRM_TTT_TOTAL_STEPS": str(total),
        }
    )
    log(
        f"start {label} group={group} extra={extra} "
        f"steps/cohort={steps_per_cohort} total={total} cohorts={cohorts}"
    )
    subprocess.run(["bash", str(LAUNCHER)], cwd=str(ROOT), env=env, check=True)
    report = score_submission(submission)
    result = {
        "label": label,
        "group": group,
        "extra": extra,
        "steps_per_cohort": steps_per_cohort,
        "cohorts": cohorts,
        "points": report["points"],
        "official": report["official"],
        "parts": report["parts"],
        "reused": False,
    }
    log(f"done {label} official {result['points']:.3f}/30")
    return result


def write_ledger(results: dict) -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    payload = {"prior": PRIOR, "runs": results}
    (BASE / "explore_ledger.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Holdout-30 horizon explore",
        "",
        "| arm | group | steps/cohort | official /30 |",
        "|---|---:|---:|---:|",
    ]
    for name, row in list(PRIOR.items()) + [(r["label"], r) for r in results.values()]:
        if "points" in row and "steps_per_cohort" in row:
            lines.append(
                f"| {name} | {row.get('group', '')} | {row['steps_per_cohort']} | "
                f"{row['points']:.3f} |"
            )
    (BASE / "explore_ledger.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    write_ledger(results)

    # 1. Is 3500 special for a 30-task holdout-only group?
    results["g30_3000"] = run_arm("g30_3000", 30, 0, 3000)
    write_ledger(results)
    if results["g30_3000"]["points"] > PRIOR["g30_3500"]["points"]:
        results["g30_2500"] = run_arm("g30_2500", 30, 0, 2500)
    else:
        results["g30_4000"] = run_arm("g30_4000", 30, 0, 4000)
    write_ledger(results)

    # 2. More-than-matched exposure on 15-task cohorts.
    results["g15_3500"] = run_arm("g15_3500", 15, 0, 3500)
    write_ledger(results)
    g15_3500 = results["g15_3500"]["points"]
    if g15_3500 > PRIOR["g15_1750"]["points"] + 0.15:
        results["g15_5500"] = run_arm("g15_5500", 15, 0, 5500)
        write_ledger(results)

    best_g30 = max(
        PRIOR["g30_3500"]["points"],
        results["g30_3000"]["points"],
        results.get("g30_2500", {}).get("points", 0),
        results.get("g30_4000", {}).get("points", 0),
    )
    if results["g15_3500"]["points"] > best_g30:
        log("g15 at 3500/cohort beat every g30 horizon so far")
    elif results["g15_3500"]["points"] <= PRIOR["g15_1750"]["points"]:
        log("g15 did not improve at 3500/cohort; more-than-matched is not free")
    else:
        log("g15 improved with more steps but did not beat g30")

    write_ledger(results)
    log("explore queue complete")
    print(json.dumps({"runs": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
