#!/usr/bin/env python3
"""Replicate the main group/horizon findings on ARC-1.5 hard50, new seed.

Scored set is the first 50 hard100 tasks (one test item each). Official
score is hits/50. Seed 20260818, distinct from the 20260817 screens.

Arms:
- joint 50 at 3000 and 3500
- two groups of 25 at 1750 (matched visits/pair vs joint 3500)
- two groups of 25 at 3500 (more than matched)
- 50 + 10 extras at 3500 (contamination)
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
SCORER = ROOT / "scripts" / "score_holdout30_official.py"
HARD_CH = Path("/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json")
HARD_SOL = Path("/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json")
SOURCE = Path("/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000")
BASE = Path(
    os.environ.get(
        "DRM_RUN_ROOT",
        "/media/jcole75/8T/arc2026-runs/drm_w1280_arc15_hard50_seed20260818",
    )
)
SEED = "20260818"
SCORED_N = 50


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def wait_for_gpu() -> None:
    while True:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if not any(part.strip().isdigit() for part in result.stdout.splitlines()):
            return
        log("waiting for local CUDA compute process")
        time.sleep(30)


def write_suite(label: str, extra_count: int) -> tuple[list[str], Path, Path]:
    challenges = json.loads(HARD_CH.read_text())
    solutions = json.loads(HARD_SOL.read_text())
    scored_ids = list(challenges)[:SCORED_N]
    extras = [task_id for task_id in challenges if task_id not in set(scored_ids)]
    ttt_ids = scored_ids + extras[:extra_count]
    suite = BASE / "suites" / label
    suite.mkdir(parents=True, exist_ok=True)
    ch_path = suite / "challenges.json"
    sol_path = suite / "solutions.json"
    ch_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ttt_ids}))
    sol_path.write_text(json.dumps({task_id: solutions[task_id] for task_id in ttt_ids}))
    scored_ch = BASE / "suites" / "_scored50_challenges.json"
    scored_sol = BASE / "suites" / "_scored50_solutions.json"
    scored_ch.write_text(json.dumps({task_id: challenges[task_id] for task_id in scored_ids}))
    scored_sol.write_text(json.dumps({task_id: solutions[task_id] for task_id in scored_ids}))
    return scored_ids, ch_path, sol_path


def official_score(submission: Path) -> dict:
    output = submission.parent / "official_score.json"
    subprocess.run(
        [
            str(PY),
            str(SCORER),
            "--submission",
            str(submission),
            "--challenges",
            str(BASE / "suites" / "_scored50_challenges.json"),
            "--solutions",
            str(BASE / "suites" / "_scored50_solutions.json"),
            "--output",
            str(output),
        ],
        check=True,
        cwd=str(ROOT),
    )
    return json.loads(output.read_text())


def write_ledger(results: dict) -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "replicate_ledger.json").write_text(
        json.dumps({"seed": int(SEED), "scored_n": SCORED_N, "runs": results}, indent=2)
        + "\n"
    )
    lines = [
        f"# ARC-1.5 hard50 seed {SEED} replication",
        "",
        "Official score is hits/50 (one test item per task).",
        "",
        "| arm | group | extras | steps/cohort | official /50 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results.values():
        lines.append(
            f"| {row['label']} | {row['group']} | {row['extra']} | "
            f"{row['steps_per_cohort']} | {row['points']:.1f} |"
        )
    (BASE / "replicate_ledger.md").write_text("\n".join(lines) + "\n")


def run_arm(label: str, group: int, extra: int, steps_per_cohort: int) -> dict:
    scored_ids, challenges_path, solutions_path = write_suite(label, extra)
    cohorts = max(1, math.ceil((SCORED_N + extra) / group))
    arm_dir = BASE / label
    submission = arm_dir / "submission.json"
    if (arm_dir / "COMPLETE").is_file() and submission.is_file():
        report = official_score(submission)
        log(f"reuse {label} official {report['points']:.1f}/{report['out_of']}")
        return {
            "label": label,
            "group": group,
            "extra": extra,
            "steps_per_cohort": steps_per_cohort,
            "cohorts": cohorts,
            "points": report["points"],
            "out_of": report["out_of"],
            "parts": report["parts"],
            "reused": True,
        }
    wait_for_gpu()
    arm_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DRM_CHECKPOINT_PATH": str(SOURCE),
            "DRM_CHALLENGES_PATH": str(challenges_path),
            "DRM_SOLUTIONS_PATH": str(solutions_path),
            "DRM_OUTPUT_DIR": str(arm_dir / "output"),
            "DRM_SUBMISSION_PATH": str(submission),
            "DRM_SCORE_REPORT_PATH": str(arm_dir / "score_report.json"),
            "DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval",
            "DRM_HYDRA_OVERRIDES": (
                "augment_train=true augment_dihedral=true "
                "augment_color=true augment_translate=true"
            ),
            "DRM_TASK_GROUP_SIZE": str(group),
            "DRM_MAX_GROUP_SIZE": str(group),
            "DRM_NUM_GPUS": "1",
            "DRM_BALANCE_COHORT_COSTS": "true",
            "DRM_PUBLIC_MAX_TASKS": "0",
            "DRM_AIRV_TASK_IDS": ",".join(scored_ids),
            "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
            "DRM_TTT_MAX_STEPS": str(steps_per_cohort),
            "DRM_TTT_BUDGET_MODE": "per-cohort",
            "DRM_TTT_BATCH_SIZE": "12",
            "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
            "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8",
            "DRM_EVAL_BATCH_SIZE": "32",
            "DRM_TTT_SNAPSHOT_EVERY": "0",
            "DRM_SEED": SEED,
            "DRM_EVAL_SEED": SEED,
            "DRM_TTT_EMA_RATE": "0.999",
            "DRM_LR_WARMUP_FRACTION": "0.14285714285714285",
            "DRM_OOM_RETRIES": "3",
            "DRM_COMPILE": "false",
            "DRM_RESUME": "true",
            "DRM_DEADLINE_SECONDS": "0",
            "DRM_DEADLINE_BUFFER_SECONDS": "0",
            "DRM_PROGRESS_INTERVAL_SECONDS": "60",
        }
    )
    env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    log(
        f"start {label} group={group} extra={extra} "
        f"steps/cohort={steps_per_cohort} cohorts={cohorts} seed={SEED}"
    )
    subprocess.run(
        [str(PY), "-u", "kaggle_drm_runner.py"],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    report = official_score(submission)
    (arm_dir / "COMPLETE").write_text("")
    result = {
        "label": label,
        "group": group,
        "extra": extra,
        "steps_per_cohort": steps_per_cohort,
        "cohorts": cohorts,
        "points": report["points"],
        "out_of": report["out_of"],
        "parts": report["parts"],
        "reused": False,
    }
    log(f"done {label} official {result['points']:.1f}/{result['out_of']}")
    return result


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    # Order: joint horizon first, then split matched vs more-than-matched, then extras.
    for label, group, extra, steps in (
        ("h50_joint_3000", 50, 0, 3000),
        ("h50_joint_3500", 50, 0, 3500),
        ("h25_1750", 25, 0, 1750),
        ("h25_3500", 25, 0, 3500),
        ("h60_extras_3500", 60, 10, 3500),
        ("h25_2500", 25, 0, 2500),
        ("h50_joint_2500", 50, 0, 2500),
        ("h50_joint_2000", 50, 0, 2000),
    ):
        results[label] = run_arm(label, group, extra, steps)
        write_ledger(results)
    log("hard50 seed replication complete")
    print(json.dumps({"seed": SEED, "runs": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
