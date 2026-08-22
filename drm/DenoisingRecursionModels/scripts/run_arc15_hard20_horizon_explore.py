#!/usr/bin/env python3
"""ARC-1.5 hard20 group/horizon screen.

Each hard task has 4 support pairs and 1 test item, so official score is
hits/20 with no multi-test weighting. First 20 IDs in the checksummed
hard100 file are the scored set; extras come from the remaining 80.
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
HARD_CH = Path(
    os.environ.get(
        "DRM_ARC15_CHALLENGES",
        "/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json",
    )
)
HARD_SOL = Path(
    os.environ.get(
        "DRM_ARC15_SOLUTIONS",
        "/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json",
    )
)
SOURCE = Path(
    os.environ.get(
        "DRM_SOURCE_CHECKPOINT",
        "/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000",
    )
)
BASE = Path(
    os.environ.get(
        "DRM_RUN_ROOT",
        "/media/jcole75/8T/arc2026-runs/drm_w1280_arc15_hard20_horizon_20260817",
    )
)
SCORED_N = 20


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
    if extra_count > len(extras):
        raise ValueError(f"need {extra_count} extras, only {len(extras)} available")
    ttt_ids = scored_ids + extras[:extra_count]
    suite = BASE / "suites" / label
    suite.mkdir(parents=True, exist_ok=True)
    ch_path = suite / "challenges.json"
    sol_path = suite / "solutions.json"
    ch_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ttt_ids}))
    sol_path.write_text(json.dumps({task_id: solutions[task_id] for task_id in ttt_ids}))
    (suite / "manifest.json").write_text(
        json.dumps(
            {
                "label": label,
                "scored_ids": scored_ids,
                "ttt_ids": ttt_ids,
                "extra_count": extra_count,
            },
            indent=2,
        )
        + "\n"
    )
    return scored_ids, ch_path, sol_path


def official_score(submission: Path, scored_ids: list[str]) -> dict:
    output = submission.parent / "official_score.json"
    scored_ch = BASE / "suites" / "_scored20_challenges.json"
    scored_sol = BASE / "suites" / "_scored20_solutions.json"
    if not scored_ch.is_file():
        challenges = json.loads(HARD_CH.read_text())
        solutions = json.loads(HARD_SOL.read_text())
        scored_ch.write_text(json.dumps({task_id: challenges[task_id] for task_id in scored_ids}))
        scored_sol.write_text(json.dumps({task_id: solutions[task_id] for task_id in scored_ids}))
    subprocess.run(
        [
            str(PY),
            str(SCORER),
            "--submission",
            str(submission),
            "--challenges",
            str(scored_ch),
            "--solutions",
            str(scored_sol),
            "--output",
            str(output),
        ],
        check=True,
        cwd=str(ROOT),
    )
    return json.loads(output.read_text())


def run_arm(label: str, group: int, extra: int, steps_per_cohort: int) -> dict:
    scored_ids, challenges_path, solutions_path = write_suite(label, extra)
    task_count = SCORED_N + extra
    cohorts = max(1, math.ceil(task_count / group))
    cap = steps_per_cohort
    arm_dir = BASE / label
    submission = arm_dir / "submission.json"
    if (arm_dir / "COMPLETE").is_file() and submission.is_file():
        report = official_score(submission, scored_ids)
        log(f"reuse {label} official {report['points']:.3f}/{report['out_of']}")
        return {
            "label": label,
            "group": group,
            "extra": extra,
            "steps_per_cohort": steps_per_cohort,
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
            "DRM_TTT_MAX_STEPS": str(cap),
            "DRM_TTT_BUDGET_MODE": "per-cohort",
            "DRM_TTT_BATCH_SIZE": "12",
            "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
            "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8",
            "DRM_EVAL_BATCH_SIZE": "32",
            "DRM_TTT_SNAPSHOT_EVERY": "0",
            "DRM_SEED": "20260817",
            "DRM_EVAL_SEED": "20260817",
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
        f"steps/cohort={steps_per_cohort} cohorts={cohorts} cap={cap}"
    )
    subprocess.run(
        [str(PY), "-u", "kaggle_drm_runner.py"],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    report = official_score(submission, scored_ids)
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
    log(f"done {label} official {result['points']:.3f}/{result['out_of']}")
    return result


def write_ledger(results: dict) -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "explore_ledger.json").write_text(json.dumps({"runs": results}, indent=2) + "\n")
    lines = [
        "# ARC-1.5 hard20 horizon explore",
        "",
        "Scored set is the first 20 hard100 tasks. Each has one test item,",
        "so official score is hits/20.",
        "",
        "| arm | group | extras | steps/cohort | official /20 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results.values():
        lines.append(
            f"| {row['label']} | {row['group']} | {row['extra']} | "
            f"{row['steps_per_cohort']} | {row['points']:.3f} |"
        )
    (BASE / "explore_ledger.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    results["h20_3000"] = run_arm("h20_3000", 20, 0, 3000)
    write_ledger(results)
    results["h20_3500"] = run_arm("h20_3500", 20, 0, 3500)
    write_ledger(results)
    if results["h20_3000"]["points"] > results["h20_3500"]["points"]:
        results["h20_2500"] = run_arm("h20_2500", 20, 0, 2500)
    elif results["h20_3500"]["points"] > results["h20_3000"]["points"]:
        results["h20_4000"] = run_arm("h20_4000", 20, 0, 4000)
    write_ledger(results)

    results["h10_1750"] = run_arm("h10_1750", 10, 0, 1750)
    write_ledger(results)
    results["h10_3500"] = run_arm("h10_3500", 10, 0, 3500)
    write_ledger(results)

    best_h20_steps = (
        3000
        if results["h20_3000"]["points"] >= results["h20_3500"]["points"]
        else 3500
    )
    results["h30_extras"] = run_arm("h30_extras", 30, 10, best_h20_steps)
    write_ledger(results)

    log("arc15 hard20 explore complete")
    print(json.dumps({"runs": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
