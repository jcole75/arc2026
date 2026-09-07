#!/usr/bin/env python3
"""Run a frozen set of label-safe LLaDA arms without accepting solution labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def child_plan(master: dict[str, Any], arm: dict[str, Any], runner: Path) -> dict[str, Any]:
    ttt = dict(master["common_ttt"])
    ttt.update(
        {
            "steps": int(arm["ttt_steps"]),
            "evaluation_checkpoints": [int(value) for value in arm["evaluation_checkpoints"]],
        }
    )
    inference = dict(master["inference"])
    inference.update(
        {
            "recursions": int(arm["recursions"]),
            "infer_augs": int(arm["infer_augs"]),
            "batch_size": int(arm["batch_size"]),
        }
    )
    runtime = dict(master["runtime"])
    runtime["runner_sha256"] = sha256(runner)
    runtime.pop("child_runner_sha256", None)
    return {
        "format_version": 1,
        "protocol": f'{master["protocol"]}-{arm["name"]}',
        "run_id": f'{master["run_id"]}_{arm["name"]}',
        "panel": {
            "task_ids": master["panel"]["dev_task_ids"],
            "task_count": len(master["panel"]["dev_task_ids"]),
            "query_count": master["panel"]["dev_query_count"],
            "challenge_sha256": master["panel"]["panel_challenges_sha256"],
        },
        "model": master["model"],
        "initial_adapter": master["initial_adapter"],
        "ttt": ttt,
        "inference": inference,
        "runtime": runtime,
        "label_safety": master["label_safety"],
        "promotion": {
            "requires_cuda_reserved_bytes_at_most": master["selection"]["requires_cuda_reserved_bytes_at_most"]
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--child-runner", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("settings-grid runner must not accept solutions")

    master = load(args.plan)
    if sha256(args.challenges) != master["panel"]["panel_challenges_sha256"]:
        raise SystemExit("challenge identity drift")
    if sha256(args.child_runner) != master["runtime"]["child_runner_sha256"]:
        raise SystemExit("child-runner identity drift")
    challenges = load(args.challenges)
    expected = [f"task_{value}" for value in range(51, 81)]
    if master["panel"]["task_ids"] != expected or list(challenges) != expected:
        raise SystemExit("hard30 panel drift")
    if master["panel"]["dev_task_ids"] != expected[:10]:
        raise SystemExit("dev10 panel drift")
    if sum(len(challenges[key]["test"]) for key in expected) != 30:
        raise SystemExit("hard30 query-count drift")
    if any(set(row) != {"input"} for task in challenges.values() for row in task["test"]):
        raise SystemExit("challenge file contains test outputs")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plans = args.output_dir / "plans"
    plans.mkdir()
    started = time.time()
    progress: dict[str, Any] = {
        "status": "running",
        "plan_sha256": sha256(args.plan),
        "challenge_sha256": sha256(args.challenges),
        "solution_argument_supported": False,
        "test_outputs_used_for_training": False,
        "test_outputs_used_for_generation": False,
        "completed_arms": [],
        "active_arm": None,
    }
    atomic_json(args.output_dir / "progress.json", progress)

    for arm in master["arms"]:
        name = str(arm["name"])
        plan_path = plans / f"{name}.json"
        atomic_json(plan_path, child_plan(master, arm, args.child_runner))
        progress["active_arm"] = name
        atomic_json(args.output_dir / "progress.json", progress)
        arm_dir = args.output_dir / "arms" / name
        arm_dir.parent.mkdir(exist_ok=True)
        log_path = args.output_dir / f"{name}.log"
        command = [
            sys.executable,
            "-u",
            str(args.child_runner),
            "--plan",
            str(plan_path),
            "--challenges",
            str(args.challenges),
            "--model",
            str(args.model),
            "--initial-adapter",
            str(args.initial_adapter),
            "--output-dir",
            str(arm_dir),
        ]
        arm_started = time.time()
        with log_path.open("w", encoding="utf-8") as log_handle:
            subprocess.run(command, stdout=log_handle, stderr=subprocess.STDOUT, check=True)
        run = load(arm_dir / "run.json")
        if run["status"] != "complete" or run["task_ids"] != expected[:10] or run["query_count"] != 10:
            raise SystemExit(f"arm contract failed: {name}")
        if run["query_labels_used_for_training"] is not False:
            raise SystemExit(f"label-safety contract failed: {name}")
        if int(run["cuda_peak_reserved_bytes"]) > int(master["selection"]["requires_cuda_reserved_bytes_at_most"]):
            raise SystemExit(f"L4 memory gate failed: {name}")
        progress["completed_arms"].append(
            {
                "name": name,
                "wall_seconds": time.time() - arm_started,
                "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
            }
        )
        atomic_json(args.output_dir / "progress.json", progress)

    progress["status"] = "complete"
    progress["active_arm"] = None
    progress["wall_seconds"] = time.time() - started
    atomic_json(args.output_dir / "progress.json", progress)
    atomic_json(
        args.output_dir / "run.json",
        {
            "status": "complete",
            "arms": progress["completed_arms"],
            "task_ids": expected[:10],
            "query_count": 10,
            "wall_seconds": progress["wall_seconds"],
            "solution_argument_supported": False,
            "test_outputs_used_for_training": False,
            "test_outputs_used_for_generation": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
