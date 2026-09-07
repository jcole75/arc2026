#!/usr/bin/env python3
"""Freeze matched AIRV4/AIRV8 LLaDA plans for task82 and additive task100."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    source = load(args.source_plan)
    challenges = load(args.challenges)
    task_ids = ["task_82", "task_100"]
    if any(task_id not in challenges for task_id in task_ids):
        raise ValueError("task panel missing from challenges")
    args.output_dir.mkdir(parents=True)
    for augmentations in (8, 4):
        plan = copy.deepcopy(source)
        plan["protocol"] = f"architects-llada-step8-ttt16-airv{augmentations}-matched2-local3090-v1"
        plan["run_id"] = (
            f"architects_llada_step8_ttt16_airv{augmentations}_task82_100_"
            "local3090_20260901"
        )
        plan["inference"]["infer_augs"] = augmentations
        plan["model"]["path"] = (
            "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/"
            "Fraser__LLaDA-8B-Recursive-ARC"
        )
        plan["initial_adapter"]["path"] = (
            "/media/jcole75/8T/arc2026-runs/"
            "architects_llada_nvarc_v2_seed20260901_curve200_confirm15_"
            "gh200b_20260901/run/checkpoint-000008"
        )
        plan["panel"] = {
            "challenge_sha256": sha256(args.challenges),
            "query_count": 2,
            "role": "matched_speed_quality_gate",
            "selection": (
                "task100 is the frozen additive positive and task82 is the frozen "
                "negative control; no setting was selected from this run"
            ),
            "task_count": 2,
            "task_ids": task_ids,
        }
        plan["runtime"] = {
            "gpu": "NVIDIA RTX 3090",
            "host": "local",
            "package_versions": {
                "accelerate": "1.10.1",
                "bitsandbytes": "0.48.1",
                "peft": "0.20.0",
                "python": "3.12.3",
                "safetensors": "0.6.2",
                "torch": "2.8.0+cu128",
                "transformers": "4.57.0",
            },
            "runner_sha256": source["runtime"]["runner_sha256"],
            "timeout_seconds": 1800,
        }
        plan["promotion"] = {
            "comparison": "AIRV4 candidate versus matched AIRV8 control",
            "requires_airv4_task100_attempt2_exact": True,
            "requires_airv4_no_task82_false_gain": True,
            "requires_airv4_wall_seconds_below_airv8": True,
            "requires_all_disagreements_execute_ttt16": True,
            "primary_metric": "preserve additive task100 while reducing wall time",
        }
        plan["selection_provenance"] = {
            "source_plan": str(args.source_plan),
            "source_plan_sha256": sha256(args.source_plan),
            "task100_role": "fixed previously confirmed additive positive",
            "task82_role": "fixed previous actual-L4 negative control",
            "labels_used_for_generation": False,
        }
        write(args.output_dir / f"plan_airv{augmentations}.json", plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
