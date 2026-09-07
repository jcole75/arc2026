#!/usr/bin/env python3
"""Freeze a label-safe, prior-panel-disjoint ARC-2 LLaDA SJF gate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import re
from typing import Any

import pyarrow.parquet as pq
import torch


EXPECTED_TASK_IDS = [
    "20270e3b",
    "e8686506",
    "28a6681f",
    "dbff022c",
    "7b5033c1",
    "eee78d87",
    "b0039139",
    "4c3d4a41",
]
HEX_TASK = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_count(grid: list[list[int]]) -> int:
    return sum(len(row) for row in grid)


def visible_cells(task: dict[str, Any]) -> int:
    return sum(
        cell_count(row["input"]) + cell_count(row["output"])
        for row in task["train"]
    ) + sum(cell_count(row["input"]) for row in task["test"])


def prior_llada_panel_ids(
    plan_dir: Path, known: set[str], ignore_names: set[str]
) -> tuple[set[str], list[str]]:
    used: set[str] = set()
    sources: list[str] = []
    for path in sorted(plan_dir.glob("*llada*.json")):
        if path.name in ignore_names:
            continue
        try:
            payload = load(path)
        except (OSError, json.JSONDecodeError):
            continue
        task_ids = set(map(str, (payload.get("panel") or {}).get("task_ids") or []))
        overlap = task_ids & known
        if overlap:
            used.update(overlap)
            sources.append(path.name)
    return used, sources


def adapter_exposure_ids(sample: Path, receipt: Path) -> tuple[set[str], list[str]]:
    state = load(receipt)["data_state"]
    indices = list(map(int, state["order"][: int(state["cursor"])]))
    table = pq.read_table(sample, columns=["puzzle_name"])
    names = [str(table["puzzle_name"][index].as_py()) for index in indices]
    task_ids = {match.group(0) for name in names for match in HEX_TASK.finditer(name)}
    return task_ids, names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--adapter-receipt", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        default="architects_llada_step8_ttt16_arc2_sjf_disjoint8_local3090_20260901",
    )
    parser.add_argument("--ignore-plan-name", action="append", default=[])
    args = parser.parse_args()

    if args.output_dir.exists() or args.output_plan.exists():
        raise SystemExit("refusing to overwrite an existing prepared gate")
    challenges = load(args.challenges)
    known = set(challenges)
    prior_ids, prior_plans = prior_llada_panel_ids(
        args.plan_dir, known, set(args.ignore_plan_name)
    )
    exposure_ids, exposure_names = adapter_exposure_ids(args.sample, args.adapter_receipt)
    excluded = prior_ids | (exposure_ids & known)
    ranked = sorted(
        (visible_cells(task), task_id)
        for task_id, task in challenges.items()
        if task_id not in excluded
    )
    task_ids = [task_id for _, task_id in ranked[:8]]
    if task_ids != EXPECTED_TASK_IDS:
        raise SystemExit(f"deterministic SJF panel drift: {task_ids}")

    subset = {
        task_id: {
            "train": challenges[task_id]["train"],
            "test": [{"input": row["input"]} for row in challenges[task_id]["test"]],
        }
        for task_id in task_ids
    }
    if any(
        set(row) != {"input"}
        for task in subset.values()
        for row in task["test"]
    ):
        raise SystemExit("test output leaked into generator challenges")
    args.output_dir.mkdir(parents=True)
    panel_path = args.output_dir / "challenges.json"
    panel_path.write_text(
        json.dumps(subset, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )

    plan = copy.deepcopy(load(args.base_plan))
    plan["protocol"] = "architects-llada-step8-ttt16-zero-agreement-arc2-sjf-disjoint8-local3090-v1"
    plan["run_id"] = args.run_id
    plan["question"] = (
        "Does the rebuilt-balanced-NVARC-v2 step-8 LLaDA adapter reproduce useful "
        "zero-shot or TTT16 ARC-2 coverage on the smallest panel disjoint from every "
        "documented prior LLaDA ARC-2 panel and its exact first-32 adapter examples?"
    )
    plan["panel"] = {
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(subset[task_id]["test"]) for task_id in task_ids),
        "challenge_sha256": sha256(panel_path),
        "source_challenges_sha256": sha256(args.challenges),
        "role": "label-free visible-cell-SJF disjoint mechanism confirmation",
        "unbiased_holdout_estimate": False,
        "selection": (
            "eight smallest visible-cell tasks after excluding all documented prior "
            "LLaDA ARC-2 panels and task IDs exposed in the exact step-8 adapter examples"
        ),
    }
    plan["initial_adapter"]["path"] = (
        "work/staging/architects_llada_nvarc_v2_seed20260901_step8_adapter"
    )
    plan["model"]["path"] = (
        "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/"
        "Fraser__LLaDA-8B-Recursive-ARC"
    )
    plan["runtime"].update(
        {
            "host": "local3090",
            "gpu": "NVIDIA GeForce RTX 3090",
            "runner_sha256": sha256(args.runner),
            "timeout_seconds": 7200,
            "package_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": metadata.version("transformers"),
                "peft": metadata.version("peft"),
                "bitsandbytes": metadata.version("bitsandbytes"),
                "safetensors": metadata.version("safetensors"),
                "accelerate": metadata.version("accelerate"),
            },
        }
    )
    plan["selection_provenance"] = {
        "prior_llada_arc2_panel_task_count": len(prior_ids),
        "prior_llada_plan_files": prior_plans,
        "adapter_sample_sha256": sha256(args.sample),
        "adapter_receipt_sha256": sha256(args.adapter_receipt),
        "adapter_example_count": len(exposure_names),
        "adapter_example_puzzle_names": exposure_names,
        "adapter_exposed_arc2_task_ids": sorted(exposure_ids & known),
        "selection_used_query_labels": False,
    }
    plan["promotion"] = {
        "primary_metric": "official top2 task-macro gain from step0 to step16",
        "secondary_metrics": [
            "exact tasks",
            "query hits",
            "wall seconds",
            "early-stopped tasks",
        ],
        "requires_positive_step16_delta": True,
        "requires_zero_generation_errors": True,
        "requires_cuda_reserved_bytes_at_most": 24159191040,
        "deployment_context": (
            "actual-L4 occurrence-routed runtime already passed at 312.35 seconds/task"
        ),
    }
    args.output_plan.parent.mkdir(parents=True, exist_ok=True)
    args.output_plan.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    receipt = {
        "format_version": 1,
        "task_ids": task_ids,
        "visible_cells": {task_id: visible_cells(challenges[task_id]) for task_id in task_ids},
        "query_count": plan["panel"]["query_count"],
        "excluded_prior_panel_tasks": len(prior_ids),
        "excluded_adapter_exposure_tasks": sorted(exposure_ids & known),
        "panel_sha256": sha256(panel_path),
        "plan_sha256": sha256(args.output_plan),
        "query_labels_available_to_generation": False,
    }
    (args.output_dir / "PREPARATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
