#!/usr/bin/env python3
"""Freeze a task-disjoint 27B-to-9B ARC pseudocode distillation collection.

The fixed benchmark panel is excluded before teacher tasks are selected.  The
teacher receives public-training demonstrations and test inputs, but never the
public-training test outputs.  Those outputs are written separately for a
trusted host-side verifier and must not be mounted into the model sandbox.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHALLENGES = ROOT / "data/arc-agi-2_training_challenges.json"
DEFAULT_SOLUTIONS = ROOT / "data/arc-agi-2_training_solutions.json"
DEFAULT_PANEL = (
    ROOT
    / "eval_out/opencode_qwen38_27b_outer_airv_v44_20260906/split_manifest.json"
)
SCHEMA = "qwen35-9b-pseudocode-code-distillation-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def visible_cells(task: dict[str, Any]) -> int:
    grids = [row["input"] for row in task["train"] + task["test"]]
    grids += [row["output"] for row in task["train"]]
    return sum(len(grid) * len(grid[0]) for grid in grids)


def stable_rank(task_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()


def select_stratified(
    challenges: dict[str, Any], excluded: set[str], count: int, seed: int
) -> list[str]:
    eligible = sorted(
        (task_id for task_id in challenges if task_id not in excluded),
        key=lambda task_id: (visible_cells(challenges[task_id]), task_id),
    )
    if count <= 0 or count > len(eligible):
        raise ValueError(f"count must be in 1..{len(eligible)}")
    # Split the full complexity ordering into four contiguous strata, then use
    # a seeded hash within each stratum.  This avoids a cheap-task-only corpus.
    boundaries = [round(len(eligible) * index / 4) for index in range(5)]
    strata = [eligible[boundaries[index] : boundaries[index + 1]] for index in range(4)]
    quotas = [count // 4 + (index < count % 4) for index in range(4)]
    selected: list[str] = []
    for stratum, quota in zip(strata, quotas, strict=True):
        selected.extend(sorted(stratum, key=lambda task_id: stable_rank(task_id, seed))[:quota])
    return sorted(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--fixed-panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-tasks", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    panel = json.loads(args.fixed_panel.read_text())
    if set(challenges) != set(solutions):
        raise SystemExit("public-training challenge and solution IDs differ")
    excluded = (
        set(panel.get("development_ids", []))
        | set(panel.get("confirmation_ids", []))
        | set(panel.get("dev_task_ids", []))
        | set(panel.get("confirm_task_ids", []))
    )
    if not excluded or not excluded <= set(challenges):
        raise SystemExit("fixed panel is empty or is not a subset of public training")
    selected = select_stratified(challenges, excluded, args.teacher_tasks, args.seed)
    if set(selected) & excluded:
        raise AssertionError("benchmark leakage in teacher collection")

    args.output_dir.mkdir(parents=True)
    collection_challenges = {task_id: challenges[task_id] for task_id in selected}
    verifier_solutions = {task_id: solutions[task_id] for task_id in selected}
    atomic_json(args.output_dir / "teacher_challenges.json", collection_challenges)
    atomic_json(args.output_dir / "host_only_teacher_solutions.json", verifier_solutions)
    plan = {
        "schema": SCHEMA,
        "status": "preregistered",
        "objective": (
            "Distill verified 27B pseudocode plus executable transform(grid) trajectories "
            "into a one-call Qwen3.5-9B policy, then optimize official-equivalent solves/hour."
        ),
        "seed": args.seed,
        "teacher_task_count": len(selected),
        "teacher_task_ids": selected,
        "benchmark_excluded_task_ids": sorted(excluded),
        "inputs": {
            "challenges": {"path": str(args.challenges.resolve()), "sha256": sha256_file(args.challenges)},
            "solutions": {"path": str(args.solutions.resolve()), "sha256": sha256_file(args.solutions)},
            "fixed_panel": {"path": str(args.fixed_panel.resolve()), "sha256": sha256_file(args.fixed_panel)},
        },
        "collection": {
            "teacher": "Qwen3.8-27B NVFP4",
            "samples_per_task": 2,
            "prompt_target": "concise pseudocode followed by complete Python transform(grid)",
            "query_outputs_visible_to_model": False,
            "host_only_exact_verification": True,
            "retain_only_protocol_clean_executable_rows": True,
            "retain_only_all_training_and_public_query_exact_rows": True,
            "reject_task_id_or_complete_grid_lookup": True,
            "require_input_immutability": True,
        },
        "training": {
            "first_stage": "assistant-only LoRA SFT on verified teacher text",
            "second_stage_if_needed": "DPO on verified versus failed siblings",
            "grpo_after_sft_only": True,
            "grpo_group_size": 8,
            "grpo_reward_order": [
                "host exactness on a hidden public-training query",
                "exactness on all demonstrations",
                "valid deterministic transform(grid) and clean protocol",
                "equivariance under justified geometry and color renaming",
                "shorter output and lower measured runtime",
            ],
        },
        "promotion_gate": {
            "panel": "fixed wave-2 public-training 16",
            "labels_used_only_by_host_scorer": True,
            "minimum_top1_points": 14,
            "minimum_top2_points": 14,
            "maximum_startup_inclusive_seconds": 462,
            "primary_metric": "official-equivalent exact solves per startup-inclusive hour",
        },
    }
    atomic_json(args.output_dir / "PLAN.json", plan)
    manifest = []
    for path in sorted(args.output_dir.iterdir()):
        if path.name != "SHA256SUMS":
            manifest.append(f"{sha256_file(path)}  {path.name}")
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "selected": len(selected)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
