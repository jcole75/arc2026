#!/usr/bin/env python3
"""Compare independently audited Qwen3.8 OPSD learning-curve arms.

The comparison is deliberately seed-aware.  It never selects an update count
from aggregate points alone when independent training seeds rank checkpoints
differently.  Development labels are read only from the saved host-side
evaluation records; they are not model inputs and are not used for training.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from audit_qwen38_opsd_dev8 import audit


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _training_seed(protocol: dict[str, Any]) -> int:
    args = protocol.get("args")
    if not isinstance(args, dict) or "seed" not in args:
        raise ValueError("protocol is missing args.seed")
    return int(args["seed"])


def _exact_task_ids(evaluation: dict[str, Any]) -> list[str]:
    rows = evaluation.get("rows_detail")
    if not isinstance(rows, list):
        raise ValueError("evaluation is missing rows_detail")
    hits: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("evaluation contains a non-object row")
        hits[str(row.get("task_id"))].append(bool(row.get("exact")))
    return sorted(task_id for task_id, values in hits.items() if values and all(values))


def _evaluation_keys(evaluation: dict[str, Any]) -> list[tuple[str, int, int]]:
    rows = evaluation.get("rows_detail")
    if not isinstance(rows, list):
        raise ValueError("evaluation is missing rows_detail")
    return [
        (str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1)))
        for row in rows
    ]


def _checkpoint_rank(step: str, summary: dict[str, Any]) -> tuple[int, int, float, int]:
    return (
        int(summary["exact_tasks"]),
        int(summary["exact_rows"]),
        -float(summary["selection_wall_seconds"]),
        -int(step),
    )


def compare(arms: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    if len(arms) < 2:
        raise ValueError("at least two independent OPSD arms are required")

    audited: list[dict[str, Any]] = []
    seeds: list[int] = []
    reference_dev: list[str] | None = None
    reference_steps: tuple[str, ...] | None = None
    reference_split_seed: int | None = None
    reference_query_keys: list[tuple[str, int, int]] | None = None

    for run, protocol in arms:
        arm_audit = audit(run, protocol)
        seed = _training_seed(protocol)
        if seed in seeds:
            raise ValueError(f"duplicate training seed: {seed}")
        seeds.append(seed)

        dev_ids = [str(value) for value in run.get("dev_task_ids", [])]
        steps = tuple(sorted((str(value) for value in protocol.get("checkpoints", [])), key=int))
        args = protocol.get("args") if isinstance(protocol.get("args"), dict) else {}
        split_seed = int(args.get("split_seed", -1))
        query_keys = _evaluation_keys(run.get("evaluations", {}).get("0", {}))
        if len(query_keys) != 11 or len(set(query_keys)) != 11:
            raise ValueError("arms must contain the frozen 11-query development panel")
        if reference_dev is None:
            reference_dev = dev_ids
            reference_steps = steps
            reference_split_seed = split_seed
            reference_query_keys = query_keys
        elif dev_ids != reference_dev:
            raise ValueError("arms use different development task IDs or order")
        elif steps != reference_steps:
            raise ValueError("arms use different checkpoints")
        elif split_seed != reference_split_seed:
            raise ValueError("arms use different split seeds")
        elif query_keys != reference_query_keys:
            raise ValueError("arms use different development query IDs or order")

        if run.get("query_labels_used_for_training") is not False:
            raise ValueError("arm does not assert label-safe training")
        audited.append(arm_audit)

    if reference_steps != ("5", "15", "50"):
        raise ValueError(f"expected frozen checkpoints 5/15/50, got {reference_steps}")

    per_seed: dict[str, Any] = {}
    best_steps: list[str] = []
    for seed, (run, _), arm_audit in zip(seeds, arms, audited, strict=True):
        evaluations: dict[str, Any] = {}
        for step in ("0", *reference_steps):
            summary = dict(arm_audit["evaluations"][step])
            summary["exact_task_ids"] = _exact_task_ids(run["evaluations"][step])
            evaluations[step] = summary
        best_step = max(
            ("0", *reference_steps),
            key=lambda value: _checkpoint_rank(value, evaluations[value]),
        )
        best_steps.append(best_step)
        per_seed[str(seed)] = {
            "best_checkpoint": int(best_step),
            "evaluations": evaluations,
        }

    aggregate: dict[str, Any] = {}
    for step in ("0", *reference_steps):
        summaries = [arm_audit["evaluations"][step] for arm_audit in audited]
        total_tasks = sum(int(value["exact_tasks"]) for value in summaries)
        total_rows = sum(int(value["exact_rows"]) for value in summaries)
        total_seconds = sum(float(value["selection_wall_seconds"]) for value in summaries)
        max_seconds = max(float(value["selection_wall_seconds"]) for value in summaries)
        task_sets = [set(per_seed[str(seed)]["evaluations"][step]["exact_task_ids"]) for seed in seeds]
        aggregate[step] = {
            "exact_task_observations": total_tasks,
            "possible_task_observations": len(seeds) * len(reference_dev or []),
            "exact_query_observations": total_rows,
            "possible_query_observations": len(seeds)
            * len(reference_query_keys or []),
            "mean_exact_tasks_per_seed": total_tasks / len(seeds),
            "mean_exact_rows_per_seed": total_rows / len(seeds),
            "total_selection_gpu_seconds": total_seconds,
            "parallel_selection_wall_seconds": max_seconds,
            "exact_tasks_per_gpu_hour": total_tasks * 3600.0 / total_seconds,
            "stable_exact_task_ids": sorted(set.intersection(*task_sets)),
            "union_exact_task_ids": sorted(set.union(*task_sets)),
        }

    consensus = len(set(best_steps)) == 1
    consensus_step = int(best_steps[0]) if consensus else None
    if not consensus:
        decision_status = "inconclusive_requires_third_training_seed"
    elif consensus_step == 0:
        decision_status = "no_opsd_checkpoint_beats_base"
    elif consensus_step == 50:
        decision_status = "endpoint_peak_requires_extended_curve"
    else:
        decision_status = "consensus_candidate_requires_label_safe_opencode_gate"
    return {
        "status": "complete",
        "objective": "two_seed_opsd_learning_curve_comparison",
        "query_labels_used_for_training": False,
        "development_labels_in_model_prompt": False,
        "training_seeds": seeds,
        "split_seed": reference_split_seed,
        "dev_task_ids": reference_dev,
        "checkpoints": [int(value) for value in reference_steps],
        "per_seed": per_seed,
        "aggregate": aggregate,
        "screen_decision": {
            "seed_rankings_agree": consensus,
            "consensus_checkpoint": consensus_step,
            "status": decision_status,
            "selection_order": [
                "exact_tasks",
                "exact_query_rows",
                "training_plus_merged_evaluation_seconds",
            ],
            "note": (
                "Base participates in selection. A consensus interior checkpoint is only a dev-screen "
                "candidate; a consensus endpoint at 50 requires extension before an optimum claim."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        nargs=2,
        metavar=("RUN_JSON", "PROTOCOL_JSON"),
        required=True,
        help="Repeat for each independently seeded arm.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = [(_load(Path(run_path)), _load(Path(protocol_path))) for run_path, protocol_path in args.arm]
    result = compare(arms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(
        "OPSD curve comparison complete: "
        f"status={result['screen_decision']['status']} "
        f"checkpoint={result['screen_decision']['consensus_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
