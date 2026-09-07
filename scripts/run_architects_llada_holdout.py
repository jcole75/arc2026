#!/usr/bin/env python3
"""Challenges-only Fraser LLaDA holdout generator.

The generator process has no solutions argument. Test rows may contain only
an input grid. A separate scorer opens solutions after generation freezes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.architects_llada_runner import run_architects_llada_subset  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def panel_task_ids(panel: dict[str, Any]) -> list[str]:
    task_ids = [str(value) for value in panel.get("task_ids") or panel.get("dev_task_ids") or []]
    if not task_ids:
        raise ValueError("panel has no task_ids")
    return task_ids


def challenges_only(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    train = []
    for row in task.get("train") or []:
        if not is_grid(row.get("input")) or not is_grid(row.get("output")):
            raise ValueError(f"invalid train pair in {task_id}")
        train.append({"input": row["input"], "output": row["output"]})
    tests = []
    for index, row in enumerate(task.get("test") or []):
        if set(row) != {"input"}:
            raise ValueError(f"test output key present: {task_id}/{index}")
        if not is_grid(row.get("input")):
            raise ValueError(f"invalid test input in {task_id}/{index}")
        tests.append({"input": row["input"]})
    if not tests:
        raise ValueError(f"no test queries in {task_id}")
    return {"train": train, "test": tests}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def grids_from_prediction(payload: Any) -> list[list[list[int]]]:
    grids: list[list[list[int]]] = []
    rows = payload if isinstance(payload, list) else [payload]
    for row in rows:
        if isinstance(row, dict):
            for grid in row.get("predecoded_grids") or []:
                if is_grid(grid):
                    grids.append(grid)
        elif is_grid(row):
            grids.append(row)
    return grids


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    destinations = {action.dest for action in parser._actions}
    if "solutions" in destinations:
        raise SystemExit("this generator does not accept a solutions argument")

    plan = load(args.plan)
    challenges = load(args.challenges)
    task_ids = panel_task_ids(plan["panel"] if "panel" in plan and "task_ids" in plan["panel"] else plan)
    if plan.get("label_safety", {}).get("generator_solution_argument_supported") is not False:
        raise SystemExit("plan must forbid a generator solutions argument")
    expected_queries = int(plan.get("panel", {}).get("query_count") or 0)
    model = plan.get("model") or {}
    all_task_data: dict[str, Any] = {}
    selected_keys: list[str] = []
    query_count = 0
    for task_id in task_ids:
        projected = challenges_only(challenges[task_id], task_id)
        for index, test_row in enumerate(projected["test"]):
            key = f"{task_id}_{index}"
            all_task_data[key] = {
                "train": projected["train"],
                "test": [test_row],
            }
            selected_keys.append(key)
            query_count += 1
    if expected_queries and query_count != expected_queries:
        raise SystemExit(f"query-count mismatch: {query_count} != {expected_queries}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "protocol": plan.get("protocol"),
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "test_outputs_used_for_generation": False,
        "shape_source": "symbolic_from_train_pairs_else_input",
        "task_ids": task_ids,
        "query_count": query_count,
        "plan_sha256": sha256(args.plan),
        "challenges_sha256": sha256(args.challenges),
        "model_path": str(args.model),
    }
    atomic_json(output_dir / "protocol.json", protocol)
    started = time.time()
    settings = {
        "general": {
            "architects_llada_dtype": model.get("dtype", "bf16"),
            "architects_llada_device_map": model.get("device_map", "single_cuda"),
            "architects_llada_disable_flash_attention": bool(
                model.get("disable_flash_attention", False)
            ),
            "architects_llada_recursive_wrapper_source": str(model.get("wrapper_source") or ""),
            "ttt_enabled": False,
        },
        "training": {"seed": 20260830},
        "inference": {
            "architects_llada_recursions": int(model.get("recursions") or 32),
            "architects_llada_infer_augs": int(model.get("infer_augs") or 8),
            "architects_llada_batch_size": int(model.get("batch_size") or 1),
            "architects_llada_num_guesses": int(model.get("num_guesses") or 2),
            "architects_llada_shape_source": "symbolic",
            "architects_llada_shape_fallback": "input",
            "architects_llada_allow_constant_output_shape": True,
        },
    }
    raw_pred, metrics = run_architects_llada_subset(
        model_path=str(args.model),
        all_task_data=all_task_data,
        selected_keys=selected_keys,
        settings=settings,
        run_id=str(plan.get("run_id") or "architects_llada_holdout"),
        run_num=0,
    )
    runner_metrics = metrics["architects_llada_runner"]
    completed_requests = int(runner_metrics.get("completed_request_count") or 0)
    expected_requests = int(runner_metrics.get("request_count") or 0)
    generation_errors = runner_metrics.get("generation_errors") or []
    status = (
        "complete"
        if expected_requests > 0 and completed_requests == expected_requests and not generation_errors
        else "infrastructure_error"
    )
    submission: dict[str, list[dict[str, Any]]] = {task_id: [] for task_id in task_ids}
    for key in selected_keys:
        task_id, index_text = key.rsplit("_", 1)
        index = int(index_text)
        grids = grids_from_prediction(raw_pred.get(key) or [])
        while len(submission[task_id]) <= index:
            submission[task_id].append({"attempt_1": [[0]], "attempt_2": [[0]]})
        attempt_1 = grids[0] if grids else [[0]]
        attempt_2 = grids[1] if len(grids) > 1 else attempt_1
        submission[task_id][index] = {"attempt_1": attempt_1, "attempt_2": attempt_2}
    run = {
        "status": status,
        "query_labels_used_for_training": False,
        "task_ids": task_ids,
        "query_count": query_count,
        "wall_seconds": time.time() - started,
        "metrics": metrics,
    }
    atomic_json(output_dir / "submission.json", submission)
    atomic_json(output_dir / "run.json", run)
    atomic_json(output_dir / "raw_predictions.json", raw_pred)
    marker = "COMPLETE" if status == "complete" else "INFRASTRUCTURE_ERROR"
    (output_dir / marker).write_text(f"{time.time()}\n")
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
