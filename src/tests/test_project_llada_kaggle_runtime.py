from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


PATH = Path(__file__).parents[2] / "scripts/project_llada_kaggle_runtime.py"
SPEC = importlib.util.spec_from_file_location("project_llada_kaggle_runtime", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def task(size: int) -> dict:
    grid = [[0] * size for _ in range(size)]
    return {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}]}


def test_projection_and_balanced_scheduler() -> None:
    challenges = {"a": task(1), "b": task(2), "c": task(3), "d": task(4)}
    schedule = {
        "checkpoint": 16,
        "tasks": [
            {"task_id": task_id, "seconds": seconds}
            for task_id, seconds in zip(challenges, [10, 20, 30, 40], strict=True)
        ],
    }
    result = MODULE.project(
        challenges,
        schedule,
        workers=2,
        hidden_tasks=8,
        speed_multipliers=[2.0],
        setup_seconds=100,
    )
    assert result["single_gpu_reference_seconds"] == 100
    assert result["scenarios"][0]["projected_wall_seconds"] == 300
    balanced = result["retrospective_reference_schedule"]["balanced_visible_cells_sjf"]
    assert sorted(task_id for shard in balanced["shards"] for task_id in shard) == sorted(challenges)
    assert balanced["makespan_seconds"] == 60
