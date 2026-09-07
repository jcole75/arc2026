from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

import pytest


def load_module() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / "run_architects_llada_kaggle_parallel.py"
    spec = importlib.util.spec_from_file_location("run_architects_llada_kaggle_parallel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def task(size: int = 1) -> dict:
    grid = [[0] * size for _ in range(size)]
    return {
        "train": [{"input": grid, "output": grid}],
        "test": [{"input": grid}],
    }


def primary(grid: list[list[int]]) -> list[dict]:
    return [{"attempt_1": grid, "attempt_2": grid}]


def test_validate_inputs_is_label_safe_and_visible_sjf() -> None:
    challenges = {"large": task(2), "small": task(1)}
    submission = {"large": primary([[2]]), "small": primary([[1]])}

    assert MODULE.validate_inputs(challenges, submission) == ["small", "large"]

    challenges["small"]["test"][0]["output"] = [[9]]
    with pytest.raises(ValueError, match="test label"):
        MODULE.validate_inputs(challenges, submission)


def test_sharding_and_plan_are_deterministic_and_label_safe() -> None:
    assert MODULE.round_robin_shards(["a", "b", "c", "d", "e"], 2) == [
        ["a", "c", "e"],
        ["b", "d"],
    ]
    template = {
        "run_id": "production",
        "protocol": "label-safe",
        "panel": {},
        "interpretation": {"live_training_uses_query_labels": True},
    }
    plan = MODULE.shard_plan(template, ["a", "c"], 0)
    assert plan["panel"]["task_ids"] == ["a", "c"]
    assert plan["interpretation"]["live_training_uses_query_labels"] is False
    assert plan["interpretation"]["live_generation_uses_query_labels"] is False
    assert template["interpretation"]["live_training_uses_query_labels"] is True


def test_balanced_sjf_shards_balance_visible_work_and_keep_short_tasks_first() -> None:
    challenges = {name: task(size) for name, size in zip("abcde", range(1, 6), strict=True)}
    shards = MODULE.balanced_sjf_shards(list(challenges), challenges, 2)
    assert sorted(task_id for shard in shards for task_id in shard) == sorted(challenges)
    for shard in shards:
        costs = [MODULE.visible_task_cost(challenges[task_id]) for task_id in shard]
        assert costs == sorted(costs)
    loads = [
        sum(MODULE.visible_task_cost(challenges[task_id])[0] for task_id in shard)
        for shard in shards
    ]
    assert loads == [87, 78]


def test_merge_preserves_primary_attempt_one_and_uses_llada_attempt_one() -> None:
    production = {
        "a": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
        "b": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    llada = {"b": [{"attempt_1": [[8]], "attempt_2": [[9]]}]}

    merged = MODULE.merge_submission(production, llada)

    assert merged["a"] == production["a"]
    assert merged["b"] == [{"attempt_1": [[3]], "attempt_2": [[8]]}]
    assert production["b"] == [{"attempt_1": [[3]], "attempt_2": [[4]]}]


def test_fixed_second_can_use_preregistered_llada_attempt_two() -> None:
    production = {"a": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}
    llada = {"a": [{"attempt_1": [[8]], "attempt_2": [[9]]}]}

    assert MODULE.merge_submission(
        production,
        llada,
        fixed_second_llada_attempt="attempt_2",
    ) == {"a": [{"attempt_1": [[1]], "attempt_2": [[9]]}]}


def test_eligible_merge_changes_only_preregistered_second_slots() -> None:
    production = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[2]]},
            {"attempt_1": [[3]], "attempt_2": [[4]]},
        ]
    }
    llada = {
        "a": [
            {"attempt_1": [[8]], "attempt_2": [[9]]},
            {"attempt_1": [[7]], "attempt_2": [[6]]},
        ]
    }

    merged = MODULE.merge_submission(
        production,
        llada,
        {
            "a": [
                {"attempt_1": False, "attempt_2": False},
                {"attempt_1": False, "attempt_2": True},
            ]
        },
    )

    assert merged["a"] == [
        {"attempt_1": [[1]], "attempt_2": [[2]]},
        {"attempt_1": [[3]], "attempt_2": [[7]]},
    ]


def test_eligible_slot_validation_is_exact() -> None:
    challenges = {"a": task(), "b": task()}
    value = {
        "a": [{"attempt_1": True, "attempt_2": True}],
        "b": [{"attempt_1": False, "attempt_2": True}],
    }
    assert MODULE.validate_eligible_slots(value, challenges) == value
    with pytest.raises(ValueError, match="task set"):
        MODULE.validate_eligible_slots({"a": [{"attempt_1": True, "attempt_2": True}]}, challenges)


def test_both_eligible_slots_use_both_llada_candidates() -> None:
    production = {"a": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    llada = {"a": [{"attempt_1": [[8]], "attempt_2": [[9]]}]}
    eligible = {"a": [{"attempt_1": True, "attempt_2": True}]}

    assert MODULE.merge_submission(production, llada, eligible) == {"a": [{"attempt_1": [[8]], "attempt_2": [[9]]}]}


def test_prediction_validation_rejects_partial_query_rows() -> None:
    challenges = {"a": task()}
    assert MODULE.valid_llada_rows({"a": [{"attempt_1": [[5]], "attempt_2": [[6]]}]}, challenges, {"a"}) == {
        "a": [{"attempt_1": [[5]], "attempt_2": [[6]]}]
    }
    assert MODULE.valid_llada_rows({"a": []}, challenges, {"a"}) == {}


def test_cli_runs_only_eligible_tasks_and_publishes_atomically(tmp_path: Path) -> None:
    challenges = {"a": task(), "b": task()}
    production = {
        "a": primary([[0]]),
        "b": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    eligible = {
        "a": [{"attempt_1": True, "attempt_2": True}],
        "b": [{"attempt_1": False, "attempt_2": False}],
    }
    plan = {
        "run_id": "integration",
        "protocol": "label-safe",
        "panel": {},
        "interpretation": {},
        "ttt": {"evaluation_checkpoints": [0]},
        "label_safety": {"generator_solution_argument_supported": False},
    }
    paths = {}
    for name, value in (
        ("challenges", challenges),
        ("primary", production),
        ("eligible", eligible),
        ("plan", plan),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value))
        paths[name] = path
    fake_runner = tmp_path / "fake_runner.py"
    fake_runner.write_text(
        "import argparse,json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--plan');p.add_argument('--challenges');p.add_argument('--model')\n"
        "p.add_argument('--initial-adapter');p.add_argument('--output-dir')\n"
        "a=p.parse_args(); plan=json.loads(Path(a.plan).read_text())\n"
        "rows={t:[{'attempt_1':[[8]],'attempt_2':[[9]]}] "
        "for t in plan['panel']['task_ids']}\n"
        "out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)\n"
        "(out/'submission_step_0.json').write_text(json.dumps(rows))\n"
    )
    output = tmp_path / "output"
    scored = tmp_path / "submission.json"

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parents[2] / "scripts/run_architects_llada_kaggle_parallel.py"),
            "--plan-template",
            str(paths["plan"]),
            "--challenges",
            str(paths["challenges"]),
            "--primary-submission",
            str(paths["primary"]),
            "--eligible-slots",
            str(paths["eligible"]),
            "--model",
            str(tmp_path / "model"),
            "--initial-adapter",
            str(tmp_path / "adapter"),
            "--runner",
            str(fake_runner),
            "--python",
            sys.executable,
            "--pythonpath",
            str(tmp_path),
            "--output-dir",
            str(output),
            "--submission-path",
            str(scored),
            "--gpu-indices",
            "0",
            "--checkpoint",
            "0",
            "--deadline-unix",
            str(time.time() + 20),
            "--final-buffer-seconds",
            "1",
            "--poll-seconds",
            "1",
            "--launch-stagger-seconds",
            "0",
        ],
        check=True,
    )

    merged = json.loads((output / "submission.json").read_text())
    receipt = json.loads((output / "run.json").read_text())
    assert json.loads(scored.read_text()) == merged
    assert merged["a"] == [{"attempt_1": [[8]], "attempt_2": [[9]]}]
    assert merged["b"] == production["b"]
    assert receipt["status"] == "complete"
    assert receipt["scheduled_task_count"] == 1
