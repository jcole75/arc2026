from __future__ import annotations

import importlib.util
from pathlib import Path


PATH = Path(__file__).parents[2] / "scripts/analyze_arc2_task_feature_predictability.py"
SPEC = importlib.util.spec_from_file_location("task_predictability", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_task_features_use_only_visible_task_data() -> None:
    task = {
        "train": [
            {"input": [[0, 1], [0, 1]], "output": [[1], [1]]},
            {"input": [[2]], "output": [[2, 2]]},
        ],
        "test": [{"input": [[0, 0, 1]]}],
    }
    result = MODULE.task_features(task)
    assert result["train_pairs"] == 2
    assert result["test_queries"] == 1
    assert result["visible_cells"] == 12
    assert result["distinct_colors"] == 3
    assert result["train_shape_change_fraction"] == 1


def test_ordering_utility_rewards_early_points() -> None:
    task_ids = ["a", "b", "c"]
    scores = {"a": 1.0, "b": 0.0, "c": 0.0}
    feature = {"a": 1.0, "b": 2.0, "c": 3.0}
    assert MODULE.ordering_utility(task_ids, scores, feature, False) == 1.0
    assert MODULE.ordering_utility(task_ids, scores, feature, True) == 1 / 3
