from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

sys.modules.setdefault("joblib", SimpleNamespace(load=lambda *args, **kwargs: None))

try:
    from src.modules.pipeline_orchestrator import _attempted_task_keys_for_scoring, _rebuild_aggregated_predictions
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.pipeline_orchestrator import _attempted_task_keys_for_scoring, _rebuild_aggregated_predictions  # type: ignore


def test_attempted_task_keys_for_scoring_filters_to_nonempty_predictions():
    aggregated_predictions = {
        "task_a_0": [{"final_decoded_grid": [[1]]}],
        "task_b_0": [],
        "task_c_0": [{"final_decoded_grid": [[2]]}],
    }

    attempted = _attempted_task_keys_for_scoring(
        aggregated_predictions,
        ["task_a_0", "task_b_0", "task_d_0", "task_c_0"],
    )

    assert attempted == ["task_a_0", "task_c_0"]


def test_attempted_task_keys_for_scoring_returns_empty_when_submission_empty():
    attempted = _attempted_task_keys_for_scoring(
        {"task_a_0": [], "task_b_0": []},
        ["task_a_0", "task_b_0"],
    )

    assert attempted == []


def test_rebuild_aggregated_predictions_preserves_enabled_model_candidates_by_split_key():
    per_model_store = {
        0: {
            "task_a_0": ["qwen-a0"],
            "task_a_1": ["qwen-a1"],
            "task_b_0": [],
        },
        1: {
            "task_a_0": ["codet5-a0"],
            "task_a_1": ["codet5-a1"],
            "task_b_0": ["codet5-b0"],
        },
    }

    rebuilt = _rebuild_aggregated_predictions(
        per_model_store,
        [True, True],
        1,
        ["task_a_0", "task_a_1", "task_b_0"],
    )

    assert rebuilt == {
        "task_a_0": ["qwen-a0", "codet5-a0"],
        "task_a_1": ["qwen-a1", "codet5-a1"],
        "task_b_0": ["codet5-b0"],
    }


def test_rebuild_aggregated_predictions_excludes_disabled_later_models():
    per_model_store = {
        0: {"task_a_0": ["qwen-a0"]},
        1: {"task_a_0": ["codet5-a0"]},
    }

    rebuilt = _rebuild_aggregated_predictions(
        per_model_store,
        [True, False],
        1,
        ["task_a_0"],
    )

    assert rebuilt == {"task_a_0": ["qwen-a0"]}
