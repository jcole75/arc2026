from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

sys.modules.setdefault("joblib", SimpleNamespace(load=lambda *args, **kwargs: None))

try:
    from src.modules.pipeline_orchestrator import _attempted_task_keys_for_scoring
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.pipeline_orchestrator import _attempted_task_keys_for_scoring  # type: ignore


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
