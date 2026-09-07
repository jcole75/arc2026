from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from select_nvarc_qwen2b_groupwise_horizon import (  # noqa: E402
    endpoint_requires_extension,
    selection_key,
)


def record(steps: int, exact: int, cell: float, seconds: float = 1.0) -> dict[str, float | int]:
    return {
        "steps": steps,
        "exact_task_count": exact,
        "macro_best_attempt_cell_accuracy": cell,
        "ttt_seconds": seconds,
    }


def test_endpoint_extension_uses_exact_then_cell_quality() -> None:
    assert endpoint_requires_extension([record(512, 5, 0.7), record(1024, 6, 0.6)])
    assert endpoint_requires_extension([record(512, 6, 0.7), record(1024, 6, 0.71)])
    assert not endpoint_requires_extension([record(512, 6, 0.7), record(1024, 6, 0.7)])
    assert not endpoint_requires_extension([record(512, 6, 0.7), record(1024, 5, 0.9)])


def test_selection_prefers_quality_then_speed_then_shorter_horizon() -> None:
    candidates = [
        record(256, 6, 0.7, 100),
        record(512, 6, 0.71, 200),
        record(1024, 6, 0.71, 190),
    ]
    assert min(candidates, key=selection_key)["steps"] == 1024
    candidates[-1]["ttt_seconds"] = 200
    assert min(candidates, key=selection_key)["steps"] == 512
