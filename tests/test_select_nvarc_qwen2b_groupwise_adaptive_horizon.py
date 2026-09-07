from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from select_nvarc_qwen2b_groupwise_adaptive_horizon import selection_key  # noqa: E402


def record(steps: int, exact: int, cell: float, seconds: float) -> dict[str, float | int]:
    return {"steps": steps, "exact_task_count": exact, "macro_best_attempt_cell_accuracy": cell, "ttt_seconds": seconds}


def test_final_selection_keeps_best_earlier_horizon() -> None:
    rows = [record(64, 7, 0.60, 100), record(1024, 6, 0.80, 500), record(2048, 6, 0.81, 900)]
    assert min(rows, key=selection_key)["steps"] == 64


def test_final_selection_uses_speed_then_steps_after_quality() -> None:
    rows = [record(512, 7, 0.70, 200), record(1024, 7, 0.70, 190), record(2048, 7, 0.70, 190)]
    assert min(rows, key=selection_key)["steps"] == 1024


def test_gh200_driver_accepts_every_frontier_horizon() -> None:
    driver = (ROOT / "scripts/run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh").read_text(encoding="utf-8")
    assert "assert ns in (32,48,64,80,96,128,256,512,1024,2048,4096)" in driver
