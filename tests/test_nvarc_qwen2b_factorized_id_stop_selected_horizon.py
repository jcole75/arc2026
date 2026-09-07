from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_qwen2b_factorized_id_stop_selected_horizon import selection_key  # noqa: E402


def row(prompt_steps: int, exact: int, cell: float, seconds: float) -> dict:
    return {"prompt_steps": prompt_steps, "ttt_seconds": seconds, "score": {"exact_task_count": exact, "macro_best_attempt_cell_accuracy": cell}}


def test_id_stop_selection_prioritizes_quality_then_speed_then_fewer_updates() -> None:
    rows = [row(8, 6, 0.60, 100), row(32, 7, 0.59, 120), row(64, 7, 0.61, 150)]
    assert min(rows, key=selection_key)["prompt_steps"] == 64
    rows = [row(8, 7, 0.61, 100), row(32, 7, 0.61, 100)]
    assert min(rows, key=selection_key)["prompt_steps"] == 8


def test_id_stop_launcher_contains_short_and_long_candidates() -> None:
    launcher = (ROOT / "scripts/run_local_nvarc_qwen2b_factorized_id_stop_selected_horizon.sh").read_text(encoding="utf-8")
    assert "for value in 8 32 64 128 256" in launcher
    assert "(( value <= STEPS ))" in launcher
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in launcher
    assert "touch \"${RUN_ROOT}/FRONTIER_COMPLETE\"" in launcher
