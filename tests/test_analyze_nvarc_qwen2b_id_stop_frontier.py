from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_qwen2b_id_stop_frontier as analyzer  # noqa: E402


def arm(name: str, mode: str, prompt: bool, exact: int, cell: float, updates: int) -> dict:
    return {
        "arm": name,
        "mode": mode,
        "prompt_enabled": prompt,
        "exact_task_count": exact,
        "macro_best_attempt_cell_accuracy": cell,
        "prompt_optimizer_updates": updates * 5,
        "task_count": 5,
        "ttt_examples_per_second": 3.0,
    }


def test_select_prefers_quality_then_shorter_id_horizon() -> None:
    result = analyzer.select(
        {
            "frontier_complete": True,
            "arms": [
                arm("control", "factorized", False, 1, 0.30, 0),
                arm("shared32", "shared", True, 1, 0.40, 32),
                arm("shared16", "shared", True, 1, 0.40, 16),
                arm("factorized8", "factorized", True, 2, 0.35, 8),
            ],
        }
    )

    assert result["status"] == "complete"
    assert result["best_shared_id"]["arm"] == "shared16"
    assert result["best_id"]["arm"] == "factorized8"
    assert result["id_exact_delta_vs_no_id"] == 1
