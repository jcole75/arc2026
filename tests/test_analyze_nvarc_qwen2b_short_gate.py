from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_qwen2b_short_gate as analyzer  # noqa: E402


def arm(name: str, batch: int, exact: int, cell: float, speed: float, memory: int = 100) -> dict:
    return {
        "arm": name,
        "train_batch_size": batch,
        "prompt_enabled": "id" in name,
        "conditioning_checkpoint": "projection" if "projection" in name else None,
        "exact_task_count": exact,
        "macro_best_attempt_cell_accuracy": cell,
        "ttt_examples_per_second": speed,
        "max_ttt_peak_allocated_bytes": memory,
    }


def test_select_prioritizes_solve_quality_then_speed() -> None:
    result = analyzer.select(
        {
            "frontier_complete": True,
            "arms": [
                arm("b1", 1, 2, 0.50, 3.0),
                arm("b1_id", 1, 2, 0.49, 3.1),
                arm("b1_id_projection", 1, 2, 0.48, 3.2),
                arm("fast_bad_id", 16, 1, 0.90, 10.0),
                arm("quality", 16, 2, 0.51, 8.0),
                arm("faster_tie", 16, 2, 0.51, 9.0),
            ],
        }
    )

    assert result["status"] == "complete"
    assert result["selected_batch16"]["arm"] == "faster_tie"
    assert result["selected_batch16_no_id"]["arm"] == "faster_tie"
    assert result["selected_batch16_factorized"]["arm"] == "fast_bad_id"
    assert result["selected_batch1_no_id"]["arm"] == "b1"
    assert result["selected_batch1_factorized"]["arm"] == "b1_id"
    assert result["selected_batch1_factorized_projection"]["arm"] == "b1_id_projection"
    assert result["batch16_exact_preserved_on_gate"] is True
    assert result["batch16_ttt_speedup_vs_reference"] == 3.0
