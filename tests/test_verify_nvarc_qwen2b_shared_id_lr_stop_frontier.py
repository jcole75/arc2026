from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_nvarc_qwen2b_shared_id_lr_stop_frontier import (  # noqa: E402
    expected_arms,
    select_shared,
)


def test_shared_id_frontier_covers_learning_rate_and_stopping_grid() -> None:
    arms = expected_arms()

    assert len(arms) == 22
    assert arms["no_id_s64_db64"] == ("none", None, 0)
    assert arms["factorized_selected_plr1e3_ps8_db64"] == (
        "factorized",
        1e-3,
        8,
    )
    shared = [recipe for recipe in arms.values() if recipe[0] == "shared"]
    assert len(shared) == 20
    assert {recipe[1] for recipe in shared} == {1e-4, 3e-4, 1e-3, 3e-3}
    assert {recipe[2] for recipe in shared} == {4, 8, 16, 32, 64}


def test_shared_id_selection_prioritizes_exact_then_macro_then_fewer_updates() -> None:
    records = []
    for arm, (mode, learning_rate, steps) in expected_arms().items():
        records.append(
            {
                "arm": arm,
                "mode": mode,
                "prompt_learning_rate": learning_rate,
                "prompt_steps": steps,
                "task_hits": 0,
                "macro_best_attempt_cell_accuracy": 0.1,
                "ttt_seconds": 10.0,
            }
        )
    shared = [row for row in records if row["mode"] == "shared"]
    shared[0].update(task_hits=2, macro_best_attempt_cell_accuracy=0.6)
    shared[1].update(task_hits=2, macro_best_attempt_cell_accuracy=0.7)
    shared[2].update(task_hits=2, macro_best_attempt_cell_accuracy=0.7)

    selected = select_shared(records)

    expected = min(
        (shared[1], shared[2]),
        key=lambda row: (row["prompt_steps"], row["ttt_seconds"], row["arm"]),
    )
    assert selected["arm"] == expected["arm"]
