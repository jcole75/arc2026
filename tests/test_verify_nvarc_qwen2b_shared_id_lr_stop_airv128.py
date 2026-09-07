from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_nvarc_qwen2b_shared_id_lr_stop_airv128 import (  # noqa: E402
    LOSS_ABS_TOL,
    LOSS_REL_TOL,
    expected_arms,
    select_shared,
)


def test_airv128_uses_the_complete_matched_frontier() -> None:
    arms = expected_arms()

    assert len(arms) == 22
    assert sum(recipe[0] == "shared" for recipe in arms.values()) == 20
    assert arms["no_id_s64_db64"] == ("none", None, 0)
    assert arms["factorized_selected_plr1e3_ps8_db64"] == (
        "factorized",
        1e-3,
        8,
    )


def test_airv128_selection_prefers_exact_then_macro() -> None:
    records = [
        {
            "arm": arm,
            "mode": mode,
            "prompt_learning_rate": learning_rate,
            "prompt_steps": steps,
            "task_hits": 0,
            "macro_best_attempt_cell_accuracy": 0.1,
            "ttt_seconds": 10.0,
        }
        for arm, (mode, learning_rate, steps) in expected_arms().items()
    ]
    shared = [row for row in records if row["mode"] == "shared"]
    shared[0].update(task_hits=2, macro_best_attempt_cell_accuracy=0.6)
    shared[1].update(task_hits=2, macro_best_attempt_cell_accuracy=0.7)

    assert select_shared(records)["arm"] == shared[1]["arm"]


def test_airv128_selection_prefers_fewer_id_updates_after_accuracy_ties() -> None:
    records = [
        {
            "arm": arm,
            "mode": mode,
            "prompt_learning_rate": learning_rate,
            "prompt_steps": steps,
            "task_hits": 2 if mode == "shared" else 0,
            "macro_best_attempt_cell_accuracy": 0.7 if mode == "shared" else 0.1,
            "ttt_seconds": 10.0,
        }
        for arm, (mode, learning_rate, steps) in expected_arms().items()
    ]

    selected = select_shared(records)

    assert selected["prompt_steps"] == 4


def test_airv128_prelabel_loss_tolerance_is_bounded() -> None:
    assert LOSS_REL_TOL == 0.15
    assert LOSS_ABS_TOL == 0.03
