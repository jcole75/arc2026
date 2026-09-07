from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nvarc_qwen2b_groupwise_shared_airv128_group30 as verifier  # noqa: E402


def record(
    arm: str,
    mode: str,
    *,
    exact: int,
    macro: float,
    updates: int,
    seconds: float,
) -> dict:
    return {
        "arm": arm,
        "mode": mode,
        "score": {
            "exact_task_count": exact,
            "macro_best_attempt_cell_accuracy": macro,
        },
        "global_optimizer_updates": updates,
        "ttt_seconds": seconds,
    }


def test_preregistration_has_independent_no_id_and_id_horizons() -> None:
    no_id_horizons = {
        values[4] for values in verifier.RECIPES.values() if values[0] == "none"
    }
    shared_horizons = {
        values[4] for values in verifier.RECIPES.values() if values[0] == "shared"
    }
    assert no_id_horizons == {128, 192}
    assert shared_horizons == {64, 96}


def test_more_no_id_steps_win_when_they_solve_more_tasks() -> None:
    records = [
        record("no_id_128", "none", exact=2, macro=0.60, updates=128, seconds=10),
        record("no_id_192", "none", exact=3, macro=0.55, updates=192, seconds=20),
        record("shared_64", "shared", exact=9, macro=0.90, updates=64, seconds=5),
    ]
    assert verifier.best(records, "none")["arm"] == "no_id_192"


def test_longer_id_horizon_wins_on_macro_before_compute_tiebreak() -> None:
    records = [
        record("shared_64", "shared", exact=3, macro=0.60, updates=64, seconds=10),
        record("shared_96", "shared", exact=3, macro=0.61, updates=96, seconds=15),
    ]
    assert verifier.best(records, "shared")["arm"] == "shared_96"


def test_fewer_updates_are_used_only_after_accuracy_ties() -> None:
    records = [
        record("no_id_192", "none", exact=3, macro=0.60, updates=192, seconds=8),
        record("no_id_128", "none", exact=3, macro=0.60, updates=128, seconds=20),
    ]
    assert verifier.best(records, "none")["arm"] == "no_id_128"


def test_no_id_and_shared_selection_pools_do_not_cross() -> None:
    records = [
        record("no_id", "none", exact=1, macro=0.40, updates=128, seconds=10),
        record("shared", "shared", exact=10, macro=1.0, updates=64, seconds=5),
    ]
    assert verifier.best(records, "none")["arm"] == "no_id"
    assert verifier.best(records, "shared")["arm"] == "shared"
