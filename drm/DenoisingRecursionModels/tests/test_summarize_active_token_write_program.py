from __future__ import annotations

import json
from pathlib import Path

from scripts.summarize_active_token_write_program import summarize


def test_program_stops_when_first_confirmation_eliminates_all_sites(
    tmp_path: Path,
) -> None:
    screen = tmp_path / "screen.json"
    confirmation = tmp_path / "confirm.json"
    screen.write_text(
        json.dumps(
            {
                "screen_decision": {
                    "passing_candidates": ["write_c0_m0_t3"]
                }
            }
        ),
        encoding="utf-8",
    )
    confirmation.write_text(
        json.dumps(
            {
                "eval_seed": 4242,
                "screen_decision": {"passing_candidates": []},
                "candidates": [
                    {
                        "name": "write_c0_m0_t3",
                        "mean_lm_gain": -0.01,
                        "mean_cell_accuracy_gain": 0.0,
                        "positive_task_fraction": 0.3,
                        "task_lm_bootstrap": {},
                        "screen_gate": {"passed": False},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = summarize(screen, [confirmation])

    assert summary["sequential_futility"] is True
    assert summary["surviving_candidates"] == []
    assert summary["imitation_authorized"] is False
    assert "stop for futility" in summary["decision"]
