from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.analyze_active_token_write_oracle import analyze


def _write_candidate(
    root: Path,
    name: str,
    losses: list[float],
    cells: list[float],
    residual: float,
) -> None:
    step = root / name / "step_250"
    predictions = step / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "per_example_lm_loss": torch.tensor(losses),
            "per_example_cell_accuracy": torch.tensor(cells),
            "puzzle_identifiers": torch.tensor([1, 1, 2, 2]),
        },
        predictions / "all_preds.pt",
    )
    (step / "metrics.json").write_text(
        json.dumps(
            {
                "metrics": {
                    "all": {
                        "routed_loop_controller_active_token_residual_rms": residual,
                        "routed_loop_controller_active_token_oracle_write_rate": 0.125,
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_analyzer_ranks_gain_and_applies_screen_gate(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "identifiers.json").write_text(
        json.dumps(["<blank>", "arc::a", "arc::b"]), encoding="utf-8"
    )
    (tmp_path / "oracle_manifest.json").write_text(
        json.dumps(
            {"data_path": str(data), "eval_seed": 4242, "max_eval_batches": 1}
        ),
        encoding="utf-8",
    )
    _write_candidate(
        tmp_path, "no_write", [1.0, 1.0, 2.0, 2.0], [0.5] * 4, 0.0
    )
    _write_candidate(
        tmp_path,
        "write_c0_m0_t0",
        [0.99, 0.99, 1.99, 1.99],
        [0.51] * 4,
        1e-5,
    )
    _write_candidate(
        tmp_path,
        "write_c7_m1_t2",
        [1.01, 1.01, 2.01, 2.01],
        [0.49] * 4,
        1e-5,
    )

    summary = analyze(tmp_path, step=250, margin=0.002, bootstrap_samples=500)

    assert summary["candidates"][0]["name"] == "write_c0_m0_t0"
    assert summary["candidates"][0]["screen_gate"]["passed"] is True
    assert summary["screen_decision"]["passing_candidates"] == [
        "write_c0_m0_t0"
    ]
