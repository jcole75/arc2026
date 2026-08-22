from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_w2048_dev50_ttt_lr_sweep import summarize


def _write_run(root: Path, lr: float, cells: list[float]) -> None:
    root.mkdir(parents=True)
    rows = []
    for step, cell in zip((50, 100, 200, 400, 800), cells, strict=True):
        checkpoint = root / f"step_{step}"
        if step == 200:
            checkpoint.touch()
        rows.append(
            {
                "tag": f"short_step{step}",
                "kind": "new_short_curve",
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": str(step),
                "optimizer_steps": step,
                "effective_ttt_examples": step * 60,
                "combined": {"pass@2": 0.0},
                "arc15_hard20": {"pass@2": 0.0},
                "arc2_holdout30": {"pass@2": 0.0, "pass@8": 0.0},
                "cell_accuracy": cell,
                "shape_accuracy": 0.1,
            }
        )
    for tag, kind, examples in (
        ("pretrain_ttt0", "pretraining_source", 0),
        ("prior_102k", "prior_corrected_endpoint", 102_217),
    ):
        rows.append(
            {
                "tag": tag,
                "kind": kind,
                "checkpoint": str(root.parent / tag),
                "checkpoint_sha256": tag,
                "optimizer_steps": 0,
                "effective_ttt_examples": examples,
                "combined": {"pass@2": 0.3 if tag == "prior_102k" else 0.0},
                "arc15_hard20": {"pass@2": 0.6 if tag == "prior_102k" else 0.0},
                "arc2_holdout30": {
                    "pass@2": 0.1 if tag == "prior_102k" else 0.0,
                    "pass@8": 0.1 if tag == "prior_102k" else 0.0,
                },
                "cell_accuracy": 0.84 if tag == "prior_102k" else 0.3,
                "shape_accuracy": 0.1,
            }
        )
    (root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "airv": 8,
                "evaluation_scope": "reduced dev50 only: ARC-1.5 hard20 plus ARC-2 holdout30",
                "learning_rate": lr,
                "rows": rows,
            }
        )
    )


def test_summarizer_distinguishes_measured_and_available_best(tmp_path: Path) -> None:
    first, second = tmp_path / "lr1", tmp_path / "lr2"
    _write_run(first, 1e-4, [0.1, 0.2, 0.9, 0.3, 0.4])
    _write_run(second, 3e-5, [0.1, 0.2, 0.8, 0.3, 0.4])

    result = summarize([first, second])

    assert result["best_short_measured"]["learning_rate"] == 1e-4
    assert result["best_short_measured"]["optimizer_steps"] == 200
    assert result["best_short_available"]["learning_rate"] == 1e-4
    assert result["best_short_available"]["checkpoint_available"] is True
    assert result["overall_winner"]["tag"] == "prior_102k"
    assert len(result["rows"]) == 10


def test_summarizer_rejects_duplicate_lr_and_reference_drift(tmp_path: Path) -> None:
    first, second = tmp_path / "lr1", tmp_path / "lr2"
    _write_run(first, 3e-5, [0.1] * 5)
    _write_run(second, 3e-5, [0.1] * 5)
    with pytest.raises(ValueError, match="duplicate learning rate"):
        summarize([first, second])

    data = json.loads((second / "summary.json").read_text())
    data["learning_rate"] = 6e-5
    next(row for row in data["rows"] if row["tag"] == "prior_102k")[
        "checkpoint_sha256"
    ] = "drift"
    (second / "summary.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reference drift"):
        summarize([first, second])
