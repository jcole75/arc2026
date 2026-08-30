from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.summarize_active_token_experiment import (
    collect_summary,
    render_markdown,
    write_summary,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _training_report(loss: float) -> dict:
    return {
        "adaptation": {
            "optimizer_steps": 250,
            "trainable_parameter_count": 100,
            "last_train_metrics": {
                "train/lm_loss": loss,
                "train/accuracy": 0.5,
                "train/exact_accuracy": 0.1,
            },
        },
        "memory": {
            "cuda_peak_allocated_gib": 1.0,
            "cuda_peak_reserved_gib": 2.0,
        },
        "runtime_seconds": {"total": 30.0},
        "source": {"checkpoint": "source"},
    }


def _evaluation(
    loss: float,
    accuracy: float,
    pass1: float,
    pass2: float | None = None,
    pass32: float | None = None,
) -> dict:
    pass2 = pass1 if pass2 is None else pass2
    pass32 = pass2 if pass32 is None else pass32
    return {
        "step": 250,
        "metrics": {
            "all": {
                "lm_loss": loss,
                "accuracy": accuracy,
                "exact_accuracy": pass1,
            },
            "ARC/pass@1": pass1,
            "ARC/pass@2": pass2,
            "ARC/pass@32": pass32,
        },
        "benchmark": {
            "evaluation_seconds": 10.0,
            "cuda_peak_reserved_gib": 1.5,
        },
    }


def _candidate_diagnostics(ranks: dict[str, int | None]) -> dict:
    return {
        "format_version": 1,
        "pass_Ks": [1, 2, 32],
        "submission_K": 2,
        "queries": [
            {
                "task_name": f"arc1_smallest20::{task}",
                "query_index": 0,
                "correct_rank": rank,
                "ranked_candidates": [],
            }
            for task, rank in ranks.items()
        ],
    }


def test_summary_collects_runs_and_primary_contrast(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "preflight_manifest.json",
        {
            "experiment_fingerprint": "fingerprint",
            "dataset": {"path": str(tmp_path / "data")},
        },
    )
    _write_json(
        tmp_path / "data" / "identifiers.json",
        ["<blank>", "arc1_smallest20::task_a", "arc1_smallest20::task_b"],
    )
    for arm, loss, accuracy, pass1, pass2, pass32 in (
        ("dense", 1.2, 0.50, 0.00, 0.00, 0.00),
        ("option_loop", 1.0, 0.55, 0.50, 0.50, 0.50),
        ("active_token", 0.8, 0.60, 0.50, 1.00, 1.00),
    ):
        arm_root = tmp_path / "pilot" / "seed42" / arm
        _write_json(
            arm_root / "finetune_report.json",
            _training_report(loss),
        )
        _write_json(
            arm_root / "evaluation" / "step_250" / "metrics.json",
            _evaluation(loss, accuracy, pass1, pass2, pass32),
        )
        ranks = (
            {"task_a": 1, "task_b": 2}
            if arm == "active_token"
            else {"task_a": 1, "task_b": None}
            if arm == "option_loop"
            else {"task_a": None, "task_b": None}
        )
        diagnostics = _candidate_diagnostics(ranks)
        _write_json(
            arm_root
            / "evaluation"
            / "step_250"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json",
            diagnostics,
        )
        prediction_path = (
            arm_root / "evaluation" / "step_250" / "predictions" / "all_preds.pt"
        )
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        arm_losses = {
            "dense": [1.2, 1.1],
            "option_loop": [1.0, 0.9],
            "active_token": [0.8, 0.7],
        }
        torch.save(
            {
                "per_example_lm_loss": torch.tensor(arm_losses[arm]),
                "per_example_cell_accuracy": torch.tensor(
                    {
                        "dense": [0.4, 0.5],
                        "option_loop": [0.5, 0.6],
                        "active_token": [0.7, 0.8],
                    }[arm]
                ),
                "puzzle_identifiers": torch.tensor([1, 2]),
            },
            prediction_path,
        )
    _write_json(
        tmp_path
        / "pilot"
        / "seed42"
        / "active_token"
        / "oracle_opcode_0"
        / "step_250"
        / "metrics.json",
        _evaluation(0.9, 0.58, 0.05),
    )

    summary = collect_summary(tmp_path)

    assert summary["completeness"] == {
        "training_run_count": 3,
        "evaluation_count": 4,
        "primary_comparison_count": 1,
        "task_level_comparison_count": 1,
    }
    comparison = summary["primary_comparisons"][0]
    assert comparison["lm_loss_delta"] == pytest.approx(-0.2)
    assert comparison["cell_accuracy_delta"] == pytest.approx(0.05)
    assert comparison["pass@1_delta"] == pytest.approx(0.0)
    paired_loss = comparison["task_level"]["lm_loss"]
    assert paired_loss["candidate_minus_control"] == pytest.approx(-0.2)
    paired_cell = comparison["task_level"]["cell_accuracy"]
    assert paired_cell["candidate_minus_control"] == pytest.approx(0.2)
    pass2 = comparison["task_level"]["exact"]["pass@2"]
    assert pass2["mcnemar"]["candidate_only"] == 1
    assert pass2["unique_active_token"] == ["task_b"]
    oracle = [
        row for row in summary["evaluations"] if row["kind"] == "oracle_opcode_0"
    ]
    assert len(oracle) == 1

    markdown = render_markdown(summary)
    assert "Active-Token DRM Experiment Ledger" in markdown
    assert "active_token" in markdown
    assert "Promotion is intentionally not automated" in markdown

    json_path, markdown_path = write_summary(summary, tmp_path)
    assert json_path.is_file()
    assert markdown_path.is_file()


def test_summary_requires_preflight_manifest(tmp_path: Path) -> None:
    try:
        collect_summary(tmp_path)
    except FileNotFoundError as exc:
        assert "preflight manifest missing" in str(exc)
    else:
        raise AssertionError("missing manifest should fail closed")
