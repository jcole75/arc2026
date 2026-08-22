from __future__ import annotations

import torch

from scripts.train_drm_prism_quality import (
    _merge_examples,
    _nucleus_sample,
    prism_quality_gate,
    quality_calibration_metrics,
)


def test_nucleus_sample_respects_top_p_and_is_reproducible() -> None:
    logits = torch.tensor([[8.0, 1.0, 0.0], [0.0, 1.0, 8.0]])
    first = _nucleus_sample(
        logits,
        probability=0.60,
        generator=torch.Generator().manual_seed(7),
    )
    second = _nucleus_sample(
        logits,
        probability=0.60,
        generator=torch.Generator().manual_seed(7),
    )

    assert torch.equal(first, second)
    assert first.tolist() == [0, 2]


def test_quality_metrics_measure_lowest_score_error_retrieval() -> None:
    metrics = quality_calibration_metrics(
        torch.tensor([0.9, 0.1, 0.8, 0.2]),
        torch.tensor([True, False, True, False]),
        torch.tensor([0, 0, 1, 1]),
    )

    assert metrics["auc"] == 1.0
    assert abs(float(metrics["brier"]) - 0.025) < 1e-6
    assert metrics["error_recall_at_one"] == 1.0
    assert metrics["error_precision_at_one"] == 1.0
    assert metrics["groups"] == 2


def test_prism_gate_requires_material_advantage_over_every_baseline() -> None:
    report = {
        "prism": {
            "auc": 0.90,
            "brier": 0.10,
            "positive_cells": 40,
            "negative_cells": 30,
            "error_recall_at_one": 0.80,
        },
        "confidence": {
            "auc": 0.85,
            "brier": 0.15,
            "positive_cells": 40,
            "negative_cells": 30,
            "error_recall_at_one": 0.70,
        },
        "margin": {
            "auc": 0.84,
            "brier": 0.16,
            "positive_cells": 40,
            "negative_cells": 30,
            "error_recall_at_one": 0.73,
        },
    }

    assert prism_quality_gate(report)["passed"] is True
    report["prism"]["error_recall_at_one"] = 0.77
    assert prism_quality_gate(report)["passed"] is False


def test_merge_examples_keeps_batches_as_distinct_remask_groups() -> None:
    def row(group_ids: list[int], task: int) -> dict[str, torch.Tensor]:
        count = len(group_ids)
        return {
            "hidden": torch.zeros(count, 3),
            "correct": torch.ones(count, dtype=torch.bool),
            "generation_probability": torch.ones(count),
            "current_probability": torch.ones(count),
            "margin": torch.ones(count),
            "negative_entropy": torch.ones(count),
            "group_ids": torch.tensor(group_ids),
            "puzzle_identifiers": torch.full((count,), task),
        }

    merged = _merge_examples([row([0, 0, 1], 11), row([0, 1, 1], 22)])

    assert merged["group_ids"].tolist() == [0, 0, 1, 2, 3, 3]
    assert merged["puzzle_identifiers"].tolist() == [11, 11, 11, 22, 22, 22]
