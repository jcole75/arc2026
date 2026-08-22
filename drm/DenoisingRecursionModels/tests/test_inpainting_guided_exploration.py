from __future__ import annotations

import pytest
import torch

from scripts.analyze_drm_inpainting_guided_exploration import (
    sample_hint_activation_steps,
    sample_spatial_hint_mask,
    summarize_all_wrong_rescue,
)


def test_spatial_hint_mask_has_exact_eligible_count_and_is_reproducible() -> None:
    labels = torch.full((2, 16), 2, dtype=torch.long)
    labels[1, [0, 3, 12, 15]] = -100
    first = sample_spatial_hint_mask(
        labels,
        fraction=0.25,
        grid_size=4,
        generator=torch.Generator().manual_seed(91),
    )
    second = sample_spatial_hint_mask(
        labels,
        fraction=0.25,
        grid_size=4,
        generator=torch.Generator().manual_seed(91),
    )

    assert torch.equal(first, second)
    assert first.sum(dim=1).tolist() == [4, 3]
    assert not first[labels.eq(-100)].any()


def test_spatial_hint_mask_forms_one_connected_chunk_on_dense_canvas() -> None:
    selected = sample_spatial_hint_mask(
        torch.full((1, 25), 2, dtype=torch.long),
        fraction=0.40,
        grid_size=5,
        generator=torch.Generator().manual_seed(7),
    )[0].reshape(5, 5)
    cells = {tuple(value) for value in torch.nonzero(selected).tolist()}
    reached = {next(iter(cells))}
    while True:
        expanded = reached | {
            (row + delta_row, column + delta_column)
            for row, column in reached
            for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if (row + delta_row, column + delta_column) in cells
        }
        if expanded == reached:
            break
        reached = expanded
    assert reached == cells


def test_spatial_hint_mask_excludes_non_color_tokens() -> None:
    labels = torch.tensor([[0, 1, 2, 11, 12, -100, 3, 4, 0]])
    selected = sample_spatial_hint_mask(
        labels,
        fraction=1.0,
        grid_size=3,
        generator=torch.Generator().manual_seed(3),
    )
    assert selected.tolist() == [
        [False, False, True, True, False, False, True, True, False]
    ]


def test_hint_activation_steps_only_draw_declared_boundaries() -> None:
    steps = sample_hint_activation_steps(
        100,
        rollout_steps=16,
        boundary_fractions=(0.25, 0.50, 0.75),
        generator=torch.Generator().manual_seed(22),
    )
    assert set(steps.tolist()) == {4, 8, 11}


def test_all_wrong_rescue_is_conditioned_on_original_inactive_groups() -> None:
    metrics = summarize_all_wrong_rescue(
        torch.tensor([0, 1, 0, 0, 1, 1, 0, 0], dtype=torch.float32),
        torch.tensor([0.5, 1.0, 0.2, 0.3, 1.0, 1.0, 0.4, 0.6]),
        torch.tensor([True, False, False, True]),
        group_size=2,
    )
    assert metrics == pytest.approx(
        {
            "baseline_all_wrong_groups": 2,
            "rescue_fraction_among_baseline_all_wrong": 0.5,
            "trajectory_exact_among_baseline_all_wrong": 0.25,
            "cell_accuracy_among_baseline_all_wrong": 0.625,
        }
    )


def test_all_wrong_rescue_handles_no_inactive_base_groups() -> None:
    metrics = summarize_all_wrong_rescue(
        torch.tensor([1, 0, 1, 1], dtype=torch.float32),
        torch.ones(4),
        torch.tensor([False, False]),
        group_size=2,
    )
    assert metrics["baseline_all_wrong_groups"] == 0
    assert metrics["rescue_fraction_among_baseline_all_wrong"] == 0.0


@pytest.mark.parametrize("fraction", (0.0, -0.1, 1.1, float("nan")))
def test_spatial_hint_mask_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="hint fraction"):
        sample_spatial_hint_mask(
            torch.full((1, 4), 2, dtype=torch.long),
            fraction=fraction,
            grid_size=2,
            generator=torch.Generator().manual_seed(1),
        )
