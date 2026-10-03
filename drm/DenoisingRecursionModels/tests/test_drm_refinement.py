from __future__ import annotations

import pytest
import torch
from torch import nn
from types import SimpleNamespace

from pretrain import (
    TrainState,
    _attach_self_generated_error_controls,
    _external_refinement_draft_from_labels,
    _scale_drm_refinement_timesteps,
    _select_drm_refinement_mask,
)


def test_random_refinement_mask_has_exact_count_across_full_canvas() -> None:
    tokens = torch.tensor(
        [
            [1, 2, 3, 4, 0, 0],
            [5, 6, 0, 0, 0, 0],
        ]
    )
    logits = torch.zeros(2, 6, 8)
    torch.manual_seed(7)

    selected = _select_drm_refinement_mask(
        tokens,
        logits,
        mask_token_id=7,
        fraction=0.5,
        mode="random",
    )

    assert selected.sum(dim=1).tolist() == [3, 3]
    # Predicted padding is deliberately editable so shape can change.
    assert selected[tokens == 0].any()


def test_confidence_refinement_selects_least_confident_canvas_cells() -> None:
    tokens = torch.tensor([[1, 2, 3, 0]])
    logits = torch.zeros(1, 4, 6)
    logits[0, 0, 1] = 9.0
    logits[0, 1, 2] = 1.0
    logits[0, 2, 3] = 5.0
    logits[0, 3, 0] = 9.0

    selected = _select_drm_refinement_mask(
        tokens,
        logits,
        mask_token_id=5,
        fraction=1 / 3,
        mode="confidence",
    )

    assert selected.tolist() == [[False, True, True, False]]


def test_stochastic_confidence_refinement_is_seeded_and_biases_low_quality() -> None:
    tokens = torch.ones(256, 4, dtype=torch.long)
    logits = torch.zeros(256, 4, 6)
    # Position zero is highly certain; the other positions retain low,
    # indistinguishable confidence.  With a cold sampling temperature the
    # certain token should almost never be selected for correction.
    logits[:, 0, 1] = 9.0

    torch.manual_seed(23)
    first = _select_drm_refinement_mask(
        tokens,
        logits,
        mask_token_id=5,
        fraction=0.25,
        mode="stochastic_confidence",
        sampling_temperature=0.05,
    )
    torch.manual_seed(23)
    second = _select_drm_refinement_mask(
        tokens,
        logits,
        mask_token_id=5,
        fraction=0.25,
        mode="stochastic_confidence",
        sampling_temperature=0.05,
    )

    assert torch.equal(first, second)
    assert first.sum(dim=1).eq(1).all()
    assert not first[:, 0].any()
    # Sampling is genuinely stochastic across the three low-confidence cells.
    assert first[:, 1:].sum(dim=0).gt(0).all()


def test_prism_refinement_selects_lowest_learned_quality() -> None:
    tokens = torch.tensor([[1, 2, 3, 0]])
    logits = torch.zeros(1, 4, 6)
    quality_logits = torch.tensor([[7.0, -4.0, -2.0, 5.0]])

    selected = _select_drm_refinement_mask(
        tokens,
        logits,
        mask_token_id=5,
        fraction=0.5,
        mode="prism_quality",
        quality_scores=quality_logits,
    )

    assert selected.tolist() == [[False, True, True, False]]


def test_prism_refinement_requires_matching_quality_scores() -> None:
    with pytest.raises(ValueError, match="quality scores"):
        _select_drm_refinement_mask(
            torch.ones(1, 4, dtype=torch.long),
            torch.zeros(1, 4, 6),
            mask_token_id=5,
            fraction=0.25,
            mode="prism_quality",
        )


@pytest.mark.parametrize("temperature", [0.0, -0.1, float("nan")])
def test_refinement_mask_rejects_invalid_sampling_temperature(
    temperature: float,
) -> None:
    with pytest.raises(ValueError, match="temperature"):
        _select_drm_refinement_mask(
            torch.ones(1, 2, dtype=torch.long),
            torch.zeros(1, 2, 3),
            mask_token_id=2,
            fraction=0.5,
            mode="stochastic_confidence",
            sampling_temperature=temperature,
        )


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.1])
def test_refinement_mask_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        _select_drm_refinement_mask(
            torch.ones(1, 2, dtype=torch.long),
            torch.zeros(1, 2, 3),
            mask_token_id=2,
            fraction=fraction,
            mode="random",
        )


def test_refinement_timesteps_start_at_partial_noise_and_keep_horizon() -> None:
    scaled = _scale_drm_refinement_timesteps(
        [1000, 750, 250, 1],
        fraction=0.25,
        num_train_timesteps=1000,
    )

    assert scaled == [250, 188, 62, 1]
    assert len(scaled) == 4


def test_external_refinement_draft_restores_padding_tokens() -> None:
    labels = torch.tensor([[1, 2, -100, 11, -100]])

    draft = _external_refinement_draft_from_labels(labels)

    assert draft.tolist() == [[1, 2, 0, 11, 0]]
    assert labels.tolist() == [[1, 2, -100, 11, -100]]


class _FakeScheduler:
    noise_type = "uniform"
    num_train_timesteps = 1000

    @staticmethod
    def get_mask_ratios(timesteps: torch.Tensor) -> torch.Tensor:
        return timesteps.to(torch.float32) / 1000


class _FakeDraftBase(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = SimpleNamespace(masking_scheduler=_FakeScheduler())
        self.config = SimpleNamespace(mask_token_id=5)


class _FakeDraftLossHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _FakeDraftBase()
        self.masked_input = None

    def initial_carry(self, batch):
        self.masked_input = batch["drm_training_initial_tokens"].clone()
        return object()

    def forward(self, *, carry, batch, return_keys):
        assert return_keys == ["logits"]
        logits = torch.zeros(*batch["labels"].shape, 6)
        logits[..., 2] = 4.0
        logits[..., 5] = 20.0  # MASK must be excluded from the clean draft.
        return carry, torch.tensor(0.0), {}, {"logits": logits}, torch.tensor(True)


def _self_error_config(*, probability: float = 1.0, mode: str = "draft"):
    return SimpleNamespace(
        seed=17,
        arch=SimpleNamespace(
            self_generated_error_training=True,
            self_generated_error_probability=probability,
            self_generated_error_min_mask_ratio=0.5,
            self_generated_error_max_mask_ratio=0.5,
            self_generated_error_mode=mode,
            discrete_diffusion_init=True,
        ),
    )


def test_self_generated_error_control_replaces_masks_with_clean_draft_tokens() -> None:
    model = _FakeDraftLossHead()
    state = TrainState(
        model=model,
        optimizers=[],
        optimizer_lrs=[],
        carry=None,
        step=9,
        total_steps=20,
    )
    labels = torch.tensor(
        [[2, 3, 3, 2, 3, 2, 3, 2], [3, 3, 2, 2, 3, 3, 2, 2]]
    )
    batch = {"labels": labels.clone()}

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        _self_error_config(), state, batch, rank=0
    )

    mask = batch["drm_training_initial_mask"]
    assert mask.any()
    assert model.masked_input is not None
    assert model.masked_input[mask].eq(5).all()
    assert batch["drm_training_initial_tokens"][mask].eq(2).all()
    assert not batch["drm_training_initial_tokens"].eq(5).any()
    assert torch.equal(
        batch["drm_training_initial_tokens"][~mask], labels[~mask]
    )
    assert metrics["self_generated_error_active"].item() == 2
    assert metrics["self_generated_error_applied"].item() == 2
    assert metrics["self_generated_error_rate"].item() > 0
    assert auxiliary_loss is None


def test_inactive_self_generated_error_control_has_stable_metric_schema() -> None:
    model = _FakeDraftLossHead()
    state = TrainState(model, [], [], None, 9, 20)
    batch = {"labels": torch.ones(2, 8, dtype=torch.long)}

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        _self_error_config(probability=0.0), state, batch, rank=1
    )

    assert set(metrics) == {
        "self_generated_error_active",
        "self_generated_error_applied",
        "self_generated_error_mask_fraction",
        "self_generated_error_rate",
        "self_generated_error_draft_masked_accuracy",
        "self_generated_error_draft_valid_accuracy",
        "self_generated_error_visible_error_rate",
        "self_generated_error_full_draft_fraction",
        "self_generated_error_denoising_loss",
    }
    assert all(value.item() == 0 for value in metrics.values())
    assert auxiliary_loss is None
    assert "drm_training_initial_tokens" not in batch


def test_self_generated_compute_control_discards_draft_at_equal_forward_cost() -> None:
    model = _FakeDraftLossHead()
    state = TrainState(model, [], [], None, 9, 20)
    labels = torch.full((2, 8), 3, dtype=torch.long)
    batch = {"labels": labels.clone()}

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        _self_error_config(mode="compute_control"),
        state,
        batch,
        rank=0,
    )

    mask = batch["drm_training_initial_mask"]
    assert model.masked_input is not None
    assert torch.equal(batch["drm_training_initial_tokens"], model.masked_input)
    assert batch["drm_training_initial_tokens"][mask].eq(5).all()
    assert metrics["self_generated_error_active"].item() == 2
    assert metrics["self_generated_error_applied"].item() == 0
    assert auxiliary_loss is None


def test_proseco_mode_corrects_a_stop_gradient_full_draft() -> None:
    model = _FakeDraftLossHead()
    state = TrainState(model, [], [], None, 9, 20)
    labels = torch.tensor(
        [[2, 3, 3, 2, 3, 2, 3, 2], [3, 3, 2, 2, 3, 3, 2, 2]]
    )
    batch = {"labels": labels.clone()}

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        _self_error_config(mode="proseco"), state, batch, rank=0
    )

    assert model.masked_input is not None
    assert model.masked_input.eq(5).any()
    assert batch["drm_training_initial_tokens"].eq(2).all()
    assert not batch["drm_training_initial_mask"].any()
    assert batch["self_generated_error_mask"].any()
    assert metrics["self_generated_error_applied"].item() == 2
    assert metrics["self_generated_error_full_draft_fraction"].item() == 2
    assert metrics["self_generated_error_visible_error_rate"].item() > 0
    assert auxiliary_loss is not None


def test_dual_denoise_control_matches_two_loss_bearing_forwards() -> None:
    model = _FakeDraftLossHead()
    state = TrainState(model, [], [], None, 9, 20)
    batch = {"labels": torch.full((2, 8), 3, dtype=torch.long)}

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        _self_error_config(mode="dual_denoise_control"),
        state,
        batch,
        rank=0,
    )

    assert model.masked_input is not None
    assert torch.equal(batch["drm_training_initial_tokens"], model.masked_input)
    assert torch.equal(
        batch["drm_training_initial_mask"], batch["self_generated_error_mask"]
    )
    assert metrics["self_generated_error_applied"].item() == 0
    assert metrics["self_generated_error_full_draft_fraction"].item() == 0
    assert auxiliary_loss is not None
