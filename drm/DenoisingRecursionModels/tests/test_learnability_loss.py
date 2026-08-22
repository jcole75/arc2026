from types import SimpleNamespace

import pytest
import torch

from models.losses import (
    learnability_informed_valid_mask,
    softmax_cross_entropy,
)
from pretrain import _attach_learnability_controls


def _ordered_gold_logits() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Gold class 0 becomes monotonically easier from cell 0 to cell 3.
    margins = torch.tensor((-3.0, -1.0, 1.0, 3.0))
    logits = torch.stack((margins, torch.zeros_like(margins)), dim=-1)
    logits = logits.unsqueeze(0).repeat(3, 1, 1)
    labels = torch.zeros((3, 4), dtype=torch.long)
    valid = torch.ones_like(labels, dtype=torch.bool)
    return logits, labels, valid


def test_lift3_selects_hard_random_and_easy_cells_by_time() -> None:
    logits, labels, valid = _ordered_gold_logits()
    random_scores = torch.tensor(
        (
            (0.1, 0.2, 0.3, 0.4),
            (0.1, 0.9, 0.8, 0.2),
            (0.1, 0.2, 0.3, 0.4),
        )
    )
    selected, metrics = learnability_informed_valid_mask(
        logits,
        labels,
        valid,
        torch.tensor((0.25, 0.50, 0.75)),
        random_scores,
        mode="lift3",
    )

    assert selected[0].tolist() == [True, False, False, False]
    assert selected[1].tolist() == [False, True, True, False]
    assert selected[2].tolist() == [False, True, True, True]
    assert metrics["learnability_hard_mode_fraction"].item() == 1
    assert metrics["learnability_random_mode_fraction"].item() == 1
    assert metrics["learnability_easy_mode_fraction"].item() == 1
    assert metrics["learnability_selected_fraction"].item() == pytest.approx(1.5)


def test_random_matched_uses_identical_cardinality_without_confidence() -> None:
    logits, labels, valid = _ordered_gold_logits()
    random_scores = torch.tensor(
        ((0.8, 0.1, 0.2, 0.3),) * 3,
    )
    selected, metrics = learnability_informed_valid_mask(
        logits,
        labels,
        valid,
        torch.tensor((0.25, 0.50, 0.75)),
        random_scores,
        mode="random_matched",
    )

    assert selected.sum(dim=-1).tolist() == [1, 2, 3]
    assert selected[:, 0].all()
    assert metrics["learnability_random_mode_fraction"].item() == 3
    assert metrics["learnability_easy_mode_fraction"].item() == 0
    assert metrics["learnability_hard_mode_fraction"].item() == 0


def test_learnability_selection_ignores_padding_and_keeps_one_target() -> None:
    logits = torch.zeros((1, 4, 2))
    labels = torch.tensor(((0, 1, -100, -100),))
    valid = labels != -100
    selected, _ = learnability_informed_valid_mask(
        logits,
        labels,
        valid,
        torch.tensor((0.0,)),
        torch.tensor(((0.1, 0.2, 1.0, 1.0),)),
        mode="random_matched",
    )
    assert selected.sum().item() == 1
    assert not selected[0, 2:].any()


def test_softmax_cross_entropy_honors_an_explicit_valid_mask() -> None:
    logits = torch.tensor((((4.0, 0.0), (0.0, 4.0)),))
    labels = torch.tensor(((0, 0),))
    valid = torch.tensor(((True, False),))
    loss = softmax_cross_entropy(logits, labels, valid_mask=valid)
    assert loss[0, 0].item() < 0.1
    assert loss[0, 1].item() == 0


def test_learnability_random_scores_are_exact_resume_deterministic() -> None:
    config = SimpleNamespace(
        seed=7,
        arch=SimpleNamespace(
            learnability_loss_mode="lift3",
            learnability_vanilla_coefficient=3.0,
        ),
    )
    state = SimpleNamespace(step=123)
    batch_a = {"labels": torch.zeros((2, 5), dtype=torch.long)}
    batch_b = {"labels": torch.zeros((2, 5), dtype=torch.long)}
    torch.manual_seed(91)
    rng_before = torch.random.get_rng_state().clone()
    _attach_learnability_controls(config, state, batch_a, rank=0)
    torch.testing.assert_close(
        torch.random.get_rng_state(), rng_before, rtol=0, atol=0
    )
    _attach_learnability_controls(config, state, batch_b, rank=0)
    torch.testing.assert_close(
        batch_a["learnability_random_scores"],
        batch_b["learnability_random_scores"],
        rtol=0,
        atol=0,
    )

    state.step += 1
    batch_c = {"labels": torch.zeros((2, 5), dtype=torch.long)}
    _attach_learnability_controls(config, state, batch_c, rank=0)
    assert not torch.equal(
        batch_a["learnability_random_scores"],
        batch_c["learnability_random_scores"],
    )
