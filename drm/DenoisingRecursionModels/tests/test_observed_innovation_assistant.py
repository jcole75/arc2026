from __future__ import annotations

import pytest
import torch

from models.observed_innovation_assistant import (
    ObservedCellInnovationAssistant,
)


HIDDEN_SIZE = 8


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(31)
    hidden_states = torch.randn(2, 6, HIDDEN_SIZE, generator=generator)
    observed_embeddings = torch.randn(
        2,
        6,
        HIDDEN_SIZE,
        generator=generator,
    )
    observed_mask = torch.tensor(
        ((True, False, True, False, False, True), (False,) * 6),
        dtype=torch.bool,
    )
    return hidden_states, observed_embeddings, observed_mask


def _module(**updates) -> ObservedCellInnovationAssistant:
    arguments = {
        "hidden_size": HIDDEN_SIZE,
        "rank": 4,
        "reconstruction_weight": 0.01,
        "feedback_enabled": True,
    }
    arguments.update(updates)
    torch.manual_seed(17)
    return ObservedCellInnovationAssistant(**arguments)


def test_innovation_assistant_is_an_exact_noop_at_initialization() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()

    output = module(hidden_states, observed_embeddings, observed_mask)

    torch.testing.assert_close(
        output.hidden_states,
        hidden_states,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        output.diagnostics["assistant_correction_rms"],
        torch.tensor(0.0),
        rtol=0,
        atol=0,
    )
    assert output.reconstruction_loss_per_example.shape == (2,)
    torch.testing.assert_close(
        output.reconstruction_loss_per_example[1],
        torch.tensor(0.0),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        output.auxiliary_loss_per_example,
        output.reconstruction_loss_per_example * 0.01,
    )
    assert torch.isfinite(output.reconstruction_loss_per_example).all()
    for value in output.diagnostics.values():
        assert torch.isfinite(value).all()


def test_reconstruction_only_keeps_the_same_auxiliary_signal_without_feedback() -> None:
    innovation = _module(feedback_enabled=True)
    reconstruction_only = _module(feedback_enabled=False)
    reconstruction_only.load_state_dict(innovation.state_dict())
    hidden_states, observed_embeddings, observed_mask = _inputs()

    innovation_output = innovation(
        hidden_states,
        observed_embeddings,
        observed_mask,
    )
    control_output = reconstruction_only(
        hidden_states,
        observed_embeddings,
        observed_mask,
    )

    torch.testing.assert_close(
        innovation_output.reconstruction_loss_per_example,
        control_output.reconstruction_loss_per_example,
    )
    torch.testing.assert_close(
        control_output.hidden_states,
        hidden_states,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        control_output.diagnostics["feedback_enabled"],
        torch.tensor(0.0),
    )


def test_unobserved_embeddings_cannot_change_loss_or_feedback() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()
    changed_embeddings = observed_embeddings.clone()
    changed_embeddings[~observed_mask] += 10_000

    baseline = module(hidden_states, observed_embeddings, observed_mask)
    changed = module(hidden_states, changed_embeddings, observed_mask)

    torch.testing.assert_close(
        baseline.reconstruction_loss_per_example,
        changed.reconstruction_loss_per_example,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        baseline.hidden_states,
        changed.hidden_states,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        baseline.diagnostics["innovation_rms"],
        changed.diagnostics["innovation_rms"],
        rtol=0,
        atol=0,
    )


def test_feedback_is_masked_to_observed_cells_after_learning() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()
    with torch.no_grad():
        module.assistant_up.weight.fill_(0.25)

    output = module(hidden_states, observed_embeddings, observed_mask)
    changed = output.hidden_states - hidden_states

    torch.testing.assert_close(
        changed[~observed_mask],
        torch.zeros_like(changed[~observed_mask]),
        rtol=0,
        atol=0,
    )
    assert torch.count_nonzero(changed[observed_mask]) > 0


def test_predictor_is_trained_by_observed_only_reconstruction_loss() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()
    hidden_states.requires_grad_()
    observed_embeddings.requires_grad_()

    output = module(hidden_states, observed_embeddings, observed_mask)
    output.reconstruction_loss_per_example.sum().backward()

    assert module.predictor_up.weight.grad is not None
    assert torch.count_nonzero(module.predictor_up.weight.grad) > 0
    # The supervised embedding target is detached rather than being pulled by
    # the auxiliary reconstruction objective.
    assert observed_embeddings.grad is None


def test_task_feedback_cannot_train_the_predictor_as_a_free_form_controller() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()

    output = module(hidden_states, observed_embeddings, observed_mask)
    output.hidden_states.sum().backward()

    # Feedback consumes a detached innovation.  The zero-start assistant can
    # learn from task loss, while the predictor remains governed by its masked
    # reconstruction target rather than a free-form answer-loss shortcut.
    assert module.predictor_up.weight.grad is None
    assert module.assistant_up.weight.grad is not None
    assert torch.count_nonzero(module.assistant_up.weight.grad) > 0


@pytest.mark.parametrize(
    ("arguments", "match"),
    (
        ({"hidden_size": 0}, "hidden_size"),
        ({"hidden_size": HIDDEN_SIZE, "rank": 0}, "rank"),
        (
            {"hidden_size": HIDDEN_SIZE, "reconstruction_weight": -0.1},
            "nonnegative",
        ),
    ),
)
def test_constructor_rejects_invalid_parameters(
    arguments: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        ObservedCellInnovationAssistant(**arguments)


def test_forward_rejects_nonboolean_or_misaligned_masks() -> None:
    module = _module()
    hidden_states, observed_embeddings, observed_mask = _inputs()
    with pytest.raises(ValueError, match="boolean"):
        module(hidden_states, observed_embeddings, observed_mask.to(torch.long))
    with pytest.raises(ValueError, match="observed_mask"):
        module(hidden_states, observed_embeddings, observed_mask[:, :-1])
