from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from drm_optimizers import split_muon_parameters
from models.adversarial_assistant import (
    AdversarialAssistantRecurrence,
    gradient_reverse,
)
from models.losses import ACTLossHeadV2
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)
from pretrain import (
    _attach_adversarial_assistant_controls,
    _attach_elastic_recurrence_controls,
    _upgrade_checkpoint_to_recurrence_assistants,
)


def _config(**updates: object) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
        batch_size=2,
        seq_len=9,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=2,
        hidden_size=16,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=1,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=0,
        discrete_diffusion_init=True,
    )
    return config.model_copy(update=updates)


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(311)
    return {
        "inputs": torch.randint(2, 12, (2, 9), generator=generator),
        "labels": torch.randint(2, 12, (2, 9), generator=generator),
        "puzzle_identifiers": torch.zeros(2, dtype=torch.long),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


def test_gradient_reversal_is_forward_identity_and_flips_backward() -> None:
    values = torch.tensor([1.0, -2.0], requires_grad=True)
    reversed_values = gradient_reverse(values, 0.25)
    torch.testing.assert_close(reversed_values, values, rtol=0, atol=0)
    reversed_values.sum().backward()
    torch.testing.assert_close(
        values.grad,
        torch.tensor([-0.25, -0.25]),
        rtol=0,
        atol=0,
    )


def test_attack_is_bounded_and_never_touches_prefix_tokens() -> None:
    module = AdversarialAssistantRecurrence(
        hidden_size=8,
        prefix_tokens=2,
        rank=4,
        mode="attack_only",
        norm_eps=1e-5,
    )
    with torch.no_grad():
        module.adversary.up.weight.fill_(0.2)
    hidden = torch.randn(3, 7, 8)
    attacked, diagnostics = module.apply_adversary(
        hidden,
        attack_mask=torch.tensor([True, False, True]),
        epsilon=0.05,
        grl_weight=0.25,
    )
    torch.testing.assert_close(attacked[:, :2], hidden[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(attacked[1], hidden[1], rtol=0, atol=0)
    assert diagnostics["perturbation_relative_rms"] <= 0.05 + 1e-6


@pytest.mark.parametrize(("epsilon", "grl_weight"), ((0.05, 0.25), (0.0, 0.0)))
def test_zero_initialized_adversary_has_finite_warmup_gradients(
    epsilon: float,
    grl_weight: float,
) -> None:
    module = AdversarialAssistantRecurrence(
        hidden_size=8,
        prefix_tokens=1,
        rank=4,
        mode="attack_only",
        norm_eps=1e-5,
    )
    attacked, _ = module.apply_adversary(
        torch.randn(2, 6, 8),
        attack_mask=torch.tensor([True, True]),
        epsilon=epsilon,
        grl_weight=grl_weight,
    )
    attacked.square().mean().backward()
    assert module.adversary.up.weight.grad is not None
    assert torch.isfinite(module.adversary.up.weight.grad).all()
    assert module.adversary.down.weight.grad is not None
    assert torch.isfinite(module.adversary.down.weight.grad).all()


def test_attack_rejects_nonboolean_mask_and_nonfinite_coefficients() -> None:
    module = AdversarialAssistantRecurrence(
        hidden_size=8,
        prefix_tokens=1,
        rank=4,
        mode="attack_only",
        norm_eps=1e-5,
    )
    hidden = torch.randn(2, 6, 8)
    with pytest.raises(ValueError, match="boolean"):
        module.apply_adversary(
            hidden,
            attack_mask=torch.ones(2),
            epsilon=0.05,
            grl_weight=0.25,
        )
    with pytest.raises(ValueError, match="finite"):
        module.apply_adversary(
            hidden,
            attack_mask=torch.ones(2, dtype=torch.bool),
            epsilon=float("nan"),
            grl_weight=0.25,
        )


def test_assistant_starts_exactly_neutral_but_is_retained_for_eval() -> None:
    module = AdversarialAssistantRecurrence(
        hidden_size=8,
        prefix_tokens=1,
        rank=4,
        mode="assistant_only",
        norm_eps=1e-5,
    )
    hidden = torch.randn(2, 6, 8)
    module.eval()
    neutral, diagnostics = module.apply_assistant(hidden)
    torch.testing.assert_close(neutral, hidden, rtol=0, atol=0)
    assert diagnostics["correction_rms"] == 0
    with torch.no_grad():
        module.assistant.up.weight.fill_(0.1)
    repaired, _ = module.apply_assistant(hidden)
    assert not torch.equal(repaired, hidden)


def test_attack_controls_are_deterministic_and_do_not_advance_global_rng() -> None:
    config = SimpleNamespace(
        seed=41,
        arch=SimpleNamespace(adversarial_assistant_mode="aar", L_cycles=3),
    )
    state = SimpleNamespace(step=17)
    torch.manual_seed(97)
    expected_after = torch.rand(1)
    torch.manual_seed(97)
    first = {"inputs": torch.zeros(2, 5, dtype=torch.long)}
    _attach_adversarial_assistant_controls(config, state, first, rank=0)
    actual_after = torch.rand(1)
    torch.testing.assert_close(actual_after, expected_after, rtol=0, atol=0)
    second = {"inputs": torch.zeros(2, 5, dtype=torch.long)}
    _attach_adversarial_assistant_controls(config, state, second, rank=0)
    torch.testing.assert_close(
        first["adversarial_assistant_attack_uniforms"],
        second["adversarial_assistant_attack_uniforms"],
        rtol=0,
        atol=0,
    )
    assert first["adversarial_assistant_train_step"].tolist() == [17, 17]


@pytest.mark.parametrize(("step", "depth"), ((1, 2), (3, 4), (5, 6), (8, 4)))
def test_attack_controls_follow_exact_resume_elastic_depth(
    step: int,
    depth: int,
) -> None:
    config = SimpleNamespace(
        seed=41,
        arch=SimpleNamespace(
            adversarial_assistant_mode="attack_only",
            L_cycles=4,
            elastic_recurrence_depths=(2, 3, 4, 5, 6),
            elastic_intermediate_loss_weight=0.0,
            elastic_ilsd_weight=0.0,
        ),
    )
    state = SimpleNamespace(step=step)
    first = {"inputs": torch.zeros(2, 5, dtype=torch.long)}
    _attach_elastic_recurrence_controls(config, state, first)
    _attach_adversarial_assistant_controls(config, state, first, rank=0)
    assert first["elastic_recurrence_depth"].tolist() == [depth, depth]
    assert first["adversarial_assistant_attack_uniforms"].shape == (2, depth)

    resumed = {"inputs": torch.zeros(2, 5, dtype=torch.long)}
    _attach_elastic_recurrence_controls(config, state, resumed)
    _attach_adversarial_assistant_controls(config, state, resumed, rank=0)
    torch.testing.assert_close(
        first["adversarial_assistant_attack_uniforms"],
        resumed["adversarial_assistant_attack_uniforms"],
        rtol=0,
        atol=0,
    )


def test_attack_rejects_noncoherent_elastic_depth_batch() -> None:
    config = SimpleNamespace(
        seed=41,
        arch=SimpleNamespace(
            adversarial_assistant_mode="attack_only",
            L_cycles=4,
        ),
    )
    batch = {
        "inputs": torch.zeros(2, 5, dtype=torch.long),
        "elastic_recurrence_depth": torch.tensor([2, 3]),
    }
    with pytest.raises(ValueError, match="batch-coherent"):
        _attach_adversarial_assistant_controls(
            config,
            SimpleNamespace(step=1),
            batch,
            rank=0,
        )


@pytest.mark.parametrize("mode", ("assistant_only", "attack_only", "aar"))
def test_checkpoint_upgrade_keeps_old_model_logits_exact(mode: str) -> None:
    source = _loss_model(_config())
    target = _loss_model(_config(adversarial_assistant_mode=mode))
    upgraded = _upgrade_checkpoint_to_recurrence_assistants(
        source.state_dict(),
        target,
    )
    target.load_state_dict(upgraded, strict=True)
    source.eval()
    target.eval()
    batch = _batch()
    with torch.no_grad():
        _, _, _, source_outputs, _ = source(
            carry=source.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, target_outputs, _ = target(
            carry=target.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
    assert source_outputs is not None and target_outputs is not None
    torch.testing.assert_close(
        target_outputs["logits"], source_outputs["logits"], rtol=0, atol=0
    )


def test_aar_parameters_use_auxiliary_adam_not_muon() -> None:
    model = RecursiveReasoningModel(
        _config(adversarial_assistant_mode="aar").model_dump()
    )
    muon, auxiliary = split_muon_parameters(model)
    muon_ids = {id(parameter) for parameter in muon}
    auxiliary_ids = {id(parameter) for parameter in auxiliary}
    for name, parameter in model.named_parameters():
        if "adversarial_assistant" in name:
            assert id(parameter) in auxiliary_ids
            assert id(parameter) not in muon_ids


def test_aar_training_accepts_prefixless_batches_and_has_finite_gradient() -> None:
    model = _loss_model(_config(adversarial_assistant_mode="aar"))
    batch = _batch()
    batch["adversarial_assistant_attack_uniforms"] = torch.zeros(2, 1)
    batch["adversarial_assistant_train_step"] = torch.full(
        (2,), 250, dtype=torch.long
    )
    model.train()
    _, loss, _, _, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=("logits",),
    )
    loss.backward()
    gradient = model.model.core.adversarial_assistant.adversary.up.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()


def test_innovation_checkpoint_upgrade_and_reconstruction_only_loss() -> None:
    source = _loss_model(_config())
    target = _loss_model(
        _config(
            observed_innovation_assistant=True,
            observed_innovation_rank=4,
            observed_innovation_feedback=False,
        )
    )
    upgraded = _upgrade_checkpoint_to_recurrence_assistants(
        source.state_dict(),
        target,
    )
    target.load_state_dict(upgraded, strict=True)

    batch = _batch()
    source.eval()
    target.eval()
    with torch.no_grad():
        _, _, _, source_outputs, _ = source(
            carry=source.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, target_outputs, _ = target(
            carry=target.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
    assert source_outputs is not None and target_outputs is not None
    torch.testing.assert_close(
        target_outputs["logits"], source_outputs["logits"], rtol=0, atol=0
    )

    target.train()
    _, loss, metrics, _, _ = target(
        carry=target.initial_carry(batch),
        batch=batch,
        return_keys=("logits",),
    )
    assert loss.requires_grad
    assert metrics["observed_innovation_calls"] > 0
    assert metrics["observed_innovation_aux_loss"] > 0
    loss.backward()
    predictor_grad = (
        target.model.core.observed_innovation_assistant.predictor_up.weight.grad
    )
    assert predictor_grad is not None and torch.isfinite(predictor_grad).all()
    assert (
        target.model.core.observed_innovation_assistant.assistant_up.weight.grad
        is None
    )


def test_innovation_feedback_runs_at_eval_and_ignores_special_tokens() -> None:
    source = _loss_model(_config())
    target = _loss_model(
        _config(
            observed_innovation_assistant=True,
            observed_innovation_rank=4,
            observed_innovation_feedback=True,
        )
    )
    target.load_state_dict(
        _upgrade_checkpoint_to_recurrence_assistants(source.state_dict(), target),
        strict=True,
    )
    with torch.no_grad():
        target.model.core.observed_innovation_assistant.assistant_up.weight.fill_(
            0.1
        )
    batch = _batch()
    batch["inputs"] = torch.tensor(
        [[0, 1, 12, 2, 3, 0, 1, 12, 4], [12, 0, 1, 5, 6, 7, 12, 1, 0]]
    )
    source.eval()
    target.eval()
    with torch.no_grad():
        _, _, _, source_outputs, _ = source(
            carry=source.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, target_outputs, _ = target(
            carry=target.initial_carry(batch),
            batch=batch,
            return_keys=(
                "logits",
                "observed_innovation_observed_cell_fraction",
                "observed_innovation_calls",
            ),
        )
    assert source_outputs is not None and target_outputs is not None
    assert target_outputs["observed_innovation_calls"] > 0
    torch.testing.assert_close(
        target_outputs["observed_innovation_observed_cell_fraction"],
        torch.tensor(6 / 18),
    )
    assert not torch.equal(target_outputs["logits"], source_outputs["logits"])
