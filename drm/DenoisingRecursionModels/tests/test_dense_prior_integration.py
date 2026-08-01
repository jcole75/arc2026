from __future__ import annotations

from drm_optimizers import split_muon_parameters
from models.losses import ACTLossHeadV2
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
)
from pretrain import _upgrade_checkpoint_to_dense_priors
import pytest
import torch


def _config(**updates) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
        batch_size=4,
        seq_len=16,
        num_puzzle_identifiers=2,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=2,
        L_cycles=1,
        H_layers=0,
        L_layers=2,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=1,
        support_context=True,
        support_encoder_channels=8,
        discrete_diffusion_init=True,
    )
    return config.model_copy(update=updates)


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(619)
    inputs = torch.randint(2, 12, (4, 16), generator=generator)
    labels = torch.randint(2, 12, (4, 16), generator=generator)
    support_inputs = torch.randint(
        2,
        12,
        (4, 2, 16),
        generator=generator,
    )
    # Keep support canvas occupancy aligned while providing nontrivial edits.
    support_labels = (support_inputs - 2 + 1) % 10 + 2
    return {
        "inputs": inputs,
        "labels": labels,
        "puzzle_identifiers": torch.tensor([0, 0, 1, 1]),
        "support_inputs": support_inputs,
        "support_labels": support_labels,
        "support_mask": torch.ones(4, 2, dtype=torch.bool),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"dense_source_fusion_mode": "invalid"}, "fusion_mode"),
        ({"dense_source_fusion_rank": 0}, "must be positive"),
        (
            {"dense_local_contrast_mode": "invalid"},
            "dense_local_contrast_mode",
        ),
        (
            {"dense_input_shape_prior_mode": "invalid"},
            "dense_input_shape_prior_mode",
        ),
        (
            {
                "dense_edit_logit_prior": True,
                "support_context": False,
            },
            "requires support_context",
        ),
        (
            {"dense_edit_logit_prior_mode": "invalid"},
            "dense_edit_logit_prior_mode",
        ),
        (
            {"dense_edit_logit_prior_mode": "identity_copy_only"},
            "requires dense_edit_logit_prior",
        ),
        (
            {
                "dense_grid_rope_residual": True,
                "pos_encodings": "none",
            },
            "requires rope",
        ),
        *(
            (
                {"dense_grid_rope_fixed_mix": invalid_mix},
                "must be -1 or",
            )
            for invalid_mix in (-0.999, -0.5, -0.1, 1.1)
        ),
        (
            {"dense_grid_rope_fixed_mode": "invalid"},
            "fixed_mode",
        ),
        (
            {"dense_grid_rope_fixed_mode": "unit"},
            "requires a fixed mix",
        ),
        (
            {"dense_grid_rope_fixed_amplitude_power": -0.1},
            "must be finite and nonnegative",
        ),
        (
            {"dense_grid_rope_fixed_amplitude_power": 0.5},
            "requires amplitude_1d",
        ),
        (
            {
                "dense_grid_rope_residual": True,
                "dense_grid_rope_fixed_mix": 0.5,
            },
            "mutually exclusive",
        ),
    ),
)
def test_dense_prior_config_validation(
    updates: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        RecursiveReasoningCore(_config(**updates))


@pytest.mark.parametrize("fixed_mix", (-1.0, 0.0, 1.0))
def test_dense_grid_rope_accepts_only_valid_sentinel_or_mix(
    fixed_mix: float,
) -> None:
    RecursiveReasoningCore(
        _config(dense_grid_rope_fixed_mix=fixed_mix)
    )


@pytest.mark.parametrize("power", (0.0, 0.5, 1.0, 2.0))
def test_dense_grid_rope_accepts_amplitude_power(power: float) -> None:
    RecursiveReasoningCore(
        _config(
            dense_grid_rope_fixed_mix=0.5,
            dense_grid_rope_fixed_mode="amplitude_1d",
            dense_grid_rope_fixed_amplitude_power=power,
        )
    )


@pytest.mark.parametrize(
    "target_updates",
    (
        {"dense_grid_rope_residual": True},
        {"dense_edit_logit_prior": True},
        {
            "dense_edit_logit_prior": True,
            "dense_edit_logit_prior_mode": "observed_only_neutral",
        },
        {
            "dense_edit_logit_prior": True,
            "dense_edit_logit_prior_mode": "identity_copy_only",
        },
        {
            "dense_source_fusion_mode": "role_separated",
            "dense_source_fusion_rank": 8,
        },
        {
            "dense_source_fusion_mode": "summed_state",
            "dense_source_fusion_rank": 8,
        },
        {"dense_local_contrast_mode": "grid"},
        {"dense_local_contrast_mode": "permuted_grid"},
        {"dense_local_contrast_mode": "flat_1d"},
        {"dense_input_shape_prior_mode": "full"},
        {"dense_input_shape_prior_mode": "eos_only"},
        {"dense_input_shape_prior_mode": "interior_only"},
        {
            "dense_grid_rope_residual": True,
            "dense_edit_logit_prior": True,
            "dense_source_fusion_mode": "role_separated",
            "dense_source_fusion_rank": 8,
            "dense_local_contrast_mode": "grid",
            "dense_input_shape_prior_mode": "full",
        },
    ),
)
def test_dense_checkpoint_conversion_preserves_exact_logits(
    target_updates: dict,
) -> None:
    dense = _loss_model(_config())
    target = _loss_model(_config(**target_updates))
    dense_state = dense.state_dict()

    upgraded = _upgrade_checkpoint_to_dense_priors(dense_state, target)
    target.load_state_dict(upgraded, strict=True)

    assert upgraded is not dense_state
    for key, value in dense_state.items():
        torch.testing.assert_close(upgraded[key], value, rtol=0, atol=0)

    added = set(upgraded) - set(dense_state)
    assert added
    assert all(
        any(
            marker in key
            for marker in (
                "grid_rope_gate",
                "support_edit_logit_prior.",
                "dense_source_fusion.",
                "dense_local_contrast.",
                "dense_input_shape_prior.",
            )
        )
        for key in added
    )

    batch = _batch()
    dense.eval()
    target.eval()
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, target_outputs, _ = target(
            carry=target.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and target_outputs is not None
    torch.testing.assert_close(
        target_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_fixed_grid_rope_loads_dense_checkpoint_without_new_state() -> None:
    dense = _loss_model(_config())
    fixed = _loss_model(_config(dense_grid_rope_fixed_mix=1.0))
    dense_state = dense.state_dict()

    converted = _upgrade_checkpoint_to_dense_priors(dense_state, fixed)

    assert converted is dense_state
    fixed.load_state_dict(converted, strict=True)
    assert set(fixed.state_dict()) == set(dense_state)
    batch = _batch()
    fixed.eval()
    with torch.no_grad():
        _, _, _, outputs, _ = fixed(
            carry=fixed.initial_carry(batch),
            batch=batch,
            return_keys=("logits", "dense_grid_rope_gate"),
        )
    assert outputs is not None
    assert torch.isfinite(outputs["logits"]).all()
    torch.testing.assert_close(
        outputs["dense_grid_rope_gate"],
        torch.tensor(1.0),
    )


def test_fixed_grid_and_edit_combination_starts_as_grid_only() -> None:
    grid_updates = {
        "dense_grid_rope_fixed_mix": 0.5,
        "dense_grid_rope_fixed_mode": "amplitude_1d",
        "dense_grid_rope_fixed_amplitude_power": 0.25,
    }
    dense = _loss_model(_config())
    grid = _loss_model(_config(**grid_updates))
    combination = _loss_model(
        _config(
            **grid_updates,
            dense_edit_logit_prior=True,
            dense_edit_logit_prior_mode="support_with_copy_fallback",
        )
    )
    upgraded = _upgrade_checkpoint_to_dense_priors(
        dense.state_dict(),
        combination,
    )
    combination.load_state_dict(upgraded, strict=True)
    grid.load_state_dict(dense.state_dict(), strict=True)

    batch = _batch()
    grid.eval()
    combination.eval()
    with torch.no_grad():
        _, _, _, grid_outputs, _ = grid(
            carry=grid.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, combination_outputs, _ = combination(
            carry=combination.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert grid_outputs is not None and combination_outputs is not None
    torch.testing.assert_close(
        combination_outputs["logits"],
        grid_outputs["logits"],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("updates", "marker"),
    (
        ({"dense_grid_rope_residual": True}, "grid_rope_gate"),
        ({"dense_edit_logit_prior": True}, "support_edit_logit_prior."),
        (
            {
                "dense_source_fusion_mode": "role_separated",
                "dense_source_fusion_rank": 8,
            },
            "dense_source_fusion.",
        ),
        (
            {"dense_local_contrast_mode": "grid"},
            "dense_local_contrast.",
        ),
        (
            {"dense_input_shape_prior_mode": "full"},
            "dense_input_shape_prior.",
        ),
    ),
)
def test_dense_prior_upgrader_leaves_partial_families_strict(
    updates: dict,
    marker: str,
) -> None:
    source = _loss_model(_config())
    target = _loss_model(_config(**updates))
    target_state = target.state_dict()
    family_keys = sorted(key for key in target_state if marker in key)
    assert len(family_keys) > 0
    partial_state = dict(source.state_dict())
    partial_state[family_keys[0]] = target_state[family_keys[0]].clone()

    converted = _upgrade_checkpoint_to_dense_priors(
        partial_state,
        target,
    )

    assert converted is partial_state
    if len(family_keys) > 1:
        with pytest.raises(RuntimeError, match="Missing key"):
            target.load_state_dict(converted, strict=True)
    else:
        # A one-tensor family cannot be internally partial. A stale shape is
        # still rejected by strict loading rather than silently replaced.
        converted[family_keys[0]] = torch.zeros(1)
        with pytest.raises(RuntimeError, match="size mismatch"):
            target.load_state_dict(converted, strict=True)


@pytest.mark.parametrize(
    "target_updates",
    (
        {"dense_grid_rope_residual": True},
        {"dense_edit_logit_prior": True},
        {
            "dense_source_fusion_mode": "role_separated",
            "dense_source_fusion_rank": 8,
        },
        {"dense_local_contrast_mode": "grid"},
        {"dense_input_shape_prior_mode": "full"},
    ),
)
def test_dense_prior_modules_do_not_shift_global_rng(
    target_updates: dict,
) -> None:
    seed = 78_125
    torch.manual_seed(seed)
    RecursiveReasoningCore(_config())
    dense_rng_state = torch.random.get_rng_state()

    torch.manual_seed(seed)
    RecursiveReasoningCore(_config(**target_updates))
    target_rng_state = torch.random.get_rng_state()

    torch.testing.assert_close(
        target_rng_state,
        dense_rng_state,
        rtol=0,
        atol=0,
    )


def test_dense_prior_optimizer_partition_keeps_gates_on_adam() -> None:
    model = _loss_model(
        _config(
            dense_grid_rope_residual=True,
            dense_edit_logit_prior=True,
            dense_source_fusion_mode="role_separated",
            dense_source_fusion_rank=8,
            dense_local_contrast_mode="grid",
            dense_input_shape_prior_mode="full",
        )
    )
    muon, auxiliary = split_muon_parameters(model)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    muon_names = {names[id(parameter)] for parameter in muon}
    auxiliary_names = {names[id(parameter)] for parameter in auxiliary}

    assert any(
        "dense_source_fusion.role_projection.weight" in name
        for name in muon_names
    )
    assert any(
        "dense_source_fusion.fusion_up.weight" in name
        for name in muon_names
    )
    assert any("grid_rope_gate" in name for name in auxiliary_names)
    assert any(
        "support_edit_logit_prior.gate_weight" in name
        for name in auxiliary_names
    )
    assert any(
        "support_edit_logit_prior.gate_bias" in name
        for name in auxiliary_names
    )
    assert any(
        "dense_local_contrast.gate_weight" in name
        for name in auxiliary_names
    )
    assert any(
        "dense_local_contrast.gate_bias" in name
        for name in auxiliary_names
    )
    assert any(
        "dense_input_shape_prior.gate_weight" in name
        for name in auxiliary_names
    )
    assert any(
        "dense_input_shape_prior.gate_bias" in name
        for name in auxiliary_names
    )
