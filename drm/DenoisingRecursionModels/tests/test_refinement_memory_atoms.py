from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.losses import (
    ACTLossHeadV2,
    refinement_memory_alignment_auxiliary,
    refinement_memory_wrong_code_indices,
)
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
)
from models.refinement_memory_atoms import (
    RefinementMemoryAtoms,
    RefinementMemoryUpdateContext,
)
from pretrain import (
    _attach_refinement_memory_controls,
    _upgrade_checkpoint_to_loop_residuals,
    refinement_memory_prefix_dropout_probability,
)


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


def _memory_updates(mode: str = "recurrent") -> dict:
    return {
        "refinement_memory_atoms": True,
        "refinement_memory_num_atoms": 8,
        "refinement_memory_atom_rank": 4,
        "refinement_memory_active_atoms": 2,
        "refinement_memory_update_mode": mode,
        "refinement_memory_update_rank": 16,
    }


def _grounded_updates() -> dict:
    return _memory_updates("grounded") | {
        "refinement_memory_support_probe": True,
        "refinement_memory_support_probe_width": 16,
        "refinement_memory_support_probe_layers": 1,
        "refinement_memory_support_probe_heads": 4,
        "refinement_memory_support_probe_aux_weight": 0.1,
        "refinement_memory_grounded_step_scale": 0.02,
    }


def _batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)
    return {
        "inputs": torch.randint(
            0,
            12,
            (batch_size, 16),
            generator=generator,
        ),
        "labels": torch.randint(
            0,
            12,
            (batch_size, 16),
            generator=generator,
        ),
        "puzzle_identifiers": torch.arange(batch_size, dtype=torch.long),
        "support_inputs": torch.randint(
            0,
            12,
            (batch_size, 3, 16),
            generator=generator,
        ),
        "support_labels": torch.randint(
            0,
            12,
            (batch_size, 3, 16),
            generator=generator,
        ),
        "support_mask": torch.ones(batch_size, 3, dtype=torch.bool),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


def _update_context(batch_size: int, hidden_size: int):
    return RefinementMemoryUpdateContext(
        task_vector=torch.randn(batch_size, hidden_size),
        outer_timestep=torch.full((batch_size,), 0.5),
        mask_fraction=torch.full((batch_size,), 0.25),
        macrocycle=0,
        total_macrocycles=2,
    )


def test_atom_read_is_exactly_zero_at_initialization() -> None:
    memory = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=2,
        num_atoms=8,
        atom_rank=4,
        active_atoms=2,
    )
    states = torch.randn(3, 18, 16)
    code = memory.initialize_code(torch.randn(3, 16))

    residual, diagnostics = memory.read(states, code)

    torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0, atol=0)
    assert diagnostics["atom_load"].shape == (8,)
    torch.testing.assert_close(
        diagnostics["atom_load"].sum(),
        torch.tensor(1.0),
    )
    assert diagnostics["effective_atoms"] <= 2.0


def test_recurrent_consolidation_changes_code_but_static_does_not() -> None:
    recurrent = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=2,
        num_atoms=8,
        atom_rank=4,
        active_atoms=2,
        update_mode="recurrent",
        update_rank=12,
    )
    static = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=2,
        num_atoms=8,
        atom_rank=4,
        active_atoms=2,
        update_mode="static",
        update_rank=12,
    )
    code = torch.randn(3, 8)
    before_z = torch.randn(3, 18, 16)
    after_z = before_z + 0.2 * torch.randn_like(before_z)
    before_y = torch.randn(3, 18, 16)
    after_y = before_y + 0.2 * torch.randn_like(before_y)
    kwargs = {
        "scratch_before": before_z,
        "scratch_after": after_z,
        "decode_before": before_y,
        "decode_after": after_y,
        "context": _update_context(3, 16),
    }

    recurrent_code, diagnostics = recurrent.consolidate(code, **kwargs)
    static_code, static_diagnostics = static.consolidate(code, **kwargs)

    assert not torch.equal(recurrent_code, code)
    torch.testing.assert_close(static_code, code, rtol=0, atol=0)
    assert diagnostics["code_delta_rms"] > 0
    assert static_diagnostics["code_delta_rms"] == 0


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"refinement_memory_update_mode": "bad"}, "update_mode"),
        ({"refinement_memory_num_atoms": 0}, "must be positive"),
        (
            {
                "refinement_memory_num_atoms": 4,
                "refinement_memory_active_atoms": 5,
            },
            "cannot exceed",
        ),
        (
            _memory_updates() | {"support_context": False},
            "support_context",
        ),
        (
            _memory_updates() | {"H_cycles": 1},
            "at least two H cycles",
        ),
        (
            {"refinement_memory_suppress_support_prefix": True},
            "requires refinement memory atoms",
        ),
        (
            {"refinement_memory_support_prefix_dropout": 1.1},
            r"in \[0, 1\]",
        ),
        (
            {"refinement_memory_carrier_aux_weight": -0.1},
            "nonnegative",
        ),
        (
            {"refinement_memory_shuffle_code_at_eval": True},
            "require refinement memory atoms",
        ),
        (
            {"refinement_memory_disable_read_at_eval": True},
            "require refinement memory atoms",
        ),
        (
            {"refinement_memory_alignment_weight": -0.1},
            "alignment_weight",
        ),
        (
            _memory_updates()
            | {"refinement_memory_alignment_weight": 1.0},
            "requires the duplicated wrong-code stream",
        ),
        (
            {"refinement_memory_constant_code_at_eval": True},
            "require refinement memory atoms",
        ),
        (
            _memory_updates()
            | {
                "refinement_memory_constant_code_at_eval": True,
                "refinement_memory_shuffle_code_at_eval": True,
            },
            "mutually exclusive",
        ),
        (
            _memory_updates("grounded"),
            "requires the support probe",
        ),
        (
            {"refinement_memory_c0_support_limit_at_eval": -1},
            "must be nonnegative",
        ),
    ),
)
def test_refinement_memory_config_validation(
    updates: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        RecursiveReasoningCore(_config(**updates))


def test_optional_memory_does_not_shift_base_rng() -> None:
    seed = 867_5309
    torch.manual_seed(seed)
    RecursiveReasoningCore(_config())
    dense_rng = torch.random.get_rng_state()

    torch.manual_seed(seed)
    RecursiveReasoningCore(_config(**_memory_updates()))
    memory_rng = torch.random.get_rng_state()

    torch.testing.assert_close(memory_rng, dense_rng, rtol=0, atol=0)


def test_dense_checkpoint_upgrade_preserves_exact_logits() -> None:
    torch.manual_seed(7)
    dense = _loss_model(_config())
    torch.manual_seed(7)
    memory = _loss_model(_config(**_memory_updates()))
    upgraded = _upgrade_checkpoint_to_loop_residuals(
        dense.state_dict(),
        memory,
    )
    memory.load_state_dict(upgraded, strict=True)

    batch = _batch()
    dense.eval()
    memory.eval()
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, memory_outputs, _ = memory(
            carry=memory.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and memory_outputs is not None
    torch.testing.assert_close(
        memory_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_recurrent_code_persists_and_frozen_eval_ablation_stops_updates() -> None:
    batch = _batch()
    recurrent = RecursiveReasoningModel(
        _config(**_memory_updates()).model_dump()
    ).eval()
    frozen = RecursiveReasoningModel(
        _config(
            **_memory_updates(),
            refinement_memory_freeze_updates_at_eval=True,
        ).model_dump()
    ).eval()
    frozen.load_state_dict(recurrent.state_dict(), strict=True)

    with torch.no_grad():
        recurrent_initial = recurrent.initial_carry(batch)
        recurrent_next, recurrent_outputs = recurrent(
            recurrent_initial,
            batch,
        )
        frozen_initial = frozen.initial_carry(batch)
        frozen_next, frozen_outputs = frozen(
            frozen_initial,
            batch,
        )

    assert recurrent_initial.recurrent_state.memory_code is not None
    assert recurrent_next.recurrent_state.memory_code is not None
    assert not torch.equal(
        recurrent_next.recurrent_state.memory_code,
        recurrent_initial.recurrent_state.memory_code,
    )
    torch.testing.assert_close(
        frozen_next.recurrent_state.memory_code,
        frozen_initial.recurrent_state.memory_code,
        rtol=0,
        atol=0,
    )
    assert recurrent_outputs["refinement_memory_updates"] == 2
    assert frozen_outputs["refinement_memory_updates"] == 0


def test_c0_only_ablation_keeps_compiled_code_but_zeros_recurrent_prefix() -> None:
    batch = _batch()
    model = RecursiveReasoningModel(
        _config(
            **_memory_updates(),
            refinement_memory_suppress_support_prefix=True,
        ).model_dump()
    ).eval()

    with torch.no_grad():
        task_prefix = model.core.encode_task(batch)
        assert task_prefix is not None
        memory_code = model.core._initial_memory_code(task_prefix)
        recurrent_prefix = model.core._recurrent_task_prefix(task_prefix)
        carry = model.initial_carry(batch)

    assert memory_code is not None
    assert memory_code.abs().sum() > 0
    assert recurrent_prefix is not None
    torch.testing.assert_close(
        recurrent_prefix,
        torch.zeros_like(recurrent_prefix),
        rtol=0,
        atol=0,
    )
    assert carry.recurrent_state.memory_code is not None
    torch.testing.assert_close(
        carry.recurrent_state.memory_code,
        memory_code,
    )
    torch.testing.assert_close(
        carry.recurrent_state.decode_latent[:, : model.core.puzzle_emb_len],
        torch.zeros_like(
            carry.recurrent_state.decode_latent[:, : model.core.puzzle_emb_len]
        ),
        rtol=0,
        atol=0,
    )


def test_updater_and_initializer_receive_gradient_in_final_window() -> None:
    model = _loss_model(_config(**_memory_updates()))
    memory = model.model.core.refinement_memory_atoms
    with torch.no_grad():
        memory.read_gate.fill_(0.2)
    batch = _batch()
    carry = model.initial_carry(batch)

    _, loss, _, _, _ = model(
        carry=carry,
        batch=batch,
        return_keys=(),
    )
    loss.backward()

    assert memory.read_gate.grad is not None
    assert memory.code_initializer.weight.grad is not None
    assert memory.update_delta.weight.grad is not None
    assert memory.atom_down.grad is not None
    assert memory.code_initializer.weight.grad.norm() > 0
    assert memory.update_delta.weight.grad.norm() > 0
    assert memory.atom_down.grad.norm() > 0


def test_carrier_decoder_uses_only_compact_code_and_receives_gradient() -> None:
    memory = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=1,
        num_atoms=6,
        atom_rank=3,
        active_atoms=2,
        update_rank=12,
    )
    task = torch.randn(4, 16)
    code = memory.initialize_code(task)

    per_example, diagnostics = memory.reconstruct_task(code, task)
    per_example.sum().backward()

    assert per_example.shape == (4,)
    assert torch.isfinite(per_example).all()
    assert -1 <= diagnostics["cosine"] <= 1
    assert memory.code_initializer.weight.grad is not None
    assert memory.carrier_decoder_down.weight.grad is not None
    assert memory.carrier_decoder_up.weight.grad is not None
    assert memory.code_initializer.weight.grad.norm() > 0


def test_prefix_dropout_happens_after_c0_and_is_per_example() -> None:
    core = RecursiveReasoningCore(
        _config(
            **_memory_updates(),
            refinement_memory_support_prefix_dropout=0.8,
        )
    ).train()
    task_prefix = torch.randn(4, 1, 32)
    controls = {
        "refinement_memory_support_prefix_keep": torch.tensor(
            [True, False, True, False]
        )
    }

    c0_before = core._initial_memory_code(task_prefix)
    recurrent_prefix = core._recurrent_task_prefix(
        task_prefix,
        controls,
    )
    c0_after = core._initial_memory_code(task_prefix)

    assert c0_before is not None and c0_after is not None
    assert recurrent_prefix is not None
    torch.testing.assert_close(c0_before, c0_after, rtol=0, atol=0)
    torch.testing.assert_close(
        recurrent_prefix[[0, 2]],
        task_prefix[[0, 2]],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        recurrent_prefix[[1, 3]],
        torch.zeros_like(recurrent_prefix[[1, 3]]),
        rtol=0,
        atol=0,
    )


def test_carrier_dropout_controls_are_exact_resume_deterministic() -> None:
    assert refinement_memory_prefix_dropout_probability(
        target_probability=0.8,
        warmup_steps=100,
        optimizer_step=50,
    ) == pytest.approx(0.4)
    config = SimpleNamespace(
        seed=42,
        arch=SimpleNamespace(
            refinement_memory_atoms=True,
            refinement_memory_support_prefix_dropout=0.8,
            refinement_memory_support_prefix_dropout_warmup_steps=100,
            refinement_memory_support_prefix_dropout_seed=17,
        ),
    )
    state = SimpleNamespace(step=50)
    first = {"inputs": torch.zeros(32, 16, dtype=torch.long)}
    second = {"inputs": torch.zeros(32, 16, dtype=torch.long)}

    torch.manual_seed(123)
    rng_before = torch.random.get_rng_state()
    _attach_refinement_memory_controls(
        config,
        state,
        first,
        rank=0,
    )
    rng_after = torch.random.get_rng_state()
    _attach_refinement_memory_controls(
        config,
        state,
        second,
        rank=0,
    )

    torch.testing.assert_close(rng_after, rng_before, rtol=0, atol=0)
    torch.testing.assert_close(
        first["refinement_memory_support_prefix_keep"],
        second["refinement_memory_support_prefix_keep"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        first["refinement_memory_support_prefix_dropout_probability"],
        torch.full((32,), 0.4),
    )


def test_eval_code_shuffle_is_a_deterministic_cross_example_intervention() -> None:
    unshuffled = RecursiveReasoningCore(
        _config(**_memory_updates())
    ).eval()
    shuffled = RecursiveReasoningCore(
        _config(
            **_memory_updates(),
            refinement_memory_shuffle_code_at_eval=True,
        )
    ).eval()
    shuffled.load_state_dict(unshuffled.state_dict(), strict=True)
    task_prefix = torch.randn(4, 1, 32)

    ordinary_code = unshuffled._initial_memory_code(task_prefix)
    shuffled_code = shuffled._initial_memory_code(task_prefix)

    assert ordinary_code is not None and shuffled_code is not None
    torch.testing.assert_close(
        shuffled_code,
        ordinary_code.roll(shifts=1, dims=0),
        rtol=0,
        atol=0,
    )


def test_eval_read_disable_is_an_exact_zero_intervention() -> None:
    memory = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=1,
        num_atoms=8,
        atom_rank=4,
        active_atoms=2,
        update_rank=16,
    )
    with torch.no_grad():
        memory.read_gate.fill_(1.0)
    hidden = torch.randn(3, 7, 16)
    code = torch.randn(3, 8)

    ordinary, ordinary_metrics = memory.read(hidden, code)
    disabled, disabled_metrics = memory.read(hidden, code, disable=True)

    assert ordinary.abs().max() > 0
    torch.testing.assert_close(disabled, torch.zeros_like(disabled))
    assert ordinary_metrics["read_gate_abs"] > 0
    assert disabled_metrics["read_gate_abs"] == 0
    assert disabled_metrics["residual_rms"] == 0


def test_eval_c0_can_compile_from_one_support_while_full_task_is_retained() -> None:
    core = RecursiveReasoningCore(
        _config(
            **_memory_updates(),
            refinement_memory_c0_support_limit_at_eval=1,
        )
    ).eval()
    batch = _batch()
    full_prefix = core.encode_task(batch)
    assert full_prefix is not None
    actual = core._initial_memory_code(full_prefix, batch)
    limited_batch = dict(batch)
    limited_mask = torch.zeros_like(batch["support_mask"])
    limited_mask[:, 0] = True
    limited_batch["support_mask"] = limited_mask
    limited_prefix = core.encode_task(limited_batch)
    assert limited_prefix is not None
    expected = core.refinement_memory_atoms.initialize_code(
        limited_prefix[:, 0]
    )
    full_code = core.refinement_memory_atoms.initialize_code(full_prefix[:, 0])

    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, full_code)


def test_carrier_target_has_no_query_label_path_and_auxiliary_backprops() -> None:
    config = _config(
        **_memory_updates(),
        refinement_memory_carrier_aux_weight=0.05,
    )
    model = _loss_model(config)
    batch = _batch()
    changed_labels = dict(batch)
    changed_labels["labels"] = torch.flip(batch["labels"], dims=(1,))

    prefix = model.model.core.encode_task(batch)
    changed_prefix = model.model.core.encode_task(changed_labels)
    assert prefix is not None and changed_prefix is not None
    torch.testing.assert_close(prefix, changed_prefix, rtol=0, atol=0)
    code = model.model.core._initial_memory_code(prefix)
    changed_code = model.model.core._initial_memory_code(changed_prefix)
    assert code is not None and changed_code is not None
    original_loss, _ = model.model.core.refinement_memory_atoms.reconstruct_task(
        code,
        prefix[:, 0],
    )
    changed_loss, _ = model.model.core.refinement_memory_atoms.reconstruct_task(
        changed_code,
        changed_prefix[:, 0],
    )
    torch.testing.assert_close(original_loss, changed_loss, rtol=0, atol=0)

    carry = model.initial_carry(batch)
    _, total_loss, metrics, _, _ = model(
        carry=carry,
        batch=batch,
        return_keys=(),
    )
    total_loss.backward()

    assert "refinement_memory_carrier_aux_loss_weighted" in metrics
    assert "refinement_memory_support_prefix_keep_fraction" in metrics
    decoder_grad = (
        model.model.core.refinement_memory_atoms.carrier_decoder_up.weight.grad
    )
    assert decoder_grad is not None
    assert decoder_grad.norm() > 0


def test_grounded_update_decreases_support_energy_inside_inference_mode() -> None:
    memory = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=1,
        num_atoms=6,
        atom_rank=3,
        active_atoms=2,
        update_mode="grounded",
        update_rank=12,
        grid_tokens=16,
        vocab_size=13,
        support_probe=True,
        support_probe_width=16,
        support_probe_layers=1,
        support_probe_heads=4,
        grounded_step_scale=0.02,
    )
    batch_size = 3
    support_inputs = torch.randint(2, 12, (batch_size, 2, 16))
    support_labels = torch.roll(support_inputs, shifts=1, dims=-1)
    support_mask = torch.ones(batch_size, 2, dtype=torch.bool)
    code = memory.initialize_code(torch.randn(batch_size, 16))
    state = torch.randn(batch_size, 17, 16)
    context = RefinementMemoryUpdateContext(
        task_vector=torch.randn(batch_size, 16),
        outer_timestep=torch.full((batch_size,), 0.5),
        mask_fraction=torch.full((batch_size,), 0.25),
        macrocycle=0,
        total_macrocycles=2,
        support_inputs=support_inputs,
        support_labels=support_labels,
        support_mask=support_mask,
    )

    with torch.inference_mode():
        new_code, diagnostics = memory.consolidate(
            code,
            scratch_before=state,
            scratch_after=state,
            decode_before=state,
            decode_after=state,
            context=context,
        )

    assert diagnostics["grounded_support_loss_after"] <= diagnostics[
        "grounded_support_loss_before"
    ]
    assert diagnostics["grounded_support_improvement"] >= 0
    assert diagnostics["grounded_accepted_fraction"] > 0
    assert not torch.equal(new_code, code)


def test_grounded_support_probe_auxiliary_backprops_without_query_labels() -> None:
    model = _loss_model(_config(**_grounded_updates()))
    batch = _batch()
    carry = model.initial_carry(batch)

    _, loss, metrics, _, _ = model(
        carry=carry,
        batch=batch,
        return_keys=(),
    )
    loss.backward()

    assert "refinement_memory_support_probe_aux_loss_weighted" in metrics
    assert metrics["refinement_memory_grounded_support_improvement"] >= 0
    probe_grad = (
        model.model.core.refinement_memory_atoms
        .support_probe_head.weight.grad
    )
    assert probe_grad is not None
    assert probe_grad.norm() > 0


def test_carrier_grounded_update_repairs_task_reconstruction_energy() -> None:
    memory = RefinementMemoryAtoms(
        hidden_size=16,
        prefix_tokens=1,
        num_atoms=6,
        atom_rank=3,
        active_atoms=2,
        update_mode="carrier_grounded",
        update_rank=12,
        grounded_step_scale=0.02,
    )
    task = torch.randn(4, 16)
    correct_code = memory.initialize_code(task)
    corrupted_code = correct_code.roll(shifts=1, dims=0)
    state = torch.randn(4, 17, 16)
    context = RefinementMemoryUpdateContext(
        task_vector=task,
        outer_timestep=torch.full((4,), 0.5),
        mask_fraction=torch.full((4,), 0.25),
        macrocycle=0,
        total_macrocycles=2,
    )

    with torch.inference_mode():
        repaired, diagnostics = memory.consolidate(
            corrupted_code,
            scratch_before=state,
            scratch_after=state,
            decode_before=state,
            decode_after=state,
            context=context,
        )

    assert diagnostics["grounded_support_loss_after"] <= diagnostics[
        "grounded_support_loss_before"
    ]
    assert diagnostics["grounded_accepted_fraction"] > 0
    assert not torch.equal(repaired, corrupted_code)


def test_wrong_code_assignment_never_reuses_the_same_task() -> None:
    identifiers = torch.tensor([7, 7, 11, 13, 13, 17])

    indices = refinement_memory_wrong_code_indices(identifiers)

    assert indices.shape == identifiers.shape
    assert indices.dtype == torch.long
    assert torch.all(identifiers.index_select(0, indices) != identifiers)


def test_training_wrong_code_indices_replace_only_compiled_c0() -> None:
    core = RecursiveReasoningCore(
        _config(**_memory_updates("static"))
    ).train()
    task_prefix = torch.randn(4, 1, 32)
    wrong_indices = torch.tensor([1, 2, 3, 0])

    ordinary = core._initial_memory_code(task_prefix)
    intervened = core._initial_memory_code(
        task_prefix,
        {"refinement_memory_wrong_code_indices": wrong_indices},
    )

    assert ordinary is not None and intervened is not None
    torch.testing.assert_close(
        intervened,
        ordinary.index_select(0, wrong_indices),
        rtol=0,
        atol=0,
    )


def test_constant_code_eval_uses_zero_logits_with_live_atoms() -> None:
    core = RecursiveReasoningCore(
        _config(
            **_memory_updates("static"),
            refinement_memory_constant_code_at_eval=True,
        )
    ).eval()

    code = core._initial_memory_code(torch.randn(4, 1, 32))

    assert code is not None
    torch.testing.assert_close(code, torch.zeros_like(code), rtol=0, atol=0)


def test_alignment_hinge_prefers_correct_code_loss() -> None:
    correct = torch.tensor([1.0, 0.5, 0.2], requires_grad=True)
    wrong = torch.tensor([1.02, 0.8, 0.1], requires_grad=True)
    valid = torch.tensor([True, True, False])

    loss, metrics = refinement_memory_alignment_auxiliary(
        correct,
        wrong,
        valid,
        weight=2.0,
        margin=0.1,
    )
    loss.backward()

    assert loss.detach().item() == pytest.approx(0.16)
    assert metrics[
        "refinement_memory_alignment_gap"
    ].item() == pytest.approx(0.32)
    assert metrics[
        "refinement_memory_alignment_active_fraction"
    ].item() == 1
    torch.testing.assert_close(correct.grad, torch.tensor([2.0, 0.0, 0.0]))
    torch.testing.assert_close(wrong.grad, torch.tensor([-2.0, 0.0, 0.0]))


def test_zero_weight_duplicated_stream_is_rng_and_output_neutral() -> None:
    ordinary_config = _config(
        **_memory_updates("static"),
        refinement_memory_suppress_support_prefix=True,
    )
    control_config = ordinary_config.model_copy(
        update={
            "refinement_memory_alignment_duplicate_wrong_stream": True,
            "refinement_memory_alignment_weight": 0.0,
            "refinement_memory_alignment_margin": 0.05,
        }
    )
    torch.manual_seed(91)
    ordinary = _loss_model(ordinary_config).train()
    torch.manual_seed(91)
    control = _loss_model(control_config).train()
    control.load_state_dict(ordinary.state_dict(), strict=True)
    with torch.no_grad():
        ordinary.model.core.refinement_memory_atoms.read_gate.fill_(0.2)
        control.model.core.refinement_memory_atoms.read_gate.fill_(0.2)
    batch = _batch()

    torch.manual_seed(1234)
    carry = ordinary.initial_carry(batch)
    forward_rng = torch.random.get_rng_state()
    _, ordinary_loss, _, ordinary_outputs, _ = ordinary(
        carry=carry,
        batch=batch,
        return_keys=("logits",),
    )
    ordinary_rng_after = torch.random.get_rng_state()

    torch.random.set_rng_state(forward_rng)
    _, control_loss, control_metrics, control_outputs, _ = control(
        carry=carry,
        batch=batch,
        return_keys=("logits",),
    )
    control_rng_after = torch.random.get_rng_state()

    assert ordinary_outputs is not None and control_outputs is not None
    torch.testing.assert_close(
        control_outputs["logits"],
        ordinary_outputs["logits"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(control_loss, ordinary_loss, rtol=0, atol=0)
    torch.testing.assert_close(
        control_rng_after,
        ordinary_rng_after,
        rtol=0,
        atol=0,
    )
    assert "refinement_memory_alignment_loss" in control_metrics
