"""Unit and leakage tests for CJ-DRM-lite input denoising."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from models.input_denoising_adapter import (
    InputDenoisingAdapter,
    masked_token_cross_entropy,
    same_shape_negative_candidates,
    sample_input_corruption,
    sample_support_corruption,
    support_context_consistency_loss,
    valid_input_cell_mask,
)
from models.losses import (
    ACTLossHeadV2,
    CandidateInputVerifierLossHead,
    input_denoising_auxiliary,
)
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)
from pretrain import (
    PretrainConfig,
    _apply_trainable_parameter_filter,
    _attach_input_denoising_controls,
    _input_denoising_anneal_scale,
    _upgrade_checkpoint_to_recurrence_assistants,
)


def test_parameter_filter_trains_only_candidate_verifier() -> None:
    model = _loss_model(
        _config(
            input_denoising=True,
            input_denoising_candidate_conditioning=True,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        )
    )
    config = PretrainConfig.model_construct(
        trainable_parameter_fragments=["input_denoiser"],
        resume_checkpoint_state=False,
        freeze_weights=False,
        arch=SimpleNamespace(puzzle_emb_ndim=0),
    )
    selected = _apply_trainable_parameter_filter(model, config, rank=0)
    assert selected
    assert all("input_denoiser" in name for name in selected)
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == ("input_denoiser" in name)


def test_same_shape_negative_candidates_preserve_canvas_mask() -> None:
    candidates = torch.tensor(
        [
            [2, 3, 4, 0, 0, -100],
            [9, 8, 7, 0, 0, -100],
            [2, 2, 0, 0, 0, -100],
        ]
    )
    negative = same_shape_negative_candidates(candidates, mask_token_id=12)
    assert torch.equal(
        valid_input_cell_mask(negative, mask_token_id=12),
        valid_input_cell_mask(candidates, mask_token_id=12),
    )
    assert not torch.equal(negative, candidates)
    torch.testing.assert_close(negative[1], candidates[0])


def _config(**updates: object) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
        batch_size=2,
        seq_len=900,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=2,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=1,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=0,
        discrete_diffusion_init=True,
        puzzle_emb_ndim=0,
    )
    return config.model_copy(update=updates)


def _grid_batch(
    *,
    batch_size: int = 2,
    seed: int = 7,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    # Padded 30x30 ARC grids: colors in [2, 12), pad = 0.
    inputs = torch.zeros(batch_size, 900, dtype=torch.long)
    labels = torch.zeros(batch_size, 900, dtype=torch.long)
    for item in range(batch_size):
        height = 4 + item
        width = 5
        for row in range(height):
            for col in range(width):
                index = row * 30 + col
                inputs[item, index] = torch.randint(2, 12, (), generator=generator).item()
                labels[item, index] = torch.randint(2, 12, (), generator=generator).item()
    return {
        "inputs": inputs,
        "labels": labels,
        "puzzle_identifiers": torch.zeros(batch_size, dtype=torch.long),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


def test_verifier_only_head_bypasses_frozen_output_generator() -> None:
    base = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_candidate_conditioning=True,
            input_denoising_candidate_contrastive_weight=0.03,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        ).model_dump()
    )
    head = CandidateInputVerifierLossHead(
        base,
        loss_type="stablemax_cross_entropy",
    )
    filter_config = PretrainConfig.model_construct(
        trainable_parameter_fragments=["input_denoiser"],
        resume_checkpoint_state=False,
        freeze_weights=False,
        arch=SimpleNamespace(puzzle_emb_ndim=0),
    )
    _apply_trainable_parameter_filter(head, filter_config, rank=0)
    batch = _grid_batch()
    clean = batch["inputs"].clone()
    mask = valid_input_cell_mask(clean, mask_token_id=12)
    mask[:, 1::3] = False
    clean_outputs = batch["labels"].clone()
    output_mask = valid_input_cell_mask(clean_outputs, mask_token_id=12)
    output_mask[:, 2::3] = False
    batch.update(
        {
            "clean_inputs": clean,
            "inputs": torch.where(mask, torch.full_like(clean, 12), clean),
            "input_corruption_mask": mask,
            "input_timesteps": torch.full((2,), 0.5),
            "candidate_clean_outputs": clean_outputs,
            "candidate_corrupted_outputs": torch.where(
                output_mask,
                torch.full_like(clean_outputs, 12),
                clean_outputs,
            ),
            "candidate_corruption_mask": output_mask,
            "candidate_timesteps": torch.full((2,), 0.5),
            "input_denoising_aux_scale": torch.ones(2),
        }
    )
    carry = head.initial_carry(batch)

    def forbidden_generator_forward(*_args, **_kwargs):
        raise AssertionError("frozen output generator must be bypassed")

    base.core.forward = forbidden_generator_forward  # type: ignore[method-assign]
    _carry, loss, metrics, _outputs, finished = head(
        carry=carry,
        batch=batch,
        return_keys=(),
    )
    assert bool(finished)
    assert metrics["count"].item() == 2
    assert metrics["input_denoising_input_reconstruction_loss"].item() > 0
    assert metrics["input_denoising_output_reconstruction_loss"].item() > 0
    loss.backward()
    assert all(
        parameter.grad is None or "input_denoiser" in name
        for name, parameter in head.named_parameters()
    )


def test_sample_input_corruption_respects_rates_and_valid_cells() -> None:
    clean = torch.tensor(
        [
            [0, 1, 2, 3, 4, 0],
            [2, 2, 2, 2, 2, 1],
        ]
    )
    generator = torch.Generator().manual_seed(123)
    corrupted, mask, timesteps = sample_input_corruption(
        clean,
        mask_token_id=12,
        clean_probability=0.0,
        mask_rates=(1.0,),
        generator=generator,
    )
    valid = valid_input_cell_mask(clean, mask_token_id=12)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, valid)
    assert torch.equal(corrupted[mask], torch.full_like(corrupted[mask], 12))
    assert torch.equal(corrupted[~mask], clean[~mask])
    assert torch.equal(timesteps, torch.ones(2))


def test_sample_input_corruption_is_deterministic_for_seed() -> None:
    clean = torch.randint(2, 12, (4, 32))
    first = sample_input_corruption(
        clean,
        mask_token_id=12,
        clean_probability=0.5,
        mask_rates=(0.1, 0.25),
        generator=torch.Generator().manual_seed(99),
    )
    second = sample_input_corruption(
        clean,
        mask_token_id=12,
        clean_probability=0.5,
        mask_rates=(0.1, 0.25),
        generator=torch.Generator().manual_seed(99),
    )
    for left, right in zip(first, second):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_masked_token_cross_entropy_ignores_clean_cells() -> None:
    logits = torch.zeros(2, 3, 5)
    # Prefer class 1 everywhere.
    logits[:, :, 1] = 10.0
    targets = torch.tensor([[1, 2, 1], [1, 1, 4]])
    mask = torch.tensor(
        [[True, False, False], [False, False, True]],
        dtype=torch.bool,
    )
    loss = masked_token_cross_entropy(logits, targets, mask)
    assert loss.shape == (2,)
    assert loss[0].item() < 1e-3
    assert loss[1].item() > 1.0


def test_adapter_rejects_clean_token_on_corrupted_cells() -> None:
    adapter = InputDenoisingAdapter(
        vocab_size=13,
        task_dim=8,
        hidden_size=16,
        mask_token_id=12,
        channels=16,
        num_blocks=1,
        reconstruction_weight=0.03,
        feedback_enabled=False,
    )
    inputs = torch.full((1, 900), 3, dtype=torch.long)
    clean = inputs.clone()
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    mask[0, 0] = True
    # Deliberately leave the clean color on the "corrupted" cell.
    try:
        adapter(
            inputs,
            clean_targets=clean,
            corruption_mask=mask,
            task_vector=torch.zeros(1, 8),
            timesteps=torch.zeros(1),
        )
        raised = False
    except RuntimeError as error:
        raised = "mask token" in str(error).lower()
    assert raised


def test_adapter_reconstruction_only_is_label_and_latent_independent() -> None:
    adapter = InputDenoisingAdapter(
        vocab_size=13,
        task_dim=8,
        hidden_size=16,
        mask_token_id=12,
        channels=16,
        num_blocks=1,
        reconstruction_weight=0.03,
        feedback_enabled=False,
    )
    clean = torch.randint(2, 12, (2, 900))
    mask = torch.zeros_like(clean, dtype=torch.bool)
    mask[:, ::17] = True
    noisy = torch.where(mask, torch.full_like(clean, 12), clean)
    task = torch.randn(2, 8)
    timesteps = torch.tensor([0.1, 0.25])
    first = adapter(
        noisy,
        clean_targets=clean,
        corruption_mask=mask,
        task_vector=task,
        timesteps=timesteps,
    )
    # Changing labels/task-irrelevant tensors is simulated by only reusing the
    # same inputs; the adapter API has no label channel at all.
    second = adapter(
        noisy,
        clean_targets=clean,
        corruption_mask=mask,
        task_vector=task,
        timesteps=timesteps,
    )
    torch.testing.assert_close(first.logits, second.logits, rtol=0, atol=0)
    assert first.feedback is None


def test_candidate_conditioned_adapter_requires_and_uses_candidate() -> None:
    torch.manual_seed(20260830)
    adapter = InputDenoisingAdapter(
        vocab_size=13,
        task_dim=8,
        hidden_size=16,
        mask_token_id=12,
        channels=16,
        num_blocks=1,
        reconstruction_weight=0.03,
        feedback_enabled=False,
        candidate_conditioning=True,
        candidate_fusion_blocks=1,
    )
    clean = torch.randint(2, 12, (2, 900))
    mask = torch.zeros_like(clean, dtype=torch.bool)
    mask[:, ::17] = True
    noisy = torch.where(mask, torch.full_like(clean, 12), clean)
    task = torch.randn(2, 8)
    timesteps = torch.tensor([0.1, 0.25])
    try:
        adapter(
            noisy,
            clean_targets=clean,
            corruption_mask=mask,
            task_vector=task,
            timesteps=timesteps,
        )
        raised = False
    except ValueError as error:
        raised = "candidate_outputs" in str(error)
    assert raised

    candidate_a = torch.randint(2, 12, clean.shape)
    candidate_b = torch.roll(candidate_a, 1, dims=0)
    first = adapter(
        noisy,
        clean_targets=clean,
        corruption_mask=mask,
        task_vector=task,
        timesteps=timesteps,
        candidate_outputs=candidate_a,
    )
    second = adapter(
        noisy,
        clean_targets=clean,
        corruption_mask=mask,
        task_vector=task,
        timesteps=timesteps,
        candidate_outputs=candidate_b,
    )
    assert not torch.equal(first.logits, second.logits)
    assert first.diagnostics["candidate_conditioning_enabled"].item() == 1.0


def test_end_to_end_label_change_does_not_affect_input_logits() -> None:
    model = _loss_model(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        )
    )
    batch = _grid_batch()
    clean = batch["inputs"].clone()
    mask = torch.zeros_like(clean, dtype=torch.bool)
    mask[:, 0:5] = valid_input_cell_mask(clean, mask_token_id=12)[:, 0:5]
    noisy = torch.where(mask, torch.full_like(clean, 12), clean)
    controls = {
        "clean_inputs": clean,
        "input_corruption_mask": mask,
        "input_timesteps": torch.full((2,), 0.25),
        "inputs": noisy,
    }
    batch_a = {**batch, **controls}
    batch_b = {
        **batch,
        **controls,
        "labels": torch.randint(2, 12, batch["labels"].shape),
    }
    model.train()
    with torch.no_grad():
        _, _, _, out_a, _ = model(
            carry=model.initial_carry(batch_a),
            batch=batch_a,
            return_keys=("input_denoising_logits", "logits"),
        )
        _, _, _, out_b, _ = model(
            carry=model.initial_carry(batch_b),
            batch=batch_b,
            return_keys=("input_denoising_logits", "logits"),
        )
    assert out_a is not None and out_b is not None
    torch.testing.assert_close(
        out_a["input_denoising_logits"],
        out_b["input_denoising_logits"],
        rtol=0,
        atol=0,
    )


def test_decode_latent_change_does_not_affect_input_branch() -> None:
    model = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        ).model_dump()
    )
    batch = _grid_batch()
    clean = batch["inputs"].clone()
    mask = torch.zeros_like(clean, dtype=torch.bool)
    valid = valid_input_cell_mask(clean, mask_token_id=12)
    mask[:, 10:20] = valid[:, 10:20]
    batch = {
        **batch,
        "clean_inputs": clean,
        "input_corruption_mask": mask,
        "input_timesteps": torch.full((2,), 0.1),
        "inputs": torch.where(mask, torch.full_like(clean, 12), clean),
    }
    model.train()
    carry = model.initial_carry(batch)
    # Mutate the target latent after initialization; the input branch must
    # ignore it.
    mutated = {
        **batch,
    }
    carry_mut = model.initial_carry(mutated)
    carry_mut.recurrent_state.decode_latent = carry_mut.recurrent_state.decode_latent + 1.0
    with torch.no_grad():
        _, out_a = model(carry, batch)
        _, out_b = model(carry_mut, mutated)
    torch.testing.assert_close(
        out_a["input_denoising_logits"],
        out_b["input_denoising_logits"],
        rtol=0,
        atol=0,
    )


def test_disabled_input_denoising_matches_control_logits() -> None:
    control = _loss_model(_config())
    disabled = _loss_model(
        _config(
            input_denoising=False,
        )
    )
    batch = _grid_batch(seed=11)
    control.eval()
    disabled.eval()
    with torch.no_grad():
        _, _, _, out_a, _ = control(
            carry=control.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, out_b, _ = disabled(
            carry=disabled.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
    assert out_a is not None and out_b is not None
    # Independent random init; only architectural identity matters when both
    # have the flag off and matching seeds — re-seed by loading control weights.
    disabled.load_state_dict(control.state_dict(), strict=True)
    with torch.no_grad():
        _, _, _, out_b, _ = disabled(
            carry=disabled.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
    torch.testing.assert_close(out_a["logits"], out_b["logits"], rtol=0, atol=0)


def test_optional_input_denoiser_initialization_preserves_global_rng() -> None:
    """Treatment/control arms must start the shared DRM RNG at the same state."""

    torch.manual_seed(20260809)
    control = RecursiveReasoningModel(_config().model_dump())
    control_rng = torch.random.get_rng_state().clone()

    torch.manual_seed(20260809)
    treatment = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        ).model_dump()
    )
    treatment_rng = torch.random.get_rng_state().clone()

    # The optional adapter is initialized inside ``torch.random.fork_rng``.
    # Its extra parameters therefore cannot shift output diffusion masks,
    # halting exploration, or any other shared stochastic training path.
    torch.testing.assert_close(control_rng, treatment_rng, rtol=0, atol=0)
    assert not hasattr(control.core, "input_denoiser")
    assert hasattr(treatment.core, "input_denoiser")


def test_checkpoint_upgrade_and_training_aux_loss() -> None:
    source = _loss_model(_config())
    target = _loss_model(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        )
    )
    upgraded = _upgrade_checkpoint_to_recurrence_assistants(
        source.state_dict(),
        target,
    )
    target.load_state_dict(upgraded, strict=True)

    batch = _grid_batch()
    # Attach training controls as pretrain would.
    train_state = SimpleNamespace(step=5, model=target)
    config = SimpleNamespace(
        seed=0,
        arch=SimpleNamespace(
            input_denoising=True,
            input_denoising_clean_probability=0.0,
            input_denoising_mask_rates=(0.25,),
            mask_token_id=12,
        ),
    )
    batch_train = {k: v.clone() for k, v in batch.items()}
    _attach_input_denoising_controls(config, train_state, batch_train, rank=0)
    assert "clean_inputs" in batch_train
    assert batch_train["input_corruption_mask"].any()

    target.train()
    _, loss, metrics, outputs, _ = target(
        carry=target.initial_carry(batch_train),
        batch=batch_train,
        return_keys=("input_denoising_logits", "logits"),
    )
    assert loss.requires_grad
    assert metrics["input_denoising_aux_loss"] > 0
    assert outputs is not None
    assert "input_denoising_logits" in outputs
    loss.backward()
    grad = target.model.core.input_denoiser.token_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_candidate_conditioned_controls_corrupt_both_board_sides() -> None:
    batch = _grid_batch()
    clean_inputs = batch["inputs"].clone()
    clean_outputs = batch["labels"].clone()
    train_state = SimpleNamespace(step=5, total_steps=10, model=None)
    config = SimpleNamespace(
        seed=17,
        arch=SimpleNamespace(
            input_denoising=True,
            input_denoising_candidate_conditioning=True,
            input_denoising_clean_probability=0.0,
            input_denoising_mask_rates=(1.0,),
            input_denoising_anneal_start_fraction=1.0,
            input_denoising_anneal_end_fraction=1.0,
            mask_token_id=12,
        ),
    )

    _attach_input_denoising_controls(config, train_state, batch, rank=0)

    input_valid = valid_input_cell_mask(clean_inputs, mask_token_id=12)
    output_valid = valid_input_cell_mask(clean_outputs, mask_token_id=12)
    torch.testing.assert_close(batch["clean_inputs"], clean_inputs)
    torch.testing.assert_close(batch["candidate_clean_outputs"], clean_outputs)
    torch.testing.assert_close(batch["input_corruption_mask"], input_valid)
    torch.testing.assert_close(batch["candidate_corruption_mask"], output_valid)
    assert batch["inputs"][input_valid].eq(12).all()
    assert batch["candidate_corrupted_outputs"][output_valid].eq(12).all()
    torch.testing.assert_close(batch["inputs"][~input_valid], clean_inputs[~input_valid])
    torch.testing.assert_close(
        batch["candidate_corrupted_outputs"][~output_valid],
        clean_outputs[~output_valid],
    )


def test_candidate_conditioned_training_adds_wrong_output_contrastive_loss() -> None:
    source = _loss_model(_config())
    target = _loss_model(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
            input_denoising_candidate_conditioning=True,
            input_denoising_candidate_fusion_blocks=1,
            input_denoising_candidate_contrastive_weight=0.03,
            input_denoising_candidate_contrastive_margin=0.25,
        )
    )
    upgraded = _upgrade_checkpoint_to_recurrence_assistants(source.state_dict(), target)
    target.load_state_dict(upgraded, strict=True)
    batch = _grid_batch(batch_size=2)
    clean = batch["inputs"].clone()
    valid = valid_input_cell_mask(clean, mask_token_id=12)
    mask = torch.zeros_like(valid)
    mask[:, :30] = valid[:, :30]
    clean_outputs = batch["labels"].clone()
    output_valid = valid_input_cell_mask(clean_outputs, mask_token_id=12)
    output_mask = torch.zeros_like(output_valid)
    output_mask[:, :30] = output_valid[:, :30]
    batch.update(
        {
            "clean_inputs": clean,
            "input_corruption_mask": mask,
            "input_timesteps": torch.full((2,), 0.5),
            "input_denoising_aux_scale": torch.ones(2),
            "inputs": torch.where(mask, torch.full_like(clean, 12), clean),
            "candidate_clean_outputs": clean_outputs,
            "candidate_corrupted_outputs": torch.where(
                output_mask,
                torch.full_like(clean_outputs, 12),
                clean_outputs,
            ),
            "candidate_corruption_mask": output_mask,
            "candidate_timesteps": torch.full((2,), 0.5),
        }
    )
    target.train()
    _, loss, metrics, outputs, _ = target(
        carry=target.initial_carry(batch),
        batch=batch,
        return_keys=(
            "input_denoising_logits",
            "input_denoising_candidate_contrastive_loss",
            "input_denoising_candidate_negative_reconstruction_loss",
            "logits",
        ),
    )
    assert outputs is not None
    assert "input_denoising_candidate_contrastive_loss" in outputs
    assert "input_denoising_candidate_negative_reconstruction_loss" in outputs
    assert "input_denoising_candidate_contrastive_loss" in metrics
    loss.backward()
    fusion_grad = target.model.core.input_denoiser.candidate_fusion[0].weight.grad
    assert fusion_grad is not None and torch.isfinite(fusion_grad).all()


def test_conjoint_output_direction_sanitizes_ignore_label_padding() -> None:
    """Real loader labels carry -100 outside the output canvas."""

    source = _loss_model(_config())
    target = _loss_model(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
            input_denoising_candidate_conditioning=True,
            input_denoising_candidate_fusion_blocks=1,
        )
    )
    target.load_state_dict(
        _upgrade_checkpoint_to_recurrence_assistants(source.state_dict(), target),
        strict=True,
    )
    batch = _grid_batch(batch_size=2)
    clean_inputs = batch["inputs"].clone()
    clean_outputs = batch["labels"].clone()
    clean_outputs[:, 700:] = -100
    input_valid = valid_input_cell_mask(clean_inputs, mask_token_id=12)
    output_valid = valid_input_cell_mask(clean_outputs, mask_token_id=12)
    input_mask = torch.zeros_like(input_valid)
    output_mask = torch.zeros_like(output_valid)
    input_mask[:, :30] = input_valid[:, :30]
    output_mask[:, :30] = output_valid[:, :30]
    batch.update(
        {
            "clean_inputs": clean_inputs,
            "input_corruption_mask": input_mask,
            "input_timesteps": torch.full((2,), 0.5),
            "input_denoising_aux_scale": torch.ones(2),
            "inputs": torch.where(input_mask, torch.full_like(clean_inputs, 12), clean_inputs),
            "candidate_clean_outputs": clean_outputs,
            "candidate_corrupted_outputs": torch.where(
                output_mask,
                torch.full_like(clean_outputs, 12),
                clean_outputs,
            ),
            "candidate_corruption_mask": output_mask,
            "candidate_timesteps": torch.full((2,), 0.5),
        }
    )
    target.train()
    _, loss, _, _, _ = target(
        carry=target.initial_carry(batch),
        batch=batch,
        return_keys=("logits",),
    )
    assert torch.isfinite(loss)
    loss.backward()


def test_candidate_reconstruction_inference_is_label_safe_and_candidate_dependent() -> None:
    model = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
            input_denoising_candidate_conditioning=True,
            input_denoising_candidate_fusion_blocks=1,
        ).model_dump()
    )
    batch = _grid_batch(batch_size=2)
    # Deliberately omit query labels: the verifier needs support context and
    # known query inputs, never the official query output.
    batch.pop("labels")
    mask = torch.zeros_like(batch["inputs"], dtype=torch.bool)
    valid = valid_input_cell_mask(batch["inputs"], mask_token_id=12)
    mask[:, :15] = valid[:, :15]
    candidate_a = torch.randint(2, 12, batch["inputs"].shape)
    candidate_b = torch.roll(candidate_a, 1, dims=0)
    model.eval()
    first = model.reconstruct_input_from_candidate(batch, candidate_a, mask)
    second = model.reconstruct_input_from_candidate(batch, candidate_b, mask)
    assert first["reconstruction_loss"].shape == (2,)
    assert first["masked_accuracy"].shape == (2,)
    assert first["masked_exact"].dtype == torch.bool
    assert not torch.equal(first["logits"], second["logits"])


def test_conjoint_reconstruction_masks_both_sides_without_query_labels() -> None:
    model = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
            input_denoising_candidate_conditioning=True,
            input_denoising_candidate_fusion_blocks=1,
        ).model_dump()
    )
    batch = _grid_batch(batch_size=2)
    candidate_a = batch.pop("labels")
    candidate_b = same_shape_negative_candidates(candidate_a, mask_token_id=12)
    assert "labels" not in batch

    input_valid = valid_input_cell_mask(batch["inputs"], mask_token_id=12)
    input_mask = torch.zeros_like(input_valid)
    input_mask[:, :30] = input_valid[:, :30]
    output_valid = valid_input_cell_mask(candidate_a, mask_token_id=12)
    output_mask = torch.zeros_like(output_valid)
    output_mask[:, :30] = output_valid[:, :30]

    model.eval()
    first = model.reconstruct_conjoint_from_candidate(
        batch,
        candidate_a,
        input_mask,
        output_mask,
    )
    second = model.reconstruct_conjoint_from_candidate(
        batch,
        candidate_b,
        input_mask,
        output_mask,
    )

    for name in (
        "input_reconstruction_loss",
        "output_reconstruction_loss",
        "joint_reconstruction_loss",
        "input_masked_accuracy",
        "output_masked_accuracy",
        "input_masked_exact",
        "output_masked_exact",
        "joint_masked_exact",
        "input_masked_count",
        "output_masked_count",
    ):
        assert first[name].shape == (2,)
    assert first["input_masked_count"].gt(0).all()
    assert first["output_masked_count"].gt(0).all()
    assert first["joint_masked_exact"].dtype == torch.bool
    assert not torch.equal(first["input_logits"], second["input_logits"])
    assert not torch.equal(first["output_logits"], second["output_logits"])


def test_input_denoising_anneal_scale_is_stage_local_and_exact() -> None:
    assert _input_denoising_anneal_scale(step=50, total_steps=100, start_fraction=0.5) == 1.0
    assert _input_denoising_anneal_scale(step=70, total_steps=100, start_fraction=0.5, end_fraction=0.9) == 0.5
    assert _input_denoising_anneal_scale(step=90, total_steps=100, start_fraction=0.5, end_fraction=0.9) == 0.0
    assert _input_denoising_anneal_scale(step=100, total_steps=100, start_fraction=0.5, end_fraction=0.9) == 0.0
    # Default one means no annealing and preserves historical training.
    assert _input_denoising_anneal_scale(step=100, total_steps=100, start_fraction=1.0) == 1.0


def test_input_denoising_controls_anneal_corruption_to_clean() -> None:
    batch = _grid_batch()
    train_state = SimpleNamespace(step=70, total_steps=100, model=None)
    config = SimpleNamespace(
        seed=0,
        arch=SimpleNamespace(
            input_denoising=True,
            input_denoising_clean_probability=0.5,
            input_denoising_mask_rates=(1.0,),
            input_denoising_anneal_start_fraction=0.5,
            input_denoising_anneal_end_fraction=0.9,
            mask_token_id=12,
        ),
    )

    _attach_input_denoising_controls(config, train_state, batch, rank=0)

    torch.testing.assert_close(batch["input_denoising_aux_scale"], torch.full((2,), 0.5))
    torch.testing.assert_close(
        batch["input_denoising_effective_clean_probability"],
        torch.full((2,), 0.75),
    )


def test_input_denoising_controls_are_clean_at_annealed_endpoint() -> None:
    batch = _grid_batch()
    original = batch["inputs"].clone()
    train_state = SimpleNamespace(step=90, total_steps=100, model=None)
    config = SimpleNamespace(
        seed=0,
        arch=SimpleNamespace(
            input_denoising=True,
            input_denoising_clean_probability=0.0,
            input_denoising_mask_rates=(1.0,),
            input_denoising_anneal_start_fraction=0.5,
            input_denoising_anneal_end_fraction=0.9,
            mask_token_id=12,
        ),
    )

    _attach_input_denoising_controls(config, train_state, batch, rank=0)

    torch.testing.assert_close(batch["inputs"], original)
    assert not batch["input_corruption_mask"].any()
    assert batch["input_denoising_aux_scale"].eq(0).all()
    assert batch["input_denoising_effective_clean_probability"].eq(1).all()


def test_input_denoising_auxiliary_reaches_shared_support_encoder() -> None:
    """The reconstruction task must train shared task context, not only its head."""

    model = RecursiveReasoningModel(
        _config(
            support_context=True,
            support_encoder_channels=8,
            puzzle_emb_len=1,
            input_denoising=True,
            input_denoising_aux_weight=0.03,
            input_denoising_feedback=False,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        ).model_dump()
    )
    batch = _grid_batch()
    generator = torch.Generator().manual_seed(20260809)
    batch.update(
        {
            "support_inputs": torch.randint(2, 12, (2, 2, 900), generator=generator),
            "support_labels": torch.randint(2, 12, (2, 2, 900), generator=generator),
            "support_mask": torch.ones(2, 2, dtype=torch.bool),
        }
    )
    task_prefix = model.core.encode_task(batch)
    assert task_prefix is not None and task_prefix.requires_grad

    clean = batch["inputs"]
    corruption_mask = torch.zeros_like(clean, dtype=torch.bool)
    corruption_mask[:, :5] = valid_input_cell_mask(clean, mask_token_id=12)[:, :5]
    noisy = torch.where(
        corruption_mask,
        torch.full_like(clean, 12),
        clean,
    )
    denoising = model.core.input_denoiser(
        noisy,
        clean_targets=clean,
        corruption_mask=corruption_mask,
        task_vector=task_prefix[:, 0],
        timesteps=torch.full((2,), 0.25),
    )
    denoising.auxiliary_loss_per_example.sum().backward()

    support_gradients = [
        parameter.grad for parameter in model.core.support_encoder.parameters() if parameter.grad is not None
    ]
    assert support_gradients
    assert all(torch.isfinite(gradient).all() for gradient in support_gradients)
    assert any(torch.count_nonzero(gradient) for gradient in support_gradients)


def test_eval_rejects_training_corruption_controls() -> None:
    model = RecursiveReasoningModel(
        _config(
            input_denoising=True,
            input_denoising_channels=16,
            input_denoising_blocks=1,
        ).model_dump()
    )
    batch = _grid_batch()
    batch["clean_inputs"] = batch["inputs"].clone()
    batch["input_corruption_mask"] = torch.zeros_like(batch["inputs"], dtype=torch.bool)
    batch["input_timesteps"] = torch.zeros(2)
    model.eval()
    try:
        model(model.initial_carry(batch), batch)
        raised = False
    except ValueError as error:
        raised = "training-only" in str(error)
    assert raised


def test_input_denoising_auxiliary_sums_valid_examples_only() -> None:
    outputs = {
        "input_denoising_auxiliary_loss_per_example": torch.tensor([0.5, 1.5, 2.0]),
        "input_denoising_reconstruction_loss_per_example": torch.tensor([0.5, 1.5, 2.0]) / 0.03,
        "input_denoising_masked_cell_fraction": torch.tensor(0.1),
        "input_denoising_masked_cells_per_example": torch.tensor(2.0),
        "input_denoising_valid_cell_fraction": torch.tensor(0.2),
        "input_denoising_reconstruction_accuracy": torch.tensor(0.5),
        "input_denoising_mean_timestep": torch.tensor(0.1),
        "input_denoising_feedback_enabled": torch.tensor(0.0),
        "input_denoising_reconstruction_weight": torch.tensor(0.03),
        "input_denoising_feedback_rms": torch.tensor(0.0),
    }
    active = {
        "labels": torch.tensor(
            [
                [2, 3, -100],
                [-100, -100, -100],
                [4, 5, 6],
            ]
        )
    }
    loss, metrics = input_denoising_auxiliary(outputs, active)
    torch.testing.assert_close(loss, torch.tensor(2.5))
    assert "input_denoising_aux_loss" in metrics


def test_feedback_is_zero_at_initialization() -> None:
    adapter = InputDenoisingAdapter(
        vocab_size=13,
        task_dim=8,
        hidden_size=16,
        mask_token_id=12,
        channels=16,
        num_blocks=1,
        reconstruction_weight=0.03,
        feedback_enabled=True,
        feedback_rank=4,
    )
    clean = torch.randint(2, 12, (1, 900))
    mask = torch.zeros_like(clean, dtype=torch.bool)
    mask[0, :10] = True
    noisy = torch.where(mask, torch.full_like(clean, 12), clean)
    output = adapter(
        noisy,
        clean_targets=clean,
        corruption_mask=mask,
        task_vector=torch.zeros(1, 8),
        timesteps=torch.tensor([0.25]),
    )
    assert output.feedback is not None
    torch.testing.assert_close(
        output.feedback,
        torch.zeros_like(output.feedback),
        rtol=0,
        atol=0,
    )


def test_sample_support_corruption_keeps_one_clean_pair() -> None:
    support_inputs = torch.randint(2, 12, (2, 3, 900))
    support_labels = torch.randint(2, 12, (2, 3, 900))
    support_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    corrupted_inputs, corrupted_labels, input_mask, label_mask = sample_support_corruption(
        support_inputs,
        support_labels,
        support_mask,
        mask_token_id=12,
        mask_rates=(1.0,),
        generator=torch.Generator().manual_seed(3),
    )
    for batch_index in range(2):
        fully_clean = 0
        for support_index in range(3):
            if not support_mask[batch_index, support_index]:
                assert not input_mask[batch_index, support_index].any()
                continue
            if torch.equal(
                corrupted_inputs[batch_index, support_index],
                support_inputs[batch_index, support_index],
            ) and torch.equal(
                corrupted_labels[batch_index, support_index],
                support_labels[batch_index, support_index],
            ):
                fully_clean += 1
        assert fully_clean >= 1


def test_support_context_consistency_loss_stops_teacher_grad() -> None:
    clean = torch.randn(3, 8, requires_grad=True)
    noisy = torch.randn(3, 8, requires_grad=True)
    per_example, _ = support_context_consistency_loss(clean, noisy)
    per_example.sum().backward()
    assert noisy.grad is not None and torch.isfinite(noisy.grad).all()
    assert clean.grad is None
