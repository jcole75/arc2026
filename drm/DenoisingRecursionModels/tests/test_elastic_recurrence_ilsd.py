from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from models.losses import (
    elastic_ilsd_ramp_fraction,
    elastic_intermediate_auxiliary,
    stablemax_cross_entropy,
)
from models.recursive_reasoning.rm import (
    ACTLoopState,
    RecurrentState,
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
    elastic_intermediate_cycle_for_step,
    elastic_recurrence_depth_for_step,
)
from pretrain import _attach_elastic_recurrence_controls


def _config(**updates: object) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
        batch_size=2,
        seq_len=4,
        num_puzzle_identifiers=1,
        vocab_size=8,
        mask_token_id=7,
        H_cycles=1,
        L_cycles=4,
        H_layers=0,
        L_layers=2,
        hidden_size=16,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=0,
        discrete_diffusion_init=True,
    )
    return config.model_copy(update=updates)


class _CountingBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[int, bool]] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        *,
        recurrent_step: int,
        write_mode: bool,
        **_kwargs,
    ) -> torch.Tensor:
        self.calls.append((recurrent_step, write_mode))
        return hidden_states + input_injection


class _RecordingEditPrior(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.latents: list[torch.Tensor] = []

    def logit_delta(
        self,
        latent: torch.Tensor,
        inputs: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del inputs, support_inputs, support_labels, support_mask
        self.latents.append(latent)
        delta = torch.full(
            (*latent.shape[:2], self.vocab_size),
            0.25,
            device=latent.device,
            dtype=latent.dtype,
        )
        zero = latent.new_zeros(())
        return delta, {
            "gate_abs": zero,
            "prior_rms": zero,
            "seen_row_fraction": zero,
            "query_seen_transition_fraction": zero,
            "query_copy_fallback_fraction": zero,
        }


def _batch(*, step: int, depth: int) -> dict[str, torch.Tensor]:
    return {
        "inputs": torch.tensor([[2, 3, 4, 5], [5, 4, 3, 2]]),
        "labels": torch.tensor([[2, 3, 4, 5], [5, 4, 3, 2]]),
        "support_inputs": torch.zeros(2, 1, 4, dtype=torch.long),
        "support_labels": torch.zeros(2, 1, 4, dtype=torch.long),
        "support_mask": torch.zeros(2, 1, dtype=torch.bool),
        "elastic_recurrence_depth": torch.full((2,), depth, dtype=torch.long),
        "elastic_recurrence_train_step": torch.full((2,), step, dtype=torch.long),
    }


def _state() -> RecurrentState:
    return RecurrentState(
        decode_latent=torch.zeros(2, 4, 16),
        scratchpad_latent=torch.zeros(2, 4, 16),
    )


def test_balanced_depth_and_student_schedules_are_exact_resume_functions() -> None:
    depths = (2, 3, 4, 5, 6)
    assert [
        elastic_recurrence_depth_for_step(depths, step)
        for step in range(1, 11)
    ] == [2, 3, 4, 5, 6, 2, 3, 4, 5, 6]
    assert [
        elastic_intermediate_cycle_for_step(
            selected_depth=4,
            optimizer_step=step,
            schedule_length=len(depths),
        )
        for step in (3, 8, 13, 18)
    ] == [1, 2, 3, 4]


def test_c4_anchored_schedule_is_exact_resume_and_compute_matched() -> None:
    schedule = (4, 2, 4, 3, 4, 5, 4, 6, 4, 4)
    assert sum(schedule) == 10 * 4
    assert [
        elastic_recurrence_depth_for_step(schedule, step)
        for step in range(1, 21)
    ] == list(schedule) * 2


def test_pretrain_control_attachment_uses_restored_optimizer_step() -> None:
    arch = types.SimpleNamespace(
        elastic_recurrence_depths=(2, 3, 4, 5, 6),
        elastic_intermediate_loss_weight=0.0,
        elastic_ilsd_weight=0.0,
        L_cycles=4,
    )
    config = types.SimpleNamespace(arch=arch)
    batch = {"inputs": torch.zeros(3, 4, dtype=torch.long)}
    _attach_elastic_recurrence_controls(
        config,
        types.SimpleNamespace(step=8),
        batch,
    )
    assert batch["elastic_recurrence_depth"].tolist() == [4, 4, 4]
    assert batch["elastic_recurrence_train_step"].tolist() == [8, 8, 8]


def test_pretrain_control_attachment_uses_anchored_schedule() -> None:
    schedule = (4, 2, 4, 3, 4, 5, 4, 6, 4, 4)
    arch = types.SimpleNamespace(
        elastic_recurrence_depths=(2, 3, 4, 5, 6),
        elastic_recurrence_schedule=schedule,
        elastic_intermediate_loss_weight=0.0,
        elastic_ilsd_weight=0.0,
        L_cycles=4,
    )
    config = types.SimpleNamespace(arch=arch)
    for step, expected in enumerate(schedule, start=1):
        batch = {"inputs": torch.zeros(2, 4, dtype=torch.long)}
        _attach_elastic_recurrence_controls(
            config,
            types.SimpleNamespace(step=step),
            batch,
        )
        assert batch["elastic_recurrence_depth"].eq(expected).all()


def test_training_uses_selected_depth_and_same_head_and_edit_prior() -> None:
    core = RecursiveReasoningCore(
        _config(
            elastic_recurrence_depths=(2, 3, 4, 5, 6),
            elastic_intermediate_loss_weight=0.25,
            elastic_ilsd_weight=0.25,
            elastic_ilsd_ramp_steps=250,
        )
    )
    block = _CountingBlock()
    edit_prior = _RecordingEditPrior(core.config.vocab_size)
    core.recurrent_block = block
    core.support_edit_logit_prior = edit_prior
    core.train()

    _new_state, final_logits, _q_logits, outputs = core(
        _state(),
        _batch(step=1, depth=2),
        task_prefix=None,
    )

    assert block.calls == [(0, False), (1, False), (2, True)]
    assert outputs is not None
    assert outputs["elastic_recurrence_depth"].item() == 2
    assert outputs["elastic_intermediate_cycle"].item() == 1
    assert len(edit_prior.latents) == 2
    expected_final = core.lm_head(edit_prior.latents[0]) + 0.25
    expected_student = core.lm_head(edit_prior.latents[1]) + 0.25
    torch.testing.assert_close(final_logits, expected_final, rtol=0, atol=0)
    torch.testing.assert_close(
        outputs["elastic_intermediate_logits"],
        expected_student,
        rtol=0,
        atol=0,
    )


def test_fixed_c4_elastic_control_is_step_zero_bitwise_equal() -> None:
    torch.manual_seed(731)
    control = RecursiveReasoningCore(_config())
    elastic = RecursiveReasoningCore(
        _config(elastic_recurrence_depths=(4,))
    )
    elastic.load_state_dict(control.state_dict(), strict=True)
    control.train()
    elastic.train()
    control_batch = _batch(step=1, depth=4)
    del control_batch["elastic_recurrence_depth"]
    del control_batch["elastic_recurrence_train_step"]

    control_state, control_logits, control_q, _control_outputs = control(
        _state(),
        control_batch,
        task_prefix=None,
    )
    elastic_state, elastic_logits, elastic_q, elastic_outputs = elastic(
        _state(),
        _batch(step=1, depth=4),
        task_prefix=None,
    )

    torch.testing.assert_close(control_logits, elastic_logits, rtol=0, atol=0)
    torch.testing.assert_close(control_q[0], elastic_q[0], rtol=0, atol=0)
    torch.testing.assert_close(control_q[1], elastic_q[1], rtol=0, atol=0)
    torch.testing.assert_close(
        control_state.decode_latent,
        elastic_state.decode_latent,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        control_state.scratchpad_latent,
        elastic_state.scratchpad_latent,
        rtol=0,
        atol=0,
    )
    assert elastic_outputs is not None
    assert elastic_outputs["elastic_recurrence_depth"].item() == 4


def test_eval_without_controls_keeps_fixed_configured_depth() -> None:
    core = RecursiveReasoningCore(
        _config(
            elastic_recurrence_depths=(2, 3, 4, 5, 6),
            elastic_intermediate_loss_weight=0.25,
            elastic_ilsd_weight=0.25,
            elastic_ilsd_ramp_steps=250,
        )
    )
    block = _CountingBlock()
    core.recurrent_block = block
    core.eval()
    batch = _batch(step=1, depth=2)
    del batch["elastic_recurrence_depth"]
    del batch["elastic_recurrence_train_step"]

    _new_state, _logits, _q_logits, outputs = core(
        _state(),
        batch,
        task_prefix=None,
    )

    assert block.calls == [
        (0, False),
        (1, False),
        (2, False),
        (3, False),
        (4, True),
    ]
    assert outputs is None or "elastic_recurrence_depth" not in outputs


def test_ilsd_detaches_teacher_and_masks_invalid_tokens() -> None:
    student = torch.randn(2, 3, 5, requires_grad=True)
    teacher = torch.randn(2, 3, 5, requires_grad=True)
    labels = torch.tensor([[2, 3, -100], [1, 4, -100]])
    mask = labels != -100
    outputs = {
        "logits": teacher,
        "elastic_intermediate_logits": student,
        "elastic_recurrence_depth": torch.tensor(4.0),
        "elastic_recurrence_train_step": torch.tensor(250),
        "elastic_intermediate_cycle": torch.tensor(3.0),
    }
    config = types.SimpleNamespace(
        elastic_intermediate_loss_weight=0.25,
        elastic_ilsd_weight=0.25,
        elastic_ilsd_ramp_steps=250,
        elastic_ilsd_temperature=1.0,
        eos_loss_weight=1.0,
    )

    loss, metrics = elastic_intermediate_auxiliary(
        outputs,
        labels,
        mask,
        stablemax_cross_entropy,
        config,
    )
    assert isinstance(loss, torch.Tensor)
    loss.backward()

    assert teacher.grad is None
    assert student.grad is not None
    assert student.grad[:, 2].count_nonzero().item() == 0
    assert metrics["elastic_ilsd_ramp"].item() == pytest.approx(2.0)
    assert metrics["elastic_intermediate_gt_weight"].item() == 0.0
    assert metrics["elastic_ilsd_weight"].item() == pytest.approx(0.5)


def test_ilsd_ramp_endpoints() -> None:
    assert elastic_ilsd_ramp_fraction(1, 250) == 0.0
    assert elastic_ilsd_ramp_fraction(250, 250) == 1.0
    assert elastic_ilsd_ramp_fraction(125, 250) == pytest.approx(124 / 249)


@pytest.mark.parametrize(
    ("step", "expected_gt_weight", "expected_ilsd_weight"),
    ((1, 0.25, 0.0), (250, 0.0, 0.25)),
)
def test_mild_ilsd_objective_exchanges_constant_auxiliary_weight(
    step: int,
    expected_gt_weight: float,
    expected_ilsd_weight: float,
) -> None:
    outputs = {
        "logits": torch.randn(1, 2, 5),
        "elastic_intermediate_logits": torch.randn(1, 2, 5),
        "elastic_recurrence_depth": torch.tensor(4.0),
        "elastic_recurrence_train_step": torch.tensor(step),
        "elastic_intermediate_cycle": torch.tensor(1.0),
    }
    labels = torch.tensor([[2, 3]])
    config = types.SimpleNamespace(
        elastic_intermediate_loss_weight=0.25,
        elastic_ilsd_weight=0.25,
        elastic_ilsd_ramp_steps=250,
        elastic_ilsd_temperature=1.0,
        eos_loss_weight=1.0,
    )

    _loss, metrics = elastic_intermediate_auxiliary(
        outputs,
        labels,
        torch.ones_like(labels, dtype=torch.bool),
        stablemax_cross_entropy,
        config,
    )

    assert metrics["elastic_intermediate_gt_weight"].item() == pytest.approx(
        expected_gt_weight
    )
    assert metrics["elastic_ilsd_weight"].item() == pytest.approx(
        expected_ilsd_weight
    )


def test_active_batch_refreshes_elastic_controls_for_unhalted_items() -> None:
    model = RecursiveReasoningModel.__new__(RecursiveReasoningModel)
    nn.Module.__init__(model)
    carry = ACTLoopState(
        recurrent_state=_state(),
        step_count=torch.zeros(2, dtype=torch.long),
        is_halted=torch.zeros(2, dtype=torch.bool),
        active_batch={
            "inputs": torch.ones(2, 4, dtype=torch.long),
            "elastic_recurrence_depth": torch.full((2,), 2, dtype=torch.long),
            "elastic_recurrence_train_step": torch.full((2,), 1, dtype=torch.long),
        },
        task_prefix=None,
    )
    new_batch = {
        "inputs": torch.full((2, 4), 9, dtype=torch.long),
        "elastic_recurrence_depth": torch.full((2,), 3, dtype=torch.long),
        "elastic_recurrence_train_step": torch.full((2,), 2, dtype=torch.long),
    }

    merged = model._merge_active_batch(carry, new_batch)

    assert merged["inputs"].eq(1).all()
    assert merged["elastic_recurrence_depth"].eq(3).all()
    assert merged["elastic_recurrence_train_step"].eq(2).all()


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"elastic_recurrence_depths": (2, 2)}, "duplicates"),
        ({"elastic_recurrence_depths": (0, 4)}, "positive"),
        (
            {
                "elastic_recurrence_depths": (2, 3, 4),
                "elastic_recurrence_schedule": (2, 5, 4),
            },
            "configured elastic depths",
        ),
        ({"elastic_ilsd_temperature": 0.0}, "temperature"),
        ({"elastic_ilsd_ramp_steps": -1}, "ramp"),
        (
            {
                "elastic_recurrence_depths": (2, 3),
                "routed_num_experts": 2,
            },
            "dense non-routed",
        ),
    ),
)
def test_elastic_config_validation(
    updates: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RecursiveReasoningCore(_config(**updates))
