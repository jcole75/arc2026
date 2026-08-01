from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from models.recursive_reasoning.rm import (
    ACTLoopState,
    RecurrentState,
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
)


class _CaptureCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received_states: list[RecurrentState] = []

    def encode_task(self, _batch: dict[str, torch.Tensor]) -> None:
        return None

    def forward(
        self,
        carry: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: torch.Tensor | None,
        state_noise_scheduler=None,
    ):
        del task_prefix, state_noise_scheduler
        self.received_states.append(carry)
        batch_size = batch["inputs"].shape[0]
        logits = torch.zeros(batch_size, 1, 3)
        q_logits = torch.zeros(batch_size)
        return carry, logits, (q_logits, q_logits), None


def _model(
    *,
    noise_std: float,
    training: bool,
    training_noise_std: float = 0.0,
) -> RecursiveReasoningModel:
    # This focused wrapper fixture exercises the exact boundary immediately
    # before the deep core, without requiring a full transformer setup.
    model = RecursiveReasoningModel.__new__(RecursiveReasoningModel)
    nn.Module.__init__(model)
    model.config = types.SimpleNamespace(
        discrete_diffusion_init=False,
        halt_max_steps=4,
        halt_exploration_prob=0.0,
        no_ACT_continue=True,
        training_scratchpad_noise_std=training_noise_std,
        inference_scratchpad_noise_std=noise_std,
    )
    model.core = _CaptureCore()
    model.state_noise_scheduler = None
    model.train(training)
    return model


def _carry() -> ACTLoopState:
    recurrent_state = RecurrentState(
        decode_latent=torch.zeros(2, 3, 4),
        scratchpad_latent=torch.zeros(2, 3, 4),
    )
    return ACTLoopState(
        recurrent_state=recurrent_state,
        step_count=torch.zeros(2, dtype=torch.int32),
        is_halted=torch.zeros(2, dtype=torch.bool),
        active_batch={"inputs": torch.zeros(2, 1, dtype=torch.long)},
        task_prefix=None,
    )


def _core_config(**updates) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
        batch_size=2,
        seq_len=4,
        num_puzzle_identifiers=1,
        vocab_size=8,
        mask_token_id=7,
        H_cycles=1,
        L_cycles=2,
        H_layers=0,
        L_layers=2,
        hidden_size=16,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=1,
        recurrent_layer_schedule="forward_reverse_pair",
        recurrent_layer_inference_schedule="forward_only",
    )
    return config.model_copy(update=updates)


def test_core_wires_inference_schedule_without_checkpoint_parameters() -> None:
    core = RecursiveReasoningCore(_core_config())

    assert core.recurrent_block.layer_schedule == "forward_reverse_pair"
    assert core.recurrent_block.inference_schedule == "forward_only"


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        (
            {
                "recurrent_layer_schedule": "all",
                "recurrent_layer_inference_schedule": "forward_only",
            },
            "requires a two-layer reverse schedule",
        ),
        (
            {"inference_scratchpad_noise_std": -0.01},
            "finite and nonnegative",
        ),
        (
            {"training_scratchpad_noise_std": -0.01},
            "finite and nonnegative",
        ),
    ),
)
def test_inference_policy_config_validation(
    updates: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RecursiveReasoningCore(_core_config(**updates))


def test_inference_noise_is_added_immediately_before_the_core_call() -> None:
    model = _model(noise_std=0.25, training=False)
    carry = _carry()
    batch = {"inputs": torch.zeros(2, 1, dtype=torch.long)}

    torch.manual_seed(123)
    expected_noise = torch.randn_like(
        carry.recurrent_state.scratchpad_latent
    ) * 0.25
    torch.manual_seed(123)
    model(carry, batch)

    received = model.core.received_states[0]
    torch.testing.assert_close(
        received.scratchpad_latent,
        carry.recurrent_state.scratchpad_latent + expected_noise,
        rtol=0,
        atol=0,
    )
    assert received.decode_latent is carry.recurrent_state.decode_latent


def test_inference_noise_default_and_training_paths_are_unchanged() -> None:
    batch = {"inputs": torch.zeros(2, 1, dtype=torch.long)}
    carry = _carry()

    default_model = _model(noise_std=0.0, training=False)
    default_model(carry, batch)
    assert (
        default_model.core.received_states[0] is carry.recurrent_state
    )

    train_model = _model(noise_std=0.25, training=True)
    train_model(carry, batch)
    assert train_model.core.received_states[0] is carry.recurrent_state


def test_training_noise_is_added_and_clean_eval_remains_available() -> None:
    batch = {"inputs": torch.zeros(2, 1, dtype=torch.long)}
    carry = _carry()
    model = _model(
        noise_std=0.0,
        training=True,
        training_noise_std=0.1,
    )

    torch.manual_seed(456)
    expected_noise = torch.randn_like(
        carry.recurrent_state.scratchpad_latent
    ) * 0.1
    torch.manual_seed(456)
    model(carry, batch)

    received = model.core.received_states[0]
    torch.testing.assert_close(
        received.scratchpad_latent,
        carry.recurrent_state.scratchpad_latent + expected_noise,
        rtol=0,
        atol=0,
    )

    model.eval()
    model.core.received_states.clear()
    model(carry, batch)
    assert model.core.received_states[0] is carry.recurrent_state
