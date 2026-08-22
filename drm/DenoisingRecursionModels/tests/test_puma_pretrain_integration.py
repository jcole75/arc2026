import types

import pytest
import torch
from torch import nn

import pretrain
from models.puma_curriculum import ProgressiveUnmaskingBuffer


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.core = types.SimpleNamespace(
            config=types.SimpleNamespace(mask_token_id=3)
        )


def _config(**overrides):
    values = {
        "epochs": 10,
        "global_batch_size": 2,
        "max_steps": None,
        "resume_checkpoint_state": True,
        "resume_optimizer_allow_appended_params": False,
        "progressive_unmasking": True,
        "progressive_unmasking_fraction": 1.0,
        "progressive_unmasking_reveals_per_step": 1,
        "progressive_unmasking_confidence_threshold": None,
        "progressive_unmasking_initialize_from_ordinary_step": 100,
        "temporal_consistency_weight": 0.0,
        "x_prediction_alignment_weight": 0.0,
        "arch": types.SimpleNamespace(
            discrete_diffusion_init=True,
            self_generated_error_training=False,
            input_denoising=False,
        ),
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _metadata():
    return types.SimpleNamespace(total_groups=2, mean_puzzle_examples=2.0)


def _patch_model(monkeypatch, payload):
    model = _FakeModel()
    monkeypatch.setattr(
        pretrain,
        "create_model",
        lambda *_args, **_kwargs: (model, [], [], payload),
    )
    return model


def test_declared_ordinary_source_step_can_initialize_progressive_buffer(
    monkeypatch,
) -> None:
    _patch_model(monkeypatch, {"step": 100})
    state = pretrain.init_train_state(
        _config(), _metadata(), rank=0, world_size=1
    )
    assert state.step == 100
    assert isinstance(
        state.progressive_unmasking_buffer,
        ProgressiveUnmaskingBuffer,
    )
    with pytest.raises(RuntimeError, match="uninitialized"):
        _ = state.progressive_unmasking_buffer.stage


def test_missing_buffer_at_any_other_resume_step_fails_closed(monkeypatch) -> None:
    _patch_model(monkeypatch, {"step": 101})
    with pytest.raises(ValueError, match="no buffer state at step 101"):
        pretrain.init_train_state(
            _config(), _metadata(), rank=0, world_size=1
        )


def test_progressive_buffer_restores_exact_checkpoint_state(monkeypatch) -> None:
    source = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    batch = {
        "inputs": torch.tensor([[1, 0], [2, 0]]),
        "labels": torch.tensor([[1, 2], [2, 1]]),
    }
    source.prepare_batch(
        batch,
        schedule_mask_ratios=torch.tensor([0.0, 0.5, 1.0]),
    )
    source.advance(
        torch.tensor(
            [
                [[0.0, 2.0, 0.0, -5.0], [0.0, 1.0, 0.0, -5.0]],
                [[0.0, 1.0, 0.0, -5.0], [0.0, 2.0, 0.0, -5.0]],
            ]
        )
    )
    _patch_model(
        monkeypatch,
        {"step": 101, "progressive_unmasking_buffer": source.state_dict()},
    )
    state = pretrain.init_train_state(
        _config(), _metadata(), rank=0, world_size=1
    )
    assert state.step == 101
    assert state.progressive_unmasking_buffer.stage.tolist() == [1, 1]


def test_progressive_checkpoint_cannot_resume_with_feature_disabled(
    monkeypatch,
) -> None:
    source = ProgressiveUnmaskingBuffer(mask_token_id=3, reveals_per_step=1)
    source.prepare_batch(
        {
            "inputs": torch.tensor([[1, 0], [2, 0]]),
            "labels": torch.tensor([[1, 2], [2, 1]]),
        },
        schedule_mask_ratios=torch.tensor([0.0, 0.5, 1.0]),
    )
    _patch_model(
        monkeypatch,
        {"step": 101, "progressive_unmasking_buffer": source.state_dict()},
    )
    with pytest.raises(ValueError, match="feature is disabled"):
        pretrain.init_train_state(
            _config(progressive_unmasking=False),
            _metadata(),
            rank=0,
            world_size=1,
        )


def test_multi_rank_progressive_resume_is_rejected(monkeypatch) -> None:
    _patch_model(monkeypatch, {"step": 100})
    with pytest.raises(ValueError, match="requires one rank"):
        pretrain.init_train_state(
            _config(), _metadata(), rank=0, world_size=2
        )


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [
        (0.25, [False, False, False, True, False, False, False, True]),
        (0.5, [False, True, False, True, False, True, False, True]),
        (1.0, [True] * 8),
        (0.3, [False, False, False, True, False, False, True, False, False, True]),
    ],
)
def test_progressive_update_schedule_has_exact_deterministic_dose(
    fraction,
    expected,
) -> None:
    actual = [
        pretrain.progressive_unmasking_active_for_step(step, fraction)
        for step in range(1, len(expected) + 1)
    ]
    assert actual == expected


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.1, float("nan")])
def test_progressive_update_schedule_rejects_invalid_fraction(fraction) -> None:
    with pytest.raises(ValueError, match="fraction"):
        pretrain.progressive_unmasking_active_for_step(1, fraction)
