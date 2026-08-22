from __future__ import annotations

import pytest
import torch

from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)


def _config() -> RecursiveReasoningConfig:
    return RecursiveReasoningConfig(
        batch_size=2,
        seq_len=16,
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
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=1,
        support_context=True,
        support_encoder_channels=8,
        discrete_diffusion_init=True,
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "inputs": torch.randint(0, 12, (2, 16)),
        "labels": torch.randint(0, 12, (2, 16)),
        "puzzle_identifiers": torch.zeros(2, dtype=torch.long),
        "support_inputs": torch.randint(0, 12, (2, 2, 16)),
        "support_labels": torch.randint(0, 12, (2, 2, 16)),
        "support_mask": torch.ones(2, 2, dtype=torch.bool),
    }


def test_monotonic_decoder_preserves_commits_and_fixed_progress() -> None:
    config = _config()
    config.diffusion_inference_monotonic_rule = "confidence"
    model = RecursiveReasoningModel(config.model_dump()).eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current = torch.full_like(batch["labels"], model.config.mask_token_id)
    current[:, 0] = 7
    logits = torch.zeros(*current.shape, model.config.vocab_size)
    logits[..., 1] = torch.arange(16, dtype=torch.float32)
    decoder_state: dict[str, torch.Tensor] = {}

    _, halfway = model.update_drm_eval_carry(
        carry,
        {"preds": logits.argmax(dim=-1), "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert halfway[:, 0].eq(7).all()
    assert (~halfway.eq(model.config.mask_token_id)).sum(dim=1).tolist() == [8, 8]
    assert decoder_state["monotonic_last_commit_count"].tolist() == [7, 7]

    terminal_logits = torch.zeros_like(logits)
    terminal_logits[..., 3] = 5
    _, terminal = model.update_drm_eval_carry(
        carry,
        {"preds": terminal_logits.argmax(dim=-1), "logits": terminal_logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=halfway,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert not terminal.eq(model.config.mask_token_id).any()
    assert terminal[halfway != model.config.mask_token_id].equal(
        halfway[halfway != model.config.mask_token_id]
    )


def test_monotonic_decoder_rule_is_validated_and_exclusive() -> None:
    invalid = _config()
    invalid.diffusion_inference_monotonic_rule = "entropy"
    with pytest.raises(ValueError, match="none, confidence, or margin"):
        RecursiveReasoningModel(invalid.model_dump())

    conflicting = _config()
    conflicting.diffusion_inference_monotonic_rule = "margin"
    conflicting.diffusion_inference_confidence_masking = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())
