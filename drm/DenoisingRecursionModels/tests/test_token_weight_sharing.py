from __future__ import annotations

import torch

from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
)


def _config(mode: str) -> RecursiveReasoningConfig:
    return RecursiveReasoningConfig(
        batch_size=2,
        seq_len=16,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=1,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        support_context=True,
        support_encoder_channels=8,
        token_weight_sharing=mode,
    )


def test_all_token_matrices_share_one_parameter() -> None:
    model = RecursiveReasoningCore(_config("input_label_output"))

    assert (
        model.embed_tokens.embedding_weight
        is model.embed_tokens_labels.embedding_weight
        is model.lm_head.weight
    )
    token_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if "embed_tokens" in name or "lm_head.weight" in name
    ]
    assert len(token_parameters) == 1


def test_untied_checkpoint_is_averaged_and_retied_after_load() -> None:
    model = RecursiveReasoningCore(_config("input_label_output"))
    state = {key: value.clone() for key, value in model.state_dict().items()}
    state["embed_tokens.embedding_weight"].fill_(1)
    state["embed_tokens_labels.embedding_weight"].fill_(2)
    state["lm_head.weight"].fill_(3)

    model.load_state_dict(state, assign=True)

    shared = model.embed_tokens.embedding_weight
    assert shared is model.embed_tokens_labels.embedding_weight
    assert shared is model.lm_head.weight
    torch.testing.assert_close(shared, torch.full_like(shared, 2), rtol=0, atol=0)


def test_halt_head_can_train_without_backpropagating_to_backbone_features() -> None:
    attached = RecursiveReasoningCore(_config("none"))
    attached.q_head.weight.data.fill_(0.25)
    attached_features = torch.randn(2, 17, 32, requires_grad=True)
    attached._decode_q_logits(attached_features).sum().backward()
    assert attached_features.grad is not None
    assert torch.count_nonzero(attached_features.grad).item() > 0

    detached_config = _config("none")
    detached_config.halt_loss_backprop_to_backbone = False
    detached = RecursiveReasoningCore(detached_config)
    detached.q_head.weight.data.fill_(0.25)
    detached_features = torch.randn(2, 17, 32, requires_grad=True)
    detached._decode_q_logits(detached_features).sum().backward()

    assert detached_features.grad is None
    assert detached.q_head.weight.grad is not None
    assert torch.count_nonzero(detached.q_head.weight.grad).item() > 0
