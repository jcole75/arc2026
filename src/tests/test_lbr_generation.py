from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from modules.generation.lbr import (
    LBRRouter,
    LBRSettings,
    attach_lbr_router,
    build_lbr_tree,
    lbr_generate_texts,
    lbr_supervised_router_loss,
)


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    bos_token_id = 0

    def decode(self, token_ids, skip_special_tokens=True):
        toks = [int(tok) for tok in token_ids]
        if skip_special_tokens:
            toks = [tok for tok in toks if tok not in {self.pad_token_id, self.eos_token_id}]
        return " ".join(str(tok) for tok in toks)


class _Encoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Embedding(16, hidden)

    def forward(self, input_ids, attention_mask=None, return_dict=True):
        return SimpleNamespace(last_hidden_state=self.proj(input_ids))


class _TinySeq2Seq(nn.Module):
    def __init__(self, hidden: int = 8, vocab: int = 7):
        super().__init__()
        self.config = SimpleNamespace(
            is_encoder_decoder=True,
            d_model=hidden,
            vocab_size=vocab,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=2,
        )
        self.encoder = _Encoder(hidden)
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, vocab)

    def get_encoder(self):
        return self.encoder

    def forward(
        self,
        encoder_outputs=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        use_cache=False,
        output_hidden_states=False,
        return_dict=True,
    ):
        hidden = self.embed(decoder_input_ids)
        logits = self.proj(hidden)
        if output_hidden_states:
            return SimpleNamespace(logits=logits, decoder_hidden_states=(hidden,))
        return SimpleNamespace(logits=logits)


def test_lbr_settings_aliases_and_router_shape():
    settings = LBRSettings.from_config(
        {
            "K": 2,
            "L": 2,
            "router_dim": 16,
            "router_heads": 4,
            "sample_with_replacement": "false",
            "seed": "123",
        }
    )
    assert settings.width == 2
    assert settings.depth == 2
    assert settings.sample_with_replacement is False
    assert settings.seed == 123
    router = LBRRouter(hidden_dim=8, settings=settings)
    logits = router(torch.randn(3, 4, 2, 8), width=2)
    assert logits.shape == (3, 2)


def test_lbr_generation_returns_requested_rows():
    torch.manual_seed(0)
    model = _TinySeq2Seq()
    tokenizer = _TinyTokenizer()
    cfg = SimpleNamespace(num_return_sequences=2, max_generation_length=3)
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    rows = lbr_generate_texts(
        model,
        tokenizer,
        input_ids,
        attention_mask,
        cfg,
        {"enabled": True, "depth": 1, "width": 2, "sampling_temperature": 0.0, "router_policy": "prob_weighted"},
    )
    assert len(rows) == 1
    assert len(rows[0]) == 2
    assert all(isinstance(text, str) for text in rows[0])


def test_lbr_depth_two_tree_groups_paths_by_root_token():
    torch.manual_seed(0)
    model = _TinySeq2Seq()
    settings = LBRSettings.from_config(
        {
            "enabled": True,
            "depth": 2,
            "width": 2,
            "router_dim": 16,
            "router_heads": 4,
            "sampling_temperature": 0.0,
        }
    )
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    enc = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)

    tree = build_lbr_tree(model, enc.last_hidden_state, attention_mask, [], settings, tokenizer=_TinyTokenizer())

    assert tree.path_hidden_states.shape == (4, 2, 8)
    assert tree.path_token_ids.shape == (4, 2)
    assert tree.path_token_ids[0, 0].item() == tree.path_token_ids[1, 0].item()
    assert tree.path_token_ids[2, 0].item() == tree.path_token_ids[3, 0].item()
    assert tree.path_token_ids[0, 0].item() != tree.path_token_ids[2, 0].item()


def test_lbr_seed_makes_sampled_generation_reproducible():
    torch.manual_seed(2)
    model = _TinySeq2Seq()
    tokenizer = _TinyTokenizer()
    cfg = SimpleNamespace(num_return_sequences=2, max_generation_length=4)
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    lbr_cfg = {
        "enabled": True,
        "depth": 1,
        "width": 2,
        "sampling_temperature": 1.0,
        "router_policy": "prob_weighted",
        "route_strategy": "sample",
        "seed": 17,
    }

    first = lbr_generate_texts(model, tokenizer, input_ids, attention_mask, cfg, lbr_cfg)
    second = lbr_generate_texts(model, tokenizer, input_ids, attention_mask, cfg, lbr_cfg)

    assert first == second


def test_lbr_supervised_router_loss_backprops_to_router():
    torch.manual_seed(1)
    model = _TinySeq2Seq()
    settings = LBRSettings.from_config(
        {
            "enabled": True,
            "depth": 1,
            "width": 2,
            "router_dim": 16,
            "router_heads": 4,
            "sampling_temperature": 0.0,
            "training_positions": 1,
            "router_loss_weight": 1.0,
        }
    )
    attach_lbr_router(model, settings)
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([[3, 4, 2]])

    loss = lbr_supervised_router_loss(model, input_ids, attention_mask, labels, settings, tokenizer=_TinyTokenizer())

    assert loss is not None
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.lbr_router.parameters() if p.requires_grad]
    assert any(grad is not None and torch.isfinite(grad).all() for grad in grads)
