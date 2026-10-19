from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from standalone.qwen27_compact_ttt.compact_vocab import (
    build_compact_codec,
    build_compact_vocab,
    compact_model_embeddings,
    compact_model_vocab,
    default_json_grammar_texts,
)


class _Tokenizer:
    vocab_size = 8
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = None
    unk_token_id = 2
    pad_token = "<pad>"
    eos_token = "<eos>"
    unk_token = "<unk>"

    _vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7}

    def encode(self, text, add_special_tokens=False, **_kwargs):
        ids = [self._vocab.get(char, self.unk_token_id) for char in str(text)]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids, skip_special_tokens=False, **_kwargs):
        inverse = {value: key for key, value in self._vocab.items()}
        pieces = []
        for value in ids:
            token = inverse[int(value)]
            if skip_special_tokens and int(value) in {0, 1, 2}:
                continue
            pieces.append(token)
        return "".join(pieces)

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token, self.unk_token_id)

    def convert_ids_to_tokens(self, ids):
        inverse = {value: key for key, value in self._vocab.items()}
        if isinstance(ids, int):
            return inverse[int(ids)]
        return [inverse[int(value)] for value in ids]

    def get_vocab(self):
        return dict(self._vocab)

    def apply_chat_template(self, messages, *, tokenize=False, **_kwargs):
        text = "".join(str(message["content"]) for message in messages)
        return self.encode(text) if tokenize else text


class _TinyCausalLM(nn.Module):
    def __init__(self, *, tied: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        if tied:
            self.lm_head.weight = self.embed_tokens.weight
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.arange(32, dtype=torch.float32).reshape(8, 4))
            if not tied:
                self.lm_head.weight.copy_(100 + torch.arange(32, dtype=torch.float32).reshape(8, 4))
        self.config = SimpleNamespace(
            vocab_size=8,
            pad_token_id=0,
            eos_token_id=1,
            tie_word_embeddings=tied,
            text_config=SimpleNamespace(vocab_size=8, pad_token_id=0, eos_token_id=1),
        )
        self.generation_config = SimpleNamespace(vocab_size=8, pad_token_id=0, eos_token_id=1)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def test_codec_remaps_visible_rows_and_rejects_unseen_ids(tmp_path):
    tokenizer = _Tokenizer()
    codec = build_compact_codec(tokenizer, texts=["ab"], grammar_texts=["cd"])

    assert codec.compact_to_source == (0, 1, 2, 3, 4, 5, 6)
    assert codec.encode("ab") == [3, 4]
    assert codec.decode([3, 4], tokenizer) == "ab"
    assert codec.encode_ids([3, -100, 4], allow_ignore=True) == [3, -100, 4]
    codec.save(tmp_path / "compact.json")
    assert (tmp_path / "compact.json").is_file()
    with pytest.raises(KeyError, match="absent"):
        codec.map_ids([7])


def test_compatibility_build_and_batch_adapter():
    tokenizer = _Tokenizer()
    codec = build_compact_vocab(tokenizer, [[3, 4], [5]])
    batch = codec(["ab", "c"], add_special_tokens=False, padding=True, return_tensors="pt")
    assert tuple(batch["input_ids"].shape) == (2, 2)
    assert tuple(batch["attention_mask"].shape) == (2, 2)
    assert codec.batch_decode([[3, 4], [5]], skip_special_tokens=False) == ["ab", "c"]


def test_compaction_preserves_untied_embedding_and_lm_head_rows():
    tokenizer = _Tokenizer()
    codec = build_compact_codec(tokenizer, token_ids=[[6], [3], [1]])
    model = _TinyCausalLM(tied=False)
    old_embed = model.embed_tokens.weight.detach().clone()
    old_head = model.lm_head.weight.detach().clone()

    report = compact_model_embeddings(model, codec)

    assert report["tied_before"] is False
    assert report["tied_after"] is False
    assert torch.equal(model.embed_tokens.weight, old_embed[list(codec.compact_to_source)])
    assert torch.equal(model.lm_head.weight, old_head[list(codec.compact_to_source)])
    assert model.embed_tokens.weight.shape == (5, 4)
    assert model.lm_head.weight.shape == (5, 4)
    assert model.config.vocab_size == 5
    assert model.config.text_config.vocab_size == 5
    assert model.generation_config.eos_token_id == codec.eos_token_id


def test_compaction_slices_output_bias_and_remaps_padding_idx():
    tokenizer = _Tokenizer()
    codec = build_compact_codec(tokenizer, token_ids=[[6], [3], [1]])
    model = _TinyCausalLM(tied=False)
    model.embed_tokens.padding_idx = 6
    old_weight = model.lm_head.weight.detach().clone()
    model.lm_head = nn.Linear(4, 8, bias=True)
    with torch.no_grad():
        model.lm_head.weight.copy_(old_weight)
        model.lm_head.bias.copy_(torch.arange(8, dtype=torch.float32) + 50)
    old_bias = model.lm_head.bias.detach().clone()

    report = compact_model_embeddings(model, codec)

    assert report["lm_head_bias_compacted"] is True
    assert torch.equal(model.lm_head.bias, old_bias[list(codec.compact_to_source)])
    assert model.embed_tokens.padding_idx == codec.source_to_compact[6]


def test_compaction_preserves_tied_alias_and_logits_width():
    tokenizer = _Tokenizer()
    codec = build_compact_codec(tokenizer, token_ids=[[6], [3], [1]])
    model = _TinyCausalLM(tied=True)
    old_embed = model.embed_tokens.weight.detach().clone()

    report = compact_model_vocab(model, codec)

    assert report["tied_before"] is True
    assert report["tied_after"] is True
    assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert torch.equal(model.lm_head.weight, old_embed[list(codec.compact_to_source)])
    logits = torch.nn.functional.linear(model.embed_tokens.weight[:1], model.lm_head.weight)
    assert logits.shape[-1] == len(codec)


def test_tiny_qwen35_conditional_logits_match_selected_source_columns():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    text_config = {
        "vocab_size": 8,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "layer_types": ["full_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "pad_token_id": 0,
        "eos_token_id": 1,
    }
    vision_config = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 2,
        "spatial_merge_size": 1,
        "temporal_patch_size": 1,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
    }
    model = __import__(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        fromlist=["Qwen3_5ForConditionalGeneration"],
    ).Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(text_config=text_config, vision_config=vision_config)
    ).eval()
    codec = build_compact_codec(_Tokenizer(), token_ids=[[0, 4, 6]])
    source_ids = torch.tensor([[0, 4, 6]])
    with torch.inference_mode():
        source_logits = model(input_ids=source_ids, use_cache=False).logits

    compact_model_embeddings(model, codec)
    compact_ids = torch.tensor([codec.encode_ids(source_ids[0].tolist())])
    with torch.inference_mode():
        compact_logits = model(input_ids=compact_ids, use_cache=False).logits

    expected = source_logits[..., list(codec.compact_to_source)]
    assert compact_logits.shape[-1] == len(codec)
    assert torch.allclose(compact_logits, expected, atol=1e-5, rtol=1e-5)


def test_default_grammar_is_label_free_and_nonempty():
    grammar = default_json_grammar_texts()
    assert grammar
    assert any("0,1" in value for value in grammar)
    assert all(isinstance(value, str) for value in grammar)


def test_config_only_bos_id_is_remapped_even_when_tokenizer_has_no_bos():
    codec = build_compact_codec(_Tokenizer(), token_ids=[[6], [3], [1]])
    model = _TinyCausalLM()
    model.config.text_config.bos_token_id = 6
    model.generation_config.bos_token_id = 6
    compact_model_vocab(model, codec)
    assert model.config.text_config.bos_token_id == codec.source_to_compact[6]
    assert model.generation_config.bos_token_id == codec.source_to_compact[6]
