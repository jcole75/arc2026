from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import torch.nn as nn

from src.modules.looped_seq2seq_decoder import LoopedDecoderBlocks, apply_looped_seq2seq_decoder


class _FakeSeq2Seq(nn.Module):
    def __init__(self, decoder_layers: int) -> None:
        super().__init__()
        self.shared = nn.Embedding(17, 4)
        self.encoder = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        self.decoder = nn.Module()
        self.decoder.block = nn.ModuleList(nn.Linear(4, 4) for _ in range(decoder_layers))
        self.decoder.config = SimpleNamespace(num_layers=decoder_layers, use_cache=True)
        self.lm_head = nn.Linear(4, 17, bias=False)
        self.config = SimpleNamespace(num_decoder_layers=decoder_layers, use_cache=True)


def test_looped_decoder_preserves_native_seq2seq_components_and_shares_blocks():
    model = _FakeSeq2Seq(8)
    encoder = model.encoder
    shared = model.shared
    lm_head = model.lm_head
    first = model.decoder.block[0]
    last = model.decoder.block[7]

    report = apply_looped_seq2seq_decoder(
        model,
        {"enabled": True, "source_layer_indices": [0, 7], "repeats": 4},
    )

    assert report is not None
    assert model.encoder is encoder
    assert model.shared is shared
    assert model.lm_head is lm_head
    assert isinstance(model.decoder.block, LoopedDecoderBlocks)
    assert list(model.decoder.block) == [first, last, first, last, first, last, first, last]
    assert model.decoder.block.unique_layer_count == 2
    assert model.config.num_decoder_layers == 2
    assert model.decoder.config.num_layers == 8
    assert model.config.use_cache is False
    assert report["tokenizer_contract"] == "original_seq2seq_input_and_output"

    decoder_keys = [key for key in model.state_dict() if key.startswith("decoder.block.")]
    assert decoder_keys
    assert all(key.startswith(("decoder.block.0.", "decoder.block.1.")) for key in decoder_keys)


def test_looped_decoder_restores_sharing_from_saved_config_metadata():
    source = _FakeSeq2Seq(8)
    metadata = apply_looped_seq2seq_decoder(
        source,
        {"enabled": True, "source_layer_indices": [0, 3, 7], "repeats": 3},
    )
    restored = _FakeSeq2Seq(3)
    restored.config.arc_looped_decoder = deepcopy(metadata)
    unique = list(restored.decoder.block)

    report = apply_looped_seq2seq_decoder(restored)

    assert report == metadata
    assert list(restored.decoder.block) == unique * 3
    assert restored.decoder.block.unique_layer_count == 3
    assert restored.decoder.config.num_layers == 9


def test_looped_decoder_can_be_disabled_for_an_unmodified_control():
    model = _FakeSeq2Seq(8)
    assert apply_looped_seq2seq_decoder(model, {"enabled": False}) is None
    assert isinstance(model.decoder.block, nn.ModuleList)
    assert not isinstance(model.decoder.block, LoopedDecoderBlocks)
    assert len(model.decoder.block) == 8


def test_native_codet5_loop_configs_keep_the_codet5_tokenizer_contract():
    from src.modules.config.model_configs import codet5_small, codet5_small_loop2, codet5_small_loop3

    for module in (codet5_small_loop2, codet5_small_loop3):
        assert module.MODEL_PATH == codet5_small.MODEL_PATH
        assert module.MODEL_CONFIG["general"]["prompt_format"] == "legacy"
        assert module.MODEL_CONFIG["general"]["model_type"] == "seq2seq"

    assert codet5_small_loop2.MODEL_CONFIG["general"]["looped_decoder"] == {
        "enabled": True,
        "source_layer_indices": [0, 7],
        "repeats": 4,
    }
    assert codet5_small_loop3.MODEL_CONFIG["general"]["looped_decoder"] == {
        "enabled": True,
        "source_layer_indices": [0, 3, 7],
        "repeats": 3,
    }
