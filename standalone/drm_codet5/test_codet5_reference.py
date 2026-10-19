"""CPU-only parity checks against the native repository helpers.

This file is an audit aid and is not embedded in the Kaggle notebook.  The
production engine remains independent of ``src``; these tests make the
standalone extraction's claimed prompt and loss equivalence concrete.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from codet5_engine import _focal_loss, _legacy_prompt, _target_text


def test_prompt_and_target_match_native_legacy_helpers() -> None:
    native_grid_utils = pytest.importorskip("src.modules.grid_utils")
    task = {
        "train": [
            {
                "input": [[0, 1, 2], [3, 4, 5]],
                "output": [[5, 4, 3], [2, 1, 0]],
            },
            {
                "input": [[6, 0], [1, 2], [3, 4]],
                "output": [[4, 3], [2, 1], [0, 6]],
            },
        ],
        "test": [{"input": [[1, 0, 2], [3, 5, 4]]}],
    }
    assert _legacy_prompt(task) == native_grid_utils.makeprompt(task, style="legacy")
    target_grid = [[9, 8, 7], [6, 5, 4]]
    native_target = " " + native_grid_utils.output_prefix(target_grid) + native_grid_utils.grid_to_string(target_grid) + "."
    assert _target_text(target_grid) == native_target


def test_real_tiny_t5_focal_scalar_and_parameter_gradients_match_native() -> None:
    transformers = pytest.importorskip("transformers")
    native_losses = pytest.importorskip("src.modules.losses")

    config = transformers.T5Config(
        vocab_size=32,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    torch.manual_seed(20260925)
    model = transformers.T5ForConditionalGeneration(config).eval()
    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([[9, 10, 1, -100, -100]], dtype=torch.long)
    tokenizer_stub = SimpleNamespace(eos_token_id=1)
    settings = {"focal_gamma": 2.0, "focal_alpha": 0.2, "eos_weight": 1.2}

    model.zero_grad(set_to_none=True)
    native_logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).logits.float()
    native_loss = native_losses.compute_seq2seq_loss(
        native_logits,
        labels,
        loss_variant="focal",
        focal_gamma=2.0,
        focal_alpha=0.2,
        focal_gamma_scaling_enabled=False,
        eos_weight=1.2,
        position_weight_scheme="none",
        position_weight_max=1.0,
        proc_or_tok=tokenizer_stub,
    )
    native_loss.backward()
    native_grad = model.shared.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    standalone_logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).logits.float()
    standalone_loss = _focal_loss(standalone_logits, labels, tokenizer_stub, settings)
    standalone_loss.backward()
    standalone_grad = model.shared.weight.grad.detach().clone()

    assert torch.allclose(standalone_loss, native_loss.detach(), rtol=1e-6, atol=1e-8)
    assert torch.allclose(standalone_grad, native_grad, rtol=1e-5, atol=1e-7)



def test_legacy_untied_checkpoint_survives_transformers_config_migration(tmp_path):
    """Exercise actual config parsing and .bin loading, preserving head values."""
    import json
    from codet5_engine import _load_untied_config
    from transformers import AutoModelForSeq2SeqLM, T5Config, T5ForConditionalGeneration

    raw = dict(model_type="t5", vocab_size=32, d_model=16, d_kv=4, d_ff=32,
               num_layers=1, num_decoder_layers=1, num_heads=4, dropout_rate=0.0,
               pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
               tie_word_embeddings=False)
    (tmp_path / 'config.json').write_text(json.dumps(raw))
    config = _load_untied_config(str(tmp_path))
    assert config.tie_word_embeddings is False
    if hasattr(config, 'scale_decoder_outputs'):
        assert config.scale_decoder_outputs is False
    original = T5ForConditionalGeneration(config).eval()
    original.encoder.embed_tokens.weight = original.shared.weight
    original.decoder.embed_tokens.weight = original.shared.weight
    with torch.no_grad():
        original.lm_head.weight.fill_(0.37)
        original.shared.weight.fill_(0.13)
    torch.save(original.state_dict(), tmp_path / 'pytorch_model.bin')
    loaded = AutoModelForSeq2SeqLM.from_pretrained(
        str(tmp_path), config=_load_untied_config(str(tmp_path)), local_files_only=True).eval()
    assert loaded.lm_head.weight.data_ptr() != loaded.shared.weight.data_ptr()
    torch.testing.assert_close(loaded.lm_head.weight, original.lm_head.weight, rtol=0, atol=0)
    torch.testing.assert_close(loaded.shared.weight, original.shared.weight, rtol=0, atol=0)
    batch = dict(input_ids=torch.tensor([[2, 3, 1]]), decoder_input_ids=torch.tensor([[0, 4]]))
    torch.testing.assert_close(loaded(**batch).logits, original(**batch).logits, rtol=0, atol=0)


@pytest.mark.parametrize('serialized', [True, None])
def test_untied_loader_rejects_tied_or_unspecified_checkpoint(tmp_path, serialized):
    import json
    from codet5_engine import _load_untied_config
    raw = {'model_type': 't5'}
    if serialized is not None:
        raw['tie_word_embeddings'] = serialized
    (tmp_path / 'config.json').write_text(json.dumps(raw))
    with pytest.raises(RuntimeError, match='explicitly declare'):
        _load_untied_config(str(tmp_path))
