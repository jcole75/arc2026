from __future__ import annotations

from types import SimpleNamespace

import torch


def test_illada_numericchars_export_tokenizer_has_mask_token():
    from scripts.export_illada_numericchars import ILLADA_NUMERICCHARS_VOCAB, _build_tokenizer, _normalise_config

    tokenizer = _build_tokenizer(8192)

    assert len(ILLADA_NUMERICCHARS_VOCAB) == 17
    assert tokenizer.pad_token_id == 0
    assert tokenizer.eos_token_id == 1
    assert tokenizer.unk_token_id == 2
    assert tokenizer.mask_token_id == 3
    assert tokenizer.encode("09\n=", add_special_tokens=False) == [4, 13, 14, 15]
    config = _normalise_config({"model_type": "illada", "tie_word_embeddings": False}, model_max_length=8192)
    assert config["tie_word_embeddings"] is True


def test_illada_numericchars_config_routes_pipeline_to_llada_diffusion():
    import importlib

    module = importlib.import_module("src.modules.config.model_configs.illada_8b_numericchars_nvarc")
    general = module.MODEL_CONFIG["general"]
    training = module.MODEL_CONFIG["training"]
    inference = module.MODEL_CONFIG["inference"]

    assert module.MODEL_PATH.startswith("/media/jcole75/8T/")
    assert general["model_type"] == "causal_lm"
    assert general["dream_enabled"] is True
    assert general["output_label"] == ""
    assert training["pretraining_root"].startswith("/media/jcole75/8T/")
    assert training["dream"]["family"] == "illada"
    assert training["dream"]["mask_token_id"] == 3
    assert training["dream"]["mask_full_sequence"] is True
    assert training["learning_rate"] == 5e-6
    assert training["weight_decay"] == 0.1
    assert training["lr_scheduler_type"] == "constant_with_warmup"
    assert training["lora"]["task_type"] == "CAUSAL_LM"
    assert training["lora"]["ensure_weight_tying"] is True
    assert inference["generation_mode"] == "llada_diffusion"
    assert inference["llada_mask_token_id"] == 3
    assert inference["force_single_char_decoding"] is True


def test_illada_full_sequence_training_features_mask_prompt_response_and_eos():
    from scripts.export_illada_numericchars import _build_tokenizer
    from src.modules.dream_utils import build_dream_training_features

    tokenizer = _build_tokenizer(64)
    full_features = build_dream_training_features(
        ["00=\n"],
        ["1\n"],
        tokenizer,
        max_length=64,
        append_eos=True,
        mask_full_sequence=True,
    )
    answer_only_features = build_dream_training_features(
        ["00=\n"],
        ["1\n"],
        tokenizer,
        max_length=64,
        append_eos=True,
        mask_full_sequence=False,
    )

    assert full_features["input_ids"][0][-1] == tokenizer.eos_token_id
    assert full_features["loss_mask"][0] == [1] * len(full_features["input_ids"][0])
    assert 0 in answer_only_features["loss_mask"][0]
    assert answer_only_features["loss_mask"][0][-1] == 1


def test_llada_loss_predicts_same_position_without_shift():
    from src.modules.dream_utils import compute_llada_loss

    class PerfectSamePositionModel(torch.nn.Module):
        def __init__(self, expected: torch.Tensor, vocab_size: int):
            super().__init__()
            self.expected = expected
            self.vocab_size = vocab_size

        def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
            logits = torch.full((*input_ids.shape, self.vocab_size), -10.0, device=input_ids.device)
            logits.scatter_(-1, self.expected.to(input_ids.device).unsqueeze(-1), 10.0)
            logits.requires_grad_(True)
            return SimpleNamespace(logits=logits)

    input_ids = torch.tensor([[4, 5, 6, 1]], dtype=torch.long)
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        "position_ids": torch.arange(input_ids.size(1)).unsqueeze(0),
        "loss_mask": torch.tensor([[False, False, True, True]]),
    }
    tokenizer = SimpleNamespace(mask_token_id=3, eos_token_id=1)
    model = PerfectSamePositionModel(input_ids, vocab_size=17)

    loss = compute_llada_loss(
        model,
        batch,
        tokenizer=tokenizer,
        settings={"mask_token_id": 3, "eps": 1.0, "normalization": "masked_mean"},
    )

    assert torch.isfinite(loss)
    assert float(loss.detach()) < 1e-4


def test_llada_diffusion_decoder_respects_min_new_tokens():
    from scripts.export_illada_numericchars import _build_tokenizer
    from src.modules.inference_worker import GenerationConfig, multipredict_llada

    class EosBiasedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(mask_token_id=3)

        def forward(self, input_ids, attention_mask=None, **kwargs):
            logits = torch.full((*input_ids.shape, 17), -10.0, device=input_ids.device)
            prompt_width = int(input_ids.shape[1]) - 2
            logits[:, prompt_width:, 1] = 12.0
            logits[:, prompt_width:, 11] = 10.0
            return SimpleNamespace(logits=logits)

    tokenizer = _build_tokenizer(64)
    cfg = GenerationConfig(
        generation_mode="llada_diffusion",
        max_length=16,
        max_input_length=8,
        max_generation_length=2,
        diffusion_steps=2,
        llada_block_length=2,
        llada_mask_token_id=3,
        force_single_char_decoding=True,
        single_char_allowed_chars="0123456789\n",
        single_char_min_new_tokens=1,
        temperature=0.0,
    )

    decoded = multipredict_llada(EosBiasedModel(), tokenizer, torch.device("cpu"), ["00=\n"], generation=cfg)

    assert decoded == [["7"]]
