from types import SimpleNamespace

import torch

from src.modules import inference_worker as iw


class _FakeBatch(dict):
    def __getattr__(self, name):
        return self[name]


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2

    def __call__(self, prompts, **kwargs):
        batch_size = len(prompts)
        return _FakeBatch(
            input_ids=torch.ones((batch_size, 3), dtype=torch.long),
            attention_mask=torch.ones((batch_size, 3), dtype=torch.long),
        )

    def batch_decode(self, sequences, skip_special_tokens=True):
        return ["decoded" for _ in range(sequences.shape[0])]


class _FakeT5Gemma2Model:
    name_or_path = "google/t5gemma-2-270m-270m"

    def __init__(self):
        self.config = SimpleNamespace(
            is_encoder_decoder=True,
            model_type="t5gemma2",
            decoder=SimpleNamespace(sliding_window=512, bos_token_id=2, pad_token_id=0),
        )
        self.generate_kwargs = None
        self.forward_calls = []

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        raise AssertionError("T5Gemma2 path should use manual generation instead of HF generate")

    def __call__(self, **kwargs):
        self.forward_calls.append(kwargs)
        batch_size = kwargs["decoder_input_ids"].shape[0]
        vocab_size = 8
        logits = torch.full((batch_size, 1, vocab_size), -100.0)
        next_token = 5 if len(self.forward_calls) == 1 else 1
        logits[:, :, next_token] = 100.0
        encoder_last_hidden_state = None
        if kwargs.get("encoder_outputs") is None:
            encoder_last_hidden_state = torch.ones((batch_size, 3, 4))
        return SimpleNamespace(
            logits=logits,
            past_key_values=object(),
            encoder_last_hidden_state=encoder_last_hidden_state,
        )


class _FakeConstrainedT5Gemma2Model(_FakeT5Gemma2Model):
    def __call__(self, **kwargs):
        self.forward_calls.append(kwargs)
        batch_size = kwargs["decoder_input_ids"].shape[0]
        vocab_size = 8
        logits = torch.full((batch_size, 1, vocab_size), -100.0)
        if len(self.forward_calls) == 1:
            logits[:, :, 7] = 100.0
            logits[:, :, 5] = 50.0
        else:
            logits[:, :, 1] = 100.0
        encoder_last_hidden_state = None
        if kwargs.get("encoder_outputs") is None:
            encoder_last_hidden_state = torch.ones((batch_size, 3, 4))
        return SimpleNamespace(
            logits=logits,
            past_key_values=object(),
            encoder_last_hidden_state=encoder_last_hidden_state,
        )


class _ConstrainedTokenizer(_FakeTokenizer):
    def encode(self, text, add_special_tokens=False):
        if text == "2":
            return [5]
        return []


def test_t5gemma2_generation_uses_manual_loop_without_decoder_attention_mask():
    model = _FakeT5Gemma2Model()

    texts = iw.multipredict(
        model,
        _FakeTokenizer(),
        torch.device("cpu"),
        ["prompt a", "prompt b"],
        generation=iw.GenerationConfig(max_generation_length=4, max_input_length=16, temperature=0.0),
    )

    assert texts == [["decoded"], ["decoded"]]
    assert model.generate_kwargs is None
    assert len(model.forward_calls) == 2
    assert all(call["decoder_attention_mask"] is None for call in model.forward_calls)
    assert model.forward_calls[0]["input_ids"].shape == (2, 3)
    assert "encoder_outputs" in model.forward_calls[1]


def test_t5gemma2_manual_generation_applies_single_char_constraint():
    model = _FakeConstrainedT5Gemma2Model()

    iw.multipredict(
        model,
        _ConstrainedTokenizer(),
        torch.device("cpu"),
        ["prompt"],
        generation=iw.GenerationConfig(
            max_generation_length=3,
            max_input_length=16,
            temperature=0.0,
            force_single_char_decoding=True,
            single_char_allowed_chars="2",
            single_char_min_new_tokens=1,
        ),
    )

    assert len(model.forward_calls) == 2
    assert model.forward_calls[1]["decoder_input_ids"].tolist() == [[5]]


def test_generation_use_cache_override_wins_for_t5gemma2():
    model = _FakeT5Gemma2Model()
    cfg = iw.GenerationConfig(generation_use_cache=True)

    assert iw._resolve_generation_use_cache(model, cfg) is True
