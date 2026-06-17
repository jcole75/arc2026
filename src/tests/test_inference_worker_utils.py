import sys
from pathlib import Path

import pytest

try:
    from src.modules.inference_worker import _merge_refined_texts
except ModuleNotFoundError:  # pragma: no cover - fallback when running directly
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
from src.modules.inference_worker import (
    GenerationConfig,
    RefineContext,
    _merge_refined_texts,
    _prepare_refine_inputs,
    _single_character_allowed_token_ids,
    _single_character_prefix_allowed_tokens_fn,
)


def test_model_loader_tokenizer_limits_use_general_settings(monkeypatch):
    class _Tokenizer:
        def get_vocab(self):
            return {}

    captured = {}

    def fake_load_tokenizer(source, **kwargs):
        captured["source"] = source
        captured["load_kwargs"] = kwargs
        return _Tokenizer()

    def fake_configure(tokenizer, *, max_input_length, max_target_length=None, left_truncation=False):
        captured["max_input_length"] = max_input_length
        captured["max_target_length"] = max_target_length
        captured["left_truncation"] = left_truncation

    monkeypatch.setattr("src.modules.inference_worker.load_auto_tokenizer_with_local_fallback", fake_load_tokenizer)
    monkeypatch.setattr("src.modules.inference_worker.configure_tokenizer_context_limits", fake_configure)

    loader = __import__("src.modules.inference_worker", fromlist=["_ModelLoader"])._ModelLoader(
        model_path="fake-model",
        rank=0,
        use_torch_compile=False,
        model_type="seq2seq",
        is_causal_lm=False,
        tokenizer_dropout_enabled=False,
        tokenizer_dropout_rate=0.0,
        attn_implementation=None,
        general_settings_override={
            "max_input_length": 1234,
            "max_target_length": 321,
            "left_truncation": True,
        },
    )

    loader._initialize_tokenizer("base-model")

    assert captured["source"] == "base-model"
    assert captured["max_input_length"] == 1234
    assert captured["max_target_length"] == 321
    assert captured["left_truncation"] is True


class _CharTokenizer:
    eos_token_id = 1

    def __init__(self):
        self._ids = {" ": 223, ".": 16, "\n": 201}
        self._ids.update({str(i): 18 + i for i in range(10)})

    def encode(self, text, add_special_tokens=False):
        return [self._ids[ch] for ch in str(text) if ch in self._ids]


@pytest.mark.parametrize(
    "baseline, refined, expected",
    [
        (["a", "b"], ["c", "d"], ["a", "b", "c", "d"]),
        (["a", "b"], ["b", "c"], ["a", "b", "c"]),
        ([], ["x"], ["x"]),
        (["orig"], [], ["orig"]),
    ],
)
def test_merge_refined_texts(baseline, refined, expected):
    assert _merge_refined_texts(baseline, refined) == expected


def test_prepare_refine_inputs_uses_baseline_when_enabled():
    context = RefineContext(enabled=True, replace_original=True, always_use_original=True)
    baseline = [["first", "second"], ["only"]]
    current = [["first", "second"], ["only"]]
    prepared = _prepare_refine_inputs(context, baseline, current)
    assert prepared == [["first", "first"], ["only"]]


def test_prepare_refine_inputs_passthrough_when_disabled():
    context = RefineContext(enabled=False)
    baseline = [["first", "second"]]
    current = [["pred1", "pred2"]]
    assert _prepare_refine_inputs(context, baseline, current) == current


def test_merge_refined_texts_without_dedupe_allows_duplicates():
    baseline = ["a"]
    refined = ["a", "b"]
    assert _merge_refined_texts(baseline, refined, dedupe=False) == ["a", "a", "b"]


def test_single_character_allowed_tokens_include_only_singletons_and_eos():
    tokenizer = _CharTokenizer()
    allowed = _single_character_allowed_token_ids(tokenizer, "0123456789 .\\n")
    assert tokenizer.eos_token_id in allowed
    for char in "0123456789 .\n":
        assert tokenizer._ids[char] in allowed


def test_single_character_prefix_blocks_early_eos():
    import torch

    tokenizer = _CharTokenizer()
    cfg = GenerationConfig(force_single_char_decoding=True, single_char_min_new_tokens=2)
    allowed_fn = _single_character_prefix_allowed_tokens_fn(tokenizer, cfg)
    at_start = allowed_fn(0, torch.tensor([0]))
    assert tokenizer.eos_token_id not in at_start
    after_min = allowed_fn(0, torch.tensor([0, tokenizer._ids["1"], tokenizer._ids["2"]]))
    assert tokenizer.eos_token_id in after_min
