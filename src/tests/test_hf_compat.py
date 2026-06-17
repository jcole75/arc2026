from __future__ import annotations

import sys
from pathlib import Path

from transformers.tokenization_utils_base import SpecialTokensMixin

try:
    from src.modules.hf_compat import (
        apply_seq2seq_decoder_label_prep_compat,
        apply_tokenizer_specials_compat_patch,
        call_prepare_decoder_input_ids_from_labels,
        configure_tokenizer_context_limits,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.hf_compat import (  # type: ignore
        apply_seq2seq_decoder_label_prep_compat,
        apply_tokenizer_specials_compat_patch,
        call_prepare_decoder_input_ids_from_labels,
        configure_tokenizer_context_limits,
    )


class _DummyTokenizer(SpecialTokensMixin):
    def __init__(self):
        super().__init__()
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.additional_special_tokens = ["<extra>"]


def test_apply_tokenizer_specials_compat_patch_restores_missing_properties(monkeypatch):
    monkeypatch.delattr(SpecialTokensMixin, "special_tokens_map_extended", raising=False)
    monkeypatch.delattr(SpecialTokensMixin, "all_special_tokens_extended", raising=False)
    monkeypatch.delattr(SpecialTokensMixin, "_arc_tokenizer_specials_patched", raising=False)

    assert apply_tokenizer_specials_compat_patch("pytest") is True

    tokenizer = _DummyTokenizer()

    assert tokenizer.special_tokens_map_extended == {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "additional_special_tokens": ["<extra>"],
    }
    assert tokenizer.all_special_tokens_extended == ["<s>", "</s>", "<extra>"]


def test_configure_tokenizer_context_limits_sets_model_max_length_and_truncation():
    tokenizer = _DummyTokenizer()
    tokenizer.model_max_length = 2048
    tokenizer.truncation_side = "right"

    configure_tokenizer_context_limits(
        tokenizer,
        max_input_length=8192,
        max_target_length=1024,
        left_truncation=True,
    )

    assert tokenizer.model_max_length == 8192
    assert tokenizer.truncation_side == "left"


class _DecoderPrepModel:
    def prepare_decoder_input_ids_from_labels(self, input_ids):
        return f"shifted:{input_ids}"


def test_apply_seq2seq_decoder_label_prep_compat_accepts_labels_kwarg():
    model = _DecoderPrepModel()
    assert apply_seq2seq_decoder_label_prep_compat(model) is True
    assert call_prepare_decoder_input_ids_from_labels(model, "abc") == "shifted:abc"
    assert apply_seq2seq_decoder_label_prep_compat(model) is False
