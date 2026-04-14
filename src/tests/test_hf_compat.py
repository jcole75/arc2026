from __future__ import annotations

import sys
from pathlib import Path

from transformers.tokenization_utils_base import SpecialTokensMixin

try:
    from src.modules.hf_compat import apply_tokenizer_specials_compat_patch
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.hf_compat import apply_tokenizer_specials_compat_patch  # type: ignore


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
