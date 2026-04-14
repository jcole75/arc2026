from __future__ import annotations

import importlib
from types import SimpleNamespace


def _reload_unsloth_compat(monkeypatch):
    monkeypatch.setenv("ARC_DISABLE_UNSLOTH_IMPORT", "1")
    import src.modules.unsloth_compat as unsloth_compat

    return importlib.reload(unsloth_compat)


def test_unsloth_requested_allows_seq2seq(monkeypatch):
    unsloth_compat = _reload_unsloth_compat(monkeypatch)

    assert unsloth_compat.unsloth_requested({"fast_backend": "unsloth"}, model_type="seq2seq") is True
    assert unsloth_compat.unsloth_requested({"fast_backend": "transformers"}, model_type="seq2seq") is False


def test_load_unsloth_model_uses_fastmodel_for_seq2seq(monkeypatch):
    unsloth_compat = _reload_unsloth_compat(monkeypatch)

    calls: list[dict[str, object]] = []

    class FakeFastModel:
        @staticmethod
        def from_pretrained(**kwargs):
            calls.append(kwargs)
            return "model", "tokenizer"

    marker = object()
    monkeypatch.setattr(unsloth_compat, "FastModel", FakeFastModel)
    monkeypatch.setattr(unsloth_compat, "AutoModelForSeq2SeqLM", marker)

    model, tokenizer = unsloth_compat.load_unsloth_model(
        "/tmp/model",
        general_settings={"fast_backend": "unsloth"},
        model_type="seq2seq",
        max_seq_length=2048,
        load_in_4bit=True,
        use_gradient_checkpointing=True,
    )

    assert (model, tokenizer) == ("model", "tokenizer")
    assert calls
    assert calls[0]["auto_model"] is marker
    assert calls[0]["model_name"] == "/tmp/model"
    assert calls[0]["use_gradient_checkpointing"] == "unsloth"


def test_apply_unsloth_lora_omits_task_type_for_causal_lm(monkeypatch):
    unsloth_compat = _reload_unsloth_compat(monkeypatch)

    calls: list[dict[str, object]] = []

    class FakeFastLanguageModel:
        @staticmethod
        def get_peft_model(model, **kwargs):
            calls.append(kwargs)
            return model

    monkeypatch.setattr(unsloth_compat, "FastLanguageModel", FakeFastLanguageModel)

    model = object()
    result = unsloth_compat.apply_unsloth_lora(
        model,
        general_settings={"fast_backend": "unsloth"},
        model_type="causal_lm",
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj"],
        modules_to_save=None,
        use_gradient_checkpointing=True,
        seed=42,
        task_type=SimpleNamespace(value="CAUSAL_LM"),
        layers_to_transform=None,
        layers_pattern=None,
        rank_pattern=None,
    )

    assert result is model
    assert calls
    assert "task_type" not in calls[0]


def test_apply_unsloth_lora_keeps_task_type_for_seq2seq(monkeypatch):
    unsloth_compat = _reload_unsloth_compat(monkeypatch)

    calls: list[dict[str, object]] = []

    class FakeFastModel:
        @staticmethod
        def get_peft_model(model, **kwargs):
            calls.append(kwargs)
            return model

    monkeypatch.setattr(unsloth_compat, "FastModel", FakeFastModel)

    model = object()
    result = unsloth_compat.apply_unsloth_lora(
        model,
        general_settings={"fast_backend": "unsloth"},
        model_type="seq2seq",
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj"],
        modules_to_save=None,
        use_gradient_checkpointing=True,
        seed=42,
        task_type=SimpleNamespace(value="SEQ_2_SEQ_LM"),
        layers_to_transform=None,
        layers_pattern=None,
        rank_pattern=None,
    )

    assert result is model
    assert calls
    assert calls[0]["task_type"].value == "SEQ_2_SEQ_LM"


def test_unsloth_unavailable_reason_reports_available_when_import_succeeds(monkeypatch):
    unsloth_compat = _reload_unsloth_compat(monkeypatch)

    monkeypatch.setattr(unsloth_compat, "FastLanguageModel", object())
    monkeypatch.setattr(unsloth_compat, "FastModel", None)

    assert unsloth_compat.unsloth_available() is True
    assert unsloth_compat.unsloth_unavailable_reason() == "unsloth available"
