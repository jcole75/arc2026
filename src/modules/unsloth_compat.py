from __future__ import annotations

import os
from typing import Any

# Disable torch.compile in Unsloth to avoid compatibility issues with disabled functions
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

_UNSLOTH_IMPORT_DISABLED = str(os.environ.get("ARC_DISABLE_UNSLOTH_IMPORT", "")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

if _UNSLOTH_IMPORT_DISABLED:  # pragma: no cover - optional dependency
    FastLanguageModel = None  # type: ignore[assignment]
    FastModel = None  # type: ignore[assignment]
    _UNSLOTH_IMPORT_ERROR: Exception | None = RuntimeError(
        "unsloth import disabled by ARC_DISABLE_UNSLOTH_IMPORT"
    )
else:
    try:  # pragma: no cover - optional dependency
        from unsloth import FastLanguageModel, FastModel  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        FastLanguageModel = None  # type: ignore[assignment]
        FastModel = None  # type: ignore[assignment]
        _UNSLOTH_IMPORT_ERROR = exc
    else:  # pragma: no cover - optional dependency
        _UNSLOTH_IMPORT_ERROR = None

try:  # pragma: no cover - import only needed when Unsloth is enabled
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM
except Exception:  # pragma: no cover - transformers is a hard dependency for callers
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoModelForSeq2SeqLM = None  # type: ignore[assignment]


def unsloth_available() -> bool:
    return FastLanguageModel is not None or FastModel is not None


def unsloth_unavailable_reason() -> str:
    if unsloth_available():
        return "unsloth available"
    if _UNSLOTH_IMPORT_ERROR is None:
        return "unsloth is unavailable"
    return str(_UNSLOTH_IMPORT_ERROR)


def get_fast_backend_name(general_settings: dict[str, Any] | None) -> str:
    if not isinstance(general_settings, dict):
        return ""
    return str(general_settings.get("fast_backend") or "").strip().lower()


def unsloth_requested(
    general_settings: dict[str, Any] | None,
    *,
    model_type: str | None = None,
    is_causal_lm: bool | None = None,
    is_coda_model: bool = False,
    is_dream_model: bool = False,
) -> bool:
    normalized_model_type = str(model_type or "").strip().lower()
    if not normalized_model_type:
        if is_causal_lm is True:
            normalized_model_type = "causal_lm"
        elif is_causal_lm is False:
            normalized_model_type = "seq2seq"
    return (
        normalized_model_type in {"causal_lm", "seq2seq"}
        and not is_coda_model
        and not is_dream_model
        and get_fast_backend_name(general_settings) == "unsloth"
    )


def _coerce_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def get_unsloth_settings(general_settings: dict[str, Any] | None) -> dict[str, Any]:
    cfg = general_settings.get("unsloth") if isinstance(general_settings, dict) else None
    if not isinstance(cfg, dict):
        cfg = {}
    temporary_location = str(
        cfg.get("temporary_location")
        or os.environ.get("UNSLOTH_TEMP")
        or "/tmp/unsloth_offload"
    )
    return {
        "enabled": get_fast_backend_name(general_settings) == "unsloth",
        "use_rslora": _coerce_bool(cfg.get("use_rslora"), True),
        "temporary_location": temporary_location,
        "local_files_only": _coerce_bool(cfg.get("local_files_only"), True),
    }


def resolve_unsloth_max_seq_length(
    general_settings: dict[str, Any] | None,
    *,
    model_type: str,
    fallback: int = 4096,
) -> int:
    if not isinstance(general_settings, dict):
        return int(fallback)

    def _maybe_int(value: Any) -> int | None:
        try:
            if value in (None, "", False):
                return None
            resolved = int(value)
        except Exception:
            return None
        return resolved if resolved > 0 else None

    explicit = _maybe_int(general_settings.get("max_length"))
    if explicit is not None:
        return explicit

    normalized_model_type = str(model_type or "").strip().lower()
    if normalized_model_type == "seq2seq":
        candidates = [
            _maybe_int(general_settings.get("max_input_length")),
            _maybe_int(general_settings.get("max_target_length")),
            _maybe_int(general_settings.get("max_generation_length")),
        ]
        positives = [value for value in candidates if value is not None]
        if positives:
            return max(positives)

    return int(fallback)


def _get_unsloth_loader(model_type: str):
    normalized = str(model_type or "").strip().lower()
    if normalized == "seq2seq":
        if FastModel is None or AutoModelForSeq2SeqLM is None:
            raise RuntimeError(f"unsloth seq2seq support unavailable: {unsloth_unavailable_reason()}")
        return FastModel, AutoModelForSeq2SeqLM
    if normalized == "causal_lm":
        if FastLanguageModel is not None:
            return FastLanguageModel, None
        if FastModel is not None and AutoModelForCausalLM is not None:
            return FastModel, AutoModelForCausalLM
        raise RuntimeError(f"unsloth causal support unavailable: {unsloth_unavailable_reason()}")
    raise ValueError(f"Unsupported model_type for unsloth: {model_type}")


def load_unsloth_model(
    load_path: str,
    *,
    general_settings: dict[str, Any] | None,
    model_type: str,
    max_seq_length: int,
    load_in_4bit: bool,
    use_gradient_checkpointing: bool,
    full_finetuning: bool = False,
):
    loader_cls, auto_model = _get_unsloth_loader(model_type)
    settings = get_unsloth_settings(general_settings)
    temporary_location = settings.get("temporary_location")
    if temporary_location:
        os.makedirs(str(temporary_location), exist_ok=True)

    kwargs: dict[str, Any] = {
        "model_name": load_path,
        "max_seq_length": int(max_seq_length),
        "load_in_4bit": bool(load_in_4bit),
        "local_files_only": bool(settings.get("local_files_only", True)),
        "full_finetuning": bool(full_finetuning),
        "use_gradient_checkpointing": ("unsloth" if use_gradient_checkpointing else False),
    }
    if auto_model is not None:
        kwargs["auto_model"] = auto_model
    model, tokenizer = loader_cls.from_pretrained(
        **kwargs,
    )
    return model, tokenizer


def load_unsloth_causal_model(
    load_path: str,
    *,
    general_settings: dict[str, Any] | None,
    max_seq_length: int,
    load_in_4bit: bool,
    use_gradient_checkpointing: bool,
):
    return load_unsloth_model(
        load_path,
        general_settings=general_settings,
        model_type="causal_lm",
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )


def apply_unsloth_lora(
    model,
    *,
    general_settings: dict[str, Any] | None,
    model_type: str,
    r: int,
    lora_alpha: float,
    lora_dropout: float,
    bias: str,
    target_modules: list[str] | None,
    modules_to_save: list[str] | None,
    use_gradient_checkpointing: bool,
    seed: int,
    task_type: Any | None = None,
    layers_to_transform: list[int] | None = None,
    layers_pattern: str | None = None,
    rank_pattern: dict[str, int] | None = None,
):
    loader_cls, _ = _get_unsloth_loader(model_type)
    normalized_model_type = str(model_type or "").strip().lower()
    settings = get_unsloth_settings(general_settings)
    temporary_location = settings.get("temporary_location")
    if temporary_location:
        os.makedirs(str(temporary_location), exist_ok=True)

    kwargs: dict[str, Any] = {
        "r": int(r),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "bias": str(bias),
        "use_gradient_checkpointing": "unsloth" if use_gradient_checkpointing else False,
        "random_state": int(seed),
        "use_rslora": bool(settings.get("use_rslora", True)),
        "loftq_config": None,
    }
    # FastLanguageModel.get_peft_model() does not accept task_type cleanly for causal LM.
    if task_type is not None and normalized_model_type != "causal_lm":
        kwargs["task_type"] = task_type
    if target_modules:
        kwargs["target_modules"] = target_modules
    if modules_to_save:
        kwargs["modules_to_save"] = modules_to_save
    if layers_to_transform:
        kwargs["layers_to_transform"] = layers_to_transform
    if layers_pattern:
        kwargs["layers_pattern"] = layers_pattern
    if rank_pattern:
        kwargs["rank_pattern"] = rank_pattern
    if temporary_location:
        kwargs["temporary_location"] = temporary_location
    return loader_cls.get_peft_model(model, **kwargs)


def prepare_unsloth_for_training(model):
    backend = FastLanguageModel or FastModel
    if backend is None:  # pragma: no cover - optional dependency
        return model
    return backend.for_training(model)


def prepare_unsloth_for_inference(model):
    backend = FastLanguageModel or FastModel
    if backend is None:  # pragma: no cover - optional dependency
        return model
    return backend.for_inference(model)
