from __future__ import annotations

import os
from typing import Any

try:  # pragma: no cover - optional dependency
    from unsloth import FastLanguageModel  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    FastLanguageModel = None  # type: ignore[assignment]
    _UNSLOTH_IMPORT_ERROR: Exception | None = exc
else:  # pragma: no cover - optional dependency
    _UNSLOTH_IMPORT_ERROR = None


def unsloth_available() -> bool:
    return FastLanguageModel is not None


def unsloth_unavailable_reason() -> str:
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
    is_causal_lm: bool,
    is_coda_model: bool = False,
    is_dream_model: bool = False,
) -> bool:
    return (
        is_causal_lm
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
        "enabled": unsloth_requested(
            general_settings,
            is_causal_lm=True,
            is_coda_model=_coerce_bool((general_settings or {}).get("coda_enabled"), False) if isinstance(general_settings, dict) else False,
            is_dream_model=_coerce_bool((general_settings or {}).get("dream_enabled"), False) if isinstance(general_settings, dict) else False,
        ),
        "use_rslora": _coerce_bool(cfg.get("use_rslora"), True),
        "temporary_location": temporary_location,
        "local_files_only": _coerce_bool(cfg.get("local_files_only"), True),
    }


def load_unsloth_causal_model(
    load_path: str,
    *,
    general_settings: dict[str, Any] | None,
    max_seq_length: int,
    load_in_4bit: bool,
    use_gradient_checkpointing: bool,
):
    if FastLanguageModel is None:  # pragma: no cover - optional dependency
        raise RuntimeError(f"unsloth requested but unavailable: {unsloth_unavailable_reason()}")

    settings = get_unsloth_settings(general_settings)
    temporary_location = settings.get("temporary_location")
    if temporary_location:
        os.makedirs(str(temporary_location), exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_path,
        max_seq_length=int(max_seq_length),
        load_in_4bit=bool(load_in_4bit),
        local_files_only=bool(settings.get("local_files_only", True)),
        full_finetuning=False,
        use_gradient_checkpointing=("unsloth" if use_gradient_checkpointing else False),
    )
    return model, tokenizer


def apply_unsloth_lora(
    model,
    *,
    general_settings: dict[str, Any] | None,
    r: int,
    lora_alpha: float,
    lora_dropout: float,
    bias: str,
    target_modules: list[str] | None,
    modules_to_save: list[str] | None,
    use_gradient_checkpointing: bool,
    seed: int,
    layers_to_transform: list[int] | None = None,
    layers_pattern: str | None = None,
    rank_pattern: dict[str, int] | None = None,
):
    if FastLanguageModel is None:  # pragma: no cover - optional dependency
        raise RuntimeError(f"unsloth requested but unavailable: {unsloth_unavailable_reason()}")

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
    return FastLanguageModel.get_peft_model(model, **kwargs)


def prepare_unsloth_for_training(model):
    if FastLanguageModel is None:  # pragma: no cover - optional dependency
        return model
    return FastLanguageModel.for_training(model)


def prepare_unsloth_for_inference(model):
    if FastLanguageModel is None:  # pragma: no cover - optional dependency
        return model
    return FastLanguageModel.for_inference(model)
