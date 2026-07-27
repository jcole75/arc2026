"""Compatibility utilities for Hugging Face models used in ARC solution."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
import logging
import os
import types

__all__ = [
    "allow_unsafe_torch_load_for_trusted_local_path",
    "apply_seq2seq_decoder_label_prep_compat",
    "apply_tokenizer_specials_compat_patch",
    "apply_t5gemma_config_patch",
    "call_prepare_decoder_input_ids_from_labels",
    "configure_tokenizer_context_limits",
    "load_auto_tokenizer_with_local_fallback",
    "load_seq2seq_model_with_local_bin_fallback",
    "resize_token_embeddings_for_tokenizer",
    "suppress_hf_progress_bars",
]

logger = logging.getLogger(__name__)
_PATCHED_FLAG = "_arc_num_hidden_layers_patched"
_TOKENIZER_SPECIALS_PATCHED_FLAG = "_arc_tokenizer_specials_patched"
_TORCH_LOAD_PATCHED_FLAG = "_arc_torch_load_safety_patched"


def _get_hf_logging():
    from transformers.utils import logging as hf_logging

    return hf_logging


def _get_tokenizer_classes():
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    return AutoTokenizer, PreTrainedTokenizerFast


@contextmanager
def suppress_hf_progress_bars():
    """Temporarily suppress HF/transformers progress bars during model loads."""
    hf_logging = _get_hf_logging()
    try:
        was_enabled = hf_logging.is_progress_bar_enabled()
    except Exception:
        was_enabled = True
    if was_enabled:
        try:
            hf_logging.disable_progress_bar()
        except Exception:
            pass
    try:
        yield
    finally:
        if was_enabled:
            try:
                hf_logging.enable_progress_bar()
            except Exception:
                pass


def apply_t5gemma_config_patch(source: str | None = None) -> bool:
    """Ensure T5Gemma configs expose ``num_hidden_layers`` for newer HF releases."""
    try:
        from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig  # type: ignore
    except ImportError:
        if source:
            logger.debug("T5GemmaConfig not available; skipping patch (%s)", source)
        else:
            logger.debug("T5GemmaConfig not available; skipping patch")
        return False

    if getattr(T5GemmaConfig, _PATCHED_FLAG, False):
        return False

    original_getattribute = T5GemmaConfig.__getattribute__

    def _patched_getattribute(self, key):
        if key == "num_hidden_layers":
            try:
                decoder = original_getattribute(self, "decoder")
            except AttributeError:
                decoder = None
            except Exception:
                decoder = None
            if decoder is not None and hasattr(decoder, "num_hidden_layers"):
                return decoder.num_hidden_layers
        return original_getattribute(self, key)

    T5GemmaConfig.__getattribute__ = _patched_getattribute  # type: ignore[assignment]
    setattr(T5GemmaConfig, _PATCHED_FLAG, True)

    if source:
        logger.info("Applied T5GemmaConfig num_hidden_layers compatibility patch (%s)", source)
    else:
        logger.info("Applied T5GemmaConfig num_hidden_layers compatibility patch")
    return True


def apply_tokenizer_specials_compat_patch(source: str | None = None) -> bool:
    """Backfill tokenizer special-token properties expected by vLLM on older HF builds."""
    try:
        from transformers.tokenization_utils import PreTrainedTokenizer
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        if source:
            logger.debug("Tokenizer base classes unavailable; skipping tokenizer patch (%s)", source)
        else:
            logger.debug("Tokenizer base classes unavailable; skipping tokenizer patch")
        return False

    patch_targets = [PreTrainedTokenizerBase, PreTrainedTokenizer]
    try:
        from transformers.tokenization_utils_base import SpecialTokensMixin
    except Exception:
        SpecialTokensMixin = None
    if SpecialTokensMixin is not None:
        patch_targets.append(SpecialTokensMixin)
    try:
        from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    except Exception:
        Qwen2Tokenizer = None
    if Qwen2Tokenizer is not None:
        patch_targets.append(Qwen2Tokenizer)

    seen_targets: set[type] = set()
    deduped_targets: list[type] = []
    for target in patch_targets:
        if target in seen_targets:
            continue
        seen_targets.add(target)
        deduped_targets.append(target)

    patched = False
    patched_names: list[str] = []

    for target in deduped_targets:
        target_patched = False

        if not hasattr(target, "special_tokens_map_extended"):

            @property
            def _special_tokens_map_extended(self):
                set_attr = {}
                special_tokens_attributes = getattr(self, "SPECIAL_TOKENS_ATTRIBUTES", ()) or ()
                special_tokens_map = getattr(self, "_special_tokens_map", {}) or {}
                for attr in special_tokens_attributes:
                    attr_value = special_tokens_map.get(attr)
                    if attr_value:
                        set_attr[attr] = attr_value
                extra_special_tokens = list(getattr(self, "_extra_special_tokens", []) or [])
                if extra_special_tokens:
                    set_attr["additional_special_tokens"] = extra_special_tokens
                return set_attr

            setattr(target, "special_tokens_map_extended", _special_tokens_map_extended)
            target_patched = True

        if not hasattr(target, "all_special_tokens_extended"):

            @property
            def _all_special_tokens_extended(self):
                all_tokens = []
                seen = set()
                for value in self.special_tokens_map_extended.values():
                    if isinstance(value, (list, tuple)):
                        tokens_to_add = [token for token in value if str(token) not in seen]
                    else:
                        tokens_to_add = [value] if str(value) not in seen else []
                    seen.update(map(str, tokens_to_add))
                    all_tokens.extend(tokens_to_add)
                return all_tokens

            setattr(target, "all_special_tokens_extended", _all_special_tokens_extended)
            target_patched = True

        setattr(target, _TOKENIZER_SPECIALS_PATCHED_FLAG, True)
        if target_patched:
            patched = True
            patched_names.append(getattr(target, "__name__", repr(target)))

    if not patched:
        return False

    if source:
        logger.info(
            "Applied tokenizer special-token compatibility patch (%s) to %s",
            source,
            ", ".join(patched_names),
        )
    else:
        logger.info(
            "Applied tokenizer special-token compatibility patch to %s",
            ", ".join(patched_names),
        )
    return True


def allow_unsafe_torch_load_for_trusted_local_path(source_path: str | None = None) -> bool:
    """Bypass HF's torch.load safety guard for trusted local model mounts only."""
    if not source_path:
        return False
    raw_value = os.getenv("ARC_ALLOW_UNSAFE_TORCH_LOAD", "true").strip().lower()
    if raw_value not in {"1", "true", "t", "yes", "y", "on"}:
        return False

    try:
        normalized = os.path.abspath(source_path)
    except Exception:
        return False

    trusted_prefixes = (
        "/kaggle/input/",
        "/kaggle/working/",
        "/tmp/",
    )
    if not any(normalized.startswith(prefix) for prefix in trusted_prefixes):
        return False

    try:
        import transformers.modeling_utils as modeling_utils
        from transformers.utils import import_utils
    except Exception:
        return False

    if getattr(modeling_utils, _TORCH_LOAD_PATCHED_FLAG, False):
        return True

    def _noop():
        return None

    try:
        modeling_utils.check_torch_load_is_safe = _noop  # type: ignore[assignment]
        import_utils.check_torch_load_is_safe = _noop  # type: ignore[assignment]
        setattr(modeling_utils, _TORCH_LOAD_PATCHED_FLAG, True)
    except Exception:
        return False

    logger.warning(
        "Bypassing transformers torch.load safety guard for trusted local model path: %s",
        normalized,
    )
    return True



def _load_json_if_exists(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_token_value(value):
    if isinstance(value, dict) and "content" in value:
        return value["content"]
    if isinstance(value, list):
        return [_normalize_token_value(item) for item in value]
    return value


def _build_pretrained_tokenizer_fast(tokenizer_source: str, *, alpha: float | None = None):
    _, PreTrainedTokenizerFast = _get_tokenizer_classes()
    tokenizer_json = os.path.join(tokenizer_source, "tokenizer.json")
    tokenizer_config = _load_json_if_exists(os.path.join(tokenizer_source, "tokenizer_config.json"))
    special_tokens_map = _load_json_if_exists(os.path.join(tokenizer_source, "special_tokens_map.json"))

    init_kwargs: dict[str, object] = {"tokenizer_file": tokenizer_json}
    for key in (
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
        "additional_special_tokens",
        "model_max_length",
        "padding_side",
        "truncation_side",
        "clean_up_tokenization_spaces",
    ):
        if key in special_tokens_map:
            init_kwargs[key] = _normalize_token_value(special_tokens_map[key])
        elif key in tokenizer_config:
            init_kwargs[key] = _normalize_token_value(tokenizer_config[key])

    tok = PreTrainedTokenizerFast(**init_kwargs)
    if alpha and hasattr(tok, "backend_tokenizer") and hasattr(tok.backend_tokenizer, "model"):
        try:
            tok.backend_tokenizer.model.dropout = float(alpha)
        except Exception:
            pass
    return tok


def call_prepare_decoder_input_ids_from_labels(model, labels):
    """Call seq2seq decoder-input prep across HF model signature variants."""
    prepare_ids = getattr(model, "prepare_decoder_input_ids_from_labels", None)
    if not callable(prepare_ids):
        return None
    try:
        return prepare_ids(labels=labels)
    except TypeError:
        return prepare_ids(labels)


def apply_seq2seq_decoder_label_prep_compat(model) -> bool:
    """Patch models whose decoder prep helper uses ``input_ids`` instead of ``labels``."""
    prepare_ids = getattr(model, "prepare_decoder_input_ids_from_labels", None)
    if not callable(prepare_ids) or getattr(prepare_ids, "_arc_labels_kwarg_patched", False):
        return False
    try:
        params = list(inspect.signature(prepare_ids).parameters)
    except (TypeError, ValueError):
        params = []
    if "labels" in params:
        return False
    if len(params) <= 1 and "input_ids" not in params:
        return False

    original = prepare_ids.__func__ if hasattr(prepare_ids, "__func__") else prepare_ids

    def _compat(self, labels=None, input_ids=None, **kwargs):
        ids = labels if labels is not None else input_ids
        if ids is None:
            raise TypeError("prepare_decoder_input_ids_from_labels requires labels or input_ids")
        return original(self, ids)

    _compat._arc_labels_kwarg_patched = True  # type: ignore[attr-defined]
    model.prepare_decoder_input_ids_from_labels = types.MethodType(_compat, model)
    logger.info("Patched prepare_decoder_input_ids_from_labels for %s", type(model).__name__)
    return True


def configure_tokenizer_context_limits(
    tokenizer,
    *,
    max_input_length: int | None = None,
    max_target_length: int | None = None,
    left_truncation: bool = False,
) -> None:
    """Align tokenizer metadata with configured sequence limits."""
    if tokenizer is None:
        return
    limits = [
        value
        for value in (max_input_length, max_target_length)
        if isinstance(value, int) and value > 0
    ]
    if limits:
        tokenizer.model_max_length = max(limits)
    if left_truncation:
        tokenizer.truncation_side = "left"


def load_auto_tokenizer_with_local_fallback(tokenizer_source: str, **kwargs):
    AutoTokenizer, _ = _get_tokenizer_classes()
    tokenizer_json = os.path.join(tokenizer_source, "tokenizer.json")
    spiece_model = os.path.join(tokenizer_source, "spiece.model")
    tokenizer_config = _load_json_if_exists(os.path.join(tokenizer_source, "tokenizer_config.json"))
    tokenizer_class = str(tokenizer_config.get("tokenizer_class") or "").strip()

    local_fast_classes = {"T5Tokenizer", "T5TokenizerFast", "TokenizersBackend", "PreTrainedTokenizerFast"}
    if os.path.exists(tokenizer_json) and not os.path.exists(spiece_model) and tokenizer_class in local_fast_classes:
        logger.warning(
            "Tokenizer config for %s advertises %s without spiece.model; using PreTrainedTokenizerFast(tokenizer_file=...).",
            tokenizer_source,
            tokenizer_class,
        )
        return _build_pretrained_tokenizer_fast(tokenizer_source, alpha=kwargs.get("alpha"))

    try:
        return AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True, **kwargs)
    except Exception as err:
        retryable = isinstance(err, (KeyError, TypeError)) or "convert_to_native_format" in str(err)
        if kwargs.get("use_fast") is False or not retryable:
            raise

        retry_kwargs = dict(kwargs)
        retry_kwargs["use_fast"] = False
        try:
            logger.warning(
                "Tokenizer load failed for %s (%s). Retrying AutoTokenizer with use_fast=False.",
                tokenizer_source,
                err,
            )
            return AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True, **retry_kwargs)
        except Exception as retry_err:
            if not os.path.exists(tokenizer_json) or os.path.exists(spiece_model):
                raise retry_err
            logger.warning(
                "AutoTokenizer slow fallback also failed for %s (%s). Using PreTrainedTokenizerFast(tokenizer_file=...).",
                tokenizer_source,
                retry_err,
            )
            return _build_pretrained_tokenizer_fast(tokenizer_source, alpha=kwargs.get("alpha"))


def _module_child(module, name: str):
    if name.isdigit() and hasattr(module, "__getitem__"):
        return module[int(name)]
    return getattr(module, name)


def _set_module_child(module, name: str, value) -> None:
    if name.isdigit() and hasattr(module, "__setitem__"):
        module[int(name)] = value
    else:
        setattr(module, name, value)


def _replace_embedding_rows(model, module_name: str, target_size: int) -> bool:
    import torch

    parent = model
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = _module_child(parent, part)
    old_embedding = _module_child(parent, parts[-1])
    old_weight = getattr(old_embedding, "weight", None)
    if old_weight is None or old_weight.ndim != 2 or int(old_weight.shape[0]) == int(target_size):
        return False

    old_rows, embedding_dim = int(old_weight.shape[0]), int(old_weight.shape[1])
    padding_idx = getattr(old_embedding, "padding_idx", None)
    if padding_idx is not None and (int(padding_idx) < 0 or int(padding_idx) >= int(target_size)):
        padding_idx = None
    new_embedding = torch.nn.Embedding(
        int(target_size),
        embedding_dim,
        padding_idx=padding_idx,
        max_norm=getattr(old_embedding, "max_norm", None),
        norm_type=getattr(old_embedding, "norm_type", 2.0),
        scale_grad_by_freq=bool(getattr(old_embedding, "scale_grad_by_freq", False)),
        sparse=bool(getattr(old_embedding, "sparse", False)),
    ).to(device=old_weight.device, dtype=old_weight.dtype)
    new_embedding.train(bool(getattr(old_embedding, "training", True)))
    with torch.no_grad():
        rows_to_copy = min(old_rows, int(target_size))
        new_embedding.weight[:rows_to_copy].copy_(old_weight[:rows_to_copy])
        if int(target_size) > rows_to_copy and rows_to_copy > 0:
            filler = old_weight[:rows_to_copy].mean(dim=0, keepdim=True)
            new_embedding.weight[rows_to_copy:].copy_(filler.expand(int(target_size) - rows_to_copy, -1))
    new_embedding.weight.requires_grad = bool(getattr(old_weight, "requires_grad", True))
    _set_module_child(parent, parts[-1], new_embedding)
    return True


def resize_token_embeddings_for_tokenizer(model, tokenizer, *, source: str | None = None) -> bool:
    """Resize all token embedding tables to match a tokenizer, including split T5Gemma2 decoders."""

    if model is None or tokenizer is None:
        return False
    try:
        target_size = int(len(tokenizer))
    except Exception:
        return False
    if target_size <= 0:
        return False

    changed = False
    before_input_rows = None
    try:
        input_embeddings = model.get_input_embeddings()
        input_weight = getattr(input_embeddings, "weight", None)
        if input_weight is not None and input_weight.ndim == 2:
            before_input_rows = int(input_weight.shape[0])
    except Exception:
        before_input_rows = None

    if before_input_rows != target_size and hasattr(model, "resize_token_embeddings"):
        try:
            model.resize_token_embeddings(target_size)
            changed = True
        except Exception as exc:
            logger.warning("Token embedding resize failed for %s: %s", source or type(model).__name__, exc)

    for name, module in list(model.named_modules()):
        if not name.endswith("embed_tokens"):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or getattr(weight, "ndim", 0) != 2 or int(weight.shape[0]) == target_size:
            continue
        try:
            old_rows = int(weight.shape[0])
            if _replace_embedding_rows(model, name, target_size):
                changed = True
                logger.info(
                    "Resized token embedding table %s from %s to %s for %s.",
                    name,
                    old_rows,
                    target_size,
                    source or type(model).__name__,
                )
        except Exception as exc:
            logger.warning(
                "Token embedding table resize failed for %s on %s: %s",
                name,
                source or type(model).__name__,
                exc,
            )

    config = getattr(model, "config", None)
    if config is not None:
        try:
            setattr(config, "vocab_size", target_size)
        except Exception:
            pass
    return changed


def load_seq2seq_model_with_local_bin_fallback(model_source: str, **kwargs):
    """Load local CodeT5/T5 PyTorch bins without the slow Transformers from_pretrained path."""
    from transformers import AutoConfig, AutoModelForSeq2SeqLM

    source = str(model_source)
    try:
        from .t5gemma_dropvision import (
            apply_t5gemma2_dropvision_patch,
            configure_t5gemma2_dropvision_config,
            finalize_t5gemma2_dropvision_model,
            is_dropvision_t5gemma2_path,
        )
    except Exception:  # pragma: no cover - script mode fallback
        try:
            from t5gemma_dropvision import (  # type: ignore
                apply_t5gemma2_dropvision_patch,
                configure_t5gemma2_dropvision_config,
                finalize_t5gemma2_dropvision_model,
                is_dropvision_t5gemma2_path,
            )
        except Exception:
            apply_t5gemma2_dropvision_patch = None  # type: ignore[assignment]
            configure_t5gemma2_dropvision_config = None  # type: ignore[assignment]
            finalize_t5gemma2_dropvision_model = None  # type: ignore[assignment]
            is_dropvision_t5gemma2_path = None  # type: ignore[assignment]

    raw_config = _load_json_if_exists(os.path.join(source, "config.json"))
    raw_meta = _load_json_if_exists(os.path.join(source, "nvarc_export_metadata.json"))
    dropvision_t5gemma2 = bool(
        is_dropvision_t5gemma2_path is not None and is_dropvision_t5gemma2_path(source)
    )
    dropvision_t5gemma2 = bool(
        dropvision_t5gemma2
        or (
            str(raw_config.get("model_type") or "").lower() == "t5gemma2"
            and (
                bool(raw_config.get("arc_dropvision_text_only"))
                or bool(raw_meta.get("vision_tower_dropped"))
                or str(os.environ.get("ARC_FORCE_T5GEMMA2_DROPVISION_PATCH") or "").strip().lower()
                in {"1", "true", "yes", "on"}
            )
        )
    )

    def _finalize_model(model):
        if dropvision_t5gemma2 and finalize_t5gemma2_dropvision_model is not None:
            if finalize_t5gemma2_dropvision_model(model):
                logger.info("Finalized text-only T5Gemma2 model for %s.", model_source)
        return model

    if dropvision_t5gemma2:
        patch_applied = bool(
            apply_t5gemma2_dropvision_patch is not None and apply_t5gemma2_dropvision_patch(source)
        )
        logger.info("T5Gemma2 text-only dropvision patch applied=%s for %s.", patch_applied, model_source)
        config = kwargs.get("config")
        if config is None:
            config_kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in {"trust_remote_code", "local_files_only", "revision", "cache_dir", "token"}
            }
            config = AutoConfig.from_pretrained(model_source, **config_kwargs)
        if configure_t5gemma2_dropvision_config is not None:
            configure_t5gemma2_dropvision_config(config)
        kwargs["config"] = config

    weights_path = os.path.join(source, "pytorch_model.bin")
    if not os.path.isdir(source) or not os.path.isfile(weights_path):
        return _finalize_model(AutoModelForSeq2SeqLM.from_pretrained(model_source, **kwargs))
    if any(key in kwargs for key in ("quantization_config", "load_in_4bit", "load_in_8bit", "from_flax")):
        return _finalize_model(AutoModelForSeq2SeqLM.from_pretrained(model_source, **kwargs))

    config = kwargs.get("config")
    if config is None:
        config_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in {"trust_remote_code", "local_files_only", "revision", "cache_dir", "token"}
        }
        config = AutoConfig.from_pretrained(model_source, **config_kwargs)
    if (
        "tie_word_embeddings" in raw_config
        and not dropvision_t5gemma2
        and getattr(config, "tie_word_embeddings", None) is not False
    ):
        # Some newer Transformers builds restore T5Config with the class default
        # (True) even when the local CodeT5 config explicitly says False. If we
        # instantiate from that mutated config, shared.weight and lm_head.weight
        # become the same Parameter and load_state_dict collapses the two
        # checkpoint tensors. Normal from_pretrained preserves the distinct
        # CodeT5 head, so mirror the raw config here before from_config().
        try:
            setattr(config, "tie_word_embeddings", bool(raw_config["tie_word_embeddings"]))
        except Exception:
            pass

    model_type = str(getattr(config, "model_type", "") or "").lower()
    architectures = " ".join(str(item).lower() for item in (getattr(config, "architectures", None) or []))
    source_lower = source.lower()
    if "t5" not in model_type and "t5" not in architectures and "codet5" not in source_lower:
        return _finalize_model(AutoModelForSeq2SeqLM.from_pretrained(model_source, **kwargs))

    logger.warning(
        "Loading local %s weights via manual config + pytorch_model.bin path to avoid slow from_pretrained.",
        model_type or "seq2seq",
    )
    model = AutoModelForSeq2SeqLM.from_config(config)

    import torch

    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(
            "Manual seq2seq load for %s had %d missing and %d unexpected keys.",
            model_source,
            len(missing),
            len(unexpected),
        )

    dtype = kwargs.get("torch_dtype")
    if isinstance(dtype, torch.dtype):
        model.to(dtype=dtype)
    return _finalize_model(model)
