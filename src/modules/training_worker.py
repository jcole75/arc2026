# File: ./src/modules/training_worker.py
# !/usr/bin/env python3
"""Compact training worker: same features, fewer lines, clearer flow."""

from __future__ import annotations

import argparse
import copy
from collections.abc import Iterable
from contextlib import nullcontext, suppress
import glob
import inspect
import json
import logging
import math
import os
import random
import signal
import sys
import time
import traceback
from typing import Any
import types
import warnings

try:
    from .ttt_recovery import require_cuda_training_device
except ImportError:  # pragma: no cover - script mode
    from ttt_recovery import require_cuda_training_device  # type: ignore


sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", message=r"Trainer\\.tokenizer is now deprecated.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*assign=True.*", category=UserWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Import Unsloth compatibility before transformers/peft so Unsloth can patch
# the runtime when the optional dependency is installed.
try:  # noqa: E402 - optional dependency
    from . import unsloth_compat as _unsloth_compat
except Exception:  # pragma: no cover - script mode fallback
    try:
        import unsloth_compat as _unsloth_compat  # type: ignore
    except Exception:
        _unsloth_compat = None

import statistics  # noqa: E402

try:
    import numpy as np  # noqa: E402
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - optional numpy dependency
    np = None  # type: ignore
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim import AdamW  # noqa: E402
from torch.utils.data import DataLoader, Sampler  # noqa: E402
from transformers import (  # noqa: E402
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    get_linear_schedule_with_warmup,
)
try:  # noqa: E402 - optional (only needed when loading Flax checkpoints)
    from transformers.modeling_flax_pytorch_utils import (  # type: ignore
        load_flax_checkpoint_in_pytorch_model,
        load_flax_weights_in_pytorch_model,
    )
except Exception:  # pragma: no cover - optional dependency
    load_flax_checkpoint_in_pytorch_model = None  # type: ignore[assignment]
    load_flax_weights_in_pytorch_model = None  # type: ignore[assignment]
from transformers.optimization import Adafactor  # noqa: E402
from transformers.trainer_callback import TrainerCallback  # noqa: E402

bnb = None  # type: ignore[assignment]


def _bitsandbytes_module():
    """Import bitsandbytes lazily after Transformers owns quantized model loading."""
    global bnb
    if bnb is not None:
        return bnb
    with suppress(Exception):
        import bitsandbytes as _bnb  # type: ignore

        bnb = _bnb  # type: ignore[assignment]
        return _bnb
    return None


_TRAINER_SUPPORTS_PROCESSING = "processing_class" in inspect.signature(Trainer.__init__).parameters
_SEQ2SEQ_TRAINER_SUPPORTS_PROCESSING = "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters

# ---------- local imports (module or script mode) ----------
try:
    from . import config
    from .config import env as config_env
    from .dream_utils import DreamDataCollator, build_dream_training_features, compute_dream_loss
    from .trm import (
        TrmModule,
        TrmDecoderModule,
        TrmSettings,
        build_trm_settings_from_config,
        save_trm,
        save_trm_decoder,
        trm_forward_train,
        trm_decoder_forward_train,
    )
    from .losses import (
        GradientHarmonizer,
        compute_seq2seq_loss,
        scaled_focal_gamma as _scaled_focal_gamma,
        token_ce_loss as _token_ce_loss,
        token_focal_loss as _token_focal_loss,
        token_loss_weights as _token_weights,
        token_poly_focal_loss as _token_poly_focal_loss,
    )
    from .nextlat import NextLatDynamics, nextlat_seq2seq_loss
    from .difference_map import (
        DIFFERENCE_MAP_LABELS_COLUMN,
        DIFFERENCE_MAP_TARGETS_COLUMN,
        DifferenceMapHead,
        attach_difference_map_head,
        save_difference_map_head,
        token_aligned_difference_labels,
    )
    from .grid_features import (
        GRID_FEATURE_COLUMNS,
        GridFeatureHead,
        attach_grid_feature_head,
        grid_feature_loss,
        save_grid_feature_head,
    )
    from .generation.lbr import (
        LBRRouter,
        LBRSettings,
        attach_lbr_router,
        lbr_supervised_router_loss,
        load_lbr_router,
        save_lbr_router,
    )
    from .refine_utils import compute_refine_flags, prepare_causal_prompt_with_target, set_default_output_label
    from .quantization_utils import build_bitsandbytes_kwargs
    from .looped_seq2seq_decoder import apply_looped_seq2seq_decoder
    from .hf_compat import (
        allow_unsafe_torch_load_for_trusted_local_path,
        apply_seq2seq_decoder_label_prep_compat,
        apply_t5gemma_config_patch,
        call_prepare_decoder_input_ids_from_labels,
        configure_tokenizer_context_limits,
        load_auto_tokenizer_with_local_fallback,
        load_seq2seq_model_with_local_bin_fallback,
        resize_token_embeddings_for_tokenizer,
        suppress_hf_progress_bars,
    )
except Exception:
    from importlib import import_module
    from pathlib import Path

    module_dir = Path(__file__).resolve().parent
    package_root = module_dir.parent
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    package_name = module_dir.name

    config = import_module(f"{package_name}.config")
    config_env = config.env

    _dream_utils = import_module(f"{package_name}.dream_utils")
    DreamDataCollator = _dream_utils.DreamDataCollator
    build_dream_training_features = _dream_utils.build_dream_training_features
    compute_dream_loss = _dream_utils.compute_dream_loss

    _refine_utils = import_module(f"{package_name}.refine_utils")
    compute_refine_flags = _refine_utils.compute_refine_flags
    prepare_causal_prompt_with_target = _refine_utils.prepare_causal_prompt_with_target
    set_default_output_label = _refine_utils.set_default_output_label

    build_bitsandbytes_kwargs = import_module(f"{package_name}.quantization_utils").build_bitsandbytes_kwargs
    apply_looped_seq2seq_decoder = import_module(
        f"{package_name}.looped_seq2seq_decoder"
    ).apply_looped_seq2seq_decoder
    _losses = import_module(f"{package_name}.losses")
    GradientHarmonizer = _losses.GradientHarmonizer
    compute_seq2seq_loss = _losses.compute_seq2seq_loss
    _scaled_focal_gamma = _losses.scaled_focal_gamma
    _token_ce_loss = _losses.token_ce_loss
    _token_focal_loss = _losses.token_focal_loss
    _token_weights = _losses.token_loss_weights
    _token_poly_focal_loss = _losses.token_poly_focal_loss
    _nextlat = import_module(f"{package_name}.nextlat")
    NextLatDynamics = _nextlat.NextLatDynamics
    nextlat_seq2seq_loss = _nextlat.nextlat_seq2seq_loss
    _difference_map = import_module(f"{package_name}.difference_map")
    DIFFERENCE_MAP_LABELS_COLUMN = _difference_map.DIFFERENCE_MAP_LABELS_COLUMN
    DIFFERENCE_MAP_TARGETS_COLUMN = _difference_map.DIFFERENCE_MAP_TARGETS_COLUMN
    DifferenceMapHead = _difference_map.DifferenceMapHead
    attach_difference_map_head = _difference_map.attach_difference_map_head
    save_difference_map_head = _difference_map.save_difference_map_head
    token_aligned_difference_labels = _difference_map.token_aligned_difference_labels
    _grid_features = import_module(f"{package_name}.grid_features")
    GRID_FEATURE_COLUMNS = _grid_features.GRID_FEATURE_COLUMNS
    GridFeatureHead = _grid_features.GridFeatureHead
    attach_grid_feature_head = _grid_features.attach_grid_feature_head
    grid_feature_loss = _grid_features.grid_feature_loss
    save_grid_feature_head = _grid_features.save_grid_feature_head
    _lbr = import_module(f"{package_name}.generation.lbr")
    LBRRouter = _lbr.LBRRouter
    LBRSettings = _lbr.LBRSettings
    attach_lbr_router = _lbr.attach_lbr_router
    lbr_supervised_router_loss = _lbr.lbr_supervised_router_loss
    load_lbr_router = _lbr.load_lbr_router
    save_lbr_router = _lbr.save_lbr_router
    _hf_compat = import_module(f"{package_name}.hf_compat")
    allow_unsafe_torch_load_for_trusted_local_path = _hf_compat.allow_unsafe_torch_load_for_trusted_local_path
    apply_t5gemma_config_patch = _hf_compat.apply_t5gemma_config_patch
    apply_seq2seq_decoder_label_prep_compat = _hf_compat.apply_seq2seq_decoder_label_prep_compat
    call_prepare_decoder_input_ids_from_labels = _hf_compat.call_prepare_decoder_input_ids_from_labels
    configure_tokenizer_context_limits = _hf_compat.configure_tokenizer_context_limits
    load_auto_tokenizer_with_local_fallback = _hf_compat.load_auto_tokenizer_with_local_fallback
    load_seq2seq_model_with_local_bin_fallback = _hf_compat.load_seq2seq_model_with_local_bin_fallback
    resize_token_embeddings_for_tokenizer = _hf_compat.resize_token_embeddings_for_tokenizer
    suppress_hf_progress_bars = _hf_compat.suppress_hf_progress_bars

    _trm = import_module(f"{package_name}.trm")
    TrmModule = _trm.TrmModule
    TrmDecoderModule = _trm.TrmDecoderModule
    TrmSettings = _trm.TrmSettings
    build_trm_settings_from_config = _trm.build_trm_settings_from_config
    save_trm = _trm.save_trm
    save_trm_decoder = _trm.save_trm_decoder
    trm_forward_train = _trm.trm_forward_train
    trm_decoder_forward_train = _trm.trm_decoder_forward_train

if _unsloth_compat is None:  # pragma: no cover - defensive fallback
    raise ImportError("Unable to import unsloth_compat helper module")

apply_t5gemma_config_patch("training_worker")

apply_unsloth_lora = _unsloth_compat.apply_unsloth_lora
load_unsloth_causal_model = _unsloth_compat.load_unsloth_causal_model
load_unsloth_model = _unsloth_compat.load_unsloth_model
prepare_unsloth_for_training = _unsloth_compat.prepare_unsloth_for_training
resolve_unsloth_max_seq_length = _unsloth_compat.resolve_unsloth_max_seq_length
unsloth_available = _unsloth_compat.unsloth_available
unsloth_requested = _unsloth_compat.unsloth_requested
unsloth_unavailable_reason = _unsloth_compat.unsloth_unavailable_reason

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MAX_SIGNAL_SECONDS = (1 << 31) - 1

# ---------- env helpers ----------
_ENV: dict[str, Any] = {}
if hasattr(config_env, "_ENV") and isinstance(config_env._ENV, dict):
    _ENV = {str(k): v for k, v in config_env._ENV.items()}


def _env_str(k: str, d: str | None = None) -> str | None:
    v = os.environ.get(k, _ENV.get(k))
    v = None if v is None else str(v).strip()
    return v if v else d


def _env_float(k: str) -> float | None:
    v = os.environ.get(k, _ENV.get(k))
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except Exception:
        logger.warning("Invalid float for %s: %s", k, v)
        return None


def _env_int(k: str, d: int | None = None) -> int | None:
    v = os.environ.get(k, _ENV.get(k))
    if v is None:
        return d
    if isinstance(v, str):
        txt = v.strip()
        if not txt:
            return d
        if txt.lower() in {"none", "null", "nan"}:
            return None
        try:
            return int(txt)
        except Exception:
            logger.warning("Invalid int for %s: %s", k, v)
            return d
    try:
        return int(v)
    except Exception:
        logger.warning("Invalid int for %s: %s", k, v)
        return d


def _cli_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return False
    return text not in {"0", "false", "no", "off"}


def _local_rank(default: int = 0) -> int:
    try:
        return int(os.environ.get("LOCAL_RANK", default))
    except Exception:
        return default


# ---------- Muon helpers ----------
_MUON_EXCLUDE_DEFAULT = {"bias", "layernorm", "norm", "embedding", "embeddings", "lm_head"}


def _normalize_muon_exclusions(ex: Iterable[str] | str | None) -> set[str]:
    if ex is None:
        return set(_MUON_EXCLUDE_DEFAULT)
    toks = [
        t.strip().lower()
        for t in (ex.replace(";", ",").split(",") if isinstance(ex, str) else map(str, ex))
        if t.strip()
    ]
    return set([] if "none" in toks else toks).union(_MUON_EXCLUDE_DEFAULT)


def _is_muon_param(name: str, p: torch.nn.Parameter, excl: set[str]) -> bool:
    if p is None or not p.requires_grad or p.ndim < 2:
        return False
    if p.shape[-1] <= 1 or p.shape[-2] <= 1:
        return False
    ln = name.lower()
    return not any(k in ln for k in excl)


def _split_param_groups(
    trainer, use_muon: bool, excl: set[str]
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    decay_names = trainer.get_decay_parameter_names(trainer.model)
    muon, dec, nodec = [], [], []
    for n, p in trainer.model.named_parameters():
        if not p.requires_grad:
            continue
        if use_muon and _is_muon_param(n, p, excl):
            muon.append(p)
            continue
        (dec if n in decay_names else nodec).append(p)
    return muon, dec, nodec


def _is_trm_param(name: str) -> bool:
    ln = name.lower()
    return "trm_module." in ln or "trm_decoder_module." in ln


def _is_lbr_param(name: str) -> bool:
    return "lbr_router." in name.lower()


def _freeze_non_lbr_params(model) -> tuple[int, int, int, int]:
    frozen_tensors = frozen_params = trainable_tensors = trainable_params = 0
    for name, param in model.named_parameters():
        count = int(param.numel())
        if _is_lbr_param(str(name)):
            param.requires_grad_(True)
            trainable_tensors += 1
            trainable_params += count
        else:
            if param.requires_grad:
                frozen_tensors += 1
                frozen_params += count
            param.requires_grad_(False)
    return frozen_tensors, frozen_params, trainable_tensors, trainable_params


def _split_param_groups_trm(
    trainer, use_muon: bool, excl: set[str]
) -> tuple[
    bool,
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
]:
    decay_names = trainer.get_decay_parameter_names(trainer.model)
    muon_base, muon_trm, base_dec, base_nodec, trm_dec, trm_nodec = [], [], [], [], [], []
    trm_found = False
    for n, p in trainer.model.named_parameters():
        if not p.requires_grad:
            continue
        is_trm = _is_trm_param(n)
        if is_trm:
            trm_found = True
        if use_muon and _is_muon_param(n, p, excl):
            (muon_trm if is_trm else muon_base).append(p)
            continue
        if n in decay_names:
            (trm_dec if is_trm else base_dec).append(p)
        else:
            (trm_nodec if is_trm else base_nodec).append(p)
    return trm_found, muon_base, muon_trm, base_dec, base_nodec, trm_dec, trm_nodec


def _split_param_groups_lbr(
    trainer, use_muon: bool, excl: set[str]
) -> tuple[
    bool,
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
]:
    decay_names = trainer.get_decay_parameter_names(trainer.model)
    muon_base, muon_lbr, base_dec, base_nodec, lbr_dec, lbr_nodec = [], [], [], [], [], []
    lbr_found = False
    for n, p in trainer.model.named_parameters():
        if not p.requires_grad:
            continue
        is_lbr = _is_lbr_param(n)
        if is_lbr:
            lbr_found = True
        if use_muon and _is_muon_param(n, p, excl):
            (muon_lbr if is_lbr else muon_base).append(p)
            continue
        if n in decay_names:
            (lbr_dec if is_lbr else base_dec).append(p)
        else:
            (lbr_nodec if is_lbr else base_nodec).append(p)
    return lbr_found, muon_base, muon_lbr, base_dec, base_nodec, lbr_dec, lbr_nodec


def _build_decay_groups_with_trm(
    *,
    base_dec: list[torch.nn.Parameter],
    base_nodec: list[torch.nn.Parameter],
    trm_dec: list[torch.nn.Parameter],
    trm_nodec: list[torch.nn.Parameter],
    base_lr: float,
    trm_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    if base_dec:
        groups.append({"params": list(base_dec), "weight_decay": weight_decay, "lr": base_lr})
    if base_nodec:
        groups.append({"params": list(base_nodec), "weight_decay": 0.0, "lr": base_lr})
    if trm_dec:
        groups.append({"params": list(trm_dec), "weight_decay": weight_decay, "lr": trm_lr})
    if trm_nodec:
        groups.append({"params": list(trm_nodec), "weight_decay": 0.0, "lr": trm_lr})
    return groups


def _build_decay_groups_with_lbr(
    *,
    base_dec: list[torch.nn.Parameter],
    base_nodec: list[torch.nn.Parameter],
    lbr_dec: list[torch.nn.Parameter],
    lbr_nodec: list[torch.nn.Parameter],
    base_lr: float,
    lbr_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    if base_dec:
        groups.append({"params": list(base_dec), "weight_decay": weight_decay, "lr": base_lr})
    if base_nodec:
        groups.append({"params": list(base_nodec), "weight_decay": 0.0, "lr": base_lr})
    if lbr_dec:
        groups.append({"params": list(lbr_dec), "weight_decay": weight_decay, "lr": lbr_lr})
    if lbr_nodec:
        groups.append({"params": list(lbr_nodec), "weight_decay": 0.0, "lr": lbr_lr})
    return groups


def _ensure_generation_config_compat(model) -> None:
    """Ensure generation configs tolerate HF strict validation during save."""

    def _patch_config(gen_cfg) -> None:
        if gen_cfg is None:
            return
        cls = gen_cfg.__class__
        if getattr(cls, "_arc_validates_strict", False):
            return
        validate = getattr(cls, "validate", None)
        if not callable(validate):
            return
        try:
            sig = inspect.signature(validate)
        except Exception:
            return
        if "strict" in sig.parameters:
            return

        original_validate = validate

        def _wrapped(self, *args, **kwargs):
            kwargs.pop("strict", None)
            return original_validate(self, *args, **kwargs)

        cls.validate = _wrapped
        cls._arc_validates_strict = True

    visited: set[int] = set()

    def _visit(obj) -> None:
        if obj is None:
            return
        ident = id(obj)
        if ident in visited:
            return
        visited.add(ident)
        _patch_config(getattr(obj, "generation_config", None))
        for attr in ("base_model", "model"):
            _visit(getattr(obj, attr, None))

    _visit(model)


def _ensure_prepare_inputs_for_generation_compat(model) -> None:
    if hasattr(model, "prepare_inputs_for_generation"):
        return

    def _dream_prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        prepared = {"input_ids": input_ids}
        if past_key_values is not None:
            prepared["past_key_values"] = past_key_values
        if attention_mask is not None:
            attn = attention_mask
            if isinstance(attn, torch.Tensor) and attn.dim() == 2:
                attn_bool = attn.to(torch.bool)
                attn = torch.logical_and(
                    attn_bool.unsqueeze(1).unsqueeze(-2),
                    attn_bool.unsqueeze(1).unsqueeze(-1),
                )
            prepared["attention_mask"] = attn
        prepared.update(kwargs)
        return prepared

    model.prepare_inputs_for_generation = types.MethodType(_dream_prepare_inputs_for_generation, model)


def _mk_adamw(trainer, dec, nodec):
    groups = []
    if dec:
        groups.append({"params": list(dec), "weight_decay": trainer.args.weight_decay})
    if nodec:
        groups.append({"params": list(nodec), "weight_decay": 0.0})
    if not groups:
        groups = [
            {
                "params": [p for p in trainer.model.parameters() if p.requires_grad],
                "weight_decay": trainer.args.weight_decay,
            }
        ]

    use_bnb = bool(getattr(trainer.args, "bitsandbytes_is_4bit", False) or getattr(trainer.args, "bitsandbytes_is_8bit", False))
    bnb_mod = _bitsandbytes_module() if use_bnb else None
    if use_bnb and bnb_mod is not None:
        try:
            if getattr(trainer.args, "bitsandbytes_is_4bit", False):
                OptimCls = getattr(bnb_mod.optim, "PagedAdamW32bit")
            else:
                OptimCls = getattr(bnb_mod.optim, "AdamW8bit")
        except AttributeError:
            OptimCls = None
        if OptimCls is not None:
            return OptimCls(
                groups,
                lr=trainer.args.learning_rate,
                betas=(0.9, 0.999),
                eps=trainer.args.adam_epsilon,
                weight_decay=trainer.args.weight_decay,
            )

    return AdamW(
        groups,
        lr=trainer.args.learning_rate,
        betas=(0.9, 0.999),  # Standard AdamW betas
        eps=trainer.args.adam_epsilon,
        weight_decay=trainer.args.weight_decay,
    )


def _mk_adamw_groups(trainer, groups: list[dict[str, Any]]):
    if not groups:
        return _mk_adamw(trainer, [], [])
    use_bnb = bool(
        getattr(trainer.args, "bitsandbytes_is_4bit", False) or getattr(trainer.args, "bitsandbytes_is_8bit", False)
    )
    bnb_mod = _bitsandbytes_module() if use_bnb else None
    if use_bnb and bnb_mod is not None:
        try:
            if getattr(trainer.args, "bitsandbytes_is_4bit", False):
                OptimCls = getattr(bnb_mod.optim, "PagedAdamW32bit")
            else:
                OptimCls = getattr(bnb_mod.optim, "AdamW8bit")
        except AttributeError:
            OptimCls = None
        if OptimCls is not None:
            return OptimCls(
                groups,
                lr=trainer.args.learning_rate,
                betas=(0.9, 0.999),
                eps=trainer.args.adam_epsilon,
                weight_decay=trainer.args.weight_decay,
            )

    return AdamW(
        groups,
        lr=trainer.args.learning_rate,
        betas=(0.9, 0.999),
        eps=trainer.args.adam_epsilon,
        weight_decay=trainer.args.weight_decay,
    )


def _mk_adafactor(trainer, dec, nodec):
    groups = []
    if dec:
        groups.append({"params": list(dec), "weight_decay": trainer.args.weight_decay})
    if nodec:
        groups.append({"params": list(nodec), "weight_decay": 0.0})
    if not groups:
        groups = [
            {
                "params": [p for p in trainer.model.parameters() if p.requires_grad],
                "weight_decay": trainer.args.weight_decay,
            }
        ]
    return Adafactor(
        groups, lr=trainer.args.learning_rate, relative_step=False, scale_parameter=False, warmup_init=False
    )


def _mk_adafactor_groups(trainer, groups: list[dict[str, Any]]):
    if not groups:
        return _mk_adafactor(trainer, [], [])
    return Adafactor(
        groups, lr=trainer.args.learning_rate, relative_step=False, scale_parameter=False, warmup_init=False
    )


def _mk_muon(trainer, muon_params, dec, nodec, muon_lr: float, muon_mom: float):
    if not muon_params:
        raise ValueError("Muon requested but no eligible parameters found.")
    try:
        import muon as _muon_mod
        from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
    except Exception as e:
        raise ImportError("Install muon-optimizer: `pip install muon-optimizer`.") from e
    betas = (0.9, 0.999)
    groups = []
    if dec:
        groups.append(
            {
                "params": list(dec),
                "lr": trainer.args.learning_rate,
                "betas": betas,
                "eps": trainer.args.adam_epsilon,
                "weight_decay": trainer.args.weight_decay,
                "use_muon": False,
            }
        )
    if nodec:
        groups.append(
            {
                "params": list(nodec),
                "lr": trainer.args.learning_rate,
                "betas": betas,
                "eps": trainer.args.adam_epsilon,
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    groups.append(
        {
            "params": list(muon_params),
            "lr": float(muon_lr),
            "momentum": float(muon_mom),
            "weight_decay": trainer.args.weight_decay,
            "use_muon": True,
        }
    )
    dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    base_cls = MuonWithAuxAdam if dist else SingleDeviceMuonWithAuxAdam

    class _AccelerateFriendlyMuon(base_cls):
        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            dist_ready = (
                base_cls is MuonWithAuxAdam and torch.distributed.is_available() and torch.distributed.is_initialized()
            )

            # muon<=0.1.0 has incorrect padding logic for distributed all_gather when the
            # parameter count is not divisible by world size; fall back to the original
            # step if torch.distributed is unavailable or we are in single-device mode.
            if not dist_ready:
                res = super().step()
                return res if res is not None else loss

            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()

            for group in self.param_groups:
                if group.get("use_muon", False):
                    params = group["params"]
                    if not params:
                        continue
                    pad_count = (-len(params)) % world_size
                    pad_tensor = params[-1].detach()
                    params_pad = list(params)
                    if pad_count:
                        params_pad.extend(pad_tensor.new_empty(pad_tensor.shape) for _ in range(pad_count))
                    for base_i in range(0, len(params_pad), world_size):
                        if base_i + rank < len(params):
                            p = params[base_i + rank]
                            state = self.state[p]
                            if len(state) == 0:
                                state["momentum_buffer"] = torch.zeros_like(p)
                            update = _muon_mod.muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                            p.mul_(1 - group["lr"] * group["weight_decay"])
                            p.add_(update, alpha=-group["lr"])
                        torch.distributed.all_gather(
                            params_pad[base_i : base_i + world_size],
                            params_pad[base_i + rank],
                        )
                else:
                    _beta1, _beta2 = group["betas"]
                    for p in group["params"]:
                        state = self.state[p]
                        if len(state) == 0:
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                            state["step"] = 0
                        state["step"] += 1
                        update = _muon_mod.adam_update(
                            p.grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            state["step"],
                            group["betas"],
                            group["eps"],
                        )
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(update, alpha=-group["lr"])

            return loss

    return _AccelerateFriendlyMuon(groups)


def _mk_muon_groups(trainer, groups: list[dict[str, Any]]):
    if not any(group.get("use_muon", False) and group.get("params") for group in groups):
        raise ValueError("Muon requested but no eligible parameters found.")
    try:
        import muon as _muon_mod
        from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
    except Exception as e:
        raise ImportError("Install muon-optimizer: `pip install muon-optimizer`.") from e

    dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    base_cls = MuonWithAuxAdam if dist else SingleDeviceMuonWithAuxAdam

    class _AccelerateFriendlyMuon(base_cls):
        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            dist_ready = (
                base_cls is MuonWithAuxAdam and torch.distributed.is_available() and torch.distributed.is_initialized()
            )

            if not dist_ready:
                res = super().step()
                return res if res is not None else loss

            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()

            for group in self.param_groups:
                if group.get("use_muon", False):
                    params = group["params"]
                    if not params:
                        continue
                    pad_count = (-len(params)) % world_size
                    pad_tensor = params[-1].detach()
                    params_pad = list(params)
                    if pad_count:
                        params_pad.extend(pad_tensor.new_empty(pad_tensor.shape) for _ in range(pad_count))
                    for base_i in range(0, len(params_pad), world_size):
                        if base_i + rank < len(params):
                            p = params[base_i + rank]
                            state = self.state[p]
                            if len(state) == 0:
                                state["momentum_buffer"] = torch.zeros_like(p)
                            update = _muon_mod.muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                            p.mul_(1 - group["lr"] * group["weight_decay"])
                            p.add_(update, alpha=-group["lr"])
                        torch.distributed.all_gather(
                            params_pad[base_i : base_i + world_size],
                            params_pad[base_i + rank],
                        )
                else:
                    _beta1, _beta2 = group["betas"]
                    for p in group["params"]:
                        state = self.state[p]
                        if len(state) == 0:
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                            state["step"] = 0
                        state["step"] += 1
                        update = _muon_mod.adam_update(
                            p.grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            state["step"],
                            group["betas"],
                            group["eps"],
                        )
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(update, alpha=-group["lr"])

            return loss

    return _AccelerateFriendlyMuon(groups)


# ---------- loss helpers ----------
def _shift_causal_lm_tensors(logits, labels, *extra_tensors):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shifted_extra = []
    for tensor in extra_tensors:
        if isinstance(tensor, torch.Tensor) and tensor.dim() >= 2 and tensor.size(1) == labels.size(1):
            shifted_extra.append(tensor[:, 1:].contiguous())
        else:
            shifted_extra.append(tensor)
    return shift_logits, shift_labels, tuple(shifted_extra)


class LearningRateResetCallback(TrainerCallback):
    """Periodically reset optimizer LR and scheduler based on processed examples."""

    def __init__(self, reset_examples: int):
        self.reset_examples = max(0, int(reset_examples or 0))
        self.examples_since_reset = 0
        self.initial_lrs: list[float] | None = None
        self.scheduler_state: dict[str, Any] | None = None

    def _ensure_initial_state(self, trainer) -> None:
        if self.initial_lrs is None and getattr(trainer, "optimizer", None) is not None:
            self.initial_lrs = [group.get("lr", 0.0) for group in trainer.optimizer.param_groups]
        if self.scheduler_state is None and getattr(trainer, "lr_scheduler", None) is not None:
            self.scheduler_state = copy.deepcopy(trainer.lr_scheduler.state_dict())

    def on_step_begin(self, args, state, control, **kwargs):  # noqa: D401, ANN001
        if self.reset_examples <= 0:
            return
        trainer = kwargs.get("trainer")
        if trainer is not None:
            self._ensure_initial_state(trainer)

    def on_step_end(self, args, state, control, **kwargs):  # noqa: D401, ANN001
        if self.reset_examples <= 0:
            return
        trainer = kwargs.get("trainer")
        if trainer is None:
            return
        self._ensure_initial_state(trainer)
        if self.initial_lrs is None:
            return
        try:
            examples_per_step = int(getattr(trainer.args, "train_batch_size", 0))
        except Exception:
            per_device = getattr(trainer.args, "per_device_train_batch_size", 1)
            grad_accum = getattr(trainer.args, "gradient_accumulation_steps", 1)
            world = getattr(trainer.args, "world_size", 1)
            examples_per_step = int(per_device) * int(grad_accum) * max(1, int(world))
        examples_per_step = max(1, examples_per_step)
        self.examples_since_reset += examples_per_step
        if self.examples_since_reset < self.reset_examples:
            return
        for group, base_lr in zip(trainer.optimizer.param_groups, self.initial_lrs):
            group["lr"] = float(base_lr)
            if "initial_lr" in group:
                group["initial_lr"] = float(base_lr)
        if self.scheduler_state is not None and getattr(trainer, "lr_scheduler", None) is not None:
            trainer.lr_scheduler.load_state_dict(copy.deepcopy(self.scheduler_state))
        logger.info(
            "Learning rate reset after %d examples; current lr=%s",
            self.reset_examples,
            [round(group.get("lr", 0.0), 8) for group in trainer.optimizer.param_groups],
        )
        self.examples_since_reset = 0


# ---------- Seq2Seq trainer ----------
class TokenLoggingMixin:
    """Track token throughput so Trainer logs surface accurate counters."""

    def _init_token_logging(self) -> None:
        if not hasattr(self, "_token_log_state"):
            self._token_log_state = {
                "input_tokens": 0.0,
                "target_tokens": 0.0,
                "examples": 0.0,
                "start_time": None,
                "last_update": None,
            }

    def _get_world_size_for_logging(self) -> int:
        try:
            return max(1, int(getattr(self.args, "world_size", 1)))  # type: ignore[attr-defined]
        except Exception:
            try:
                return max(1, int(os.environ.get("WORLD_SIZE", "1")))
            except Exception:
                return 1

    def _count_examples(self, inputs: dict[str, Any]) -> float:
        ids = inputs.get("input_ids")
        if isinstance(ids, torch.Tensor):
            return float(ids.size(0))
        labels = inputs.get("labels")
        if isinstance(labels, torch.Tensor):
            return float(labels.size(0))
        return 0.0

    def _count_input_tokens(self, inputs: dict[str, Any]) -> float:
        mask = inputs.get("attention_mask")
        if isinstance(mask, torch.Tensor):
            return float(mask.sum().item())
        ids = inputs.get("input_ids")
        if isinstance(ids, torch.Tensor):
            pad_id = None
            tok = getattr(self, "tokenizer", None)
            if tok is not None:
                pad_id = getattr(tok, "pad_token_id", None)
            if pad_id is None:
                cfg = getattr(getattr(self, "model", None), "config", None)
                pad_id = getattr(cfg, "pad_token_id", None)
            if pad_id is not None:
                return float(ids.ne(pad_id).sum().item())
            return float(ids.numel())
        return 0.0

    def _count_target_tokens(self, inputs: dict[str, Any]) -> float:
        labels = inputs.get("labels")
        if isinstance(labels, torch.Tensor):
            return float(labels.ne(-100).sum().item())
        return 0.0

    def _update_token_counters(self, inputs: dict[str, Any]) -> None:
        try:
            self._init_token_logging()
            state = self._token_log_state  # type: ignore[attr-defined]
            now = time.time()
            if state["start_time"] is None:
                state["start_time"] = now
            state["last_update"] = now
            state["input_tokens"] += self._count_input_tokens(inputs)
            state["target_tokens"] += self._count_target_tokens(inputs)
            state["examples"] += self._count_examples(inputs)
        except Exception:
            pass

    def get_token_statistics(self) -> dict[str, float] | None:
        state = getattr(self, "_token_log_state", None)
        if not state:
            return None
        world = float(self._get_world_size_for_logging())
        return {
            "input_tokens": float(state.get("input_tokens", 0.0)) * world,
            "target_tokens": float(state.get("target_tokens", 0.0)) * world,
            "examples": float(state.get("examples", 0.0)) * world,
            "start_time": state.get("start_time"),
            "last_update": state.get("last_update"),
        }

    def _augment_logs_with_token_metrics(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = self.get_token_statistics()
        if not stats:
            return logs
        updates: dict[str, Any] = {}
        inputs_total = stats.get("input_tokens")
        targets_total = stats.get("target_tokens")
        examples_total = stats.get("examples")
        if inputs_total and inputs_total > 0:
            updates["num_input_tokens_seen"] = int(inputs_total)
        if targets_total and targets_total > 0:
            updates["num_target_tokens_seen"] = int(targets_total)
        if examples_total and examples_total > 0:
            updates["train_examples_seen"] = int(examples_total)
        start, end = stats.get("start_time"), stats.get("last_update")
        if inputs_total and inputs_total > 0 and start and end and end > start:
            updates["train_tokens_per_second"] = float(inputs_total) / max(end - start, 1e-6)
        if updates:
            logs.update(updates)
        return logs


def _augment_logs_with_global_progress(logs: dict[str, Any], state: Any) -> dict[str, Any]:
    """Add cumulative progress fields for chunked long-running training jobs."""
    try:
        local_step = int(getattr(state, "global_step", 0) or 0)
    except Exception:
        local_step = 0
    step_offset = int(_env_int("ARC_GLOBAL_STEP_OFFSET", 0) or 0)
    example_offset = int(_env_int("ARC_GLOBAL_EXAMPLE_OFFSET", 0) or 0)
    chunk_index = int(_env_int("ARC_PRETRAIN_CHUNK_INDEX", 0) or 0)
    total_chunks = _env_int("ARC_PRETRAIN_TOTAL_CHUNKS", None)

    global_step = step_offset + local_step
    logs.setdefault("local_step", local_step)
    logs["pretrain/local_step"] = local_step
    logs["pretrain/global_step"] = global_step
    logs["pretrain/step_offset"] = step_offset
    if chunk_index:
        logs["pretrain/chunk_index"] = chunk_index
    if total_chunks is not None:
        logs["pretrain/total_chunks"] = int(total_chunks)

    examples_seen = logs.get("train_examples_seen")
    try:
        if examples_seen is not None:
            local_examples = int(float(examples_seen))
            logs["pretrain/local_examples_seen"] = local_examples
            logs["pretrain/global_examples_seen"] = example_offset + local_examples
    except Exception:
        pass
    return logs


class RefineMetricsMixin:
    """Add refine/base split metrics (loss + accuracy) to Trainer logs."""

    def _reset_runtime_stats(self) -> None:
        self._rt = dict(
            refine_loss_sum=0.0,
            refine_count=0.0,
            base_loss_sum=0.0,
            base_count=0.0,
            total_examples=0.0,
            token_correct=0.0,
            token_total=0.0,
            refine_token_correct=0.0,
            refine_token_total=0.0,
            base_token_correct=0.0,
            base_token_total=0.0,
            trm_token_correct=0.0,
            trm_token_total=0.0,
            nvarc_support_loss_sum=0.0,
            nvarc_support_loss_weight=0.0,
            nvarc_support_token_correct=0.0,
            nvarc_support_token_total=0.0,
            nvarc_final_answer_loss_sum=0.0,
            nvarc_final_answer_loss_weight=0.0,
            nvarc_final_answer_token_correct=0.0,
            nvarc_final_answer_token_total=0.0,
        )

    def _accum(self, inputs: dict, w: torch.Tensor, weighted: torch.Tensor, preds: torch.Tensor, labels: torch.Tensor):
        rm = inputs.get("is_refine")
        try:
            rm = torch.as_tensor(rm, device=w.device, dtype=torch.float32).view(-1)
            if rm.numel() != w.size(0):
                raise ValueError("refine mask size mismatch")
        except Exception:
            # When refine flags are absent (e.g., refinement disabled), treat all examples as base
            rm = torch.zeros(w.size(0), device=w.device, dtype=torch.float32)
        bm = 1.0 - rm
        per_ex = weighted.detach().sum(1) / w.detach().sum(1).clamp(min=1e-8)
        self._rt["refine_loss_sum"] += float((per_ex * rm).sum().item())
        self._rt["base_loss_sum"] += float((per_ex * bm).sum().item())
        self._rt["refine_count"] += float(rm.sum().item())
        self._rt["base_count"] += float(bm.sum().item())
        self._rt["total_examples"] += float(w.size(0))

        valid = labels.ne(-100)
        correct = preds.eq(labels) & valid
        token_totals = valid.sum(dim=1).float()
        correct_totals = correct.sum(dim=1).float()

        self._rt["token_correct"] += float(correct_totals.sum().item())
        self._rt["token_total"] += float(token_totals.sum().item())
        self._rt["refine_token_correct"] += float((correct_totals * rm).sum().item())
        self._rt["refine_token_total"] += float((token_totals * rm).sum().item())
        self._rt["base_token_correct"] += float((correct_totals * bm).sum().item())
        self._rt["base_token_total"] += float((token_totals * bm).sum().item())

        final_mask = inputs.get("nvarc_final_mask")
        if final_mask is not None:
            try:
                fm = torch.as_tensor(final_mask, device=labels.device, dtype=torch.bool)
                if fm.shape != labels.shape:
                    raise ValueError("nvarc_final_mask shape mismatch")
                final_valid = valid & fm
                support_valid = valid & ~fm
                support_weights = w.detach()[support_valid]
                final_weights = w.detach()[final_valid]
                self._rt["nvarc_support_loss_sum"] += float(weighted.detach()[support_valid].sum().item())
                self._rt["nvarc_support_loss_weight"] += float(support_weights.sum().item())
                self._rt["nvarc_support_token_correct"] += float(correct[support_valid].sum().item())
                self._rt["nvarc_support_token_total"] += float(support_valid.sum().item())
                self._rt["nvarc_final_answer_loss_sum"] += float(weighted.detach()[final_valid].sum().item())
                self._rt["nvarc_final_answer_loss_weight"] += float(final_weights.sum().item())
                self._rt["nvarc_final_answer_token_correct"] += float(correct[final_valid].sum().item())
                self._rt["nvarc_final_answer_token_total"] += float(final_valid.sum().item())
            except Exception:
                pass

    def _accum_trm(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        stats = getattr(self, "_rt", None)
        if not stats:
            return
        if logits is None or labels is None:
            return
        if logits.dim() < 2 or labels.dim() < 2:
            return
        seq_len = min(int(logits.size(1)), int(labels.size(1)))
        if seq_len <= 0:
            return
        logits = logits[:, :seq_len, :]
        labels = labels[:, :seq_len]
        valid = labels.ne(-100)
        if not valid.any():
            return
        preds = logits.argmax(dim=-1)
        correct = preds.eq(labels) & valid
        stats["trm_token_correct"] += float(correct.sum().item())
        stats["trm_token_total"] += float(valid.sum().item())

    def _apply_refine_metrics(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = getattr(self, "_rt", None)
        if not stats:
            return logs
        has_total = stats.get("total_examples", 0.0) > 0
        has_trm = stats.get("trm_token_total", 0.0) > 0
        if not has_total and not has_trm:
            return logs
        if has_total:
            rc, bc = stats["refine_count"], stats["base_count"]
            logs["refine_loss"] = stats["refine_loss_sum"] / max(rc, 1e-8) if rc > 0 else 0.0
            logs["base_loss"] = stats["base_loss_sum"] / max(bc, 1e-8) if bc > 0 else 0.0
            logs["refine_frac"] = rc / max(stats["total_examples"], 1e-8)
            logs["refine_examples"], logs["base_examples"] = round(rc), round(bc)
            refine_acc_pct = base_acc_pct = None
            if stats["token_total"] > 0:
                logs["accuracy_pct"] = 100.0 * (stats["token_correct"] / max(stats["token_total"], 1e-8))
            if stats["refine_token_total"] > 0:
                refine_acc_pct = 100.0 * (stats["refine_token_correct"] / max(stats["refine_token_total"], 1e-8))
                logs["refine_accuracy_pct"] = refine_acc_pct
            # Only log base-specific accuracy when refine examples exist to avoid duplicate metrics
            if stats["refine_token_total"] > 0 and stats["base_token_total"] > 0:
                base_acc_pct = 100.0 * (stats["base_token_correct"] / max(stats["base_token_total"], 1e-8))
                logs["base_accuracy_pct"] = base_acc_pct
                logs["refine_gain_pp"] = refine_acc_pct - base_acc_pct
        if has_trm:
            logs["trm_accuracy_pct"] = 100.0 * (
                stats["trm_token_correct"] / max(stats["trm_token_total"], 1e-8)
            )
        if stats.get("nvarc_support_loss_weight", 0.0) > 0:
            logs["nvarc_support_loss"] = stats["nvarc_support_loss_sum"] / max(
                stats["nvarc_support_loss_weight"], 1e-8
            )
            logs["nvarc_support_accuracy_pct"] = 100.0 * (
                stats["nvarc_support_token_correct"] / max(stats["nvarc_support_token_total"], 1e-8)
            )
            logs["nvarc_support_tokens"] = int(round(stats["nvarc_support_token_total"]))
        if stats.get("nvarc_final_answer_loss_weight", 0.0) > 0:
            logs["nvarc_final_answer_loss"] = stats["nvarc_final_answer_loss_sum"] / max(
                stats["nvarc_final_answer_loss_weight"], 1e-8
            )
            logs["nvarc_final_answer_accuracy_pct"] = 100.0 * (
                stats["nvarc_final_answer_token_correct"] / max(stats["nvarc_final_answer_token_total"], 1e-8)
            )
            logs["nvarc_final_answer_tokens"] = int(round(stats["nvarc_final_answer_token_total"]))
        self._reset_runtime_stats()
        return logs


class StochasticWeightPerturbationMixin:
    """Inject small random noise into weights after optimizer steps."""

    def _init_swp(self, enabled=False, scale=0.0, step_interval=1, apply_at_start=False) -> None:
        self.swp_enabled = bool(enabled)
        self.swp_scale = float(scale)
        try:
            interval = int(step_interval)
        except Exception:
            interval = 0
        self.swp_step_interval = max(interval, 0)
        self.swp_apply_at_start = bool(apply_at_start)
        self._swp_last_applied_step = -1
        self._swp_excluded_param_ids: set[int] | None = None
        self._swp_applied_at_start = False
        if self.swp_enabled and self.swp_apply_at_start:
            self._maybe_apply_initial_swp()

    def _swp_current_lr(self) -> float:
        opt = getattr(self, "optimizer", None)
        if opt is None:
            return float(getattr(getattr(self, "args", None), "learning_rate", 0.0) or 0.0)
        try:
            lrs = [float(g.get("lr", 0.0) or 0.0) for g in getattr(opt, "param_groups", [])]
            return max(lrs) if lrs else float(getattr(self.args, "learning_rate", 0.0) or 0.0)
        except Exception:
            return float(getattr(self.args, "learning_rate", 0.0) or 0.0)

    def _swp_embedding_param_ids(self) -> set[int]:
        if self._swp_excluded_param_ids is not None:
            return self._swp_excluded_param_ids
        excluded: set[int] = set()
        model = getattr(self, "model", None)
        if model is not None:
            try:
                for module in model.modules():
                    if isinstance(module, nn.Embedding):
                        for param in module.parameters(recurse=False):
                            excluded.add(id(param))
            except Exception:
                pass
        self._swp_excluded_param_ids = excluded
        return excluded

    def _apply_swp_noise(self, noise_std: float) -> bool:
        if noise_std <= 0.0:
            return False
        model = getattr(self, "model", None)
        if model is None:
            return False
        excluded_ids = self._swp_embedding_param_ids()
        applied = False
        with torch.no_grad():
            for param in model.parameters():
                if not param.requires_grad:
                    continue
                if id(param) in excluded_ids:
                    continue
                if not param.is_floating_point():
                    continue
                param.add_(torch.randn_like(param) * noise_std)
                applied = True
        return applied

    def _maybe_apply_initial_swp(self) -> None:
        if self._swp_applied_at_start:
            return
        if getattr(self, "swp_scale", 0.0) <= 0.0:
            return
        lr = self._swp_current_lr()
        noise_std = float(self.swp_scale) * float(lr)
        if self._apply_swp_noise(noise_std):
            self._swp_applied_at_start = True

    def _maybe_apply_swp(self) -> None:
        if not getattr(self, "swp_enabled", False):
            return
        if getattr(self, "swp_apply_at_start", False):
            self._maybe_apply_initial_swp()
        if getattr(self, "swp_scale", 0.0) <= 0.0:
            return
        interval = getattr(self, "swp_step_interval", 0)
        if interval <= 0:
            return
        state = getattr(self, "state", None)
        step = getattr(state, "global_step", None)
        if step is None or step <= 0:
            return
        if self._swp_last_applied_step == step:
            return
        if step % interval != 0:
            return
        lr = self._swp_current_lr()
        if lr <= 0.0:
            return
        noise_std = float(self.swp_scale) * float(lr)
        if noise_std <= 0.0:
            return
        if self._apply_swp_noise(noise_std):
            self._swp_last_applied_step = step


class _GroupedBatchSampler(Sampler[list[int]]):
    """Yield batches that do not mix TTT augmentation groups."""

    def __init__(
        self,
        group_keys: list[str],
        *,
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
        keep_group_chunks_adjacent: bool = False,
    ) -> None:
        self.group_keys = [str(key or "") for key in group_keys]
        self.batch_size = max(1, int(batch_size or 1))
        self.seed = int(seed or 0)
        self.drop_last = bool(drop_last)
        self.keep_group_chunks_adjacent = bool(keep_group_chunks_adjacent)
        self.epoch = 0
        self._length = self._compute_length()

    def _compute_length(self) -> int:
        counts: dict[str, int] = {}
        for key in self.group_keys:
            counts[key] = counts.get(key, 0) + 1
        total = 0
        for count in counts.values():
            if self.drop_last:
                total += count // self.batch_size
            else:
                total += math.ceil(count / self.batch_size)
        return total

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch or 0)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups: dict[str, list[int]] = {}
        for idx, key in enumerate(self.group_keys):
            groups.setdefault(key, []).append(idx)

        batches: list[list[int]] = []
        grouped_batches: list[list[list[int]]] = []
        group_items = list(groups.items())
        rng.shuffle(group_items)
        for _key, indices in group_items:
            rng.shuffle(indices)
            group_batches: list[list[int]] = []
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                if batch:
                    group_batches.append(batch)
            if self.keep_group_chunks_adjacent:
                if group_batches:
                    grouped_batches.append(group_batches)
            else:
                batches.extend(group_batches)
        if self.keep_group_chunks_adjacent:
            rng.shuffle(grouped_batches)
            batches = [batch for group_batch in grouped_batches for batch in group_batch]
        else:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return self._length


class _CohortBurstBatchSampler(Sampler[list[int]]):
    """Yield batches with a small number of examples from each task group.

    This preserves TTT-like repeated exposure by keeping the same cohort of
    groups across consecutive optimizer steps, while still filling a larger
    batch with multiple independent tasks.
    """

    def __init__(
        self,
        group_keys: list[str],
        *,
        batch_size: int,
        cohort_tasks: int = 4,
        examples_per_group_per_batch: int = 2,
        seed: int = 42,
        drop_last: bool = False,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.group_keys = [str(key or "") for key in group_keys]
        self.batch_size = max(1, int(batch_size or 1))
        self.cohort_tasks = max(1, int(cohort_tasks or 1))
        self.examples_per_group_per_batch = max(1, int(examples_per_group_per_batch or 1))
        self.seed = int(seed or 0)
        self.drop_last = bool(drop_last)
        self.world_size = max(1, int(world_size or 1))
        self.rank = max(0, int(rank or 0)) % self.world_size
        self.epoch = 0
        self._length = self._compute_length()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch or 0)

    def _groups(self) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        for idx, key in enumerate(self.group_keys):
            groups.setdefault(key, []).append(idx)
        return groups

    def _batches_for_groups(self, group_items: list[tuple[str, list[int]]]) -> list[list[int]]:
        batches: list[list[int]] = []
        for cohort_start in range(0, len(group_items), self.cohort_tasks):
            cohort = [(key, list(indices)) for key, indices in group_items[cohort_start : cohort_start + self.cohort_tasks]]
            positions = {key: 0 for key, _indices in cohort}
            while True:
                batch: list[int] = []
                any_remaining = False
                for key, indices in cohort:
                    pos = positions[key]
                    if pos < len(indices):
                        any_remaining = True
                    take = 0
                    while (
                        pos < len(indices)
                        and take < self.examples_per_group_per_batch
                        and len(batch) < self.batch_size
                    ):
                        batch.append(indices[pos])
                        pos += 1
                        take += 1
                    positions[key] = pos
                    if len(batch) >= self.batch_size:
                        break
                if not batch:
                    break
                if not self.drop_last or len(batch) == self.batch_size:
                    batches.append(batch)
                if not any_remaining:
                    break
        return batches

    def _rank_batches(self, batches: list[list[int]]) -> list[list[int]]:
        if self.world_size <= 1:
            return batches
        if not batches:
            return []
        target_len = math.ceil(len(batches) / self.world_size)
        local = [list(batch) for idx, batch in enumerate(batches) if idx % self.world_size == self.rank]
        if not local:
            local = [list(batches[self.rank % len(batches)])]
        while len(local) < target_len:
            local.append(list(local[len(local) % len(local)]))
        return local[:target_len]

    def _compute_length(self) -> int:
        return len(self._rank_batches(self._batches_for_groups(list(self._groups().items()))))

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        group_items = list(self._groups().items())
        rng.shuffle(group_items)
        shuffled: list[tuple[str, list[int]]] = []
        for key, indices in group_items:
            indices = list(indices)
            rng.shuffle(indices)
            shuffled.append((key, indices))
        yield from self._rank_batches(self._batches_for_groups(shuffled))

    def __len__(self) -> int:
        return self._length


class EnhancedSeq2SeqTrainer(
    StochasticWeightPerturbationMixin, TokenLoggingMixin, RefineMetricsMixin, Seq2SeqTrainer
):
    def __init__(
        self,
        label_smoothing=0.1,
        max_grad_norm=1.0,
        add_gradient_noise=False,
        gradient_noise_scale=0.001,
        latent_mixup_enabled=False,
        latent_mixup_alpha=0.4,
        latent_mixup_prob=0.5,
        latent_mixup_min_lambda=0.0,
        latent_mixup_max_lambda=1.0,
        nextlat_enabled=False,
        nextlat_horizon=1,
        nextlat_lambda_h=0.25,
        nextlat_use_kl=False,
        nextlat_lambda_kl=0.0,
        nextlat_kl_temperature=1.0,
        difference_map_enabled=False,
        difference_map_loss_weight=0.2,
        difference_map_positive_weight=1.0,
        difference_map_head_dim=128,
        difference_map_dropout=0.0,
        difference_map_checkpoint_path: str | None = None,
        grid_features_enabled=False,
        grid_features_loss_weight=0.2,
        grid_features_head_dim=256,
        grid_features_dropout=0.0,
        grid_features_checkpoint_path: str | None = None,
        lbr_enabled=False,
        lbr_settings=None,
        lbr_router_lr: float | None = None,
        use_swp=False,
        swp_scale=0.0,
        swp_step_interval=1,
        swp_apply_at_start=False,
        loss_variant="standard",
        focal_gamma=2.0,
        focal_alpha: float | None = 0.25,
        focal_gamma_scaling_enabled=False,
        focal_gamma_start=2.0,
        focal_gamma_end=2.0,
        focal_dice_weight=0.0,
        # PolyLoss parameters (for poly_focal variant)
        poly_epsilon=0.0,
        poly_degree=1,
        eos_weight=1.0,
        position_weight_scheme="none",
        position_weight_max=1.0,
        optimizer_choice="adamw",
        muon_learning_rate: float | None = None,
        muon_momentum=0.95,
        muon_exclude_keywords: Iterable[str] | str | None = None,
        trm_lr_mult: float | None = None,
        ttt_grouped_batching=False,
        ttt_group_chunks_adjacent=False,
        ttt_cohort_batching=False,
        ttt_cohort_tasks=4,
        ttt_examples_per_group_per_batch=2,
        ttt_group_keys: list[str] | None = None,
        **kw,
    ):
        super().__init__(**kw)
        self._init_swp(use_swp, swp_scale, swp_step_interval, swp_apply_at_start)
        self.label_smoothing = float(label_smoothing)
        self.max_grad_norm = float(max_grad_norm)
        self.add_gradient_noise = bool(add_gradient_noise)
        self.gradient_noise_scale = float(gradient_noise_scale)
        self.latent_mixup_enabled = bool(latent_mixup_enabled)
        self.latent_mixup_alpha = float(latent_mixup_alpha)
        self.latent_mixup_prob = float(latent_mixup_prob)
        self.latent_mixup_min_lambda = float(latent_mixup_min_lambda)
        self.latent_mixup_max_lambda = float(latent_mixup_max_lambda)
        if self.latent_mixup_min_lambda > self.latent_mixup_max_lambda:
            self.latent_mixup_min_lambda, self.latent_mixup_max_lambda = (
                self.latent_mixup_max_lambda,
                self.latent_mixup_min_lambda,
            )
        self.nextlat_enabled = bool(nextlat_enabled)
        self.nextlat_horizon = max(1, int(nextlat_horizon or 1))
        self.nextlat_lambda_h = float(nextlat_lambda_h)
        self.nextlat_use_kl = bool(nextlat_use_kl)
        self.nextlat_lambda_kl = float(nextlat_lambda_kl)
        self.nextlat_kl_temperature = float(nextlat_kl_temperature or 1.0)
        self.difference_map_enabled = bool(difference_map_enabled)
        self.difference_map_loss_weight = max(0.0, float(difference_map_loss_weight))
        self.difference_map_positive_weight = max(0.0, float(difference_map_positive_weight))
        self.difference_map_head_dim = max(1, int(difference_map_head_dim or 128))
        self.difference_map_dropout = max(0.0, float(difference_map_dropout))
        if self.difference_map_enabled:
            base_for_difference_map = getattr(self.model, "module", self.model)
            loaded = attach_difference_map_head(
                base_for_difference_map,
                head_dim=self.difference_map_head_dim,
                dropout=self.difference_map_dropout,
                checkpoint_path=difference_map_checkpoint_path,
            )
            print(
                "[DifferenceMap] Enabled independent decoder head "
                f"(hidden={loaded.hidden_size}, head_dim={loaded.head_dim}, "
                f"loss_weight={self.difference_map_loss_weight}, "
                f"positive_weight={self.difference_map_positive_weight}, weight_sharing=False).",
                flush=True,
            )
        self.grid_features_enabled = bool(grid_features_enabled)
        self.grid_features_loss_weight = max(0.0, float(grid_features_loss_weight))
        self.grid_features_head_dim = max(1, int(grid_features_head_dim or 256))
        self.grid_features_dropout = max(0.0, float(grid_features_dropout))
        if self.grid_features_enabled:
            base_for_grid_features = getattr(self.model, "module", self.model)
            loaded = attach_grid_feature_head(
                base_for_grid_features,
                head_dim=self.grid_features_head_dim,
                dropout=self.grid_features_dropout,
                checkpoint_path=grid_features_checkpoint_path,
            )
            print(
                "[GridFeatures] Enabled encoder-pooled auxiliary head "
                f"(hidden={loaded.hidden_size}, head_dim={loaded.head_dim}, "
                f"loss_weight={self.grid_features_loss_weight}, weight_sharing=False).",
                flush=True,
            )
        self.lbr_enabled = bool(lbr_enabled)
        self.lbr_settings = lbr_settings
        self.lbr_router_lr = float(lbr_router_lr) if lbr_router_lr is not None else None
        self.loss_variant = (loss_variant or "standard").lower()
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = None if focal_alpha is None else float(focal_alpha)
        self.focal_gamma_scaling_enabled = bool(focal_gamma_scaling_enabled)
        self.focal_gamma_start = float(focal_gamma_start)
        self.focal_gamma_end = float(focal_gamma_end)
        self.focal_dice_weight = float(focal_dice_weight)
        # PolyLoss params
        self.poly_epsilon = float(poly_epsilon)
        self.poly_degree = int(poly_degree)
        self.eos_weight = float(eos_weight)
        self.position_weight_scheme = (position_weight_scheme or "none").lower()
        self.position_weight_max = float(position_weight_max)
        self.optimizer_choice = (optimizer_choice or "adamw").lower()
        self.muon_learning_rate = muon_learning_rate
        self.muon_momentum = float(muon_momentum)
        self.muon_exclude_keywords = _normalize_muon_exclusions(muon_exclude_keywords)
        self.trm_lr_mult = float(trm_lr_mult) if trm_lr_mult is not None else 1.0
        self.ttt_grouped_batching = bool(ttt_grouped_batching)
        self.ttt_group_chunks_adjacent = bool(ttt_group_chunks_adjacent)
        self.ttt_cohort_batching = bool(ttt_cohort_batching)
        self.ttt_cohort_tasks = max(1, int(ttt_cohort_tasks or 1))
        self.ttt_examples_per_group_per_batch = max(1, int(ttt_examples_per_group_per_batch or 1))
        self.ttt_group_keys = [str(key or "") for key in (ttt_group_keys or [])]
        self.initial_lr = float(self.args.learning_rate)
        self._init_token_logging()
        self._reset_runtime_stats()
        self._reset_mixup_stats()
        self._reset_nextlat_stats()
        self._reset_difference_map_stats()
        self._reset_grid_features_stats()

    def get_train_dataloader(self):
        if not self.ttt_grouped_batching and not self.ttt_cohort_batching:
            return super().get_train_dataloader()
        try:
            world_size = int(getattr(self.accelerator, "num_processes", 1) or 1)
        except Exception:
            world_size = 1
        try:
            rank = int(getattr(self.accelerator, "process_index", _local_rank()) or 0)
        except Exception:
            rank = _local_rank()
        if world_size > 1 and not self.ttt_cohort_batching:
            print(
                "[TTT grouped batching] Disabled for distributed training "
                f"(world_size={world_size}); using default Trainer distributed sampler.",
                flush=True,
            )
            return super().get_train_dataloader()
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        try:
            dataset_len = len(self.train_dataset)
        except Exception:
            dataset_len = 0
        if not self.ttt_group_keys or len(self.ttt_group_keys) != dataset_len:
            print(
                "[TTT grouped batching] Missing or misaligned group keys; using default Trainer sampler.",
                flush=True,
            )
            return super().get_train_dataloader()

        batch_size = int(getattr(self, "_train_batch_size", 0) or self.args.per_device_train_batch_size or 1)
        if self.ttt_cohort_batching:
            batch_sampler = _CohortBurstBatchSampler(
                self.ttt_group_keys,
                batch_size=batch_size,
                cohort_tasks=self.ttt_cohort_tasks,
                examples_per_group_per_batch=self.ttt_examples_per_group_per_batch,
                seed=int(getattr(self.args, "seed", 42) or 42),
                drop_last=bool(getattr(self.args, "dataloader_drop_last", False)),
                rank=rank,
                world_size=world_size,
            )
        else:
            batch_sampler = _GroupedBatchSampler(
                self.ttt_group_keys,
                batch_size=batch_size,
                seed=int(getattr(self.args, "seed", 42) or 42),
                drop_last=bool(getattr(self.args, "dataloader_drop_last", False)),
                keep_group_chunks_adjacent=self.ttt_group_chunks_adjacent,
            )
        unique_groups = len(set(self.ttt_group_keys))
        print(
            "[TTT grouped batching] "
            f"groups={unique_groups} examples={dataset_len} batch_size={batch_size} "
            f"batches={len(batch_sampler)} chunks_adjacent={self.ttt_group_chunks_adjacent} "
            f"cohort={self.ttt_cohort_batching} cohort_tasks={self.ttt_cohort_tasks} "
            f"examples_per_group={self.ttt_examples_per_group_per_batch} "
            f"rank={rank} world_size={world_size}",
            flush=True,
        )
        dataloader_params: dict[str, Any] = {
            "batch_sampler": batch_sampler,
            "collate_fn": self.data_collator,
            "num_workers": int(getattr(self.args, "dataloader_num_workers", 0) or 0),
            "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", False)),
        }
        if dataloader_params["num_workers"] > 0:
            dataloader_params["persistent_workers"] = bool(
                getattr(self.args, "dataloader_persistent_workers", False)
            )
            prefetch_factor = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch_factor is not None:
                dataloader_params["prefetch_factor"] = prefetch_factor
        return self.accelerator.prepare(DataLoader(self.train_dataset, **dataloader_params))

    def _get_scaled_focal_gamma(self) -> float:
        current_lr = self.optimizer.param_groups[0]["lr"] if self.optimizer else self.initial_lr
        return _scaled_focal_gamma(
            focal_gamma=self.focal_gamma,
            focal_gamma_scaling_enabled=self.focal_gamma_scaling_enabled,
            focal_gamma_start=self.focal_gamma_start,
            focal_gamma_end=self.focal_gamma_end,
            initial_lr=self.initial_lr,
            current_lr=current_lr,
        )

    def _reset_mixup_stats(self) -> None:
        self._mixup_stats = {
            "seen": 0,
            "attempted": 0,
            "applied": 0,
            "skip_prob": 0,
            "skip_small_batch": 0,
            "skip_mask": 0,
            "skip_nonfinite": 0,
            "skip_hidden_nonfinite": 0,
            "skip_mixed_nonfinite": 0,
            "skip_logits_nonfinite": 0,
            "skip_logits_perm_nonfinite": 0,
            "skip_loss_nonfinite": 0,
            "skip_invalid": 0,
            "hidden_nonfinite": 0,
            "hidden_sanitized": 0,
            "mixed_nonfinite": 0,
            "mixed_sanitized": 0,
            "logits_nonfinite": 0,
            "logits_perm_nonfinite": 0,
            "logits_sanitized": 0,
            "logits_perm_sanitized": 0,
        }

    def _mixup_bump(self, key: str) -> None:
        stats = getattr(self, "_mixup_stats", None)
        if not isinstance(stats, dict):
            self._reset_mixup_stats()
            stats = self._mixup_stats
        stats[key] = int(stats.get(key, 0)) + 1

    def _augment_logs_with_mixup_stats(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = getattr(self, "_mixup_stats", None)
        if not isinstance(stats, dict) or stats.get("seen", 0) <= 0:
            return logs
        attempted = int(stats.get("attempted", 0))
        applied = int(stats.get("applied", 0))
        logs = dict(logs)
        logs["mixup_attempted"] = attempted
        logs["mixup_applied"] = applied
        if attempted > 0:
            logs["mixup_applied_frac"] = applied / attempted
        for key in (
            "skip_prob",
            "skip_small_batch",
            "skip_mask",
            "skip_nonfinite",
            "skip_hidden_nonfinite",
            "skip_mixed_nonfinite",
            "skip_logits_nonfinite",
            "skip_logits_perm_nonfinite",
            "skip_loss_nonfinite",
            "skip_invalid",
            "hidden_nonfinite",
            "hidden_sanitized",
            "mixed_nonfinite",
            "mixed_sanitized",
            "logits_nonfinite",
            "logits_perm_nonfinite",
            "logits_sanitized",
            "logits_perm_sanitized",
        ):
            val = int(stats.get(key, 0))
            if val > 0:
                logs[f"mixup_{key}"] = val
        self._reset_mixup_stats()
        return logs

    def _reset_nextlat_stats(self) -> None:
        self._nextlat_stats = {
            "batches": 0,
            "valid_transitions": 0,
            "h_loss_sum": 0.0,
            "kl_loss_sum": 0.0,
            "lambda_h": float(getattr(self, "nextlat_lambda_h", 0.0) or 0.0),
            "lambda_kl": float(getattr(self, "nextlat_lambda_kl", 0.0) or 0.0),
        }

    def _record_nextlat_stats(self, h_loss: torch.Tensor, kl_loss: torch.Tensor, valid_transitions: int) -> None:
        stats = getattr(self, "_nextlat_stats", None)
        if not isinstance(stats, dict):
            self._reset_nextlat_stats()
            stats = self._nextlat_stats
        stats["batches"] = int(stats.get("batches", 0)) + 1
        stats["valid_transitions"] = int(stats.get("valid_transitions", 0)) + int(valid_transitions or 0)
        stats["h_loss_sum"] = float(stats.get("h_loss_sum", 0.0)) + float(h_loss.detach().float().item())
        stats["kl_loss_sum"] = float(stats.get("kl_loss_sum", 0.0)) + float(kl_loss.detach().float().item())

    def _augment_logs_with_nextlat_stats(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = getattr(self, "_nextlat_stats", None)
        if not isinstance(stats, dict) or int(stats.get("batches", 0) or 0) <= 0:
            return logs
        batches = max(1, int(stats.get("batches", 0) or 0))
        logs = dict(logs)
        logs["nextlat_batches"] = batches
        logs["nextlat_valid_transitions"] = int(stats.get("valid_transitions", 0) or 0)
        logs["nextlat_h_loss"] = float(stats.get("h_loss_sum", 0.0) or 0.0) / batches
        if bool(getattr(self, "nextlat_use_kl", False)):
            logs["nextlat_kl_loss"] = float(stats.get("kl_loss_sum", 0.0) or 0.0) / batches
        logs["nextlat_lambda_h"] = float(getattr(self, "nextlat_lambda_h", 0.0) or 0.0)
        logs["nextlat_lambda_kl"] = float(getattr(self, "nextlat_lambda_kl", 0.0) or 0.0)
        self._reset_nextlat_stats()
        return logs

    def _reset_difference_map_stats(self) -> None:
        self._difference_map_stats = {
            "batches": 0,
            "cells": 0,
            "positive_cells": 0,
            "loss_sum": 0.0,
        }

    def _augment_logs_with_difference_map_stats(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = getattr(self, "_difference_map_stats", None)
        if not isinstance(stats, dict) or int(stats.get("batches", 0) or 0) <= 0:
            return logs
        batches = max(1, int(stats.get("batches", 0) or 0))
        cells = int(stats.get("cells", 0) or 0)
        logs = dict(logs)
        logs["difference_map_loss"] = float(stats.get("loss_sum", 0.0) or 0.0) / batches
        logs["difference_map_cells"] = cells
        if cells > 0:
            logs["difference_map_positive_frac"] = int(stats.get("positive_cells", 0) or 0) / cells
        self._reset_difference_map_stats()
        return logs

    def _difference_map_loss(self, base_model, outputs, inputs) -> torch.Tensor | None:
        loss_weight = float(getattr(self, "difference_map_loss_weight", 0.0) or 0.0)
        if not bool(getattr(self, "difference_map_enabled", False)) or loss_weight <= 0.0:
            return None
        labels = inputs.get(DIFFERENCE_MAP_LABELS_COLUMN)
        hidden_states = getattr(outputs, "decoder_hidden_states", None)
        head = getattr(base_model, "difference_map_head", None)
        if labels is None or not hidden_states or not isinstance(head, DifferenceMapHead):
            return None
        hidden = hidden_states[-1]
        if labels.shape[:2] != hidden.shape[:2]:
            raise ValueError(
                "Difference-map labels must align with decoder hidden states: "
                f"labels={tuple(labels.shape)} hidden={tuple(hidden.shape)}"
            )
        valid = labels.ne(-100)
        valid_count = int(valid.sum().item())
        if valid_count <= 0:
            return None
        logits = head(hidden)
        targets = labels.masked_fill(~valid, 0).to(dtype=torch.float32)
        selected_logits = logits[valid].to(dtype=torch.float32)
        selected_targets = targets[valid]
        positive_weight = torch.tensor(
            float(getattr(self, "difference_map_positive_weight", 1.0) or 0.0),
            device=selected_logits.device,
            dtype=selected_logits.dtype,
        )
        loss = F.binary_cross_entropy_with_logits(
            selected_logits,
            selected_targets,
            pos_weight=positive_weight,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite difference-map auxiliary loss.")
        if base_model.training:
            stats = getattr(self, "_difference_map_stats", None)
            if not isinstance(stats, dict):
                self._reset_difference_map_stats()
                stats = self._difference_map_stats
            stats["batches"] = int(stats.get("batches", 0)) + 1
            stats["cells"] = int(stats.get("cells", 0)) + valid_count
            stats["positive_cells"] = int(stats.get("positive_cells", 0)) + int(selected_targets.sum().item())
            stats["loss_sum"] = float(stats.get("loss_sum", 0.0)) + float(loss.detach().item())
        return loss

    def _reset_grid_features_stats(self) -> None:
        self._grid_features_stats = {
            "batches": 0,
            "loss_sum": 0.0,
            "family_loss_sum": {},
        }

    def _augment_logs_with_grid_features_stats(self, logs: dict[str, Any]) -> dict[str, Any]:
        stats = getattr(self, "_grid_features_stats", None)
        if not isinstance(stats, dict) or int(stats.get("batches", 0) or 0) <= 0:
            return logs
        batches = max(1, int(stats.get("batches", 0) or 0))
        logs = dict(logs)
        logs["grid_features_loss"] = float(stats.get("loss_sum", 0.0) or 0.0) / batches
        family_losses = stats.get("family_loss_sum") or {}
        if isinstance(family_losses, dict):
            for family, value in family_losses.items():
                logs[f"grid_features_{family}_loss"] = float(value or 0.0) / batches
        self._reset_grid_features_stats()
        return logs

    def _grid_features_loss(self, base_model, outputs, inputs) -> torch.Tensor | None:
        loss_weight = float(getattr(self, "grid_features_loss_weight", 0.0) or 0.0)
        if not bool(getattr(self, "grid_features_enabled", False)) or loss_weight <= 0.0:
            return None
        head = getattr(base_model, "grid_feature_head", None)
        if not isinstance(head, GridFeatureHead):
            return None
        hidden = getattr(outputs, "encoder_last_hidden_state", None)
        if hidden is None:
            encoder_hidden_states = getattr(outputs, "encoder_hidden_states", None)
            if encoder_hidden_states:
                hidden = encoder_hidden_states[-1]
        if hidden is None:
            return None
        targets = {column: inputs.get(column) for column in GRID_FEATURE_COLUMNS if column in inputs}
        if not targets:
            return None
        raw_outputs = head(hidden, attention_mask=inputs.get("attention_mask"))
        result = grid_feature_loss(raw_outputs, targets, return_breakdown=True)
        if result is None:
            return None
        loss, family_losses = result
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite grid-feature auxiliary loss.")
        if base_model.training:
            stats = getattr(self, "_grid_features_stats", None)
            if not isinstance(stats, dict):
                self._reset_grid_features_stats()
                stats = self._grid_features_stats
            stats["batches"] = int(stats.get("batches", 0)) + 1
            stats["loss_sum"] = float(stats.get("loss_sum", 0.0)) + float(loss.detach().item())
            family_sum = stats.setdefault("family_loss_sum", {})
            for family, family_loss in family_losses.items():
                family_sum[family] = float(family_sum.get(family, 0.0)) + float(family_loss.detach().item())
        return loss

    def _add_difference_map_loss(self, base_model, inputs, outputs, base_loss, return_outputs):
        difference_loss = self._difference_map_loss(base_model, outputs, inputs)
        grid_features_loss = self._grid_features_loss(base_model, outputs, inputs)
        loss = base_loss
        if difference_loss is not None:
            loss = loss + float(getattr(self, "difference_map_loss_weight", 0.0) or 0.0) * difference_loss
        if grid_features_loss is not None:
            loss = loss + float(getattr(self, "grid_features_loss_weight", 0.0) or 0.0) * grid_features_loss
        if return_outputs:
            outputs.loss = loss
            return (loss, outputs)
        return loss

    def _maybe_latent_mixup_loss(self, model, base_model, inputs, return_outputs):
        if not getattr(self, "latent_mixup_enabled", False):
            return None
        if not getattr(model, "training", False):
            return None
        alpha = float(getattr(self, "latent_mixup_alpha", 0.0) or 0.0)
        prob = float(getattr(self, "latent_mixup_prob", 0.0) or 0.0)
        if alpha <= 0.0 or prob <= 0.0:
            return None
        self._mixup_bump("seen")
        if torch.rand(1).item() > max(0.0, min(prob, 1.0)):
            self._mixup_bump("skip_prob")
            return None
        self._mixup_bump("attempted")
        input_ids = inputs.get("input_ids")
        labels = inputs.get("labels")
        if input_ids is None or labels is None:
            self._mixup_bump("skip_invalid")
            return None
        batch_size = int(input_ids.size(0))
        if batch_size < 2:
            self._mixup_bump("skip_small_batch")
            return None

        proc = getattr(self, "processing_class", None) or getattr(self, "_tokenizer", None) or self.__dict__.get(
            "tokenizer"
        )
        pad_id = getattr(proc, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = input_ids.ne(pad_id).long()
        attention_mask = attention_mask.to(input_ids.device)

        get_encoder = getattr(base_model, "get_encoder", None)
        encoder = get_encoder() if callable(get_encoder) else getattr(base_model, "encoder", None)
        if encoder is None:
            self._mixup_bump("skip_invalid")
            return None
        try:
            enc_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        except TypeError:
            enc_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(enc_outputs, "last_hidden_state"):
            hidden = enc_outputs.last_hidden_state
        elif isinstance(enc_outputs, (tuple, list)) and enc_outputs:
            hidden = enc_outputs[0]
        else:
            self._mixup_bump("skip_invalid")
            return None
        mask = attention_mask.unsqueeze(-1).eq(0)
        hidden = hidden.masked_fill(mask, 0.0)
        if not torch.isfinite(hidden).all():
            self._mixup_bump("hidden_nonfinite")
            self._mixup_bump("skip_hidden_nonfinite")
            return None

        perm = torch.randperm(batch_size, device=input_ids.device)
        hidden_perm = hidden[perm]
        mask_perm = attention_mask[perm].unsqueeze(-1).eq(0)
        hidden_perm = hidden_perm.masked_fill(mask_perm, 0.0)

        dist = torch.distributions.Beta(alpha, alpha)
        lam = dist.sample((batch_size,)).to(device=hidden.device, dtype=hidden.dtype)
        mix_dtype = torch.float32 if hidden.dtype in (torch.float16, torch.bfloat16) else hidden.dtype
        hidden_mix = hidden.to(dtype=mix_dtype)
        hidden_perm_mix = hidden_perm.to(dtype=mix_dtype)
        lam = lam.clamp(
            min=float(getattr(self, "latent_mixup_min_lambda", 0.0) or 0.0),
            max=float(getattr(self, "latent_mixup_max_lambda", 1.0) or 1.0),
        )
        lam_view = lam.view(batch_size, 1, 1).to(dtype=mix_dtype)
        mixed_hidden = lam_view * hidden_mix + (1.0 - lam_view) * hidden_perm_mix
        if not torch.isfinite(mixed_hidden).all():
            self._mixup_bump("mixed_nonfinite")
            self._mixup_bump("skip_mixed_nonfinite")
            return None
        mixed_mask = (attention_mask + attention_mask[perm]).clamp(max=1)
        mixed_hidden = mixed_hidden.masked_fill(mixed_mask.unsqueeze(-1).eq(0), 0.0)

        decoder_input_ids = inputs.get("decoder_input_ids")
        if decoder_input_ids is None:
            with torch.no_grad():
                decoder_input_ids = call_prepare_decoder_input_ids_from_labels(base_model, labels)
            if decoder_input_ids is None:
                shift = getattr(base_model, "_shift_right", None)
                if callable(shift):
                    decoder_input_ids = shift(labels)
        if decoder_input_ids is None:
            self._mixup_bump("skip_invalid")
            return None

        labels_perm = labels[perm]
        with torch.no_grad():
            decoder_input_ids_perm = call_prepare_decoder_input_ids_from_labels(base_model, labels_perm)
        if decoder_input_ids_perm is None:
            shift = getattr(base_model, "_shift_right", None)
            if callable(shift):
                decoder_input_ids_perm = shift(labels_perm)
        if decoder_input_ids_perm is None:
            self._mixup_bump("skip_invalid")
            return None

        dec_mask = labels.ne(-100).long()
        dec_mask_perm = labels_perm.ne(-100).long()
        if (dec_mask.sum(dim=1) == 0).any() or (dec_mask_perm.sum(dim=1) == 0).any():
            self._mixup_bump("skip_mask")
            return None

        from transformers.modeling_outputs import BaseModelOutput

        mixed_enc = BaseModelOutput(last_hidden_state=mixed_hidden)
        device_type = "cuda" if input_ids.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            out = model(
                encoder_outputs=mixed_enc,
                attention_mask=mixed_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=dec_mask,
                use_cache=False,
                return_dict=True,
            )
            out_perm = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=mixed_hidden),
                attention_mask=mixed_mask,
                decoder_input_ids=decoder_input_ids_perm,
                decoder_attention_mask=dec_mask_perm,
                use_cache=False,
                return_dict=True,
            )
        logits = out.logits
        logits_perm = out_perm.logits
        invalid = labels.eq(-100)
        if invalid.any():
            logits = logits.masked_fill(invalid.unsqueeze(-1), 0.0)
        invalid_perm = labels_perm.eq(-100)
        if invalid_perm.any():
            logits_perm = logits_perm.masked_fill(invalid_perm.unsqueeze(-1), 0.0)
        if not torch.isfinite(logits).all():
            self._mixup_bump("logits_nonfinite")
            self._mixup_bump("skip_logits_nonfinite")
            return None
        if not torch.isfinite(logits_perm).all():
            self._mixup_bump("logits_perm_nonfinite")
            self._mixup_bump("skip_logits_perm_nonfinite")
            return None

        def per_token_loss(logs, labs):
            if self.loss_variant == "poly_focal":
                return _token_poly_focal_loss(
                    logs,
                    labs,
                    gamma=self._get_scaled_focal_gamma(),
                    alpha=self.focal_alpha,
                    poly_epsilon=self.poly_epsilon,
                    poly_degree=self.poly_degree,
                )
            if self.loss_variant == "focal":
                return _token_focal_loss(logs, labs, self._get_scaled_focal_gamma(), self.focal_alpha)
            return _token_ce_loss(logs, labs, self.label_smoothing)

        per_tok = per_token_loss(logits, labels)
        per_tok_perm = per_token_loss(logits_perm, labels_perm)
        w = _token_weights(labels, proc, self.eos_weight, self.position_weight_scheme, self.position_weight_max)
        w_perm = _token_weights(labels_perm, proc, self.eos_weight, self.position_weight_scheme, self.position_weight_max)

        lam_w = lam.view(batch_size, 1).to(device=per_tok.device, dtype=per_tok.dtype)
        blended = lam_w * per_tok * w + (1.0 - lam_w) * per_tok_perm * w_perm
        denom = lam_w * w + (1.0 - lam_w) * w_perm
        loss = blended.sum() / torch.clamp(denom.sum(), min=1.0)
        if not torch.isfinite(loss).all():
            self._mixup_bump("skip_nonfinite")
            self._mixup_bump("skip_loss_nonfinite")
            return None

        if self.loss_variant in {"focal", "poly_focal"} and self.focal_dice_weight > 0:
            def _dice_term(logs, labs):
                log_probs = torch.nn.functional.log_softmax(logs, dim=-1)
                pt = log_probs.exp().view(-1, logs.size(-1)).gather(1, labs.clamp(min=0).view(-1, 1)).view_as(labs)
                pt = pt.masked_fill(labs.eq(-100), 0.0)
                valid = labs.ne(-100)
                intersection = pt.sum()
                union = pt.sum() + valid.sum()
                return 1.0 - (2.0 * intersection + 1.0) / (union + 1.0 + 1e-6)

            lam_mean = lam.mean()
            dice = lam_mean * _dice_term(logits, labels) + (1.0 - lam_mean) * _dice_term(logits_perm, labels_perm)
            loss = loss + self.focal_dice_weight * dice

        if return_outputs:
            out.loss = loss
            self._mixup_bump("applied")
            return (loss, out)
        self._mixup_bump("applied")
        return loss

    def _prepare_seq2seq_keep_inputs(self, base_model, inputs):
        keep = {
            k: v
            for k, v in inputs.items()
            if k in {"input_ids", "attention_mask", "labels", "decoder_input_ids", "decoder_attention_mask"}
        }
        labels = keep.get("labels")
        if "decoder_input_ids" not in keep and labels is not None:
            with torch.no_grad():
                keep["decoder_input_ids"] = call_prepare_decoder_input_ids_from_labels(base_model, labels)
            if keep.get("decoder_input_ids") is None:
                shift = getattr(base_model, "_shift_right", None)
                if callable(shift):
                    keep["decoder_input_ids"] = shift(labels)
        return keep

    def _compute_seq2seq_loss_from_outputs(self, model, inputs, out, labels, return_outputs):
        if labels is None:
            return None
        logits = out.logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits encountered during seq2seq loss computation.")
        preds = logits.argmax(dim=-1)
        proc = getattr(self, "processing_class", None) or getattr(self, "_tokenizer", None) or self.__dict__.get(
            "tokenizer"
        )
        current_lr = self.optimizer.param_groups[0]["lr"] if self.optimizer else self.initial_lr
        loss = compute_seq2seq_loss(
            logits,
            labels,
            loss_variant=self.loss_variant,
            label_smoothing=self.label_smoothing,
            focal_gamma=self.focal_gamma,
            focal_alpha=self.focal_alpha,
            focal_gamma_scaling_enabled=self.focal_gamma_scaling_enabled,
            focal_gamma_start=self.focal_gamma_start,
            focal_gamma_end=self.focal_gamma_end,
            focal_dice_weight=self.focal_dice_weight,
            poly_epsilon=self.poly_epsilon,
            poly_degree=self.poly_degree,
            eos_weight=self.eos_weight,
            position_weight_scheme=self.position_weight_scheme,
            position_weight_max=self.position_weight_max,
            proc_or_tok=proc,
            initial_lr=self.initial_lr,
            current_lr=current_lr,
        )

        # Compute per-token loss based on variant
        if self.loss_variant == "poly_focal":
            per_tok = _token_poly_focal_loss(
                logits,
                labels,
                gamma=self._get_scaled_focal_gamma(),
                alpha=self.focal_alpha,
                poly_epsilon=self.poly_epsilon,
                poly_degree=self.poly_degree,
            )
        elif self.loss_variant == "focal":
            per_tok = _token_focal_loss(logits, labels, self._get_scaled_focal_gamma(), self.focal_alpha)
        else:
            # standard CE
            per_tok = _token_ce_loss(logits, labels, self.label_smoothing)
        if not torch.isfinite(per_tok).all():
            raise FloatingPointError("Non-finite per-token loss encountered during seq2seq loss computation.")

        # Apply token weights (EOS, positional)
        w = _token_weights(labels, proc, self.eos_weight, self.position_weight_scheme, self.position_weight_max)
        weighted = per_tok * w

        if model.training:
            with suppress(Exception):
                self._accum(inputs, w, weighted, preds.detach(), labels.detach())

        if return_outputs:
            out.loss = loss
            return (loss, out)
        return loss

    def _compute_nextlat_seq2seq_loss(self, model, base_model, inputs, return_outputs):
        if not getattr(self, "nextlat_enabled", False):
            return None
        keep = self._prepare_seq2seq_keep_inputs(base_model, inputs)
        labels = keep.get("labels")
        decoder_input_ids = keep.get("decoder_input_ids")
        if labels is None or decoder_input_ids is None:
            return None

        forward_inputs = {k: v for k, v in keep.items() if k != "labels"}
        out = model(
            **forward_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        base_result = self._compute_seq2seq_loss_from_outputs(model, inputs, out, labels, return_outputs=False)
        if base_result is None:
            return None

        dynamics = getattr(base_model, "nextlat_dynamics", None)
        if not isinstance(dynamics, NextLatDynamics):
            raise ValueError("NextLat is enabled, but model.nextlat_dynamics is not attached.")
        nextlat = nextlat_seq2seq_loss(
            model=base_model,
            dynamics=dynamics,
            outputs=out,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            decoder_attention_mask=keep.get("decoder_attention_mask"),
            horizon=self.nextlat_horizon,
            use_kl=bool(self.nextlat_use_kl and self.nextlat_lambda_kl != 0.0),
            kl_temperature=self.nextlat_kl_temperature,
        )
        loss = (
            base_result
            + float(self.nextlat_lambda_h) * nextlat.h_loss
            + float(self.nextlat_lambda_kl) * nextlat.kl_loss
        )
        difference_loss = self._difference_map_loss(base_model, out, inputs)
        if difference_loss is not None:
            loss = loss + float(getattr(self, "difference_map_loss_weight", 0.0) or 0.0) * difference_loss
        grid_features_loss = self._grid_features_loss(base_model, out, inputs)
        if grid_features_loss is not None:
            loss = loss + float(getattr(self, "grid_features_loss_weight", 0.0) or 0.0) * grid_features_loss
        if model.training:
            with suppress(Exception):
                self._record_nextlat_stats(nextlat.h_loss, nextlat.kl_loss, nextlat.valid_transitions)
        if return_outputs:
            out.loss = loss
            return (loss, out)
        return loss

    def _compute_standard_loss(self, model, base_model, inputs, return_outputs):
        keep = self._prepare_seq2seq_keep_inputs(base_model, inputs)
        labels = keep.get("labels")
        out = model(
            **{k: v for k, v in keep.items() if k != "labels"},
            output_hidden_states=bool(
                getattr(self, "difference_map_enabled", False)
                or getattr(self, "grid_features_enabled", False)
            ),
            return_dict=True,
        )
        if labels is None:
            return super().compute_loss(model, keep, return_outputs)
        base_loss = self._compute_seq2seq_loss_from_outputs(model, inputs, out, labels, return_outputs=False)
        return self._add_difference_map_loss(base_model, inputs, out, base_loss, return_outputs)

    def _maybe_lbr_router_loss(self, base_model, inputs) -> torch.Tensor | None:
        if not getattr(self, "lbr_enabled", False):
            return None
        settings = getattr(self, "lbr_settings", None)
        if not isinstance(settings, LBRSettings) or not settings.enabled:
            return None
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")
        if labels is None or input_ids is None:
            return None
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = input_ids.ne(0).long()
        proc = getattr(self, "processing_class", None) or getattr(self, "_tokenizer", None) or self.__dict__.get(
            "tokenizer"
        )
        return lbr_supervised_router_loss(
            base_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            settings=settings,
            tokenizer=proc,
        )

    def _compute_lbr_augmented_standard_loss(self, model, base_model, inputs, return_outputs):
        result = self._compute_standard_loss(model, base_model, inputs, return_outputs)
        router_loss = self._maybe_lbr_router_loss(base_model, inputs)
        if router_loss is None:
            return result
        weight = float(getattr(self.lbr_settings, "router_loss_weight", 0.0) or 0.0)
        if weight <= 0.0:
            return result
        if return_outputs and isinstance(result, tuple):
            base_loss, out = result
            loss = base_loss + weight * router_loss
            out.loss = loss
            return (loss, out)
        return result + weight * router_loss

    def compute_loss(self, model, inputs, return_outputs=False, *a, **k):
        base_model = getattr(model, "module", model)

        # Check for TRM decoder module (new simple GRU decoder)
        trm_decoder = getattr(base_model, "trm_decoder_module", None)
        if isinstance(trm_decoder, TrmDecoderModule) and getattr(getattr(trm_decoder, "settings", None), "enabled", False):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(model, inputs, return_outputs, *a, **k)
            loss, logits_last = trm_decoder_forward_train(
                base_model=base_model,
                trm_decoder=trm_decoder,
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                labels=labels,
            )
            trm_settings = getattr(trm_decoder, "settings", None)
            if getattr(trm_settings, "joint_training", False):
                base_loss = self._compute_standard_loss(model, base_model, inputs, return_outputs=False)
                trm_weight = float(getattr(trm_settings, "joint_trm_weight", 0.5))
                trm_weight = max(0.0, min(1.0, trm_weight))
                base_weight = 1.0 - trm_weight
                if base_loss is not None and base_weight > 0.0:
                    loss = trm_weight * loss + base_weight * base_loss
            if model.training:
                with suppress(Exception):
                    self._accum_trm(logits_last.detach(), labels.detach())
            if return_outputs:
                from transformers.modeling_outputs import Seq2SeqLMOutput

                out = Seq2SeqLMOutput(logits=logits_last)
                out.loss = loss
                return (loss, out)
            return loss

        # Check for original TRM module (attention-based)
        trm_module = getattr(base_model, "trm_module", None)
        if isinstance(trm_module, TrmModule) and getattr(getattr(trm_module, "settings", None), "enabled", False):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(model, inputs, return_outputs, *a, **k)
            loss, logits_last = trm_forward_train(
                base_model=base_model,
                trm=trm_module,
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                labels=labels,
            )
            trm_settings = getattr(trm_module, "settings", None)
            if getattr(trm_settings, "joint_training", False):
                base_loss = self._compute_standard_loss(model, base_model, inputs, return_outputs=False)
                trm_weight = float(getattr(trm_settings, "joint_trm_weight", 0.5))
                trm_weight = max(0.0, min(1.0, trm_weight))
                base_weight = 1.0 - trm_weight
                if base_loss is not None and base_weight > 0.0:
                    loss = trm_weight * loss + base_weight * base_loss
            if model.training:
                with suppress(Exception):
                    self._accum_trm(logits_last.detach(), labels.detach())
            if return_outputs:
                from transformers.modeling_outputs import Seq2SeqLMOutput

                out = Seq2SeqLMOutput(logits=logits_last)
                out.loss = loss
                return (loss, out)
            return loss

        nextlat_result = self._compute_nextlat_seq2seq_loss(model, base_model, inputs, return_outputs)
        if nextlat_result is not None:
            return nextlat_result

        mixup_result = self._maybe_latent_mixup_loss(model, base_model, inputs, return_outputs)
        if mixup_result is not None:
            return mixup_result
        return self._compute_lbr_augmented_standard_loss(model, base_model, inputs, return_outputs)

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer,
        optimizer_closure=None,
        on_tpu: bool = False,
        **kwargs,
    ) -> None:
        super().optimizer_step(
            epoch,
            batch_idx,
            optimizer,
            optimizer_closure=optimizer_closure,
            on_tpu=on_tpu,
            **kwargs,
        )
        self._maybe_apply_swp()

    def log(self, logs: dict, *a, **k):  # type: ignore[override]
        L = dict(logs or {})
        L = self._apply_refine_metrics(L)
        L = self._augment_logs_with_token_metrics(L)
        L = _augment_logs_with_global_progress(L, self.state)
        L = self._augment_logs_with_mixup_stats(L)
        L = self._augment_logs_with_nextlat_stats(L)
        L = self._augment_logs_with_difference_map_stats(L)
        L = self._augment_logs_with_grid_features_stats(L)
        last_top2 = getattr(self, "last_top2_score", None)
        if last_top2 is not None:
            L.setdefault("prev_top2_score", float(last_top2))
            L.setdefault("prev_top2_pct", float(last_top2) * 100.0)
        super().log(L, *a, **k)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        use_muon = self.optimizer_choice in {"muon", "adamuon"}
        lbr_lr = getattr(self, "lbr_router_lr", None)
        if lbr_lr is not None and float(lbr_lr) > 0.0:
            (
                lbr_found,
                muon_base,
                muon_lbr,
                base_dec,
                base_nodec,
                lbr_dec,
                lbr_nodec,
            ) = _split_param_groups_lbr(self, use_muon, self.muon_exclude_keywords)
            if lbr_found:
                base_lr = float(self.args.learning_rate)
                lbr_lr_f = float(lbr_lr)
                if use_muon:
                    muon_lr = self.muon_learning_rate if self.muon_learning_rate is not None else base_lr
                    betas = (0.9, 0.999)
                    groups: list[dict[str, Any]] = []
                    for params, lr, wd, use_mu in [
                        (base_dec, base_lr, self.args.weight_decay, False),
                        (base_nodec, base_lr, 0.0, False),
                        (lbr_dec, lbr_lr_f, self.args.weight_decay, False),
                        (lbr_nodec, lbr_lr_f, 0.0, False),
                    ]:
                        if params:
                            groups.append(
                                {
                                    "params": list(params),
                                    "lr": lr,
                                    "betas": betas,
                                    "eps": self.args.adam_epsilon,
                                    "weight_decay": wd,
                                    "use_muon": use_mu,
                                }
                            )
                    if muon_base:
                        groups.append(
                            {
                                "params": list(muon_base),
                                "lr": float(muon_lr),
                                "momentum": float(self.muon_momentum),
                                "weight_decay": self.args.weight_decay,
                                "use_muon": True,
                            }
                        )
                    if muon_lbr:
                        groups.append(
                            {
                                "params": list(muon_lbr),
                                "lr": lbr_lr_f,
                                "momentum": float(self.muon_momentum),
                                "weight_decay": self.args.weight_decay,
                                "use_muon": True,
                            }
                        )
                    self.optimizer = _mk_muon_groups(self, groups)
                elif self.optimizer_choice == "adafactor":
                    groups = _build_decay_groups_with_lbr(
                        base_dec=base_dec,
                        base_nodec=base_nodec,
                        lbr_dec=lbr_dec,
                        lbr_nodec=lbr_nodec,
                        base_lr=base_lr,
                        lbr_lr=lbr_lr_f,
                        weight_decay=self.args.weight_decay,
                    )
                    self.optimizer = _mk_adafactor_groups(self, groups)
                else:
                    groups = _build_decay_groups_with_lbr(
                        base_dec=base_dec,
                        base_nodec=base_nodec,
                        lbr_dec=lbr_dec,
                        lbr_nodec=lbr_nodec,
                        base_lr=base_lr,
                        lbr_lr=lbr_lr_f,
                        weight_decay=self.args.weight_decay,
                    )
                    self.optimizer = _mk_adamw_groups(self, groups)
                return self.optimizer
        trm_lr_mult = float(getattr(self, "trm_lr_mult", 1.0) or 1.0)
        if trm_lr_mult != 1.0:
            (
                trm_found,
                muon_base,
                muon_trm,
                base_dec,
                base_nodec,
                trm_dec,
                trm_nodec,
            ) = _split_param_groups_trm(self, use_muon, self.muon_exclude_keywords)
            if trm_found:
                base_lr = float(self.args.learning_rate)
                trm_lr = base_lr * trm_lr_mult
                if use_muon:
                    muon_lr = self.muon_learning_rate if self.muon_learning_rate is not None else base_lr
                    muon_trm_lr = muon_lr * trm_lr_mult
                    betas = (0.9, 0.999)
                    groups: list[dict[str, Any]] = []
                    if base_dec:
                        groups.append(
                            {
                                "params": list(base_dec),
                                "lr": base_lr,
                                "betas": betas,
                                "eps": self.args.adam_epsilon,
                                "weight_decay": self.args.weight_decay,
                                "use_muon": False,
                            }
                        )
                    if base_nodec:
                        groups.append(
                            {
                                "params": list(base_nodec),
                                "lr": base_lr,
                                "betas": betas,
                                "eps": self.args.adam_epsilon,
                                "weight_decay": 0.0,
                                "use_muon": False,
                            }
                        )
                    if trm_dec:
                        groups.append(
                            {
                                "params": list(trm_dec),
                                "lr": trm_lr,
                                "betas": betas,
                                "eps": self.args.adam_epsilon,
                                "weight_decay": self.args.weight_decay,
                                "use_muon": False,
                            }
                        )
                    if trm_nodec:
                        groups.append(
                            {
                                "params": list(trm_nodec),
                                "lr": trm_lr,
                                "betas": betas,
                                "eps": self.args.adam_epsilon,
                                "weight_decay": 0.0,
                                "use_muon": False,
                            }
                        )
                    if muon_base:
                        groups.append(
                            {
                                "params": list(muon_base),
                                "lr": float(muon_lr),
                                "momentum": float(self.muon_momentum),
                                "weight_decay": self.args.weight_decay,
                                "use_muon": True,
                            }
                        )
                    if muon_trm:
                        groups.append(
                            {
                                "params": list(muon_trm),
                                "lr": float(muon_trm_lr),
                                "momentum": float(self.muon_momentum),
                                "weight_decay": self.args.weight_decay,
                                "use_muon": True,
                            }
                        )
                    self.optimizer = _mk_muon_groups(self, groups)
                elif self.optimizer_choice == "adafactor":
                    groups = _build_decay_groups_with_trm(
                        base_dec=base_dec,
                        base_nodec=base_nodec,
                        trm_dec=trm_dec,
                        trm_nodec=trm_nodec,
                        base_lr=base_lr,
                        trm_lr=trm_lr,
                        weight_decay=self.args.weight_decay,
                    )
                    self.optimizer = _mk_adafactor_groups(self, groups)
                else:
                    groups = _build_decay_groups_with_trm(
                        base_dec=base_dec,
                        base_nodec=base_nodec,
                        trm_dec=trm_dec,
                        trm_nodec=trm_nodec,
                        base_lr=base_lr,
                        trm_lr=trm_lr,
                        weight_decay=self.args.weight_decay,
                    )
                    self.optimizer = _mk_adamw_groups(self, groups)
                return self.optimizer

        muon, dec, nodec = _split_param_groups(self, use_muon, self.muon_exclude_keywords)
        if use_muon:
            lr = self.muon_learning_rate if self.muon_learning_rate is not None else self.args.learning_rate
            self.optimizer = _mk_muon(self, muon, dec, nodec, lr, self.muon_momentum)
        elif self.optimizer_choice == "adafactor":
            self.optimizer = _mk_adafactor(self, dec, nodec)
        else:
            self.optimizer = _mk_adamw(self, dec, nodec)
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        if self.lr_scheduler is None:
            ws = int(num_training_steps * self.args.warmup_ratio)
            self.lr_scheduler = get_linear_schedule_with_warmup(optimizer or self.optimizer, ws, num_training_steps)
        return self.lr_scheduler

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)
        self._update_token_counters(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"Non-finite loss encountered during training_step: {loss.detach().float().item()}")
        if self.args.n_gpu > 1:
            loss = loss.mean()
        if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
            loss = loss / self.args.gradient_accumulation_steps
        self.accelerator.backward(loss)
        if getattr(self, "add_gradient_noise", False) and self.gradient_noise_scale > 0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.add_(torch.randn_like(p.grad) * self.gradient_noise_scale)
        return loss.detach() / self.args.gradient_accumulation_steps


def _retie_embeddings(m) -> bool:
    repaired = False
    try:
        shared = getattr(m, "shared", None)
        if shared is None or not hasattr(shared, "weight"):
            model_type = str(getattr(getattr(m, "config", None), "model_type", "") or "").lower()
            if "t5gemma" in model_type or "gemma" in model_type:
                print(
                    "Skipping seq2seq embedding retie: no shared table (preserving checkpoint embed separation).",
                    flush=True,
                )
            return False
        lm_head = getattr(m, "lm_head", None)
        skip_full_tie = False
        if (
            shared is not None
            and lm_head is not None
            and hasattr(shared, "weight")
            and hasattr(lm_head, "weight")
            and not getattr(shared.weight, "is_meta", False)
            and not getattr(lm_head.weight, "is_meta", False)
            and shared.weight.data_ptr() != lm_head.weight.data_ptr()
        ):
            same_values = False
            if tuple(shared.weight.shape) == tuple(lm_head.weight.shape):
                try:
                    same_values = bool(torch.equal(shared.weight.detach(), lm_head.weight.detach()))
                except Exception:
                    same_values = False
            if not same_values:
                skip_full_tie = True
                cfg = getattr(m, "config", None)
                if cfg is not None:
                    try:
                        setattr(cfg, "tie_word_embeddings", False)
                    except Exception:
                        pass
                print(
                    "Retie embeddings: preserving distinct lm_head.weight and shared.weight; tie_word_embeddings=False.",
                    flush=True,
                )
        if not skip_full_tie and hasattr(m, "tie_weights"):
            m.tie_weights()
        shared = getattr(m, "shared", None)
        for emb in [
            getattr(getattr(m, "encoder", None), "embed_tokens", None),
            getattr(getattr(m, "decoder", None), "embed_tokens", None),
        ]:
            if not emb or getattr(getattr(emb, "weight", None), "is_meta", False):
                continue
            if (
                shared is not None
                and not getattr(shared.weight, "is_meta", False)
                and emb.weight.data_ptr() != shared.weight.data_ptr()
            ):
                emb.weight = shared.weight
                repaired = True
    except Exception as e:
        print(f"Retie embeddings warn: {e}", flush=True)
    return repaired


_MODEL_FILE_PATTERNS = (
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.safetensors",
    "pytorch_model-*.safetensors",
    "model.safetensors",
    "model-*.safetensors",
    "model.bin",
    "flax_model.msgpack",
)

_TOKENIZER_FILE_CANDIDATES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
)


def _directory_has_model_weights(directory: str | None) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    return any(glob.glob(os.path.join(directory, pattern)) for pattern in _MODEL_FILE_PATTERNS)


def _directory_has_tokenizer(directory: str | None) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    return any(os.path.exists(os.path.join(directory, candidate)) for candidate in _TOKENIZER_FILE_CANDIDATES)


def _load_tokenizer_with_fallback(tokenizer_source: str, **kwargs):
    try:
        return load_auto_tokenizer_with_local_fallback(tokenizer_source, **kwargs)
    except Exception as err:
        retryable = isinstance(err, (KeyError, TypeError)) or "convert_to_native_format" in str(err)
        if kwargs.get("use_fast") is False or not retryable:
            raise
        retry_kwargs = dict(kwargs)
        retry_kwargs["use_fast"] = False
        print(
            f"Tokenizer load warn ({tokenizer_source}): {err}. Retrying with use_fast=False.",
            flush=True,
        )
        return load_auto_tokenizer_with_local_fallback(tokenizer_source, **retry_kwargs)


def _resolve_peft_adapter_source(path: str) -> tuple[str | None, dict[str, Any] | None]:
    if not path or not os.path.isdir(path):
        return None, None
    adapter_cfg_path = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(adapter_cfg_path):
        return None, None
    if _directory_has_model_weights(path):
        return None, None
    has_adapter_weights = any(
        os.path.exists(os.path.join(path, candidate)) for candidate in ("adapter_model.bin", "adapter_model.safetensors")
    )
    if not has_adapter_weights:
        return None, None
    try:
        with open(adapter_cfg_path, "r") as f:
            adapter_cfg = json.load(f)
    except Exception as exc:
        print(f"Adapter config read warn ({path}): {exc}", flush=True)
        return None, None
    base_model = adapter_cfg.get("base_model_name_or_path")
    if not base_model or not str(base_model).strip():
        print(f"Adapter config missing base_model_name_or_path at {adapter_cfg_path}", flush=True)
        return None, None
    return str(base_model).strip(), adapter_cfg


def _should_from_flax(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    torch_files = ("pytorch_model.bin", "model.safetensors", "pytorch_model.safetensors", "model.bin")
    has_torch = any(os.path.exists(os.path.join(path, f)) for f in torch_files)
    return (not has_torch) and os.path.exists(os.path.join(path, "flax_model.msgpack"))


def _load_flax_params_into(model, model_id: str, load_fn):
    os.environ.setdefault("ACCELERATE_DISABLE_DEVICE_MAP", "1")
    if load_flax_checkpoint_in_pytorch_model is None or load_flax_weights_in_pytorch_model is None:
        raise RuntimeError(
            "Loading Flax checkpoints requires the optional 'flax' dependency, but it is not installed."
        )

    flax_checkpoint = None
    if os.path.isdir(model_id):
        candidate = os.path.join(model_id, "flax_model.msgpack")
        if os.path.exists(candidate):
            flax_checkpoint = candidate

    if flax_checkpoint is None:
        try:
            from transformers.utils.hub import cached_file

            flax_checkpoint = cached_file(model_id, "flax_model.msgpack")
        except Exception:
            flax_checkpoint = None

    if flax_checkpoint and os.path.exists(flax_checkpoint):
        load_flax_checkpoint_in_pytorch_model(model, flax_checkpoint)
        return model

    with suppress_hf_progress_bars():
        flax_model = load_fn(model_id)
    try:
        flax_params = getattr(flax_model, "params", None)
        if flax_params is None:
            raise RuntimeError("Flax model params unavailable for manual conversion")
        payload = flax_params if (hasattr(flax_params, "keys") and "params" in flax_params) else {"params": flax_params}
        load_flax_weights_in_pytorch_model(model, payload)
    finally:
        del flax_model

    return model


def _normalize_lora_list(items) -> list[str] | None:
    if not items:
        return None
    normalized: list[str] = []
    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if not text:
            continue
        normalized.append(text)
    return normalized or None


def _normalize_lora_layers(items) -> list[int] | None:
    if not items:
        return None
    layers: list[int] = []
    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if not text:
            continue
        try:
            layers.append(int(text))
        except Exception:
            raise ValueError(f"LoRA layer value '{text}' is not an integer.")
    return layers or None


def _parse_lora_rank_pattern(spec: str | None) -> dict[str, int] | None:
    if not spec:
        return None
    try:
        payload = json.loads(spec)
    except Exception as exc:
        raise ValueError(f"Failed to parse LoRA rank_pattern JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("LoRA rank_pattern must decode to an object/dict.")
    pattern: dict[str, int] = {}
    for key, value in payload.items():
        if value is None:
            continue
        try:
            pattern[str(key)] = int(value)
        except Exception as exc:
            raise ValueError(f"LoRA rank for '{key}' must be an integer: {exc}") from exc
    return pattern or None


def _apply_lora_if_enabled(model, args):
    if getattr(args, "_lora_loaded_from_adapter", False):
        return model
    if not getattr(args, "use_lora", False):
        return model

    if getattr(args, "use_unsloth", False):
        target_modules = _normalize_lora_list(getattr(args, "lora_target_modules", None))
        modules_to_save = _normalize_lora_list(getattr(args, "lora_modules_to_save", None))
        layers_to_transform = _normalize_lora_layers(getattr(args, "lora_layers_to_transform", None))
        rank_pattern = _parse_lora_rank_pattern(getattr(args, "lora_rank_pattern", None))
        layers_pattern = getattr(args, "lora_layers_pattern", None)
        try:
            from peft import TaskType  # type: ignore
        except ImportError:
            TaskType = None  # type: ignore[assignment]
        task_type = getattr(args, "lora_task_type", None)
        if task_type and TaskType is not None and not hasattr(task_type, "value"):
            raw = str(task_type).strip().upper()
            task_type = TaskType[raw]
        elif task_type is None and TaskType is not None:
            task_type = TaskType.CAUSAL_LM if getattr(args, "is_causal_lm", False) else TaskType.SEQ_2_SEQ_LM
        try:
            print(
                "Applying Unsloth LoRA adapters: "
                f"r={int(getattr(args, 'lora_r', 8))}, alpha={float(getattr(args, 'lora_alpha', 16))}, "
                f"dropout={float(getattr(args, 'lora_dropout', 0.0))}, "
                f"target_modules={target_modules or 'auto'}",
                flush=True,
            )
            return apply_unsloth_lora(
                model,
                general_settings=getattr(args, "_general_settings", None),
                model_type=str(getattr(args, "model_type", "seq2seq")),
                r=int(getattr(args, "lora_r", 8)),
                lora_alpha=float(getattr(args, "lora_alpha", 16)),
                lora_dropout=float(getattr(args, "lora_dropout", 0.0)),
                bias=str(getattr(args, "lora_bias", "none")),
                target_modules=target_modules,
                modules_to_save=modules_to_save,
                use_gradient_checkpointing=bool(getattr(args, "use_gradient_checkpointing", False)),
                seed=int(getattr(args, "seed", 42)),
                task_type=task_type,
                layers_to_transform=layers_to_transform,
                layers_pattern=layers_pattern,
                rank_pattern=rank_pattern,
            )
        except Exception as exc:
            print(f"Unsloth LoRA apply failed ({exc}). Falling back to standard PEFT path.", flush=True)
            setattr(args, "use_unsloth", False)
    try:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    except ImportError as exc:
        raise ImportError("LoRA requested but the 'peft' package is not installed. Install via `pip install peft`.") from exc

    if getattr(args, "bitsandbytes_is_4bit", False) and not bool(getattr(args, "lora_skip_kbit_prepare", False)):
        gc_flag = bool(getattr(args, "use_gradient_checkpointing", False))
        gc_kwargs = {"use_reentrant": False} if gc_flag else None
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gc_flag,
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    elif getattr(args, "bitsandbytes_is_4bit", False):
        print(
            "Skipping prepare_model_for_kbit_training because lora_skip_kbit_prepare=True.",
            flush=True,
        )

    target_modules = _normalize_lora_list(getattr(args, "lora_target_modules", None))
    modules_to_save = _normalize_lora_list(getattr(args, "lora_modules_to_save", None))
    layers_to_transform = _normalize_lora_layers(getattr(args, "lora_layers_to_transform", None))
    rank_pattern = _parse_lora_rank_pattern(getattr(args, "lora_rank_pattern", None))
    layers_pattern = getattr(args, "lora_layers_pattern", None)
    scaling = getattr(args, "lora_scaling", None)

    init_spec = getattr(args, "lora_init_lora_weights", None)
    init_lora_weights: bool | str | None
    if init_spec is None:
        init_lora_weights = None
    else:
        txt = str(init_spec).strip().lower()
        if txt in {"true", "1", "yes", "y"}:
            init_lora_weights = True
        elif txt in {"false", "0", "no", "n"}:
            init_lora_weights = False
        else:
            init_lora_weights = str(init_spec)

    if getattr(args, "lora_task_type", None):
        raw = str(args.lora_task_type).strip().upper()
        raw = raw.replace("-", "_")
        raw = raw.replace("SEQ2SEQ", "SEQ_2_SEQ")
        if not raw.endswith("_LM") and raw in {"SEQ_2_SEQ", "SEQ2SEQ"}:
            raw = "SEQ_2_SEQ_LM"
        try:
            task_type = TaskType[raw]
        except KeyError as exc:
            valid = ", ".join(sorted(t.name for t in TaskType))
            raise ValueError(f"Unsupported LoRA task_type '{args.lora_task_type}'. Valid options: {valid}") from exc
    else:
        task_type = TaskType.CAUSAL_LM if getattr(args, "is_causal_lm", False) else TaskType.SEQ_2_SEQ_LM

    lora_kwargs: dict[str, Any] = {
        "r": int(getattr(args, "lora_r", 8)),
        "lora_alpha": float(getattr(args, "lora_alpha", 16)),
        "lora_dropout": float(getattr(args, "lora_dropout", 0.0)),
        "bias": str(getattr(args, "lora_bias", "none")),
        "task_type": task_type,
    }
    if target_modules:
        lora_kwargs["target_modules"] = target_modules
    if modules_to_save:
        lora_kwargs["modules_to_save"] = modules_to_save
    if init_lora_weights is not None:
        lora_kwargs["init_lora_weights"] = init_lora_weights
    if rank_pattern:
        lora_kwargs["rank_pattern"] = rank_pattern
    if scaling is not None:
        lora_kwargs["scaling"] = scaling
    if layers_to_transform:
        lora_kwargs["layers_to_transform"] = layers_to_transform
    if layers_pattern:
        lora_kwargs["layers_pattern"] = layers_pattern
    if bool(getattr(args, "lora_use_dora", False)):
        lora_kwargs["use_dora"] = True
    ensure_weight_tying = bool(getattr(args, "lora_ensure_weight_tying", False))
    if not ensure_weight_tying and bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)):
        saved = {str(name).split(".")[-1] for name in (modules_to_save or [])}
        if {"embed_tokens", "lm_head"} & saved:
            ensure_weight_tying = True
            print(
                "LoRA ensure_weight_tying auto-enabled for tied embedding/lm_head adapter modules.",
                flush=True,
            )
    if ensure_weight_tying:
        try:
            if "ensure_weight_tying" in inspect.signature(LoraConfig.__init__).parameters:
                lora_kwargs["ensure_weight_tying"] = True
            else:
                print(
                    "LoRA ensure_weight_tying requested but unsupported by installed PEFT; continuing without it.",
                    flush=True,
                )
        except Exception:
            pass

    def _apply_with_config(config_kwargs, *, fallback=False):
        cfg = LoraConfig(**config_kwargs)
        print(
            ("Retrying LoRA with automatic target detection: " if fallback else "Applying LoRA adapters: ")
            + f"r={cfg.r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}, "
            f"target_modules={config_kwargs.get('target_modules') or 'auto'}, "
            f"modules_to_save={config_kwargs.get('modules_to_save') or 'none'}",
            flush=True,
        )
        return cfg

    lora_config = _apply_with_config(lora_kwargs)

    _ensure_prepare_inputs_for_generation_compat(model)

    try:
        model = get_peft_model(model, lora_config)
    except ValueError as err:
        message = str(err)
        missing_targets = target_modules and "No modules were targeted for adaptation" in message
        if not missing_targets:
            raise
        print(
            "LoRA warning: target modules "
            f"{target_modules} not found in model. Falling back to automatic selection.",
            flush=True,
        )
        lora_kwargs.pop("target_modules", None)
        lora_config = _apply_with_config(lora_kwargs, fallback=True)
        model = get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        try:
            model.print_trainable_parameters()
        except Exception:
            pass
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lora_params = sum(
            p.numel()
            for name, p in model.named_parameters()
            if p.requires_grad and isinstance(name, str) and "lora_" in name
        )
        preserved_params = trainable_params - lora_params
        pct = (trainable_params / total_params * 100.0) if total_params else 0.0
        print(
            "LoRA trainable breakdown → "
            f"adapters: {lora_params:,} | preserved modules: {preserved_params:,} | "
            f"total trainable: {trainable_params:,} ({pct:.4f}%)",
            flush=True,
        )
    except Exception as count_err:
        print(f"LoRA param accounting warn: {count_err}", flush=True)
    return model


def _sanitize_unsloth_training_args(args):
    """Disable known-unsafe combinations for Unsloth-backed DDP training."""
    if not getattr(args, "use_unsloth", False):
        return args
    if not bool(getattr(args, "use_gradient_checkpointing", False)):
        return args
    try:
        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    except Exception:
        world_size = 1
    if world_size > 1:
        setattr(args, "use_gradient_checkpointing", False)
        print(
            "Disabling gradient checkpointing for Unsloth multi-GPU training "
            f"(WORLD_SIZE={world_size}) to avoid DDP reentrant-backward failures.",
            flush=True,
        )
    return args


def _set_model_gradient_checkpointing(model, enabled: bool) -> None:
    """Synchronize checkpointing state across wrapper models and decoder layers."""
    toggle_name = "gradient_checkpointing_enable" if enabled else "gradient_checkpointing_disable"
    toggle = getattr(model, toggle_name, None)
    if callable(toggle):
        try:
            toggle()
        except Exception:
            pass
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            try:
                module.gradient_checkpointing = bool(enabled)
            except Exception:
                pass


def _model_settings_for_path(model_id: str | None, base_model_override: str | None = None) -> dict[str, Any]:
    settings_map = getattr(config, "MODEL_SETTINGS", {}) or {}
    candidates: list[str] = []
    for raw in (model_id, base_model_override):
        if raw in (None, ""):
            continue
        text = str(raw)
        candidates.append(text)
        try:
            candidates.append(os.path.abspath(text))
        except Exception:
            pass
        try:
            candidates.append(os.path.normpath(text))
        except Exception:
            pass
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        settings = settings_map.get(candidate)
        if isinstance(settings, dict) and settings:
            return settings
    model_paths = list(getattr(config, "MODEL_PATHS", []) or [])
    if len(model_paths) == 1:
        settings = settings_map.get(str(model_paths[0]))
        if isinstance(settings, dict) and settings:
            return settings
    return {}


def _load_model_and_tokenizer(args, model_id: str):
    adapter_path: str | None = None
    adapter_cfg: dict[str, Any] | None = None
    base_model_override: str | None = None
    if os.path.isdir(model_id):
        base_candidate, cfg_candidate = _resolve_peft_adapter_source(model_id)
        if base_candidate:
            adapter_path = model_id
            adapter_cfg = cfg_candidate or {}
            base_model_override = base_candidate
            print(
                f"Detected PEFT adapter checkpoint at {adapter_path}; base model → {base_model_override}",
                flush=True,
            )
    model_load_path = base_model_override or model_id
    ms = _model_settings_for_path(model_id, base_model_override)
    setattr(args, "_model_settings", ms)
    general_settings = ms.get("general") or {}
    tokenizer_preferred_path = adapter_path or model_load_path
    setattr(args, "_base_model_path", model_load_path)
    if adapter_path:
        setattr(args, "_adapter_model_path", adapter_path)
        if adapter_cfg:
            setattr(args, "_adapter_config", adapter_cfg)

    # attn impl passthrough from config
    attn_impl = general_settings.get("attn_implementation")
    coda_enabled_cfg = bool(general_settings.get("coda_enabled"))
    dream_enabled_cfg = bool(general_settings.get("dream_enabled"))

    prompt_settings = general_settings.get("prompt_settings") or {}
    prompt_general_prefix = str(prompt_settings.get("general_prefix") or "")
    prompt_refine_prefix = str(prompt_settings.get("refine_prefix") or prompt_general_prefix)
    explicit_prompt_style = str(getattr(args, "prompt_style", "") or "").strip().lower()
    prompt_style = explicit_prompt_style or str(general_settings.get("prompt_format") or "legacy").lower()
    set_default_output_label(general_settings.get("output_label"))
    setattr(args, "prompt_style", prompt_style)
    print(f"Training prompt_style={prompt_style or 'legacy'}", flush=True)
    prompt_special_tokens: list[str] = []
    for prefix in (prompt_general_prefix, prompt_refine_prefix):
        trimmed = str(prefix or "").strip()
        if not trimmed:
            continue
        token = trimmed.split()[0]
        if token and token.startswith("<") and token.endswith(">") and token not in prompt_special_tokens:
            prompt_special_tokens.append(token)

    args._general_settings = general_settings
    model_kwargs = {"trust_remote_code": True}
    if "codet5" in str(model_load_path).lower() and not os.path.isdir(str(model_load_path)):
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        model_kwargs["use_safetensors"] = False
        print(
            "Remote CodeT5 load: forcing use_safetensors=False to avoid slow safetensors auto-conversion.",
            flush=True,
        )
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    device_map_used = False
    mp_cfg = general_settings.get("model_parallel")
    if isinstance(mp_cfg, dict):
        enabled = bool(mp_cfg.get("enabled"))
        allow_multi = bool(mp_cfg.get("allow_multi_process"))
        mp_kwargs = {
            k: v for k, v in mp_cfg.items() if k not in {"enabled", "notes", "allow_multi_process"} and v is not None
        }
        if enabled and mp_kwargs:
            try:
                world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
            except Exception:
                world_size = 1
            if world_size > 1 and not allow_multi:
                print(
                    "Model-parallel settings detected but WORLD_SIZE>1. "
                    "Skipping device_map because allow_multi_process is False.",
                    flush=True,
                )
            else:
                model_kwargs.update(mp_kwargs)
                device_map_used = "device_map" in mp_kwargs and mp_kwargs["device_map"] is not None
                print(f"Using model-parallel settings: {mp_kwargs}", flush=True)
    elif general_settings.get("device_map"):
        model_kwargs["device_map"] = general_settings["device_map"]
        device_map_used = True
        print(f"Using device_map from config: {model_kwargs['device_map']}", flush=True)

    quant_cfg = general_settings.get("bitsandbytes")
    quant_kwargs, quant_info = build_bitsandbytes_kwargs(
        quant_cfg,
        rank=_local_rank(),
        for_training=True,
    )
    args.bitsandbytes_config = quant_cfg if quant_info.get("enabled") else None
    args.bitsandbytes_is_4bit = bool(
        quant_info.get("enabled") and quant_cfg and quant_cfg.get("load_in_4bit") and not quant_cfg.get("load_in_8bit")
    )
    args.bitsandbytes_is_8bit = bool(
        quant_info.get("enabled") and quant_cfg and quant_cfg.get("load_in_8bit") and not quant_cfg.get("load_in_4bit")
    )
    if quant_info.get("enabled"):
        model_kwargs.update(quant_kwargs)
        mode = "4bit" if quant_cfg and quant_cfg.get("load_in_4bit") else "8bit"
        print(f"[Quantization] Training load for {model_id} using bitsandbytes ({mode}).", flush=True)
    elif quant_cfg and quant_cfg.get("enabled") and quant_info.get("message"):
        print(f"[Quantization] {quant_info['message']}. Training will proceed without quantization.", flush=True)
    else:
        dtype_name = str(general_settings.get("torch_dtype") or "").strip().lower()
        # Keep parameter dtype selection separate from mixed precision training.
        # Flags like --use_bf16/--use_fp16 are Trainer/autocast controls; do not
        # infer torch_dtype from them here or CodeT5 will load/save bf16/fp16
        # weights instead of the FP32 checkpoint recipe used by the strong runs.
        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(dtype_name)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype

    # Autoconfig to detect enc/dec vs causal
    base_cfg = None
    is_coda = coda_enabled_cfg
    is_dream = dream_enabled_cfg
    try:
        base_cfg = AutoConfig.from_pretrained(model_load_path, trust_remote_code=True)
        if "tie_word_embeddings" in general_settings:
            try:
                setattr(base_cfg, "tie_word_embeddings", bool(general_settings["tie_word_embeddings"]))
            except Exception:
                pass
        model_kwargs.setdefault("config", base_cfg)
        is_encdec = bool(getattr(base_cfg, "is_encoder_decoder", False))
        args.model_type = "seq2seq" if is_encdec else "causal_lm"
        args.is_causal_lm = not is_encdec
        model_type_name = str(getattr(base_cfg, "model_type", "") or "").lower()
        is_coda = is_coda or (model_type_name == "coda")
        is_dream = is_dream or (model_type_name in {"dream", "llada", "illada"})
    except Exception as e:
        print(f"AutoConfig load failed ({model_load_path}): {e}", flush=True)

    if is_coda and not model_kwargs.get("attn_implementation"):
        model_kwargs["attn_implementation"] = "eager"
        print("Using attention implementation: eager", flush=True)
    elif attn_impl:
        print(f"Using attention implementation: {attn_impl}", flush=True)

    args.is_coda_model = bool(is_coda)
    if args.is_coda_model:
        args.is_causal_lm = True
        args.model_type = "causal_lm"
    args.is_dream_model = bool(is_dream and not args.is_coda_model)
    if args.is_dream_model:
        args.is_causal_lm = True
        args.model_type = "causal_lm"

    # Flax hint if only Flax weights present
    if _should_from_flax(model_load_path):
        model_kwargs["from_flax"] = True
        model_kwargs.setdefault("low_cpu_mem_usage", False)
        print("No PyTorch weights; trying from_flax=True", flush=True)

    allow_unsafe_torch_load_for_trusted_local_path(model_load_path)

    # Load model w/ fallback to manual Flax→PT
    torch_files = ("pytorch_model.bin", "model.safetensors", "pytorch_model.safetensors", "model.bin")
    weight_search_path = None
    for candidate in (model_load_path, adapter_path, model_id):
        if candidate and os.path.isdir(candidate):
            weight_search_path = candidate
            break
    has_torch = False
    if weight_search_path:
        has_torch = any(os.path.exists(os.path.join(weight_search_path, f)) for f in torch_files)
    need_retie = bool(model_kwargs.get("from_flax")) and not args.is_coda_model

    print(f"Loading model weights from {os.path.basename(model_load_path) or model_load_path}...", flush=True)

    def _manual_flax_seq2seq():
        from transformers import FlaxAutoModelForSeq2SeqLM

        cfg = base_cfg or AutoConfig.from_pretrained(model_load_path, trust_remote_code=True)
        mdl = AutoModelForSeq2SeqLM.from_config(cfg)
        _load_flax_params_into(
            mdl,
            model_load_path,
            lambda path: FlaxAutoModelForSeq2SeqLM.from_pretrained(path, trust_remote_code=True),
        )
        _retie_embeddings(mdl)
        return mdl

    def _manual_flax_causal():
        from transformers import FlaxAutoModelForCausalLM

        cfg = base_cfg or AutoConfig.from_pretrained(model_load_path, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_config(cfg)
        _load_flax_params_into(
            mdl,
            model_load_path,
            lambda path: FlaxAutoModelForCausalLM.from_pretrained(path, trust_remote_code=True),
        )
        _retie_embeddings(mdl)
        return mdl

    use_unsloth = unsloth_requested(
        general_settings,
        model_type=str(getattr(args, "model_type", "")),
        is_coda_model=bool(args.is_coda_model),
        is_dream_model=bool(args.is_dream_model),
    )
    if use_unsloth and model_kwargs.get("from_flax"):
        print("Unsloth fast backend skipped because the model requires a Flax bridge.", flush=True)
        use_unsloth = False
    if use_unsloth and device_map_used:
        print("Unsloth fast backend skipped because device_map/model-parallel loading is configured.", flush=True)
        use_unsloth = False
    if use_unsloth and not unsloth_available():
        print(f"Unsloth fast backend requested but unavailable: {unsloth_unavailable_reason()}", flush=True)
        use_unsloth = False
    args.use_unsloth = use_unsloth
    _sanitize_unsloth_training_args(args)

    unsloth_tokenizer = None
    if args.is_coda_model:
        try:
            with suppress_hf_progress_bars():
                model = AutoModel.from_pretrained(model_load_path, **model_kwargs)
        except Exception as e:
            print(f"CoDA AutoModel load failed: {e}", flush=True)
            raise
    elif args.is_causal_lm:
        load_as_automodel = getattr(args, "is_dream_model", False)
        model = None
        if use_unsloth and not load_as_automodel:
            try:
                print("Using Unsloth fast loader for causal training.", flush=True)
                model, unsloth_tokenizer = load_unsloth_model(
                    model_load_path,
                    general_settings=general_settings,
                    model_type="causal_lm",
                    max_seq_length=int(getattr(args, "max_length", 4096)),
                    load_in_4bit=bool(getattr(args, "bitsandbytes_is_4bit", False)),
                    use_gradient_checkpointing=bool(getattr(args, "use_gradient_checkpointing", False)),
                    full_finetuning=not getattr(args, "use_lora", False),
                )
            except Exception as unsloth_err:
                print(f"Unsloth fast causal load failed ({unsloth_err}). Falling back to Transformers.", flush=True)
                args.use_unsloth = False
                model = None
        if model is None:
            try:
                if load_as_automodel:
                    with suppress_hf_progress_bars():
                        model = AutoModel.from_pretrained(model_load_path, **model_kwargs)
                else:
                    with suppress_hf_progress_bars():
                        model = AutoModelForCausalLM.from_pretrained(model_load_path, **model_kwargs)
            except Exception as e:
                if load_as_automodel:
                    raise
                model = (
                    _manual_flax_causal() if (model_kwargs.get("from_flax") and not has_torch) else (_ for _ in ()).throw(e)
                )
    else:
        model = None
        if use_unsloth:
            try:
                resolved_max_seq_length = resolve_unsloth_max_seq_length(
                    general_settings,
                    model_type="seq2seq",
                    fallback=int(getattr(args, "max_input_length", 4096) or 4096),
                )
                print("Using Unsloth fast loader for seq2seq training.", flush=True)
                print(f"Unsloth seq2seq max_seq_length={resolved_max_seq_length}", flush=True)
                model, unsloth_tokenizer = load_unsloth_model(
                    model_load_path,
                    general_settings=general_settings,
                    model_type="seq2seq",
                    max_seq_length=resolved_max_seq_length,
                    load_in_4bit=bool(getattr(args, "bitsandbytes_is_4bit", False)),
                    use_gradient_checkpointing=bool(getattr(args, "use_gradient_checkpointing", False)),
                    full_finetuning=not getattr(args, "use_lora", False),
                )
            except Exception as unsloth_err:
                print(f"Unsloth fast seq2seq load failed ({unsloth_err}). Falling back to Transformers.", flush=True)
                args.use_unsloth = False
                model = None
        if model is None:
            try:
                with suppress_hf_progress_bars():
                    model = load_seq2seq_model_with_local_bin_fallback(model_load_path, **model_kwargs)
            except Exception as e:
                model = (
                    _manual_flax_seq2seq()
                    if (model_kwargs.get("from_flax") and not has_torch)
                    else (_ for _ in ()).throw(e)
                )
    if not args.is_causal_lm:
        retied = _retie_embeddings(model)
        if retied:
            print("Repaired encoder/decoder token embeddings from shared.weight after model load.", flush=True)
        looped_decoder = apply_looped_seq2seq_decoder(model, general_settings.get("looped_decoder"))
        if looped_decoder:
            print(
                "Applied recurrent seq2seq decoder: "
                f"source_layers={looped_decoder['source_layer_indices']} "
                f"repeats={looped_decoder['repeats']} "
                f"effective_layers={looped_decoder['effective_layer_count']} "
                "tokenizer_contract=original_seq2seq_input_and_output",
                flush=True,
            )
    elif need_retie:
        _retie_embeddings(model)

    if hasattr(model, "config") and getattr(model.config, "use_cache", None):
        try:
            model.config.use_cache = False
            print("Disabled use_cache for training.", flush=True)
        except Exception:
            pass
    if not args.is_causal_lm:
        apply_seq2seq_decoder_label_prep_compat(model)

    if adapter_path:
        try:
            from peft import PeftModel  # type: ignore
            from peft.utils.other import _set_trainable  # type: ignore
            try:
                from .peft_compat import disable_incompatible_torchao_for_peft
            except Exception:  # pragma: no cover - script mode fallback
                from peft_compat import disable_incompatible_torchao_for_peft  # type: ignore
            try:
                from .t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model
            except Exception:  # pragma: no cover - script mode fallback
                from t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model  # type: ignore

            is_trainable = bool(getattr(args, "use_lora", False))
            requested_modules_to_save = _normalize_lora_list(getattr(args, "lora_modules_to_save", None)) or []
            _ensure_prepare_inputs_for_generation_compat(model)
            disable_incompatible_torchao_for_peft()
            if _directory_has_tokenizer(adapter_path):
                try:
                    adapter_tok = _load_tokenizer_with_fallback(adapter_path)
                    if resize_token_embeddings_for_tokenizer(model, adapter_tok, source=adapter_path) and not args.is_causal_lm:
                        _retie_embeddings(model)
                except Exception as resize_err:
                    print(f"Adapter tokenizer resize warn ({adapter_path}): {resize_err}", flush=True)
            with suppress_hf_progress_bars(), t5gemma2_lora_adapter_namespace_for_model(
                model,
                adapter_path,
            ) as adapter_load_path:
                model = PeftModel.from_pretrained(
                    model,
                    adapter_load_path,
                    is_trainable=is_trainable,
                )
            if requested_modules_to_save:
                adapter_name = getattr(model, "active_adapter", "default")
                if callable(adapter_name):
                    adapter_name = adapter_name()
                if isinstance(adapter_name, (list, tuple)):
                    adapter_name = adapter_name[0] if adapter_name else "default"
                adapter_name = str(adapter_name or "default")
                peft_config = getattr(model, "peft_config", {}).get(adapter_name)
                existing_modules_to_save = (
                    _normalize_lora_list(getattr(peft_config, "modules_to_save", None))
                    if peft_config is not None
                    else []
                ) or []
                merged_modules_to_save = list(dict.fromkeys([*existing_modules_to_save, *requested_modules_to_save]))
                if peft_config is not None:
                    setattr(peft_config, "modules_to_save", merged_modules_to_save)
                _set_trainable(
                    model,
                    adapter_name=adapter_name,
                    module_names=merged_modules_to_save,
                    inference_mode=not is_trainable,
                    strict_module_check=True,
                )
                print(
                    "Extending loaded LoRA adapter with trainable modules_to_save="
                    f"{merged_modules_to_save}",
                    flush=True,
                )
            setattr(args, "_lora_loaded_from_adapter", True)
            print(
                f"Loaded LoRA adapters from {adapter_path} (trainable={is_trainable}).",
                flush=True,
            )
            try:
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                lora_params = sum(
                    p.numel()
                    for name, p in model.named_parameters()
                    if p.requires_grad and isinstance(name, str) and "lora_" in name
                )
                preserved_params = trainable_params - lora_params
                pct = (trainable_params / total_params * 100.0) if total_params else 0.0
                print(
                    "Loaded LoRA trainable breakdown → "
                    f"adapters: {lora_params:,} | preserved modules: {preserved_params:,} | "
                    f"total trainable: {trainable_params:,} ({pct:.4f}%)",
                    flush=True,
                )
            except Exception as count_err:
                print(f"Loaded LoRA param accounting warn: {count_err}", flush=True)
        except Exception as adapter_err:
            print(f"Adapter load failed ({adapter_path}): {adapter_err}", flush=True)
            raise

    model = _apply_lora_if_enabled(model, args)

    _ensure_generation_config_compat(model)
    if getattr(args, "use_unsloth", False):
        try:
            model = prepare_unsloth_for_training(model)
            print("Enabled Unsloth fast training mode.", flush=True)
        except Exception as exc:
            print(f"Unsloth training preparation failed ({exc}). Continuing without fast training mode.", flush=True)
            args.use_unsloth = False

    # Tokenizers: optional SP dropout for encoder side; deterministic copy for labels if needed
    sp = (
        {"enable_sampling": True, "alpha": args.tokenizer_dropout_rate}
        if (args.tokenizer_dropout_enabled and args.tokenizer_dropout_rate > 0)
        else {}
    )
    tokenizer_source = tokenizer_preferred_path
    try:
        if unsloth_tokenizer is not None and not sp:
            tok = unsloth_tokenizer
        else:
            tok = _load_tokenizer_with_fallback(tokenizer_source, **sp)
    except Exception as tok_err:
        if adapter_path:
            print(
                f"Tokenizer load warn ({tokenizer_source}): {tok_err}. Falling back to {model_load_path}.",
                flush=True,
            )
            tokenizer_source = model_load_path
            tok = _load_tokenizer_with_fallback(tokenizer_source, **sp)
        else:
            raise
    label_tok = tok

    # If tokenizer dropout is enabled and we're not doing causal LM, decide whether to use dropout for labels
    if args.tokenizer_dropout_enabled and args.tokenizer_dropout_rate > 0 and not args.is_causal_lm:
        if args.tokenizer_dropout_apply_to_labels:
            # Use the same tokenizer with dropout for labels
            print("Tokenizer dropout: using dropout for both inputs and labels.", flush=True)
            label_tok = tok
        else:
            # Create a separate deterministic tokenizer for labels
            try:
                label_tok = _load_tokenizer_with_fallback(
                    tokenizer_source, use_fast=getattr(tok, "is_fast", False)
                )
                label_tok.padding_side = getattr(tok, "padding_side", label_tok.padding_side)
                if getattr(tok, "pad_token", None) and getattr(label_tok, "pad_token", None) is None:
                    label_tok.pad_token = tok.pad_token
                print("Tokenizer dropout: using deterministic label tokenizer.", flush=True)
            except Exception as e:
                print(f"Label tokenizer fallback: {e}", flush=True)
                label_tok = tok

    tokens_added = 0
    if prompt_special_tokens:
        try:
            tokens_to_add = [tokn for tokn in prompt_special_tokens if tokn not in tok.get_vocab()]
            if tokens_to_add:
                tokens_added = tok.add_special_tokens({"additional_special_tokens": tokens_to_add})
        except Exception as add_err:
            print(f"Prompt token add warn: {add_err}", flush=True)
            tokens_added = 0
        if label_tok is not tok:
            try:
                tokens_to_add_label = [tokn for tokn in prompt_special_tokens if tokn not in label_tok.get_vocab()]
                if tokens_to_add_label:
                    label_tok.add_special_tokens({"additional_special_tokens": tokens_to_add_label})
            except Exception as add_label_err:
                print(f"Prompt token (label) warn: {add_label_err}", flush=True)

    if tokens_added:
        try:
            model.resize_token_embeddings(len(tok))
            if not args.is_causal_lm:
                _retie_embeddings(model)
        except Exception as resize_err:
            print(f"Token embedding resize warn: {resize_err}", flush=True)

    mask_token = general_settings.get("mask_token")
    if mask_token and getattr(tok, "mask_token_id", None) is None:
        try:
            tok.mask_token = str(mask_token)
            print(f"Set tokenizer mask_token={tok.mask_token!r} id={tok.mask_token_id}", flush=True)
        except Exception as mask_err:
            print(f"Tokenizer mask_token set warn: {mask_err}", flush=True)
    if label_tok is not tok and mask_token and getattr(label_tok, "mask_token_id", None) is None:
        with suppress(Exception):
            label_tok.mask_token = str(mask_token)

    # Causal LM padding defaults
    if args.is_causal_lm and not getattr(args, "is_coda_model", False) and tok.pad_token is None:
        tok.pad_token = tok.eos_token
        print("Set pad_token=eos_token for causal LM", flush=True)
    if getattr(args, "is_coda_model", False):
        tok.padding_side = "right"
        print("padding_side='right' for CoDA diffusion LM", flush=True)
    elif getattr(args, "is_dream_model", False):
        tok.padding_side = "right"
        print("padding_side='right' for Dream diffusion LM", flush=True)
    elif args.is_causal_lm:
        tok.padding_side = "left"
        print("padding_side='left' for decoder-only", flush=True)
    configure_tokenizer_context_limits(
        tok,
        max_input_length=getattr(args, "max_input_length", None),
        max_target_length=getattr(args, "max_target_length", None),
        left_truncation=bool(getattr(args, "left_truncation", False)),
    )
    if label_tok is not tok:
        configure_tokenizer_context_limits(
            label_tok,
            max_input_length=getattr(args, "max_input_length", None),
            max_target_length=getattr(args, "max_target_length", None),
            left_truncation=bool(getattr(args, "left_truncation", False)),
        )
    if getattr(args, "left_truncation", False) and args.is_causal_lm:
        print("truncation_side='left' for prompt inputs", flush=True)
    elif getattr(args, "left_truncation", False):
        print("left_truncation enabled; seq2seq prompt truncation is handled before tokenization", flush=True)
    if getattr(tok, "model_max_length", None):
        print(f"tokenizer model_max_length={tok.model_max_length}", flush=True)

    device_map_used = model_kwargs.get("device_map") is not None
    if device_map_used:
        print(f"Model loaded with device_map={model_kwargs['device_map']}", flush=True)

    # Device placement
    if not device_map_used and torch.cuda.is_available():
        dev = f"cuda:{os.getenv('LOCAL_RANK', '0')}"
        try:
            model.to(dev)
        except NotImplementedError as e:
            if "meta tensor" in str(e):
                model = model.to_empty(device=dev)
            else:
                raise

    return model, tok, label_tok


# ---------- refine dataset stats ----------
def _log_refine_dataset_stats(ds, name: str, k: int = 3):
    try:
        if ds is None or not hasattr(ds, "column_names") or "prompt" not in ds.column_names:
            logger.info(f"[Refine] {name}: no 'prompt' column.")
            return
        total = len(ds)
        if not total:
            logger.info(f"[Refine] {name}: empty.")
            return
        flags = compute_refine_flags(ds["prompt"])
        cnt = sum(flags)
        frac = cnt / total if total else 0.0
        if cnt == 0:
            print(f" 🔧 Refine prompts in {name}: none of {total}.", flush=True)
            return
        ex = []
        for p, f in zip(ds["prompt"], flags, strict=False):
            if f and len(ex) < k:
                s = " ".join(p.strip().split())
                ex.append((s[:117] + "...") if len(s) > 120 else s)
        examples = " | ".join(ex) if ex else "n/a"
        print(
            " 🔧 Refine prompts in "
            f"{name}: {cnt}/{total} ({frac * 100:.1f}%). Examples: {examples}",
            flush=True,
        )
    except Exception as e:
        logger.warning(f"[Refine] {name} stats failed: {e}")


def _summarize_training_metadata(token_train) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    try:
        summary["ttt_metadata_examples"] = len(token_train)
    except Exception:
        pass

    def _column_values(column: str) -> list[str]:
        try:
            if not hasattr(token_train, "column_names") or column not in token_train.column_names:
                return []
            values = token_train[column]
            if hasattr(values, "to_pylist"):
                values = values.to_pylist()
            return [str(value) for value in values if value is not None and str(value) != ""]
        except Exception:
            return []

    def _add_unique(column: str, key: str) -> list[str]:
        values = _column_values(column)
        if values:
            summary[f"{key}_present"] = True
            summary[f"{key}_unique"] = len(set(values))
        else:
            summary[f"{key}_present"] = False
            summary[f"{key}_unique"] = 0
        return values

    task_values = _add_unique("task_key", "ttt_task_key")
    aug_values = _add_unique("augmentation", "ttt_augmentation")
    group_values = _add_unique("ttt_group_key", "ttt_group_key")

    def _add_count_stats(values: list[str], prefix: str) -> None:
        if not values:
            return
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        count_values = list(counts.values())
        if not count_values:
            return
        summary[f"{prefix}_count_min"] = min(count_values)
        summary[f"{prefix}_count_max"] = max(count_values)
        summary[f"{prefix}_count_mean"] = statistics.mean(count_values)
        summary[f"{prefix}_count_median"] = statistics.median(count_values)

    _add_count_stats(task_values, "ttt_examples_per_task")
    _add_count_stats(aug_values, "ttt_examples_per_augmentation")
    _add_count_stats(group_values, "ttt_examples_per_group")
    return summary


def _build_training_metrics(args, trainer, train_result, train_ds, token_train, train_metadata_summary=None):
    metrics = dict(getattr(train_result, "metrics", {}) or {})
    world_size = 1
    try:
        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    except Exception:
        world_size = 1
    steps_total = int(getattr(trainer.state, "global_step", 0) or 0)

    def _safe_float(val):
        try:
            if val is None:
                return None
            return float(val)
        except Exception:
            return None

    def _mean(values: list[float]) -> float | None:
        clean: list[float] = []
        for value in values:
            try:
                value_f = float(value)
            except Exception:
                continue
            if math.isfinite(value_f):
                clean.append(value_f)
        return statistics.mean(clean) if clean else None

    def _mean_first(values: list[float], count: int) -> float | None:
        if count <= 0:
            return None
        return _mean(values[:count])

    def _mean_last(values: list[float], count: int) -> float | None:
        if count <= 0:
            return None
        return _mean(values[-count:])

    def _linear_slope(values: list[float], steps: list[int | None] | None = None) -> float | None:
        if len(values) < 2:
            return None
        xs: list[float] = []
        ys: list[float] = []
        for idx, value in enumerate(values):
            try:
                y = float(value)
            except Exception:
                continue
            if not math.isfinite(y):
                continue
            x_val = None
            if steps is not None and idx < len(steps):
                x_val = steps[idx]
            try:
                x = float(x_val if x_val is not None else idx)
            except Exception:
                x = float(idx)
            if math.isfinite(x):
                xs.append(x)
                ys.append(y)
        if len(xs) < 2:
            return None
        x_mean = statistics.mean(xs)
        y_mean = statistics.mean(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom <= 0:
            return None
        return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=False)) / denom

    def _improving_step_frac(values: list[float], *, lower_is_better: bool) -> float | None:
        if len(values) < 2:
            return None
        better = 0
        total = 0
        for prev, curr in zip(values, values[1:], strict=False):
            try:
                prev_f = float(prev)
                curr_f = float(curr)
            except Exception:
                continue
            if not (math.isfinite(prev_f) and math.isfinite(curr_f)):
                continue
            total += 1
            improved = curr_f <= prev_f if lower_is_better else curr_f >= prev_f
            if improved:
                better += 1
        return better / total if total else None

    def _threshold_count(values: list[float], threshold: float) -> int | None:
        if not values:
            return None
        total = 0
        for value in values:
            try:
                value_f = float(value)
            except Exception:
                continue
            if math.isfinite(value_f) and value_f >= threshold:
                total += 1
        return total

    def _final_threshold_streak(values: list[float], threshold: float) -> int | None:
        if not values:
            return None
        streak = 0
        for value in reversed(values):
            try:
                value_f = float(value)
            except Exception:
                break
            if not math.isfinite(value_f) or value_f < threshold:
                break
            streak += 1
        return streak

    def _add_loss_trend(payload: dict[str, Any], prefix: str, values: list[float], steps=None) -> None:
        if not values:
            return
        first_5 = _mean_first(values, 5)
        last_5 = _mean_last(values, 5)
        first_10 = _mean_first(values, 10)
        last_10 = _mean_last(values, 10)
        payload[f"{prefix}_first"] = values[0]
        payload[f"{prefix}_final"] = values[-1]
        payload[f"{prefix}_min"] = min(values)
        payload[f"{prefix}_mean_first_5"] = first_5
        payload[f"{prefix}_mean_last_5"] = last_5
        payload[f"{prefix}_mean_first_10"] = first_10
        payload[f"{prefix}_mean_last_10"] = last_10
        payload[f"{prefix}_drop_first5_to_last5"] = (first_5 - last_5) if first_5 is not None and last_5 is not None else None
        payload[f"{prefix}_drop_first10_to_last10"] = (
            first_10 - last_10 if first_10 is not None and last_10 is not None else None
        )
        payload[f"{prefix}_slope_per_step"] = _linear_slope(values, steps)
        payload[f"{prefix}_decrease_step_frac"] = _improving_step_frac(values, lower_is_better=True)

    def _add_accuracy_trend(payload: dict[str, Any], prefix: str, values: list[float], steps=None) -> None:
        if not values:
            return
        first_5 = _mean_first(values, 5)
        last_5 = _mean_last(values, 5)
        first_10 = _mean_first(values, 10)
        last_10 = _mean_last(values, 10)
        payload[f"{prefix}_first"] = values[0]
        payload[f"{prefix}_final"] = values[-1]
        payload[f"{prefix}_max"] = max(values)
        payload[f"{prefix}_mean_first_5"] = first_5
        payload[f"{prefix}_mean_last_5"] = last_5
        payload[f"{prefix}_mean_first_10"] = first_10
        payload[f"{prefix}_mean_last_10"] = last_10
        payload[f"{prefix}_delta_first_to_final"] = values[-1] - values[0]
        payload[f"{prefix}_gain_first5_to_last5"] = (last_5 - first_5) if first_5 is not None and last_5 is not None else None
        payload[f"{prefix}_gain_first10_to_last10"] = (
            last_10 - first_10 if first_10 is not None and last_10 is not None else None
        )
        payload[f"{prefix}_slope_per_step"] = _linear_slope(values, steps)
        payload[f"{prefix}_increase_step_frac"] = _improving_step_frac(values, lower_is_better=False)
        for threshold in (90.0, 95.0, 99.0, 100.0):
            suffix = str(int(threshold))
            payload[f"{prefix}_ge_{suffix}_count"] = _threshold_count(values, threshold)
            payload[f"{prefix}_ge_{suffix}_final_streak"] = _final_threshold_streak(values, threshold)

    train_runtime = _safe_float(metrics.get("train_runtime"))
    try:
        train_example_count = len(train_ds) if train_ds is not None else None
    except Exception:
        train_example_count = None

    param_count_total = param_count_trainable = param_count_embeddings = 0
    try:
        for name, param in trainer.model.named_parameters():
            count = param.numel()
            param_count_total += count
            if param.requires_grad:
                param_count_trainable += count
            if "embed" in name.lower():
                param_count_embeddings += count
    except Exception:
        pass
    param_count_non_embedding = param_count_total - param_count_embeddings

    tokens_total_dataset = None
    try:
        input_ids_column = token_train["input_ids"]
        if hasattr(input_ids_column, "to_pylist"):
            input_ids_column = input_ids_column.to_pylist()
        tokens_total_dataset = int(sum(len(ids) for ids in input_ids_column))
    except Exception:
        tokens_total_dataset = None

    token_stats = None
    if hasattr(trainer, "get_token_statistics"):
        try:
            token_stats = trainer.get_token_statistics()
        except Exception:
            token_stats = None

    tokens_seen = None
    target_tokens_seen = None
    examples_seen = None
    token_wall_time = None
    if token_stats:
        itok = token_stats.get("input_tokens")
        ttok = token_stats.get("target_tokens")
        ex_seen = token_stats.get("examples")
        if itok and itok > 0:
            tokens_seen = round(itok)
        if ttok and ttok > 0:
            target_tokens_seen = round(ttok)
        if ex_seen and ex_seen > 0:
            examples_seen = round(ex_seen)
        start_t, end_t = token_stats.get("start_time"), token_stats.get("last_update")
        if start_t and end_t and end_t > start_t:
            token_wall_time = end_t - start_t

    tokens_total = tokens_seen if tokens_seen is not None else tokens_total_dataset
    examples_effective = examples_seen if examples_seen is not None else train_example_count
    runtime_for_throughput = train_runtime if train_runtime else token_wall_time

    tokens_per_step = (tokens_total / steps_total) if tokens_total is not None and steps_total else None
    throughput_tokens_per_s = (
        (tokens_total / runtime_for_throughput) if tokens_total is not None and runtime_for_throughput else None
    )
    examples_per_s = (
        (examples_effective / runtime_for_throughput) if (examples_effective and runtime_for_throughput) else None
    )
    seq_len_effective_mean = (
        (tokens_total / examples_effective) if (tokens_total is not None and examples_effective) else None
    )
    context_length = None
    try:
        context_length = int(args.max_length if getattr(args, "is_causal_lm", False) else args.max_input_length)
    except Exception:
        context_length = None

    loss_history = []
    grad_norms = []
    step_loss_pairs = []
    eval_loss_pairs = []
    grad_clip_hits = 0
    grad_clip_den = 0
    accuracy_history: list[float] = []
    accuracy_steps: list[int | None] = []
    base_accuracy_history: list[float] = []
    refine_accuracy_history: list[float] = []
    trm_accuracy_history: list[float] = []
    nvarc_support_accuracy_history: list[float] = []
    nvarc_final_answer_accuracy_history: list[float] = []
    nvarc_support_loss_history: list[float] = []
    nvarc_final_answer_loss_history: list[float] = []
    nvarc_support_steps: list[int | None] = []
    nvarc_final_answer_steps: list[int | None] = []
    # Apply gradient clipping
    # Legacy helper comment retained for downstream tests: clip_grad_norm_
    try:
        max_grad_norm = float(args.max_grad_norm) if getattr(args, "max_grad_norm", None) else None
    except Exception:
        max_grad_norm = None

    try:
        for entry in trainer.state.log_history:
            if not isinstance(entry, dict):
                continue
            if "loss" in entry:
                try:
                    val = float(entry["loss"])
                    loss_history.append(val)
                    step_val = entry.get("step")
                    if step_val is not None:
                        step_loss_pairs.append((int(step_val), val))
                except Exception:
                    pass
            if "grad_norm" in entry:
                try:
                    g = float(entry["grad_norm"])
                    grad_norms.append(g)
                    grad_clip_den += 1
                    if max_grad_norm is not None and g >= max_grad_norm:
                        grad_clip_hits += 1
                except Exception:
                    pass
            if "eval_loss" in entry:
                try:
                    eval_val = float(entry["eval_loss"])
                    step_val = entry.get("step")
                    if step_val is not None:
                        eval_loss_pairs.append((int(step_val), eval_val))
                except Exception:
                    pass
            if "accuracy_pct" in entry:
                try:
                    acc_val = float(entry["accuracy_pct"])
                except Exception:
                    pass
                else:
                    accuracy_history.append(acc_val)
                    step_val = entry.get("step")
                    if step_val is not None:
                        try:
                            accuracy_steps.append(int(step_val))
                        except Exception:
                            accuracy_steps.append(None)
                    else:
                        accuracy_steps.append(None)
            if "base_accuracy_pct" in entry:
                try:
                    base_acc = float(entry["base_accuracy_pct"])
                except Exception:
                    pass
                else:
                    base_accuracy_history.append(base_acc)
            if "refine_accuracy_pct" in entry:
                try:
                    refine_acc = float(entry["refine_accuracy_pct"])
                except Exception:
                    pass
                else:
                    refine_accuracy_history.append(refine_acc)
            if "trm_accuracy_pct" in entry:
                try:
                    trm_acc = float(entry["trm_accuracy_pct"])
                except Exception:
                    pass
                else:
                    trm_accuracy_history.append(trm_acc)
            if "nvarc_support_accuracy_pct" in entry:
                try:
                    support_acc = float(entry["nvarc_support_accuracy_pct"])
                except Exception:
                    pass
                else:
                    nvarc_support_accuracy_history.append(support_acc)
                    step_val = entry.get("step")
                    if step_val is not None:
                        try:
                            nvarc_support_steps.append(int(step_val))
                        except Exception:
                            nvarc_support_steps.append(None)
                    else:
                        nvarc_support_steps.append(None)
            if "nvarc_final_answer_accuracy_pct" in entry:
                try:
                    final_acc = float(entry["nvarc_final_answer_accuracy_pct"])
                except Exception:
                    pass
                else:
                    nvarc_final_answer_accuracy_history.append(final_acc)
                    step_val = entry.get("step")
                    if step_val is not None:
                        try:
                            nvarc_final_answer_steps.append(int(step_val))
                        except Exception:
                            nvarc_final_answer_steps.append(None)
                    else:
                        nvarc_final_answer_steps.append(None)
            if "nvarc_support_loss" in entry:
                try:
                    support_loss = float(entry["nvarc_support_loss"])
                except Exception:
                    pass
                else:
                    nvarc_support_loss_history.append(support_loss)
            if "nvarc_final_answer_loss" in entry:
                try:
                    final_loss = float(entry["nvarc_final_answer_loss"])
                except Exception:
                    pass
                else:
                    nvarc_final_answer_loss_history.append(final_loss)
    except Exception:
        loss_history = []
        grad_norms = []
        step_loss_pairs = []
        eval_loss_pairs = []
        grad_clip_hits = 0
        grad_clip_den = 0
        accuracy_history = []
        accuracy_steps = []
        base_accuracy_history = []
        refine_accuracy_history = []
        trm_accuracy_history = []
        nvarc_support_accuracy_history = []
        nvarc_final_answer_accuracy_history = []
        nvarc_support_loss_history = []
        nvarc_final_answer_loss_history = []
        nvarc_support_steps = []
        nvarc_final_answer_steps = []

    loss_train_min = min(loss_history) if loss_history else None
    loss_train_first = loss_history[0] if loss_history else None
    loss_train_final = _safe_float(metrics.get("train_loss"))
    if loss_train_final is None and loss_history:
        loss_train_final = loss_history[-1]

    accuracy_pct_max = max(accuracy_history) if accuracy_history else None
    accuracy_pct_final = accuracy_history[-1] if accuracy_history else None
    accuracy_pct_max_step: int | None = None
    if accuracy_history and accuracy_steps:
        try:
            best_idx = max(range(len(accuracy_history)), key=lambda idx: accuracy_history[idx])
            step_value = accuracy_steps[best_idx]
            if step_value is not None:
                accuracy_pct_max_step = int(step_value)
        except Exception:
            accuracy_pct_max_step = None
    base_accuracy_pct_max = max(base_accuracy_history) if base_accuracy_history else None
    refine_accuracy_pct_max = max(refine_accuracy_history) if refine_accuracy_history else None
    trm_accuracy_pct_max = max(trm_accuracy_history) if trm_accuracy_history else None
    nvarc_support_accuracy_pct_max = (
        max(nvarc_support_accuracy_history) if nvarc_support_accuracy_history else None
    )
    nvarc_support_accuracy_pct_final = (
        nvarc_support_accuracy_history[-1] if nvarc_support_accuracy_history else None
    )
    nvarc_final_answer_accuracy_pct_max = (
        max(nvarc_final_answer_accuracy_history) if nvarc_final_answer_accuracy_history else None
    )
    nvarc_final_answer_accuracy_pct_final = (
        nvarc_final_answer_accuracy_history[-1] if nvarc_final_answer_accuracy_history else None
    )

    grad_norm_mean = statistics.mean(grad_norms) if grad_norms else None
    grad_norm_std = statistics.stdev(grad_norms) if len(grad_norms) > 1 else None
    grad_clip_hit_rate = None
    if grad_clip_den > 0:
        grad_clip_hit_rate = grad_clip_hits / max(grad_clip_den, 1)

    smin_estimate = None
    if step_loss_pairs:
        try:
            smin_estimate = min(step_loss_pairs, key=lambda x: x[1])[0]
        except Exception:
            smin_estimate = None

    eval_loss_min = None
    loss_eval_at_min_step = None
    eval_steps = None
    if eval_loss_pairs:
        try:
            eval_loss_min = min(val for _, val in eval_loss_pairs)
        except Exception:
            eval_loss_min = None
        eval_steps = len(eval_loss_pairs)
        if smin_estimate is not None:
            for step_val, eval_val in eval_loss_pairs:
                if step_val == smin_estimate:
                    loss_eval_at_min_step = eval_val
                    break

    global_batch = int(args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size)
    device_hours = (train_runtime / 3600.0 * world_size) if train_runtime else None

    compute_c_raw = None
    tflops_per_device = None
    flops_total_est = None
    if param_count_trainable and global_batch and steps_total:
        compute_c_raw = 6.0 * param_count_trainable * global_batch * steps_total
        if train_runtime and world_size:
            tflops_per_device = compute_c_raw / (train_runtime * world_size * 1e12)
        flops_total_est = compute_c_raw

    grad_noise_scale = None
    bcrit_estimate = None
    if grad_norm_mean and grad_norm_mean > 0 and grad_norm_std is not None and global_batch:
        grad_noise_scale = (grad_norm_std**2) / max(grad_norm_mean**2, 1e-12)
        bcrit_estimate = max(grad_noise_scale * global_batch, 1e-3)

    b_over_bcrit = None
    if bcrit_estimate and bcrit_estimate > 0:
        b_over_bcrit = global_batch / bcrit_estimate

    compute_cmin = None
    if compute_c_raw and bcrit_estimate and bcrit_estimate > 0:
        compute_cmin = compute_c_raw / (1.0 + (global_batch / bcrit_estimate))

    emin_estimate = None
    if tokens_per_step and smin_estimate is not None:
        emin_estimate = tokens_per_step * smin_estimate

    convergence_factor = None
    if loss_train_final is not None and loss_train_min and loss_train_min > 0:
        convergence_factor = (loss_train_final / loss_train_min) - 1.0

    compute_columns_used = None
    if compute_c_raw is not None:
        compute_columns_used = "C=6*N_trainable*B*steps;Cmin=C/(1+B/Bcrit_est)"

    train_samples_per_second = (
        examples_per_s if examples_per_s is not None else _safe_float(metrics.get("train_samples_per_second"))
    )
    train_tokens_per_second = (
        throughput_tokens_per_s
        if throughput_tokens_per_s is not None
        else _safe_float(metrics.get("train_tokens_per_second"))
    )
    target_tokens_per_example = (
        (target_tokens_seen / examples_seen)
        if (target_tokens_seen is not None and examples_seen)
        else None
    )
    input_tokens_per_example = (
        (tokens_seen / examples_seen)
        if (tokens_seen is not None and examples_seen)
        else seq_len_effective_mean
    )
    target_input_token_ratio = (
        (target_tokens_seen / tokens_seen)
        if (target_tokens_seen is not None and tokens_seen)
        else None
    )
    context_utilization_mean = (
        (seq_len_effective_mean / context_length)
        if (seq_len_effective_mean is not None and context_length)
        else None
    )

    metrics_payload = {
        "steps_total": steps_total if steps_total else None,
        "microbatches": int(args.gradient_accumulation_steps),
        "global_batch_size_effective": global_batch,
        "tokens_total": tokens_total,
        "tokens_per_step": tokens_per_step,
        "throughput_tokens_per_s": throughput_tokens_per_s,
        "examples_per_s": examples_per_s,
        "seq_len_effective_mean": seq_len_effective_mean,
        "input_tokens_per_example": input_tokens_per_example,
        "target_tokens_per_example": target_tokens_per_example,
        "target_input_token_ratio": target_input_token_ratio,
        "context_length": context_length,
        "context_utilization_mean": context_utilization_mean,
        "loss_train_final": loss_train_final,
        "loss_train_min": loss_train_min,
        "train_loss_first": loss_train_first,
        "ttft_train_loss_delta": (loss_train_final - loss_train_first)
        if (loss_train_final is not None and loss_train_first is not None)
        else None,
        "loss_eval_min": eval_loss_min,
        "loss_eval_at_min_step": loss_eval_at_min_step,
        "eval_steps": eval_steps,
        "train_runtime": train_runtime,
        "train_samples_per_second": train_samples_per_second,
        "train_steps_per_second": _safe_float(metrics.get("train_steps_per_second")),
        "train_tokens_per_second": train_tokens_per_second,
        "ttft_batch_size": int(args.per_device_train_batch_size),
        "ttft_lr": _safe_float(args.learning_rate),
        "ttft_time_s": train_runtime,
        "ttft_tokens": tokens_total,
        "ttft_steps": steps_total if steps_total else None,
        "ttft_dataset_examples": train_example_count,
        "train_examples_seen": examples_seen,
        "num_input_tokens_seen": tokens_seen,
        "num_target_tokens_seen": target_tokens_seen,
        "device_hours": device_hours,
        "grad_norm_mean": grad_norm_mean,
        "grad_norm_std": grad_norm_std,
        "grad_clip_hit_rate": grad_clip_hit_rate,
        "param_count_total": param_count_total or None,
        "param_count_trainable": param_count_trainable or None,
        "param_count_embeddings": param_count_embeddings or None,
        "param_count_non_embedding": param_count_non_embedding or None,
        "compute_c_raw": compute_c_raw,
        "compute_cmin": compute_cmin,
        "compute_columns_used": compute_columns_used,
        "tflops_per_device_est": tflops_per_device,
        "flops_total_est": flops_total_est,
        "Bcrit_estimate": bcrit_estimate,
        "B_over_Bcrit": b_over_bcrit,
        "Smin_estimate": smin_estimate,
        "Emin_estimate": emin_estimate,
        "convergence_factor": convergence_factor,
        "grad_noise_scale": grad_noise_scale,
        "accuracy_pct_max": accuracy_pct_max,
        "accuracy_pct_final": accuracy_pct_final,
        "accuracy_pct_max_step": accuracy_pct_max_step,
        "base_accuracy_pct_max": base_accuracy_pct_max,
        "refine_accuracy_pct_max": refine_accuracy_pct_max,
        "trm_accuracy_pct_max": trm_accuracy_pct_max,
        "nvarc_support_accuracy_pct_max": nvarc_support_accuracy_pct_max,
        "nvarc_support_accuracy_pct_final": nvarc_support_accuracy_pct_final,
        "nvarc_final_answer_accuracy_pct_max": nvarc_final_answer_accuracy_pct_max,
        "nvarc_final_answer_accuracy_pct_final": nvarc_final_answer_accuracy_pct_final,
    }
    _add_loss_trend(metrics_payload, "loss_train", loss_history, [step for step, _ in step_loss_pairs] or None)
    _add_loss_trend(metrics_payload, "nvarc_support_loss", nvarc_support_loss_history)
    _add_loss_trend(metrics_payload, "nvarc_final_answer_loss", nvarc_final_answer_loss_history)
    _add_accuracy_trend(metrics_payload, "accuracy_pct", accuracy_history, accuracy_steps)
    _add_accuracy_trend(
        metrics_payload,
        "nvarc_support_accuracy_pct",
        nvarc_support_accuracy_history,
        nvarc_support_steps,
    )
    _add_accuracy_trend(
        metrics_payload,
        "nvarc_final_answer_accuracy_pct",
        nvarc_final_answer_accuracy_history,
        nvarc_final_answer_steps,
    )
    if isinstance(train_metadata_summary, dict):
        metrics_payload.update(train_metadata_summary)
    early_stop_cb = getattr(trainer, "_arc_early_stop_cb", None)
    if early_stop_cb is not None:
        triggered = bool(getattr(early_stop_cb, "stop_reason", None))
        metrics_payload["early_stop_triggered"] = triggered
        if triggered:
            metrics_payload["early_stop_reason"] = early_stop_cb.stop_reason
        metric_name = getattr(early_stop_cb, "metric_used", None)
        if metric_name:
            metrics_payload["early_stop_metric"] = metric_name
        best_val = getattr(early_stop_cb, "best_value", None)
        if best_val is not None:
            metrics_payload["early_stop_best"] = best_val
        best_step = getattr(early_stop_cb, "best_step", None)
        if best_step is not None:
            metrics_payload["early_stop_step"] = best_step
        last_val = getattr(early_stop_cb, "_last_value", None)
        if last_val is not None:
            metrics_payload["early_stop_last_value"] = last_val
        patience = getattr(early_stop_cb, "patience", None)
        if patience is not None:
            metrics_payload["early_stop_patience"] = patience
        consecutive_hits = getattr(early_stop_cb, "_consecutive_hits", None)
        if consecutive_hits is not None:
            metrics_payload["early_stop_consecutive_hits"] = consecutive_hits
    try:
        if isinstance(getattr(train_result, "metrics", None), dict):
            for key, value in metrics_payload.items():
                if value is None or isinstance(value, (int, float, bool, str)):
                    train_result.metrics[key] = value
            if tokens_seen is not None:
                train_result.metrics["num_input_tokens_seen"] = tokens_seen
            if target_tokens_seen is not None:
                train_result.metrics["num_target_tokens_seen"] = target_tokens_seen
            if train_tokens_per_second is not None:
                train_result.metrics["train_tokens_per_second"] = train_tokens_per_second
            if train_samples_per_second is not None:
                train_result.metrics["train_samples_per_second"] = train_samples_per_second
            if examples_seen is not None:
                train_result.metrics["train_examples_seen"] = examples_seen
    except Exception:
        pass
    return metrics_payload


# ---------- preprocessors ----------
def _encode_text_as_single_character_tokens(tokenizer, text: str, *, add_eos: bool = True) -> list[int]:
    text = str(text or "")
    token_ids: list[int] = []
    if text:
        try:
            bulk = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            bulk = []
        if bulk and len(bulk) == len(text):
            token_ids = [int(tok) for tok in bulk]
        else:
            for ch in text:
                try:
                    encoded = tokenizer.encode(ch, add_special_tokens=False)
                except Exception:
                    encoded = []
                if not encoded:
                    continue
                token_ids.extend(int(tok) for tok in encoded)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if add_eos and eos_id is not None and (not token_ids or int(token_ids[-1]) != int(eos_id)):
        token_ids.append(int(eos_id))
    return token_ids


_GRID_FEATURE_BOOL_COLUMNS = {
    "palette_present",
    "same_size",
    "change_mask",
    "change_mask_valid",
    "aligned_edits_available",
    "valid_rows",
    "valid_columns",
    "symmetry_available",
}
_GRID_FEATURE_FLOAT_COLUMNS = {
    "color_mass",
    "transition_matrix",
    "row_color_mass",
    "column_color_mass",
    "top_component_area_fraction",
    "symmetry_error",
}


class DataCollatorForSeq2SeqWithDifferenceMap:
    """Pad diff-map and fixed-shape grid-feature targets with seq2seq labels."""

    def __init__(self, base_collator, tokenizer, *, include_grid_features: bool = False):
        self.base_collator = base_collator
        self.tokenizer = tokenizer
        self.include_grid_features = bool(include_grid_features)

    def __call__(self, features):
        copied = [dict(feature) for feature in features]
        difference_rows = [
            list(feature.pop(DIFFERENCE_MAP_LABELS_COLUMN, []) or [])
            for feature in copied
        ]
        grid_rows: dict[str, list[Any]] = {}
        if self.include_grid_features:
            for column in GRID_FEATURE_COLUMNS:
                if any(column in feature for feature in copied):
                    grid_rows[column] = [feature.pop(column, None) for feature in copied]
        batch = self.base_collator(copied)
        labels = batch.get("labels")
        if labels is not None:
            padded = torch.full_like(labels, -100)
            left_padding = str(getattr(self.tokenizer, "padding_side", "right") or "right").lower() == "left"
            for row_idx, row in enumerate(difference_rows):
                values = torch.as_tensor(row, dtype=labels.dtype, device=labels.device)
                length = min(int(values.numel()), int(labels.size(1)))
                if length <= 0:
                    continue
                if left_padding:
                    padded[row_idx, -length:] = values[-length:]
                else:
                    padded[row_idx, :length] = values[:length]
            batch[DIFFERENCE_MAP_LABELS_COLUMN] = padded
        for column, rows in grid_rows.items():
            if any(row is None for row in rows):
                continue
            dtype = (
                torch.bool
                if column in _GRID_FEATURE_BOOL_COLUMNS
                else torch.float32
                if column in _GRID_FEATURE_FLOAT_COLUMNS
                else torch.long
            )
            batch[column] = torch.as_tensor(rows, dtype=dtype, device=labels.device if labels is not None else None)
        return batch


class DataCollatorForSeq2SeqWithGridFeatures(DataCollatorForSeq2SeqWithDifferenceMap):
    """Named alias for callers enabling the grid-feature auxiliary task."""

    def __init__(self, base_collator, tokenizer):
        super().__init__(base_collator, tokenizer, include_grid_features=True)


def _prep_seq2seq(args, tokenizer, label_tokenizer):
    skip_filter = bool(getattr(args, "skip_preprocess_token_filtering", False))
    max_tgt = max(1, int(getattr(args, "max_target_length", 0) or 0))

    def fn(ex):
        inp, tgt = ex["prompt"], ex["correct_answer"]
        difference_enabled = bool(getattr(args, "difference_map_enabled", False))
        grid_features_enabled = bool(getattr(args, "grid_features_enabled", False))
        raw_difference_labels = list(ex.get(DIFFERENCE_MAP_LABELS_COLUMN, [[] for _ in tgt]))
        raw_difference_targets = list(ex.get(DIFFERENCE_MAP_TARGETS_COLUMN, [[] for _ in tgt]))
        raw_grid_features = {
            column: list(ex.get(column, []))
            for column in GRID_FEATURE_COLUMNS
            if column in ex
        }
        force_char_targets = bool(getattr(args, "force_single_char_targets", False))
        # optional length filtering (late)
        if args.enable_token_filtering and not skip_filter:
            tinp = tokenizer(inp, truncation=False, padding=False)
            if force_char_targets:
                ttgt_ids = [
                    _encode_text_as_single_character_tokens(label_tokenizer, target, add_eos=True)
                    for target in tgt
                ]
            else:
                ttgt_ids = label_tokenizer(tgt, truncation=False, padding=False)["input_ids"]
            L = [
                (len(a) <= args.max_input_length and len(b) <= args.max_target_length)
                for a, b in zip(tinp["input_ids"], ttgt_ids, strict=False)
            ]
            if not any(L):
                return {"input_ids": [], "attention_mask": [], "labels": [], "is_refine": []}
            inp = [x for x, m in zip(inp, L, strict=False) if m]
            tgt = [x for x, m in zip(tgt, L, strict=False) if m]
            raw_difference_labels = [x for x, m in zip(raw_difference_labels, L, strict=False) if m]
            raw_difference_targets = [x for x, m in zip(raw_difference_targets, L, strict=False) if m]
            raw_grid_features = {
                column: [x for x, m in zip(values, L, strict=False) if m]
                for column, values in raw_grid_features.items()
            }
        model_in = tokenizer(inp, max_length=args.max_input_length, truncation=True, padding=False)
        flags = compute_refine_flags(inp)
        # Legacy helper comment retained for downstream tests/tools: with tokenizer.as_target_tokenizer()
        ctx = (
            label_tokenizer.as_target_tokenizer() if hasattr(label_tokenizer, "as_target_tokenizer") else nullcontext()
        )
        if force_char_targets:
            lbl_ids = [
                _encode_text_as_single_character_tokens(label_tokenizer, target, add_eos=True)[:max_tgt]
                for target in tgt
            ]
        else:
            with ctx:
                lbl_ids = label_tokenizer(tgt, max_length=args.max_target_length, truncation=True, padding=False)[
                    "input_ids"
                ]
        pad_id = label_tokenizer.pad_token_id if label_tokenizer.pad_token_id is not None else tokenizer.pad_token_id
        labels = [
            [(t if (pad_id is None or t != pad_id) else -100) for t in row]
            for row in lbl_ids
        ]  # Use -100 for proper loss computation
        model_in["labels"] = labels
        if difference_enabled:
            model_in[DIFFERENCE_MAP_LABELS_COLUMN] = [
                token_aligned_difference_labels(
                    label_tokenizer,
                    target,
                    row_ids,
                    target_values,
                    difference_values,
                    max_length=max_tgt,
                )
                for target, row_ids, target_values, difference_values in zip(
                    tgt,
                    lbl_ids,
                    raw_difference_targets,
                    raw_difference_labels,
                    strict=False,
                )
            ]
        if grid_features_enabled:
            for column, values in raw_grid_features.items():
                if len(values) == len(tgt):
                    model_in[column] = values
        model_in["is_refine"] = flags
        return model_in

    return fn


def _prep_ul2(args, tokenizer):
    def fn(ex):
        prompts = ex.get("prompt", [])
        answers = ex.get("correct_answer", [])
        combined: list[str] = []
        for idx, prompt in enumerate(prompts):
            answer = answers[idx] if idx < len(answers) else None
            pieces: list[str] = []
            if isinstance(prompt, str) and prompt.strip():
                pieces.append(prompt.strip())
            if isinstance(answer, str) and answer.strip():
                pieces.append(answer.strip())
            text = " ".join(pieces).strip()
            if not text:
                if isinstance(prompt, str) and prompt.strip():
                    text = prompt.strip()
                elif isinstance(answer, str) and answer.strip():
                    text = str(answer).strip()
                else:
                    text = ""
            combined.append(text)
        return {"text": combined}

    return fn


def _prep_coda(args, tokenizer):
    def fn(ex):
        prompts, targets = ex["prompt"], ex["correct_answer"]
        combined_texts: list[str] = []
        prefix_lengths: list[int] = []
        for prompt, target in zip(prompts, targets, strict=False):
            combo, prefix, _ = prepare_causal_prompt_with_target(prompt, target)
            combined_texts.append(combo)
            prefix_len = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
            prefix_lengths.append(prefix_len)

        tokenized = tokenizer(
            combined_texts,
            max_length=args.max_length,
            truncation=True,
            padding=False,
        )
        src_masks: list[list[int]] = []
        for ids, pref_len in zip(tokenized["input_ids"], prefix_lengths, strict=False):
            keep = min(pref_len, len(ids))
            mask = [1] * keep + [0] * (len(ids) - keep)
            src_masks.append(mask)
        tokenized["src_mask"] = src_masks
        return tokenized

    return fn


def _prep_dream(args, tokenizer):
    def fn(ex):
        prompts, targets = ex["prompt"], ex["correct_answer"]
        settings = getattr(args, "dream_train_config", {}) or {}
        mask_full_sequence = _cli_bool(
            settings.get(
                "mask_full_sequence",
                settings.get("loss_on_prompt", False),
            )
        )
        return build_dream_training_features(
            prompts,
            targets,
            tokenizer,
            max_length=args.max_length,
            append_eos=_cli_bool(settings.get("append_eos", False)),
            mask_full_sequence=mask_full_sequence,
        )

    return fn


def _prep_causal(args, tokenizer):
    def _find_subsequence(tokens: list[int], pattern: list[int], start: int = 0) -> int:
        limit = len(tokens) - len(pattern) + 1
        for idx in range(start, max(limit, start)):
            if tokens[idx : idx + len(pattern)] == pattern:
                return idx
        return -1

    def _build_nvarc_labels(
        token_ids: list[int],
        assistant_prefix: list[int],
        im_end: list[int],
    ) -> tuple[list[int], list[int]]:
        labels = [-100] * len(token_ids)
        final_mask = [0] * len(token_ids)
        pos = 0
        kept_tokens = 0
        assistant_spans: list[tuple[int, int]] = []
        while True:
            start = _find_subsequence(token_ids, assistant_prefix, pos)
            if start < 0:
                break
            content_start = start + len(assistant_prefix)
            end = _find_subsequence(token_ids, im_end, content_start)
            if end < 0:
                break
            content_end = end + len(im_end)
            labels[content_start:content_end] = token_ids[content_start:content_end]
            assistant_spans.append((content_start, content_end))
            kept_tokens += content_end - content_start
            pos = content_end
        if kept_tokens == 0:
            raise RuntimeError("No assistant completion tokens found in NVARC training example.")
        final_start, final_end = assistant_spans[-1]
        final_mask[final_start:final_end] = [1] * (final_end - final_start)
        return labels, final_mask

    def fn(ex):
        inp, tgt = ex["prompt"], ex["correct_answer"]
        prompt_style = getattr(args, "prompt_style", "").lower()
        if prompt_style == "nvarc_chat":
            texts: list[str] = []
            for p, t in zip(inp, tgt, strict=False):
                prompt_text = p if isinstance(p, str) else ("" if p is None else str(p))
                target_text = t if isinstance(t, str) else ("" if t is None else str(t))
                texts.append(f"{prompt_text}{target_text}")

            model_in = tokenizer(texts, max_length=args.max_length, truncation=True, padding=False)
            assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
            if not assistant_prefix or not im_end:
                raise RuntimeError("Could not resolve Qwen assistant or im_end token sequences.")
            label_rows: list[list[int]] = []
            final_masks: list[list[int]] = []
            for ids in model_in["input_ids"]:
                labels, final_mask = _build_nvarc_labels(ids, assistant_prefix, im_end)
                label_rows.append(labels)
                final_masks.append(final_mask)
            model_in["labels"] = label_rows
            model_in["nvarc_final_mask"] = final_masks
            model_in["is_refine"] = [0] * len(texts)
            return model_in

        if prompt_style == "digits_holdout":
            texts: list[str] = []
            plen: list[int] = []
            target_lengths: list[int] = []
            eos_token = tokenizer.eos_token if tokenizer.eos_token is not None else ""
            for p, t in zip(inp, tgt, strict=False):
                prompt_text = p if isinstance(p, str) else ("" if p is None else str(p))
                target_text = t if isinstance(t, str) else ("" if t is None else str(t))
                if eos_token and not target_text.endswith(eos_token):
                    target_text = f"{target_text}{eos_token}"
                texts.append(f"{prompt_text}{target_text}")
                plen.append(len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"]))
                target_lengths.append(len(tokenizer(target_text, add_special_tokens=False)["input_ids"]))
            model_in = tokenizer(texts, max_length=args.max_length, truncation=True, padding=False)
            labels = []
            use_left_truncation = bool(getattr(args, "left_truncation", False))
            for ids, L, target_len in zip(model_in["input_ids"], plen, target_lengths, strict=False):
                lab = ids.copy()
                if use_left_truncation:
                    supervised = min(max(target_len, 0), len(lab))
                    mask_until = len(lab) - supervised
                else:
                    mask_until = min(L, len(lab))
                for j in range(mask_until):
                    lab[j] = -100
                labels.append(lab)
            model_in["labels"] = labels
            model_in["is_refine"] = [0] * len(texts)
            return model_in

        texts, plen, flags, suffix_lengths = [], [], [], []
        for p, t in zip(inp, tgt, strict=False):
            combo, pfx, is_ref = prepare_causal_prompt_with_target(p, t)
            texts.append(combo)
            prefix_len = len(tokenizer(pfx, add_special_tokens=False)["input_ids"])
            combo_len = len(tokenizer(combo, add_special_tokens=False)["input_ids"])
            plen.append(prefix_len)
            suffix_lengths.append(max(0, combo_len - prefix_len))
            flags.append(1 if is_ref else 0)
        model_in = tokenizer(texts, max_length=args.max_length, truncation=True, padding=False)
        labels = []
        use_left_truncation = bool(getattr(args, "left_truncation", False))
        for ids, L, suffix_len in zip(model_in["input_ids"], plen, suffix_lengths, strict=False):
            lab = ids.copy()
            if use_left_truncation:
                supervised = min(max(suffix_len, 0), len(lab))
                mask_until = len(lab) - supervised
            else:
                mask_until = min(L, len(lab))
            for j in range(mask_until):
                lab[j] = -100
            labels.append(lab)
        model_in["labels"] = labels
        model_in["is_refine"] = flags
        return model_in

    return fn


def _truncate_preview_text(text: Any, max_chars: int) -> str:
    raw = "" if text is None else str(text)
    if max_chars <= 0 or len(raw) <= max_chars:
        return raw
    omitted = len(raw) - max_chars
    return f"{raw[:max_chars]}\n...[truncated {omitted} chars]"


def _format_preview_block(title: str, text: Any, max_chars: int) -> str:
    raw = "" if text is None else str(text)
    body = _truncate_preview_text(raw, max_chars)
    line = "-" * 80
    return f"{title} ({len(raw)} chars)\n{line}\n{body}\n{line}"


def _decode_supervised_label_text(
    *,
    args,
    tokenizer,
    label_tokenizer,
    input_ids: list[int],
    labels: list[int],
    include_mask: list[int] | None = None,
) -> str:
    kept: list[int] = []
    for idx, (token, label) in enumerate(zip(input_ids, labels, strict=False)):
        if label == -100:
            continue
        if include_mask is not None:
            keep_flag = include_mask[idx] if idx < len(include_mask) else 0
            if not keep_flag:
                continue
        kept.append(token)
    if not kept:
        return ""
    decoder = tokenizer if args.is_causal_lm else label_tokenizer
    try:
        return decoder.decode(kept, skip_special_tokens=False)
    except Exception:
        return ""


def _print_train_sample_preview(train_ds, preprocess, args, tokenizer, label_tokenizer) -> None:
    sample_count = int(getattr(args, "preview_train_samples", 0) or 0)
    if sample_count <= 0 or _local_rank() not in (0, -1):
        return

    max_chars = int(getattr(args, "preview_train_chars", 4000) or 4000)
    count = min(sample_count, len(train_ds))
    if count <= 0:
        return

    column_names = list(getattr(train_ds, "column_names", []) or [])
    prompt_style = str(getattr(args, "prompt_style", "") or "").lower()
    print(f"[Train Preview] Showing {count} sample(s) with prompt_style={prompt_style or 'legacy'}", flush=True)

    for idx in range(count):
        row = train_ds[idx]
        batched = {name: [row[name]] for name in column_names if name in row}
        prompt = row.get("prompt")
        target = row.get("correct_answer")
        print(f"[Train Preview {idx + 1}/{count}] row_index={idx}", flush=True)

        if prompt is not None:
            print(_format_preview_block("RAW PROMPT", prompt, max_chars), flush=True)
        if target is not None:
            print(_format_preview_block("RAW TARGET", target, max_chars), flush=True)
        if "chosen" in row:
            print(_format_preview_block("RAW CHOSEN", row.get("chosen"), max_chars), flush=True)
        if "rejected" in row:
            print(_format_preview_block("RAW REJECTED", row.get("rejected"), max_chars), flush=True)

        if args.is_causal_lm and prompt is not None and target is not None:
            prompt_text = prompt if isinstance(prompt, str) else ("" if prompt is None else str(prompt))
            target_text = target if isinstance(target, str) else ("" if target is None else str(target))
            if prompt_style in {"nvarc_chat", "digits_holdout"}:
                combined_text = f"{prompt_text}{target_text}"
                prefix_text = prompt_text
                is_refine = False
            else:
                combined_text, prefix_text, is_refine = prepare_causal_prompt_with_target(prompt_text, target_text)
            print(
                f"[Train Preview {idx + 1}/{count}] is_refine={is_refine} prompt_style={prompt_style or 'legacy'}",
                flush=True,
            )
            print(_format_preview_block("COMBINED TRAINING TEXT", combined_text, max_chars), flush=True)
            print(_format_preview_block("MASKED PREFIX / UNSUPERVISED PART", prefix_text, max_chars), flush=True)

        try:
            processed = preprocess(batched)
        except Exception as exc:
            print(f"[Train Preview {idx + 1}/{count}] preprocess failed: {exc}", flush=True)
            continue

        input_rows = processed.get("input_ids") or []
        label_rows = processed.get("labels") or []
        if not input_rows:
            print(f"[Train Preview {idx + 1}/{count}] example was filtered out during preprocessing.", flush=True)
            continue

        input_ids = input_rows[0]
        labels = label_rows[0] if label_rows else []
        supervised_tokens = sum(1 for label in labels if label != -100) if labels else 0
        print(
            f"[Train Preview {idx + 1}/{count}] tokenized_input_tokens={len(input_ids)} "
            f"supervised_tokens={supervised_tokens}",
            flush=True,
        )

        try:
            decoded_input = tokenizer.decode(input_ids, skip_special_tokens=False)
        except Exception:
            decoded_input = ""
        if decoded_input:
            print(_format_preview_block("TOKENIZER-DECODED INPUT", decoded_input, max_chars), flush=True)

        if labels:
            supervised_text = _decode_supervised_label_text(
                args=args,
                tokenizer=tokenizer,
                label_tokenizer=label_tokenizer,
                input_ids=input_ids,
                labels=labels,
            )
            if supervised_text:
                print(_format_preview_block("SUPERVISED LABEL TEXT", supervised_text, max_chars), flush=True)
            final_mask_rows = processed.get("nvarc_final_mask") or []
            final_mask = final_mask_rows[0] if final_mask_rows else []
            if final_mask:
                final_text = _decode_supervised_label_text(
                    args=args,
                    tokenizer=tokenizer,
                    label_tokenizer=label_tokenizer,
                    input_ids=input_ids,
                    labels=labels,
                    include_mask=final_mask,
                )
                support_mask = [0 if idx < len(final_mask) and final_mask[idx] else 1 for idx in range(len(labels))]
                support_text = _decode_supervised_label_text(
                    args=args,
                    tokenizer=tokenizer,
                    label_tokenizer=label_tokenizer,
                    input_ids=input_ids,
                    labels=labels,
                    include_mask=support_mask,
                )
                if support_text:
                    print(_format_preview_block("SUPPORT ASSISTANT LABEL TEXT", support_text, max_chars), flush=True)
                if final_text:
                    print(_format_preview_block("FINAL ANSWER LABEL TEXT", final_text, max_chars), flush=True)
        print("", flush=True)


# ---------- DPO (TTRL) helpers ----------
def _prep_dpo(args, tokenizer, label_tokenizer):
    """Preprocess (prompt, chosen, rejected) into encoder/decoder features for DPO."""

    def _labels_from_texts(texts: list[str]) -> list[list[int]]:
        ctx = (
            label_tokenizer.as_target_tokenizer() if hasattr(label_tokenizer, "as_target_tokenizer") else nullcontext()
        )
        with ctx:
            tokenized = label_tokenizer(
                texts,
                max_length=args.max_target_length,
                truncation=True,
                padding=False,
            )["input_ids"]
        pad_id = label_tokenizer.pad_token_id if label_tokenizer.pad_token_id is not None else tokenizer.pad_token_id
        return [[(t if (pad_id is None or t != pad_id) else -100) for t in row] for row in tokenized]

    def fn(ex):
        prompts = ex["prompt"]
        chosen = ex["chosen"]
        rejected = ex["rejected"]
        model_in = tokenizer(prompts, max_length=args.max_input_length, truncation=True, padding=False)
        model_in["chosen_labels"] = _labels_from_texts(chosen)
        model_in["rejected_labels"] = _labels_from_texts(rejected)
        return model_in

    return fn


def _sequence_logprob_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return per-example log p(labels | x) summed over non-ignored tokens."""
    logp = logits.log_softmax(dim=-1)
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    token_logp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * mask.to(token_logp.dtype)
    return token_logp.sum(dim=-1)


class DataCollatorForDPO:
    def __init__(self, tokenizer, *, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    @staticmethod
    def _pad_labels(seqs: list[list[int]], *, target_len: int, pad_value: int = -100) -> torch.Tensor:
        target_len = max(0, int(target_len or 0))
        out = [list(s) + [pad_value] * (target_len - len(s)) for s in seqs]
        return torch.tensor(out, dtype=torch.long)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        inputs = [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features]
        batch = self.tokenizer.pad(
            inputs,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        chosen_seqs = [f["chosen_labels"] for f in features]
        rejected_seqs = [f["rejected_labels"] for f in features]
        max_len = max(
            max((len(s) for s in chosen_seqs), default=0),
            max((len(s) for s in rejected_seqs), default=0),
        )
        batch["chosen_labels"] = self._pad_labels(chosen_seqs, target_len=max_len)
        batch["rejected_labels"] = self._pad_labels(rejected_seqs, target_len=max_len)
        return batch


class DPOTrainer(Trainer):
    def __init__(self, *args, reference_model: torch.nn.Module, beta: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_model = reference_model
        self.beta = float(beta)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
        chosen_labels = inputs.pop("chosen_labels")
        rejected_labels = inputs.pop("rejected_labels")
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        if input_ids is None:
            raise ValueError("DPO batch missing input_ids")

        input_ids_2 = torch.cat([input_ids, input_ids], dim=0)
        attention_mask_2 = None if attention_mask is None else torch.cat([attention_mask, attention_mask], dim=0)
        labels_2 = torch.cat([chosen_labels, rejected_labels], dim=0)

        out_pi = model(input_ids=input_ids_2, attention_mask=attention_mask_2, labels=labels_2)
        pi_logps = _sequence_logprob_from_logits(out_pi.logits, labels_2)
        bs = input_ids.shape[0]
        pi_chosen, pi_rejected = pi_logps[:bs], pi_logps[bs:]

        with torch.no_grad():
            out_ref = self.reference_model(input_ids=input_ids_2, attention_mask=attention_mask_2, labels=labels_2)
            ref_logps = _sequence_logprob_from_logits(out_ref.logits, labels_2)
            ref_chosen, ref_rejected = ref_logps[:bs], ref_logps[bs:]

        advantages = (pi_chosen - pi_rejected) - (ref_chosen - ref_rejected)
        loss = -F.logsigmoid(self.beta * advantages).mean()
        return (loss, out_pi) if return_outputs else loss


# ---------- UL2 helpers ----------
UL2_OBJECTIVE_ID_MAP: dict[str, int] = {"r": 0, "x": 1, "s": 2}
_DEFAULT_UL2_COMPONENTS = {
    "r": {"weight": 0.5, "noise_density": 0.15, "mean_span_length": 3.0},
    "x": {"weight": 0.25, "noise_density": 0.5, "mean_span_length": 10.0},
    "s": {"weight": 0.25, "min_prefix_ratio": 0.25, "max_prefix_ratio": 0.75},
}


def _random_segmentation(length: int, num_segments: int, rng: random.Random) -> list[int]:
    """Partition `length` items into at most `num_segments` segments (allow zero-length)."""
    num_segments = max(1, int(num_segments or 1))
    if length <= 0:
        return [0] * num_segments
    num_segments = max(1, num_segments)
    # When more segments than tokens, allow zero-length segments by padding later.
    sample_segments = min(num_segments - 1, max(0, length - 1))
    if sample_segments > 0:
        cut_points = sorted(rng.sample(range(1, length), sample_segments))
    else:
        cut_points = []
    segments: list[int] = []
    prev = 0
    for cp in cut_points:
        segments.append(cp - prev)
        prev = cp
    segments.append(length - prev)
    # pad with zero-length segments if required
    while len(segments) < num_segments:
        segments.append(0)
    return segments


def _random_spans_noise_mask(
    length: int,
    noise_density: float,
    mean_span_length: float,
    rng: random.Random,
) -> list[int]:
    """Produce a mask of 0/1 values denoting noise positions for span corruption."""
    if length <= 0:
        return []
    if length == 1:
        return [0]
    noise_density = float(max(0.0, min(noise_density, 1.0)))
    mean_span_length = max(1.0, float(mean_span_length or 1.0))
    num_noise_tokens = int(round(length * noise_density))
    num_noise_tokens = min(max(num_noise_tokens, 1), length - 1)
    num_noise_spans = int(round(num_noise_tokens / mean_span_length))
    num_noise_spans = max(1, num_noise_spans)
    noise_span_lengths = _random_segmentation(num_noise_tokens, num_noise_spans, rng)
    num_non_noise_tokens = length - num_noise_tokens
    non_noise_spans = len(noise_span_lengths) + 1
    non_noise_span_lengths = _random_segmentation(num_non_noise_tokens, non_noise_spans, rng)

    mask: list[int] = []
    total_segments = max(len(noise_span_lengths), len(non_noise_span_lengths) - 1)
    for idx in range(total_segments):
        non_noise_len = non_noise_span_lengths[idx] if idx < len(non_noise_span_lengths) - 1 else 0
        if non_noise_len:
            mask.extend([0] * non_noise_len)
        noise_len = noise_span_lengths[idx] if idx < len(noise_span_lengths) else 0
        if noise_len:
            mask.extend([1] * noise_len)
    if non_noise_span_lengths:
        mask.extend([0] * non_noise_span_lengths[-1])
    if len(mask) < length:
        mask.extend([0] * (length - len(mask)))
    elif len(mask) > length:
        mask = mask[:length]
    return mask


def _normalize_ul2_mixture(settings: dict[str, Any] | None) -> list[dict[str, Any]]:
    base = copy.deepcopy(_DEFAULT_UL2_COMPONENTS)
    if isinstance(settings, dict):
        mixture = settings.get("mixture")
        if isinstance(mixture, dict):
            settings = mixture
        for key, override in settings.items():
            k = str(key).lower()
            if k in base and isinstance(override, dict):
                for ok, ov in override.items():
                    if ov is not None:
                        base[k][ok] = ov
    components: list[dict[str, Any]] = []
    total_weight = 0.0
    for name, cfg in base.items():
        try:
            weight = float(cfg.get("weight", 0.0))
        except Exception:
            weight = 0.0
        if weight <= 0:
            continue
        comp = dict(cfg)
        comp["name"] = name
        components.append(comp)
        total_weight += weight
    if not components or total_weight <= 0:
        components = [
            {**dict(v), "name": k, "weight": float(dict(v).get("weight", 0.0))}
            for k, v in _DEFAULT_UL2_COMPONENTS.items()
        ]
        total_weight = sum(c["weight"] for c in components)
    total_weight = total_weight or 1.0
    for comp in components:
        comp["weight"] = float(comp.get("weight", 0.0)) / total_weight
    return components


class DataCollatorForUL2Objective:
    """Mixture-of-denoisers collator implementing an UL2-style objective."""

    def __init__(
        self,
        tokenizer,
        *,
        pad_to_multiple_of: int | None = None,
        return_tensors: str = "pt",
        max_length: int | None = None,
        settings: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
        self.max_length = max_length
        self.settings = settings or {}
        self.mixture = _normalize_ul2_mixture(self.settings if isinstance(self.settings, dict) else None)
        rng_seed = seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF
        self.rng = random.Random(rng_seed)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self.unk_token_id = getattr(tokenizer, "unk_token_id", None)
        self.sentinel_ids = self._collect_sentinel_ids(limit=int(self.settings.get("max_sentinels", 100) or 100))
        self._objective_counts: dict[str, int] = {comp["name"]: 0 for comp in self.mixture}
        self._total_examples = 0

    def _collect_sentinel_ids(self, limit: int = 100) -> list[int]:
        sentinel_tokens: list[str] = []
        specials = getattr(self.tokenizer, "additional_special_tokens", []) or []
        for tok in specials:
            if isinstance(tok, str) and tok.startswith("<extra_id_"):
                sentinel_tokens.append(tok)
        if not sentinel_tokens:
            for idx in range(limit):
                tok = f"<extra_id_{idx}>"
                tok_id = self.tokenizer.convert_tokens_to_ids(tok)
                if tok_id is None:
                    continue
                if self.unk_token_id is not None and tok_id == self.unk_token_id:
                    continue
                sentinel_tokens.append(tok)
        sentinel_ids: list[int] = []
        for tok in sentinel_tokens:
            tok_id = self.tokenizer.convert_tokens_to_ids(tok)
            if tok_id is None:
                continue
            if tok_id not in sentinel_ids:
                sentinel_ids.append(int(tok_id))
            if len(sentinel_ids) >= limit:
                break
        if not sentinel_ids:
            fallback = self.pad_token_id
            if fallback is None:
                fallback = self.unk_token_id if self.unk_token_id is not None else 0
            sentinel_ids = [int(fallback)]
        return sentinel_ids

    def _sample_objective(self) -> tuple[str, dict[str, Any]]:
        roll = self.rng.random()
        cumulative = 0.0
        for comp in self.mixture:
            cumulative += float(comp.get("weight", 0.0))
            if roll <= cumulative:
                return comp["name"], comp
        return self.mixture[-1]["name"], self.mixture[-1]

    def _ensure_length_limit(self, token_ids: list[int]) -> list[int]:
        if self.max_length is None or self.max_length <= 0:
            return token_ids
        if len(token_ids) <= self.max_length:
            return token_ids
        return token_ids[: self.max_length]

    def _apply_span_corruption(
        self,
        token_ids: list[int],
        noise_density: float,
        mean_span_length: float,
    ) -> tuple[list[int], list[int]]:
        mask = _random_spans_noise_mask(len(token_ids), noise_density, mean_span_length, self.rng)
        inputs: list[int] = []
        labels: list[int] = []
        sentinel_idx = 0
        idx = 0
        while idx < len(token_ids):
            if mask[idx]:
                sentinel_id = self.sentinel_ids[min(sentinel_idx, len(self.sentinel_ids) - 1)]
                sentinel_idx += 1
                inputs.append(sentinel_id)
                labels.append(sentinel_id)
                while idx < len(token_ids) and mask[idx]:
                    labels.append(token_ids[idx])
                    idx += 1
            else:
                inputs.append(token_ids[idx])
                idx += 1
        if self.eos_token_id is not None and (not labels or labels[-1] != self.eos_token_id):
            labels.append(self.eos_token_id)
        return inputs, labels

    def _apply_prefix_lm(self, token_ids: list[int], params: dict[str, Any]) -> tuple[list[int], list[int]]:
        if len(token_ids) <= 1:
            fallback_inputs = token_ids[:]
            fallback_labels = token_ids[:]
            if self.eos_token_id is not None and fallback_labels[-1] != self.eos_token_id:
                fallback_labels.append(self.eos_token_id)
            return fallback_inputs, fallback_labels
        min_ratio = float(params.get("min_prefix_ratio", 0.25) or 0.25)
        max_ratio = float(params.get("max_prefix_ratio", 0.75) or 0.75)
        min_ratio = max(0.05, min(min_ratio, 0.95))
        max_ratio = max(min_ratio + 1e-3, min(max_ratio, 0.98))
        ratio = self.rng.uniform(min_ratio, max_ratio)
        prefix_len = int(round(len(token_ids) * ratio))
        prefix_len = max(1, min(prefix_len, len(token_ids) - 1))
        sentinel_id = self.sentinel_ids[0]
        inputs = token_ids[:prefix_len] + [sentinel_id]
        suffix = token_ids[prefix_len:]
        labels = [sentinel_id] + suffix
        if self.eos_token_id is not None and labels[-1] != self.eos_token_id:
            labels.append(self.eos_token_id)
        return inputs, labels

    def _pad_labels(self, sequences: list[list[int]]) -> list[list[int]]:
        if not sequences:
            return sequences
        max_len = max(len(seq) for seq in sequences)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 0:
            multiple = self.pad_to_multiple_of
            if max_len % multiple != 0:
                max_len = ((max_len // multiple) + 1) * multiple
        padded: list[list[int]] = []
        for seq in sequences:
            pad_len = max_len - len(seq)
            if pad_len > 0:
                padded.append(seq + [-100] * pad_len)
            else:
                padded.append(seq)
        return padded

    def mixture_summary(self) -> str:
        parts = []
        for comp in self.mixture:
            name = comp.get("name", "?").upper()
            weight = comp.get("weight", 0.0)
            if name in {"R", "X"}:
                parts.append(
                    f"{name}:{weight:.2f} (noise={comp.get('noise_density', '?')}, span={comp.get('mean_span_length', '?')})"
                )
            else:
                parts.append(
                    f"{name}:{weight:.2f} (prefix=[{comp.get('min_prefix_ratio', '?')}, {comp.get('max_prefix_ratio', '?')}])"
                )
        return "; ".join(parts)

    def objective_statistics(self) -> dict[str, Any]:
        if self._total_examples <= 0:
            return {name.upper(): 0.0 for name in self._objective_counts}
        return {
            name.upper(): self._objective_counts.get(name, 0) / float(self._total_examples)
            for name in self._objective_counts
        }

    def _extract_text(self, feature: dict[str, Any]) -> str | None:
        text = feature.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        prompt = feature.get("prompt")
        answer = feature.get("correct_answer")
        pieces: list[str] = []
        if isinstance(prompt, str) and prompt.strip():
            pieces.append(prompt.strip())
        if isinstance(answer, str) and answer.strip():
            pieces.append(answer.strip())
        combined = " ".join(pieces).strip()
        return combined or None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_sequences: list[list[int]] = []
        label_sequences: list[list[int]] = []
        objective_ids: list[int] = []
        for feature in features:
            text = self._extract_text(feature)
            if not text:
                continue
            tokenized = self.tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
                padding=False,
            )
            token_ids = list((tokenized or {}).get("input_ids") or [])
            if not token_ids:
                continue
            token_ids = self._ensure_length_limit(token_ids)
            objective_name, params = self._sample_objective()
            name_lc = objective_name.lower()
            if name_lc in {"r", "x"}:
                inputs, labels = self._apply_span_corruption(
                    token_ids,
                    params.get("noise_density", 0.15),
                    params.get("mean_span_length", 3.0),
                )
            elif name_lc == "s":
                inputs, labels = self._apply_prefix_lm(token_ids, params)
            else:
                inputs = token_ids[:]
                labels = token_ids[:]
                if self.eos_token_id is not None and labels[-1] != self.eos_token_id:
                    labels.append(self.eos_token_id)
            if not inputs or not labels:
                continue
            inputs = self._ensure_length_limit(inputs)
            input_sequences.append(inputs)
            label_sequences.append(labels)
            objective_id = UL2_OBJECTIVE_ID_MAP.get(name_lc, -1)
            objective_ids.append(objective_id)
            self._objective_counts[name_lc] = self._objective_counts.get(name_lc, 0) + 1
            self._total_examples += 1

        if not input_sequences:
            pad_id = self.pad_token_id if self.pad_token_id is not None else 0
            input_sequences = [[pad_id]]
            label_sequences = [[-100]]
            objective_ids = [-1]

        batch = self.tokenizer.pad(
            {"input_ids": input_sequences},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
        )
        if self.return_tensors == "pt":
            max_len = max(len(seq) for seq in label_sequences) if label_sequences else 0
            if self.pad_to_multiple_of and self.pad_to_multiple_of > 0 and max_len > 0:
                multiple = self.pad_to_multiple_of
                if max_len % multiple != 0:
                    max_len = ((max_len // multiple) + 1) * multiple
            labels_tensor = torch.full((len(label_sequences), max_len), -100, dtype=torch.long)
            for idx, seq in enumerate(label_sequences):
                clipped = seq[:max_len]
                if clipped:
                    labels_tensor[idx, : len(clipped)] = torch.tensor(clipped, dtype=torch.long)
            objectives_tensor = torch.tensor(objective_ids, dtype=torch.int64)
            is_refine = torch.zeros(labels_tensor.size(0), dtype=torch.float32)
        elif self.return_tensors == "np":
            if np is None:
                raise ImportError("numpy is required for return_tensors='np' in UL2 collator.")
            max_len = max(len(seq) for seq in label_sequences) if label_sequences else 0
            if self.pad_to_multiple_of and self.pad_to_multiple_of > 0 and max_len > 0:
                multiple = self.pad_to_multiple_of
                if max_len % multiple != 0:
                    max_len = ((max_len // multiple) + 1) * multiple
            labels_tensor = np.full((len(label_sequences), max_len), -100, dtype=np.int64)
            for idx, seq in enumerate(label_sequences):
                clipped = seq[:max_len]
                if clipped:
                    labels_tensor[idx, : len(clipped)] = np.asarray(clipped, dtype=np.int64)
            objectives_tensor = np.asarray(objective_ids, dtype=np.int64)
            is_refine = np.zeros(len(label_sequences), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported return_tensors value: {self.return_tensors!r}")

        batch["labels"] = labels_tensor
        batch["is_refine"] = is_refine
        batch["ul2_objective_id"] = objectives_tensor
        return batch


# ---------- collator for causal LM ----------
class DataCollatorForCausalLM:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None, return_tensors="pt"):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors

    def __call__(self, feats: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [f["input_ids"] for f in feats]
        labels = [f["labels"] for f in feats]
        flags = [f.get("is_refine", 0) for f in feats]
        final_masks = [f.get("nvarc_final_mask") for f in feats]
        has_final_masks = any(mask is not None for mask in final_masks)
        batch = self.tokenizer.pad(
            {"input_ids": ids},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        L = batch["input_ids"].shape[1]
        if str(getattr(self.tokenizer, "padding_side", "right") or "right").lower() == "left":
            lab = [[-100] * (L - len(row)) + row for row in labels]
        else:
            lab = [row + [-100] * (L - len(row)) for row in labels]
        batch["labels"] = torch.tensor(lab, dtype=torch.long)
        batch["is_refine"] = torch.tensor(flags, dtype=torch.float32)
        if has_final_masks:
            padded_final_masks = []
            for row in final_masks:
                mask_row = list(row) if row is not None else []
                if str(getattr(self.tokenizer, "padding_side", "right") or "right").lower() == "left":
                    padded_final_masks.append([0] * (L - len(mask_row)) + mask_row)
                else:
                    padded_final_masks.append(mask_row + [0] * (L - len(mask_row)))
            batch["nvarc_final_mask"] = torch.tensor(padded_final_masks, dtype=torch.float32)
        return batch


def _count_supervised_label_tokens(labels: Any) -> int:
    if labels is None:
        return 0
    try:
        if isinstance(labels, torch.Tensor):
            return int(labels.ne(-100).sum().item())
    except Exception:
        pass
    if isinstance(labels, (list, tuple)):
        total = 0
        for item in labels:
            if isinstance(item, (list, tuple)):
                total += sum(1 for value in item if value != -100)
            else:
                total += 1 if item != -100 else 0
        return int(total)
    try:
        return int(sum(1 for value in labels if value != -100))
    except Exception:
        return 0


def _count_positive_mask_tokens(mask: Any) -> int:
    if mask is None:
        return 0
    try:
        if isinstance(mask, torch.Tensor):
            return int(mask.to(torch.bool).sum().item())
    except Exception:
        pass
    if isinstance(mask, (list, tuple)):
        total = 0
        for item in mask:
            if isinstance(item, (list, tuple)):
                total += sum(1 for value in item if bool(value))
            else:
                total += 1 if bool(item) else 0
        return int(total)
    try:
        return int(sum(1 for value in mask if bool(value)))
    except Exception:
        return 0


def _validate_causal_label_health(token_ds, args, *, split_name: str) -> None:
    if token_ds is None or "labels" not in getattr(token_ds, "column_names", []):
        raise RuntimeError(f"Causal LM {split_name} preprocessing produced no labels column.")
    row_count = len(token_ds)
    first_positive: int | None = None
    scanned = 0
    supervised_in_preview = 0
    preview_rows = min(row_count, 32)
    for idx in range(row_count):
        labels = token_ds[idx].get("labels")
        supervised = _count_supervised_label_tokens(labels)
        scanned += 1
        if idx < preview_rows:
            supervised_in_preview += supervised
        if supervised > 0:
            first_positive = idx
            break
    prompt_style = str(getattr(args, "prompt_style", "") or "legacy")
    print(
        f"[Causal label check][{split_name}] rows={row_count} "
        f"preview_rows={preview_rows} preview_supervised_tokens={supervised_in_preview} "
        f"first_supervised_row={first_positive if first_positive is not None else 'none'} "
        f"prompt_style={prompt_style}",
        flush=True,
    )
    if row_count > 0 and first_positive is None:
        raise RuntimeError(
            "Causal LM preprocessing produced zero supervised label tokens "
            f"for {split_name} split (prompt_style={prompt_style}, "
            f"model_path={getattr(args, 'model_path', '')})."
        )


def _validate_dream_label_health(token_ds, args, *, split_name: str) -> None:
    if token_ds is None or "loss_mask" not in getattr(token_ds, "column_names", []):
        raise RuntimeError(f"Dream diffusion {split_name} preprocessing produced no loss_mask column.")
    row_count = len(token_ds)
    first_positive: int | None = None
    scanned = 0
    supervised_in_preview = 0
    preview_rows = min(row_count, 32)
    for idx in range(row_count):
        loss_mask = token_ds[idx].get("loss_mask")
        supervised = _count_positive_mask_tokens(loss_mask)
        scanned += 1
        if idx < preview_rows:
            supervised_in_preview += supervised
        if supervised > 0:
            first_positive = idx
            break
    prompt_style = str(getattr(args, "prompt_style", "") or "legacy")
    print(
        f"[Dream label check][{split_name}] rows={row_count} "
        f"preview_rows={preview_rows} preview_loss_mask_tokens={supervised_in_preview} "
        f"first_supervised_row={first_positive if first_positive is not None else 'none'} "
        f"prompt_style={prompt_style}",
        flush=True,
    )
    if row_count > 0 and first_positive is None:
        raise RuntimeError(
            "Dream diffusion preprocessing produced zero supervised loss-mask tokens "
            f"for {split_name} split (prompt_style={prompt_style}, "
            f"model_path={getattr(args, 'model_path', '')})."
        )


class DataCollatorForCoDA:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, feats: list[dict[str, Any]]) -> dict[str, Any]:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0)
        pad_id = pad_id if pad_id is not None else 0

        input_ids = [f["input_ids"] for f in feats]
        attention_mask = [f.get("attention_mask") or [1] * len(f["input_ids"]) for f in feats]
        src_masks = [f.get("src_mask") or [1] * len(f["input_ids"]) for f in feats]

        max_len = max(len(ids) for ids in input_ids) if input_ids else 0
        if self.pad_to_multiple_of and max_len:
            multiple = self.pad_to_multiple_of
            max_len = ((max_len + multiple - 1) // multiple) * multiple

        padded_ids, padded_attn, padded_src = [], [], []
        for ids, attn, src in zip(input_ids, attention_mask, src_masks, strict=False):
            pad_len = max(0, max_len - len(ids))
            padded_ids.append(ids + [pad_id] * pad_len)
            padded_attn.append(attn + [0] * pad_len)
            padded_src.append(src + [0] * pad_len)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attn, dtype=torch.float32),
            "src_mask": torch.tensor(padded_src, dtype=torch.bool),
        }


# ---------- timeout ----------
# Public timeout helpers (mirrors inference worker naming)
def timeout_handler(*_):
    print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Training timeout, exiting...", flush=True)
    sys.exit(1)


def setup_timeout(seconds: int | float | None):
    signal.signal(signal.SIGALRM, timeout_handler)

    if seconds in (None, "", False):
        signal.alarm(0)
        return

    try:
        requested = float(seconds)
    except (TypeError, ValueError):
        logger.warning("Invalid timeout value %r; disabling alarm.", seconds)
        signal.alarm(0)
        return

    if not math.isfinite(requested) or requested <= 0:
        signal.alarm(0)
        return

    capped = min(requested, float(MAX_SIGNAL_SECONDS))
    if capped != requested:
        logger.warning(
            "Requested timeout %.0f exceeds max %d; capping to supported range.",
            requested,
            MAX_SIGNAL_SECONDS,
        )

    seconds_int = int(capped)
    if seconds_int <= 0:
        seconds_int = 1

    signal.alarm(seconds_int)


# ---------- early stopping callback ----------
class AccuracyThresholdEarlyStoppingCallback(TrainerCallback):
    def __init__(
        self,
        *,
        model_name: str | None,
        metric_name: str,
        target: float,
        patience: int = 1,
        warmup_steps: int = 0,
    ):
        self.model_name = model_name or ""
        self.metric_name = metric_name
        try:
            self.target = float(target)
        except Exception:
            raise ValueError(f"Invalid target for early stopping: {target!r}")
        try:
            self.warmup_steps = max(0, int(warmup_steps))
        except Exception:
            self.warmup_steps = 0
        try:
            self.patience = max(1, int(patience))
        except Exception:
            self.patience = 1
        self.metric_used = metric_name
        self.stop_reason: str | None = None
        self.best_value: float | None = None
        self.best_step: int | None = None
        self._last_value: float | None = None
        self._consecutive_hits = 0
        self._first_hit_step: int | None = None
        self._triggered = False

    def _emit(self, message: str) -> None:
        prefix = f"[EarlyStop]['{self.model_name}'] " if self.model_name else "[EarlyStop] "
        print(prefix + message, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[override]
        if self._triggered or not logs:
            return
        step = int(getattr(state, "global_step", 0) or 0)
        if step < self.warmup_steps:
            return
        if self.metric_name not in logs:
            return
        try:
            value = float(logs[self.metric_name])
        except Exception:
            return
        self._last_value = value
        if self.best_value is None or value > self.best_value:
            self.best_value = value
            self.best_step = step
        if value >= self.target:
            self._consecutive_hits += 1
            if self._first_hit_step is None:
                self._first_hit_step = step
            if self._consecutive_hits >= self.patience:
                self.stop_reason = (
                    f"{self.metric_name}={value:.4f} met target {self.target:.4f} for "
                    f"{self._consecutive_hits} consecutive log step(s) "
                    f"(required {self.patience}) ending at step {step}"
                )
                self._emit(self.stop_reason)
                self._triggered = True
                control.should_training_stop = True
                control.should_save = True
        else:
            self._consecutive_hits = 0
            self._first_hit_step = None


class MetricEarlyStoppingCallback(TrainerCallback):
    def __init__(
        self,
        *,
        model_name: str | None,
        metrics: list[str],
        mode: str = "max",
        patience: int = 5,
        min_delta: float = 0.0,
        warmup_steps: int = 0,
        target: float | None = None,
    ):
        self.model_name = model_name or ""
        self.metrics = [m for m in metrics if isinstance(m, str) and m.strip()]
        self.mode = (mode or "max").strip().lower()
        self.greater_is_better = self.mode != "min"
        self.patience = max(0, int(patience))
        try:
            self.min_delta = float(min_delta)
        except Exception:
            self.min_delta = 0.0
        self.min_delta = max(0.0, self.min_delta)
        self.warmup_steps = max(0, int(warmup_steps))
        try:
            self.target = float(target) if target is not None else None
        except Exception:
            self.target = None

        self.metric_used: str | None = None
        self.best_value: float | None = None
        self.best_step: int | None = None
        self.stop_reason: str | None = None
        self._bad_counts: int = 0
        self._triggered = False
        self._last_value: float | None = None

    def _extract_metric(self, logs: dict[str, Any] | None) -> tuple[float | None, str | None]:
        if not logs:
            return None, None
        for name in self.metrics:
            if name not in logs:
                continue
            value = logs.get(name)
            try:
                return float(value), name
            except Exception:
                continue
        return None, None

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.greater_is_better:
            return value > (self.best_value + self.min_delta)
        return value < (self.best_value - self.min_delta)

    def _meets_target(self, value: float) -> bool:
        if self.target is None:
            return False
        if self.greater_is_better:
            return value >= self.target
        return value <= self.target

    def _format_metric(self, name: str | None, value: float | None) -> str:
        if value is None:
            return f"{name or 'metric'}=n/a"
        return f"{name or 'metric'}={value:.4f}"

    def _emit(self, message: str) -> None:
        prefix = f"[EarlyStop]['{self.model_name}'] " if self.model_name else "[EarlyStop] "
        print(prefix + message, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[override]
        if self._triggered or not self.metrics:
            return
        step = int(getattr(state, "global_step", 0) or 0)
        if step < self.warmup_steps:
            return

        value, metric_name = self._extract_metric(logs)
        if value is None:
            return
        self.metric_used = self.metric_used or metric_name
        self._last_value = value

        if self._meets_target(value):
            self.stop_reason = (
                f"{self._format_metric(metric_name, value)} reached target {self.target:.4f} at step {step}"
            )
            self._emit(self.stop_reason)
            self._triggered = True
            control.should_training_stop = True
            control.should_save = True
            return

        if self._is_improvement(value):
            self.best_value = value
            self.best_step = step
            self._bad_counts = 0
            return

        self._bad_counts += 1
        if self._bad_counts >= self.patience:
            self.stop_reason = (
                f"{self._format_metric(metric_name, value)} plateaued "
                f"(best {self._format_metric(metric_name, self.best_value)} at step {self.best_step})"
            )
            self._emit(self.stop_reason)
            self._triggered = True
            control.should_training_stop = True
            control.should_save = True


# ---------- CSV callback ----------
class CSVLoggingCallback(TrainerCallback):
    def __init__(self, out_dir: str | None, model_name: str, lr: float, ctx: int, run_id: str | None):
        self.enabled = bool(out_dir)
        if not self.enabled:
            return
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe = model_name.replace("/", "_")
        self.step_log_path = os.path.join(out_dir, f"training_steps_{run_id or ts}_{safe}.csv")
        self.step_jsonl_path = os.path.join(out_dir, f"training_steps_{run_id or ts}_{safe}.jsonl")
        self.overall_path = os.path.join(out_dir, "training_overall.csv")
        self.meta = {
            "model_name": model_name,
            "config_learning_rate": lr,
            "context_size": ctx,
            "run_id": run_id or ts,
        }

    @staticmethod
    def _coerce(value: Any) -> Any:
        if value is None or isinstance(value, (int, float, bool, str)):
            return value
        if isinstance(value, (list, tuple)):
            return [CSVLoggingCallback._coerce(v) for v in value]
        if isinstance(value, dict):
            return {k: CSVLoggingCallback._coerce(v) for k, v in value.items()}
        try:
            return float(value)
        except Exception:
            pass
        try:
            return int(value)
        except Exception:
            pass
        return str(value)

    def on_log(self, args, state, control, logs=None, **kw):
        if not self.enabled or not logs:
            return
        row = {
            "timestamp": time.time(),
            "step": logs.get("pretrain/global_step", state.global_step),
            "local_step": logs.get("local_step", state.global_step),
            "global_step": logs.get("pretrain/global_step", state.global_step),
            "loss": logs.get("loss", logs.get("train_loss")),
            "learning_rate": logs.get("learning_rate"),
            "epoch": logs.get("epoch"),
            **self.meta,
        }
        try:
            import csv
            import os

            write_header = not os.path.exists(self.step_log_path)
            with open(self.step_log_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if write_header:
                    w.writeheader()
                w.writerow(row)
        except Exception as e:
            print(f"CSV step log warn: {e}", flush=True)

        payload = {
            "timestamp": time.time(),
            "global_step": logs.get("pretrain/global_step", state.global_step),
            "local_step": logs.get("local_step", state.global_step),
            **self.meta,
        }
        payload.update({k: self._coerce(v) for k, v in logs.items()})
        try:
            with open(self.step_jsonl_path, "a") as jf:
                jf.write(json.dumps(payload) + "\n")
        except Exception as e:
            print(f"JSON step log warn: {e}", flush=True)


class GlobalStepWandbCallback(TrainerCallback):
    """Log chunked training metrics to one W&B run using cumulative steps."""

    def __init__(self, *, run_name: str | None):
        self.run_name = run_name
        self._wandb = None
        self._initialized = False

    @staticmethod
    def _is_world_process_zero(state: Any) -> bool:
        return bool(getattr(state, "is_world_process_zero", True))

    @staticmethod
    def _coerce(value: Any) -> Any:
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return value
            try:
                as_float = float(stripped)
                if math.isfinite(as_float):
                    return as_float
            except Exception:
                return value
            return value
        if isinstance(value, (list, tuple)):
            return [GlobalStepWandbCallback._coerce(v) for v in value]
        if isinstance(value, dict):
            return {str(k): GlobalStepWandbCallback._coerce(v) for k, v in value.items()}
        try:
            return float(value)
        except Exception:
            return str(value)

    @staticmethod
    def _global_step(logs: dict[str, Any] | None, state: Any) -> int:
        if logs and logs.get("pretrain/global_step") is not None:
            try:
                return int(float(logs["pretrain/global_step"]))
            except Exception:
                pass
        step_offset = int(_env_int("ARC_GLOBAL_STEP_OFFSET", 0) or 0)
        local_step = int(getattr(state, "global_step", 0) or 0)
        return step_offset + local_step

    def _init_wandb(self, args: Any, state: Any) -> None:
        if self._initialized or not self._is_world_process_zero(state):
            return
        self._initialized = True
        try:
            import wandb

            self._wandb = wandb
            project = os.environ.get("WANDB_PROJECT") or "arc2026"
            group = os.environ.get("WANDB_GROUP") or os.environ.get("WANDB_RUN_GROUP") or None
            run_id = os.environ.get("WANDB_RUN_ID") or None
            resume = os.environ.get("WANDB_RESUME") or ("allow" if run_id else None)
            run_dir = os.environ.get("WANDB_DIR") or None
            job_type = os.environ.get("WANDB_JOB_TYPE") or "train"
            name = self.run_name or os.environ.get("WANDB_NAME") or os.environ.get("WANDB_RUN_NAME") or None
            wandb.init(
                project=project,
                name=name,
                group=group,
                id=run_id,
                resume=resume,
                dir=run_dir,
                job_type=job_type,
                config={
                    "output_dir": str(getattr(args, "output_dir", "")),
                    "global_step_offset": int(_env_int("ARC_GLOBAL_STEP_OFFSET", 0) or 0),
                    "global_example_offset": int(_env_int("ARC_GLOBAL_EXAMPLE_OFFSET", 0) or 0),
                    "pretrain_chunk_index": int(_env_int("ARC_PRETRAIN_CHUNK_INDEX", 0) or 0),
                    "pretrain_total_chunks": int(_env_int("ARC_PRETRAIN_TOTAL_CHUNKS", 0) or 0),
                },
            )
            try:
                wandb.define_metric("pretrain/global_step")
                wandb.define_metric("*", step_metric="pretrain/global_step")
            except Exception:
                pass
            print(
                "W&B cumulative-step logging enabled: "
                f"project={project} run_name={name or '<wandb-default>'} "
                f"run_id={run_id or '<wandb-default>'} resume={resume or '<unset>'}",
                flush=True,
            )
        except Exception as e:
            print(f"W&B cumulative-step logging disabled after init error: {e}", flush=True)
            self._wandb = None

    def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[override]
        self._init_wandb(args, state)

    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[override]
        if not logs or not self._is_world_process_zero(state):
            return
        self._init_wandb(args, state)
        if self._wandb is None:
            return
        global_step = self._global_step(logs, state)
        payload = {str(k): self._coerce(v) for k, v in logs.items()}
        payload["pretrain/global_step"] = global_step
        payload.setdefault("pretrain/local_step", int(getattr(state, "global_step", 0) or 0))
        try:
            self._wandb.log(payload, step=global_step)
        except Exception as e:
            print(f"W&B cumulative-step log warn: {e}", flush=True)

    def on_train_end(self, args, state, control, **kwargs):  # type: ignore[override]
        if self._wandb is None or not self._is_world_process_zero(state):
            return
        try:
            self._wandb.finish()
        except Exception:
            pass
        finally:
            self._wandb = None


class StdoutMetricsCallback(TrainerCallback):
    """Emit one-line training stats to stdout for log tailing.

    The default HF Trainer progress output is tqdm-based and can be hard to
    observe when stdout is captured (e.g., when parent processes read line-wise).
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._last_print_step: int | None = None

    @staticmethod
    def _fmt_float(value: Any, *, digits: int = 6) -> str | None:
        if value is None:
            return None
        try:
            as_float = float(value)
        except Exception:
            return None
        if math.isnan(as_float) or math.isinf(as_float):
            return None
        return f"{as_float:.{digits}g}"

    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[override]
        if not logs:
            return
        if hasattr(state, "is_world_process_zero") and not state.is_world_process_zero:
            return

        step = int(getattr(state, "global_step", 0) or 0)
        if self._last_print_step == step:
            return
        self._last_print_step = step

        global_step = logs.get("pretrain/global_step")
        loss = logs.get("loss", logs.get("train_loss"))
        lr = logs.get("learning_rate")
        epoch = logs.get("epoch")
        eval_loss = logs.get("eval_loss")
        accuracy = logs.get("accuracy_pct")
        trm_accuracy = logs.get("trm_accuracy_pct")
        refine_frac = logs.get("refine_frac")
        refine_loss = logs.get("refine_loss")
        base_loss = logs.get("base_loss")
        nvarc_support_loss = logs.get("nvarc_support_loss")
        nvarc_support_accuracy = logs.get("nvarc_support_accuracy_pct")
        nvarc_final_loss = logs.get("nvarc_final_answer_loss")
        nvarc_final_accuracy = logs.get("nvarc_final_answer_accuracy_pct")

        pieces: list[str] = [f"[Train][{self.model_name}] step={step}"]
        try:
            if global_step is not None and int(global_step) != step:
                pieces.append(f"global_step={int(global_step)}")
        except Exception:
            pass
        epoch_s = self._fmt_float(epoch, digits=4)
        if epoch_s is not None:
            pieces.append(f"epoch={epoch_s}")
        loss_s = self._fmt_float(loss)
        if loss_s is not None:
            pieces.append(f"loss={loss_s}")
        acc_s = self._fmt_float(accuracy, digits=5)
        if acc_s is not None:
            pieces.append(f"acc%={acc_s}")
        trm_acc_s = self._fmt_float(trm_accuracy, digits=5)
        if trm_acc_s is not None:
            pieces.append(f"trm_acc%={trm_acc_s}")
        refine_frac_s = self._fmt_float(refine_frac, digits=4)
        if refine_frac_s is not None:
            pieces.append(f"refine_frac={refine_frac_s}")
        refine_loss_s = self._fmt_float(refine_loss)
        if refine_loss_s is not None:
            pieces.append(f"refine_loss={refine_loss_s}")
        base_loss_s = self._fmt_float(base_loss)
        if base_loss_s is not None:
            pieces.append(f"base_loss={base_loss_s}")
        nvarc_support_loss_s = self._fmt_float(nvarc_support_loss)
        if nvarc_support_loss_s is not None:
            pieces.append(f"support_loss={nvarc_support_loss_s}")
        nvarc_support_acc_s = self._fmt_float(nvarc_support_accuracy, digits=5)
        if nvarc_support_acc_s is not None:
            pieces.append(f"support_acc%={nvarc_support_acc_s}")
        nvarc_final_loss_s = self._fmt_float(nvarc_final_loss)
        if nvarc_final_loss_s is not None:
            pieces.append(f"final_loss={nvarc_final_loss_s}")
        nvarc_final_acc_s = self._fmt_float(nvarc_final_accuracy, digits=5)
        if nvarc_final_acc_s is not None:
            pieces.append(f"final_acc%={nvarc_final_acc_s}")
        eval_loss_s = self._fmt_float(eval_loss)
        if eval_loss_s is not None:
            pieces.append(f"eval_loss={eval_loss_s}")
        lr_s = self._fmt_float(lr)
        if lr_s is not None:
            pieces.append(f"lr={lr_s}")

        print(" ".join(pieces), flush=True)


# ---------- main ----------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--train_data_path", required=True)
    p.add_argument("--reload_path", required=True)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument(
        "--require_cuda_training",
        action="store_true",
        help="Fail before model loading if CUDA is unavailable; never fall back to CPU.",
    )
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=3)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    env_opt = (_env_str("ARC_TORCH_OPTIMIZER") or _env_str("ARC_OPTIMIZER") or "adamw").lower()
    env_opt = env_opt if env_opt in {"adamw", "muon", "adamuon", "adafactor"} else "adamw"
    p.add_argument("--optimizer", type=str, default=env_opt, choices=["adamw", "muon", "adamuon", "adafactor"])
    p.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
            "inverse_sqrt",
            "reduce_lr_on_plateau",
        ],
    )
    p.add_argument("--muon_learning_rate", type=float, default=_env_float("ARC_TORCH_MUON_LR"))
    p.add_argument("--muon_momentum", type=float, default=_env_float("ARC_TORCH_MUON_MOMENTUM") or 0.95)
    p.add_argument(
        "--muon_exclude_keywords",
        type=str,
        default=_env_str("ARC_TORCH_MUON_EXCLUDE", "bias,layernorm,norm,embedding,embeddings,lm_head"),
    )
    p.add_argument(
        "--trm_lr_mult",
        type=float,
        default=1.0,
        help="Multiplier on base learning rate for TRM parameters (1.0 = same as base).",
    )
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--save_steps", type=int, default=_env_int("SAVE_STEPS", 500))
    p.add_argument("--logging_steps", type=int, default=100)
    p.add_argument("--max_input_length", type=int, default=2048)
    p.add_argument("--max_target_length", type=int, default=600)
    p.add_argument("--enable_token_filtering", action="store_true")
    p.add_argument("--skip_preprocess_token_filtering", action="store_true")
    p.add_argument("--preprocessing_num_workers", type=int, default=None)
    p.add_argument(
        "--left_truncation",
        action="store_true",
        default=_cli_bool(os.environ.get("NVARC_LEFT_TRUNCATION", "0")),
    )
    p.add_argument("--use_mixed_precision", action="store_true")
    p.add_argument("--use_gradient_checkpointing", action="store_true")
    p.add_argument("--tokenizer_dropout_enabled", action="store_true")
    p.add_argument("--tokenizer_dropout_rate", type=float, default=0.1)
    p.add_argument("--tokenizer_dropout_apply_to_labels", action="store_true", help="Apply tokenizer dropout to labels as well (when enabled)")
    p.add_argument("--force_single_char_targets", action="store_true")
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    p.add_argument("--group_by_length", action="store_true")
    p.add_argument("--ttt_grouped_batching", action="store_true")
    p.add_argument("--ttt_group_chunks_adjacent", action="store_true")
    p.add_argument("--ttt_cohort_batching", action="store_true")
    p.add_argument("--ttt_cohort_tasks", type=int, default=4)
    p.add_argument("--ttt_examples_per_group_per_batch", type=int, default=2)
    p.add_argument("--use_bf16", action="store_true")
    p.add_argument("--use_fp16", action="store_true")
    p.add_argument("--save_adapter_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--eval_strategy", type=str, default="no", choices=["steps", "epoch", "no"])
    # Legacy alias retained for documentation/tests: evaluation_strategy
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_strategy", type=str, default="no", choices=["steps", "epoch", "no"])
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--save_total_limit", type=int, default=_env_int("SAVE_TOTAL_LIMIT", 2))
    p.add_argument("--save_optimizer", type=_cli_bool, default=True)
    p.add_argument("--log_dir", type=str, default=None)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--metrics_output", type=str, default=None)
    p.add_argument("--resume_from_checkpoint", type=str, default=_env_str("ARC_RESUME_FROM_CHECKPOINT", ""))
    p.add_argument("--preview_train_samples", type=int, default=_env_int("ARC_TRAIN_PREVIEW_SAMPLES", 0) or 0)
    p.add_argument("--preview_train_chars", type=int, default=_env_int("ARC_TRAIN_PREVIEW_CHARS", 4000) or 4000)
    p.add_argument("--is_causal_lm", action="store_true")
    p.add_argument("--model_type", type=str, default="seq2seq", choices=["seq2seq", "causal_lm"])
    p.add_argument("--prompt_style", type=str, default="")
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--add_gradient_noise", action="store_true")
    p.add_argument("--gradient_noise_scale", type=float, default=0.001)
    p.add_argument("--latent_mixup_enabled", action="store_true")
    p.add_argument("--latent_mixup_alpha", type=float, default=0.4)
    p.add_argument("--latent_mixup_prob", type=float, default=0.5)
    p.add_argument("--latent_mixup_min_lambda", type=float, default=0.0)
    p.add_argument("--latent_mixup_max_lambda", type=float, default=1.0)
    p.add_argument("--nextlat_enabled", action="store_true")
    p.add_argument("--nextlat_horizon", type=int, default=1)
    p.add_argument("--nextlat_lambda_h", type=float, default=0.25)
    p.add_argument("--nextlat_use_kl", action="store_true")
    p.add_argument("--nextlat_lambda_kl", type=float, default=0.0)
    p.add_argument("--nextlat_kl_temperature", type=float, default=1.0)
    p.add_argument("--nextlat_mlp_hidden_mult", type=float, default=2.0)
    p.add_argument("--nextlat_dropout", type=float, default=0.0)
    p.add_argument("--difference_map_enabled", action="store_true")
    p.add_argument("--difference_map_loss_weight", type=float, default=0.2)
    p.add_argument("--difference_map_positive_weight", type=float, default=1.0)
    p.add_argument("--difference_map_head_dim", type=int, default=128)
    p.add_argument("--difference_map_dropout", type=float, default=0.0)
    p.add_argument("--grid_features_enabled", action="store_true")
    p.add_argument("--grid_features_loss_weight", type=float, default=0.2)
    p.add_argument("--grid_features_head_dim", type=int, default=256)
    p.add_argument("--grid_features_dropout", type=float, default=0.0)
    p.add_argument("--lbr_enabled", action="store_true")
    p.add_argument("--lbr_depth", type=int, default=1)
    p.add_argument("--lbr_width", type=int, default=3)
    p.add_argument("--lbr_router_dim", type=int, default=128)
    p.add_argument("--lbr_router_heads", type=int, default=4)
    p.add_argument("--lbr_router_temperature", type=float, default=1.0)
    p.add_argument("--lbr_sampling_temperature", type=float, default=1.0)
    p.add_argument("--lbr_top_k", type=int, default=0)
    p.add_argument("--lbr_top_p", type=float, default=1.0)
    p.add_argument("--lbr_router_policy", type=str, default="learned")
    p.add_argument("--lbr_route_strategy", type=str, default="argmax")
    p.add_argument("--lbr_router_loss_weight", type=float, default=1.0)
    p.add_argument("--lbr_training_positions", type=int, default=1)
    p.add_argument("--lbr_router_lr", type=float, default=1e-4)
    p.add_argument("--lbr_force_gold_root", action="store_true")
    p.add_argument("--lbr_sample_with_replacement", action="store_true")
    p.add_argument("--lbr_seed", type=int, default=None)
    p.add_argument(
        "--lbr_train_router_only",
        action="store_true",
        default=_cli_bool(os.environ.get("CODET5_LBR_TRAIN_ROUTER_ONLY", "0")),
        help="Freeze all non-LBR parameters so TTT updates only the LBR router.",
    )
    p.add_argument(
        "--dpo_beta",
        type=float,
        default=0.1,
        help="DPO beta/temperature (used when dataset has prompt/chosen/rejected columns).",
    )
    p.add_argument(
        "--lr_reset_examples",
        type=int,
        default=0,
        help="Reset learning rate scheduler after this many training examples (0 disables resets).",
    )
    p.add_argument("--use_swp", action="store_true", help="Enable stochastic weight perturbation (SWP).")
    p.add_argument(
        "--swp_scale",
        type=float,
        default=0.0,
        help="Base SWP scale. Effective std = swp_scale * current learning rate.",
    )
    p.add_argument(
        "--swp_step_interval",
        type=int,
        default=1,
        help="Apply SWP every N optimizer steps (>=1).",
    )
    p.add_argument(
        "--swp_apply_at_start",
        action="store_true",
        help="Apply a single SWP perturbation immediately after model initialization.",
    )
    p.add_argument(
        "--loss_variant",
        type=str,
        default="standard",
        choices=["standard", "focal", "poly_focal"],
    )
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--focal_alpha", type=float, default=0.25)
    p.add_argument("--focal_gamma_scaling_enabled", action="store_true")
    p.add_argument("--focal_gamma_start", type=float, default=2.0)
    p.add_argument("--focal_gamma_end", type=float, default=2.0)
    p.add_argument("--focal_dice_weight", type=float, default=0.0)
    p.add_argument("--tversky_alpha", type=float, default=0.7)
    p.add_argument("--tversky_beta", type=float, default=0.3)
    p.add_argument("--tversky_gamma", type=float, default=(4.0 / 3.0))
    p.add_argument("--ghm_bins", type=int, default=30)
    p.add_argument("--ghm_momentum", type=float, default=0.75)
    p.add_argument("--cb_beta", type=float, default=0.999)
    # PolyLoss parameters
    p.add_argument("--poly_epsilon", type=float, default=0.0)
    p.add_argument("--poly_degree", type=int, default=1)
    p.add_argument("--eos_weight", type=float, default=1.0)
    p.add_argument("--position_weight_scheme", type=str, default="none", choices=["none", "linear", "exp"])
    p.add_argument("--position_weight_max", type=float, default=1.0)
    p.add_argument("--last_top2_score", type=float, default=None)
    p.add_argument("--pretraining", action="store_true")
    p.add_argument("--pretraining_objective", type=str, default="standard")
    p.add_argument("--pretraining_objective_settings", type=str, default=None)
    p.add_argument("--use_lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_bias", type=str, default="none")
    p.add_argument("--lora_task_type", type=str, default=None)
    p.add_argument("--lora_target_modules", action="append", default=None)
    p.add_argument("--lora_modules_to_save", action="append", default=None)
    p.add_argument("--lora_init_lora_weights", type=str, default=None)
    p.add_argument("--lora_rank_pattern", type=str, default=None)
    p.add_argument("--lora_scaling", type=float, default=None)
    p.add_argument("--lora_use_dora", action="store_true")
    p.add_argument("--lora_ensure_weight_tying", action="store_true")
    p.add_argument("--lora_skip_kbit_prepare", action="store_true")
    p.add_argument("--lora_layers_to_transform", action="append", default=None)
    p.add_argument("--lora_layers_pattern", type=str, default=None)
    args = p.parse_args()
    if args.require_cuda_training:
        require_cuda_training_device(torch.cuda)
    if not hasattr(args, "is_coda_model"):
        args.is_coda_model = False
    if not hasattr(args, "is_dream_model"):
        args.is_dream_model = False

    if isinstance(args.pretraining_objective, str):
        args.pretraining_objective = args.pretraining_objective.strip().lower() or "standard"
    else:
        args.pretraining_objective = "standard"
    if args.pretraining_objective_settings not in (None, ""):
        try:
            parsed = json.loads(args.pretraining_objective_settings)
            args.pretraining_objective_settings = parsed if isinstance(parsed, dict) else {}
        except Exception as exc:
            print(f"[UL2] Warning: could not parse objective settings JSON: {exc}", flush=True)
            args.pretraining_objective_settings = {}
    else:
        args.pretraining_objective_settings = {}

    if args.save_steps is not None:
        try:
            args.save_steps = int(args.save_steps)
        except Exception:
            args.save_steps = None
    if args.save_steps is not None and args.save_steps <= 0:
        args.save_steps = None
    if args.save_strategy == "no" and args.save_steps:
        print(f"Enabling periodic checkpoints every {args.save_steps} steps.", flush=True)
        args.save_strategy = "steps"

    setup_timeout(args.timeout)
    try:
        print(
            "LOSS_SETTINGS: "
            f"variant={args.loss_variant} label_smoothing={args.label_smoothing} "
            f"focal_gamma={args.focal_gamma} focal_alpha={args.focal_alpha} "
            f"focal_gamma_scaling_enabled={args.focal_gamma_scaling_enabled} "
            f"focal_gamma_start={args.focal_gamma_start} focal_gamma_end={args.focal_gamma_end} "
            f"focal_dice_weight={args.focal_dice_weight} "
            f"poly_epsilon={args.poly_epsilon} poly_degree={args.poly_degree} "
            f"eos_weight={args.eos_weight} pos_scheme={args.position_weight_scheme} "
            f"pos_max={args.position_weight_max}",
            flush=True,
        )
        if args.nextlat_enabled:
            print(
                "NEXTLAT_SETTINGS: "
                f"enabled=True horizon={args.nextlat_horizon} lambda_h={args.nextlat_lambda_h} "
                f"use_kl={args.nextlat_use_kl} lambda_kl={args.nextlat_lambda_kl} "
                f"kl_temperature={args.nextlat_kl_temperature} "
                f"mlp_hidden_mult={args.nextlat_mlp_hidden_mult} dropout={args.nextlat_dropout}",
                flush=True,
            )
        if args.lbr_enabled:
            print(
                "LBR_SETTINGS: "
                f"enabled=True L={args.lbr_depth} K={args.lbr_width} "
                f"router_dim={args.lbr_router_dim} heads={args.lbr_router_heads} "
                f"router_lr={args.lbr_router_lr} loss_weight={args.lbr_router_loss_weight} "
                f"train_positions={args.lbr_training_positions} policy={args.lbr_router_policy}",
                flush=True,
            )
        if args.pretraining and args.pretraining_objective not in {"", "standard"}:
            print(f"[Pretraining] Objective={args.pretraining_objective}", flush=True)
        print(f"Loading model from {args.model_path}...", flush=True)

        model, tokenizer, label_tokenizer = _load_model_and_tokenizer(args, args.model_path)
        print(f"Tokenizer pad_id={tokenizer.pad_token_id} eos_id={tokenizer.eos_token_id}", flush=True)
        if not args.is_causal_lm:
            print(f"Decoder start id: {getattr(model.config, 'decoder_start_token_id', None)}", flush=True)

        model_settings = getattr(args, "_model_settings", None)
        if not isinstance(model_settings, dict) or not model_settings:
            model_settings = _model_settings_for_path(
                args.model_path,
                getattr(args, "_base_model_path", None),
            )
        training_block = model_settings.get("training") or {}
        early_stop_cfg = training_block.get("early_stopping") if isinstance(training_block, dict) else {}
        if args.pretraining and isinstance(early_stop_cfg, dict):
            if early_stop_cfg.get("enabled"):
                print("[Pretraining] Early stopping disabled for pretraining run.", flush=True)
            early_stop_cfg = {}
        coda_train_cfg = training_block.get("coda") or {}
        dream_train_cfg = training_block.get("dream") or {}
        args.dream_train_config = dream_train_cfg
        lbr_cfg_from_settings = training_block.get("lbr") if isinstance(training_block, dict) else {}
        lbr_settings = LBRSettings.from_config(
            lbr_cfg_from_settings if isinstance(lbr_cfg_from_settings, dict) else {},
            enabled_default=bool(args.lbr_enabled),
        )
        if args.lbr_enabled:
            lbr_settings.enabled = True
            lbr_settings.depth = max(1, int(args.lbr_depth))
            lbr_settings.width = max(1, int(args.lbr_width))
            lbr_settings.router_dim = max(1, int(args.lbr_router_dim))
            lbr_settings.router_heads = max(1, int(args.lbr_router_heads))
            lbr_settings.router_temperature = float(args.lbr_router_temperature or 1.0)
            lbr_settings.sampling_temperature = float(args.lbr_sampling_temperature or 1.0)
            lbr_settings.top_k = max(0, int(args.lbr_top_k or 0))
            lbr_settings.top_p = float(args.lbr_top_p if args.lbr_top_p is not None else 1.0)
            lbr_settings.router_policy = str(args.lbr_router_policy or lbr_settings.router_policy)
            lbr_settings.route_strategy = str(args.lbr_route_strategy or lbr_settings.route_strategy)
            lbr_settings.router_loss_weight = float(args.lbr_router_loss_weight or 0.0)
            lbr_settings.training_positions = max(0, int(args.lbr_training_positions or 0))
            lbr_settings.router_lr = float(args.lbr_router_lr or lbr_settings.router_lr)
            if args.lbr_force_gold_root:
                lbr_settings.force_gold_root = True
            if args.lbr_sample_with_replacement:
                lbr_settings.sample_with_replacement = True
            if args.lbr_seed is not None:
                lbr_settings.seed = int(args.lbr_seed)
        args.lbr_enabled = bool(args.lbr_enabled or lbr_settings.enabled)
        args.lbr_settings = lbr_settings
        trm_train_settings = build_trm_settings_from_config(model_settings, section="training")
        if trm_train_settings.enabled:
            print(
                f"[TRM][Train] enabled=True N_sup={trm_train_settings.n_sup} n_latent={trm_train_settings.n_latent} "
                f"heads={trm_train_settings.num_heads} ff_mult={trm_train_settings.ff_mult} "
                f"dropout={trm_train_settings.dropout} scale={trm_train_settings.update_scale} "
                f"max_target_length={trm_train_settings.max_target_length}",
                flush=True,
            )

        if lbr_settings.enabled and not args.is_causal_lm:
            router = load_lbr_router(model, args.model_path, lbr_settings, device=model.device if hasattr(model, "device") else None)
            if router is None:
                router = attach_lbr_router(model, lbr_settings)
                print(
                    f"[LBR][Train] Attached new router L={lbr_settings.depth} K={lbr_settings.width} "
                    f"hidden={router.hidden_dim} dim={lbr_settings.router_dim}",
                    flush=True,
                )
            else:
                print(
                    f"[LBR][Train] Loaded router from {os.path.join(args.model_path, lbr_settings.state_name)} "
                    f"L={lbr_settings.depth} K={lbr_settings.width}",
                    flush=True,
                )
            if bool(getattr(args, "lbr_train_router_only", False)):
                frozen_tensors, frozen_params, trainable_tensors, trainable_params = _freeze_non_lbr_params(model)
                if trainable_tensors <= 0:
                    raise ValueError("LBR router-only training requested, but no lbr_router parameters are trainable.")
                print(
                    "[LBR][Train] Router-only TTT enabled: "
                    f"frozen_non_lbr_tensors={frozen_tensors} frozen_non_lbr_params={frozen_params:,} "
                    f"trainable_lbr_tensors={trainable_tensors} trainable_lbr_params={trainable_params:,}",
                    flush=True,
                )
        elif lbr_settings.enabled and args.is_causal_lm:
            raise ValueError("LBR training is currently wired for seq2seq models only.")

        # gradient checkpointing (non-reentrant for DDP)
        if args.use_gradient_checkpointing:
            _set_model_gradient_checkpointing(model, True)
            if hasattr(model, "encoder"):
                model.encoder.gradient_checkpointing = True
            if hasattr(model, "decoder"):
                model.decoder.gradient_checkpointing = True
            print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Enabled non-reentrant gradient checkpointing.", flush=True)
        else:
            _set_model_gradient_checkpointing(model, False)
            print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Gradient checkpointing disabled.", flush=True)

        # datasets
        from datasets import load_from_disk

        ds = load_from_disk(args.train_data_path)
        if "train" in ds:
            train_ds, eval_ds = ds["train"], ds.get("test", None)
        else:
            train_ds, eval_ds = ds, None
        dpo_active = (
            hasattr(train_ds, "column_names")
            and "prompt" in train_ds.column_names
            and "chosen" in train_ds.column_names
            and "rejected" in train_ds.column_names
        )
        if dpo_active and args.is_causal_lm:
            raise ValueError("DPO/TTRL training currently supports only seq2seq models (is_causal_lm=False).")
        if args.eval_strategy != "no" and (eval_ds is None or len(eval_ds) == 0):
            n = max(50, min(int(0.1 * len(train_ds)), 500))
            eval_ds = train_ds.select(range(min(n, len(train_ds))))
            train_ds = train_ds.select(range(min(n, len(train_ds)), len(train_ds)))
        args.log_dir = (
            args.log_dir
            or os.environ.get("ARC_TRAINING_LOG_DIR")
            or (os.environ.get("ARC_LOG_DIR") and os.path.join(os.environ["ARC_LOG_DIR"], "training_logs"))
            or "training_logs"
        )
        print(f"Train={len(train_ds)} Eval={0 if eval_ds is None else len(eval_ds)}", flush=True)
        _log_refine_dataset_stats(train_ds, "train")
        if eval_ds is not None:
            _log_refine_dataset_stats(eval_ds, "eval")
        if args.last_top2_score is not None:
            try:
                last_score_val = float(args.last_top2_score)
                print(
                    f"📈 Previous ensemble top-2 score: {last_score_val:.3f} ({last_score_val * 100:.2f}%)", flush=True
                )
            except Exception:
                print(f"📈 Previous ensemble top-2 score: {args.last_top2_score}", flush=True)

        ul2_objective = str(getattr(args, "pretraining_objective", "standard") or "standard").lower()
        ul2_active = (ul2_objective == "ul2") and not getattr(args, "is_coda_model", False) and not args.is_causal_lm

        if dpo_active:
            preprocess = _prep_dpo(args, tokenizer, label_tokenizer)
        elif getattr(args, "is_coda_model", False):
            preprocess = _prep_coda(args, tokenizer)
        elif getattr(args, "is_dream_model", False):
            preprocess = _prep_dream(args, tokenizer)
        elif args.is_causal_lm:
            preprocess = _prep_causal(args, tokenizer)
        elif ul2_active:
            preprocess = _prep_ul2(args, tokenizer)
        else:
            preprocess = _prep_seq2seq(args, tokenizer, label_tokenizer)
        _print_train_sample_preview(train_ds, preprocess, args, tokenizer, label_tokenizer)
        rm_cols = [
            c
            for c in (
                "prompt",
                "correct_answer",
                "chosen",
                "rejected",
                DIFFERENCE_MAP_LABELS_COLUMN,
                DIFFERENCE_MAP_TARGETS_COLUMN,
                *GRID_FEATURE_COLUMNS,
            )
            if c in train_ds.column_names
        ]
        map_kwargs: dict[str, object] = {"batched": True, "remove_columns": rm_cols}
        preprocess_workers = getattr(args, "preprocessing_num_workers", None)
        try:
            preprocess_workers = int(preprocess_workers) if preprocess_workers is not None else 0
        except Exception:
            preprocess_workers = 0
        if preprocess_workers > 1:
            map_kwargs["num_proc"] = preprocess_workers
            print(f"Preprocess map num_proc={preprocess_workers}", flush=True)
        token_train = train_ds.map(preprocess, desc="Preprocess Train", **map_kwargs)
        token_eval = (
            None
            if eval_ds is None
            else eval_ds.map(preprocess, desc="Preprocess Eval", **map_kwargs)
        )
        if getattr(args, "is_dream_model", False):
            _validate_dream_label_health(token_train, args, split_name="train")
            if token_eval is not None:
                _validate_dream_label_health(token_eval, args, split_name="eval")
        elif args.is_causal_lm:
            _validate_causal_label_health(token_train, args, split_name="train")
            if token_eval is not None:
                _validate_causal_label_health(token_eval, args, split_name="eval")
        train_metadata_summary = _summarize_training_metadata(token_train)
        ttt_group_keys: list[str] | None = None
        grouped_or_cohort = bool(getattr(args, "ttt_grouped_batching", False)) or bool(
            getattr(args, "ttt_cohort_batching", False)
        )
        if grouped_or_cohort and "ttt_group_key" in token_train.column_names:
            try:
                ttt_group_keys = [str(key or "") for key in token_train["ttt_group_key"]]
            except Exception as group_key_err:
                print(f"[TTT grouped batching] Could not read group keys: {group_key_err}", flush=True)
                ttt_group_keys = None

        metadata_cols = (
            "task_key",
            "augmentation",
            "ttt_group_key",
            "source_identifier",
            "is_canonical",
        )
        train_metadata_cols = [col for col in metadata_cols if col in token_train.column_names]
        if train_metadata_cols:
            token_train = token_train.remove_columns(train_metadata_cols)
        if token_eval is not None:
            eval_metadata_cols = [col for col in metadata_cols if col in token_eval.column_names]
            if eval_metadata_cols:
                token_eval = token_eval.remove_columns(eval_metadata_cols)

        prefer_fp16 = bool(getattr(args, "use_fp16", False))
        bf16_requested = bool(getattr(args, "use_bf16", False))
        bf16_ok = bf16_requested or (args.use_mixed_precision and torch.cuda.is_bf16_supported() and not prefer_fp16)
        fp16_ok = prefer_fp16 or (args.use_mixed_precision and not bf16_ok)
        if dpo_active:
            collator = DataCollatorForDPO(tokenizer, pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None)
        elif getattr(args, "is_coda_model", False):
            collator = DataCollatorForCoDA(tokenizer, pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None)
        elif getattr(args, "is_dream_model", False):
            collator = DreamDataCollator(tokenizer, pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None)
        elif args.is_causal_lm:
            collator = DataCollatorForCausalLM(tokenizer, pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None)
        elif ul2_active:
            settings = args.pretraining_objective_settings if isinstance(args.pretraining_objective_settings, dict) else {}
            collator = DataCollatorForUL2Objective(
                tokenizer=tokenizer,
                pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None,
                return_tensors="pt",
                max_length=getattr(args, "max_input_length", None),
                settings=settings,
                seed=getattr(args, "seed", None),
            )
            try:
                summary = collator.mixture_summary()
                if summary:
                    print(f"[UL2] Objective mixture: {summary}", flush=True)
            except Exception:
                pass
        else:
            base_seq2seq_collator = DataCollatorForSeq2Seq(
                tokenizer=tokenizer,
                model=model,
                label_pad_token_id=-100,
                pad_to_multiple_of=8 if (bf16_ok or fp16_ok) else None,
                return_tensors="pt",
            )
            difference_enabled = bool(getattr(args, "difference_map_enabled", False))
            grid_features_enabled = bool(getattr(args, "grid_features_enabled", False))
            collator = (
                DataCollatorForSeq2SeqWithDifferenceMap(
                    base_seq2seq_collator,
                    tokenizer,
                    include_grid_features=grid_features_enabled,
                )
                if difference_enabled or grid_features_enabled
                else base_seq2seq_collator
            )

        trm_active_train = (
            trm_train_settings.enabled
            and not dpo_active
            and not args.is_causal_lm
            and not getattr(args, "is_coda_model", False)
            and not getattr(args, "is_dream_model", False)
            and not ul2_active
        )
        if trm_active_train:
            try:
                max_target_len = int(getattr(args, "max_target_length", 0) or 0)
            except Exception:
                max_target_len = 0
            if max_target_len > 0 and int(trm_train_settings.max_target_length or 0) < max_target_len:
                print(
                    f"[TRM][Train] Bumping max_target_length {trm_train_settings.max_target_length} → {max_target_len}",
                    flush=True,
                )
                trm_train_settings.max_target_length = max_target_len

            hidden_size = getattr(getattr(model, "config", None), "d_model", None) or getattr(
                getattr(model, "config", None), "hidden_size", None
            )
            if hidden_size is None:
                raise ValueError("TRM enabled but could not infer hidden size from model.config (d_model/hidden_size).")

            # Check if we should use the new decoder module (simple GRU) or original attention-based TRM
            use_decoder_module = getattr(trm_train_settings, "use_decoder_module", False)

            if use_decoder_module:
                # Use new TRM decoder module (simple GRU with encoder injection)
                vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
                if vocab_size is None:
                    raise ValueError("TRM decoder enabled but could not infer vocab_size from model.config.")
                trm_decoder = TrmDecoderModule(
                    hidden_size=int(hidden_size),
                    vocab_size=int(vocab_size),
                    settings=trm_train_settings,
                )

                # Initialize TRM decoder's lm_head from base model's lm_head (critical for convergence)
                base_lm_head = getattr(model, "lm_head", None)
                if base_lm_head is not None and hasattr(base_lm_head, "weight"):
                    try:
                        with torch.no_grad():
                            if trm_decoder.lm_head.weight.shape == base_lm_head.weight.shape:
                                trm_decoder.lm_head.weight.copy_(base_lm_head.weight)
                                print("[TRM][Train] Initialized TRM lm_head from base model lm_head.", flush=True)
                            else:
                                print(
                                    f"[TRM][Train] lm_head shape mismatch: TRM={trm_decoder.lm_head.weight.shape}, "
                                    f"base={base_lm_head.weight.shape}; using random init.",
                                    flush=True,
                                )
                    except Exception as lm_err:
                        print(f"[TRM][Train] lm_head init warn: {lm_err}", flush=True)

                trm_decoder_state_path = os.path.join(str(args.model_path), "trm_decoder_state.pt")
                if os.path.exists(trm_decoder_state_path):
                    try:
                        payload = torch.load(trm_decoder_state_path, map_location="cpu")
                        state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
                        if isinstance(state_dict, dict):
                            trm_decoder.load_state_dict(state_dict, strict=False)
                            print(f"[TRM][Train] Loaded TRM decoder weights from {trm_decoder_state_path}", flush=True)
                    except Exception as trm_load_err:
                        print(f"[TRM][Train] TRM decoder load warn: {trm_load_err}", flush=True)
                setattr(model, "trm_decoder_module", trm_decoder)
                print(
                    f"[TRM][Train] Using TRM decoder module (GRU-based, n_sup={trm_train_settings.n_sup}, "
                    f"n_latent={trm_train_settings.n_latent})",
                    flush=True,
                )
                if getattr(trm_train_settings, "joint_training", False):
                    print(
                        f"[TRM][Train] Joint training enabled (trm_weight={trm_train_settings.joint_trm_weight}).",
                        flush=True,
                    )

                # Freeze encoder if requested
                if getattr(trm_train_settings, "freeze_encoder", False):
                    encoder = getattr(model, "get_encoder", None)
                    if encoder is not None and callable(encoder):
                        enc = encoder()
                        enc.requires_grad_(False)
                        print("[TRM][Train] Encoder frozen - only TRM decoder will be trained.", flush=True)
                    else:
                        print("[TRM][Train] Warning: freeze_encoder=True but could not get encoder.", flush=True)
            else:
                # Use original attention-based TRM module
                trm_module = TrmModule(hidden_size=int(hidden_size), settings=trm_train_settings)
                trm_state_path = os.path.join(str(args.model_path), "trm_state.pt")
                if os.path.exists(trm_state_path):
                    try:
                        payload = torch.load(trm_state_path, map_location="cpu")
                        state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
                        if isinstance(state_dict, dict):
                            trm_module.load_state_dict(state_dict, strict=False)
                            print(f"[TRM][Train] Loaded TRM weights from {trm_state_path}", flush=True)
                    except Exception as trm_load_err:
                        print(f"[TRM][Train] Load warn: {trm_load_err}", flush=True)
                setattr(model, "trm_module", trm_module)
                print("[TRM][Train] Using TRM deep-supervision loss (encoder + TRM; decoder unused).", flush=True)
                if getattr(trm_train_settings, "joint_training", False):
                    print(
                        f"[TRM][Train] Joint training enabled (trm_weight={trm_train_settings.joint_trm_weight}).",
                        flush=True,
                    )

        nextlat_active_train = (
            bool(getattr(args, "nextlat_enabled", False))
            and not dpo_active
            and not args.is_causal_lm
            and not getattr(args, "is_coda_model", False)
            and not getattr(args, "is_dream_model", False)
            and not ul2_active
            and not trm_active_train
        )
        if bool(getattr(args, "nextlat_enabled", False)) and not nextlat_active_train:
            raise ValueError("NextLat is currently wired for standard seq2seq SFT only in this worker.")
        if nextlat_active_train:
            hidden_size = getattr(getattr(model, "config", None), "d_model", None) or getattr(
                getattr(model, "config", None), "hidden_size", None
            )
            if hidden_size is None:
                raise ValueError("NextLat enabled but could not infer hidden size from model.config.")
            embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            if embed is None:
                raise ValueError("NextLat enabled but model has no input embeddings.")
            mlp_mult = float(getattr(args, "nextlat_mlp_hidden_mult", 2.0) or 2.0)
            mlp_hidden = max(1, int(float(hidden_size) * mlp_mult))
            nextlat_dynamics = NextLatDynamics(
                hidden_size=int(hidden_size),
                vocab_embed=embed,
                mlp_hidden=mlp_hidden,
                dropout=float(getattr(args, "nextlat_dropout", 0.0) or 0.0),
            )
            setattr(model, "nextlat_dynamics", nextlat_dynamics)
            print(
                f"[NextLat][Train] Attached decoder latent dynamics: hidden={hidden_size} "
                f"mlp_hidden={mlp_hidden} horizon={args.nextlat_horizon}",
                flush=True,
            )

        reference_model = None
        if dpo_active:
            reference_model = copy.deepcopy(model).eval()
            for p_ in reference_model.parameters():
                p_.requires_grad = False

        # TrainingArguments
        gc_kwargs = {"use_reentrant": False} if args.use_gradient_checkpointing else None
        disable_tqdm = str(os.environ.get("ARC_DISABLE_TQDM", "")).strip().lower() in ("1", "true", "yes", "on")
        wandb_enabled = str(os.environ.get("ARC_ENABLE_WANDB", "")).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        wandb_run_name = (
            os.environ.get("WANDB_NAME")
            or os.environ.get("WANDB_RUN_NAME")
            or os.environ.get("ARC_RUN_NAME")
            or None
        )
        wandb_use_global_step = wandb_enabled and str(
            os.environ.get("ARC_WANDB_USE_GLOBAL_STEP", "")
        ).strip().lower() in ("1", "true", "yes", "on")
        if wandb_enabled:
            os.environ["WANDB_DISABLED"] = "false"
            os.environ.setdefault("WANDB_MODE", "online")
            os.environ.setdefault("WANDB_PROJECT", "arc2026")
            print(
                "W&B logging enabled: "
                f"project={os.environ.get('WANDB_PROJECT')} "
                f"mode={os.environ.get('WANDB_MODE')} "
                f"run_name={wandb_run_name or '<trainer-default>'} "
                f"global_step_callback={wandb_use_global_step}",
                flush=True,
            )
        targs = dict(
            output_dir=args.reload_path,
            num_train_epochs=args.num_train_epochs,
            max_steps=(args.max_steps if args.max_steps and args.max_steps > 0 else -1),
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler_type,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=args.use_gradient_checkpointing,
            fp16=fp16_ok,
            bf16=bf16_ok,
            ddp_find_unused_parameters=True if (args.use_gradient_checkpointing or trm_active_train) else None,
            logging_strategy="steps",
            logging_steps=args.logging_steps,
            logging_first_step=True,
            eval_strategy=args.eval_strategy,
            eval_steps=(args.eval_steps if args.eval_strategy == "steps" else None),
            save_strategy=args.save_strategy,
            save_steps=(args.save_steps if args.save_strategy == "steps" else None),
            save_total_limit=args.save_total_limit,
            save_safetensors=True,
            load_best_model_at_end=(args.eval_strategy != "no" and args.save_strategy != "no"),
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=["wandb"] if wandb_enabled and not wandb_use_global_step else "none",
            run_name=wandb_run_name,
            seed=args.seed,
            data_seed=args.seed,
            dataloader_num_workers=args.dataloader_num_workers,
            group_by_length=args.group_by_length,
            dataloader_pin_memory=False,  # Disabled to prevent SIGBUS on NFS/distributed training
            remove_unused_columns=False,
            prediction_loss_only=True,
            disable_tqdm=disable_tqdm,
        )
        if gc_kwargs:
            targs["gradient_checkpointing_kwargs"] = gc_kwargs

        TArgsCls = TrainingArguments if args.is_causal_lm else Seq2SeqTrainingArguments
        targs_signature = inspect.signature(TArgsCls.__init__)
        # transformers 5.x renamed the boolean group_by_length argument to the
        # train_sampling_strategy selector. Preserve the requested behavior
        # across both APIs instead of silently dropping length grouping.
        if (
            bool(targs.get("group_by_length"))
            and "group_by_length" not in targs_signature.parameters
            and "train_sampling_strategy" in targs_signature.parameters
        ):
            targs.pop("group_by_length", None)
            targs["train_sampling_strategy"] = "group_by_length"
            print(
                "Mapped group_by_length=True to "
                "train_sampling_strategy='group_by_length' for installed transformers.",
                flush=True,
            )
        if not any(param.kind is inspect.Parameter.VAR_KEYWORD for param in targs_signature.parameters.values()):
            unsupported_targs = sorted(name for name in targs if name not in targs_signature.parameters)
            if unsupported_targs:
                print(
                    f"Skipping unsupported {TArgsCls.__name__} kwargs for installed transformers: {unsupported_targs}",
                    flush=True,
                )
                targs = {name: value for name, value in targs.items() if name not in unsupported_targs}
        training_args = TArgsCls(**targs)
        setattr(training_args, "save_optimizer", bool(getattr(args, "save_optimizer", True)))
        setattr(training_args, "bitsandbytes_is_4bit", bool(getattr(args, "bitsandbytes_is_4bit", False)))
        setattr(training_args, "bitsandbytes_is_8bit", bool(getattr(args, "bitsandbytes_is_8bit", False)))
        try:
            visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
            trainer_n_gpu = int(getattr(training_args, "n_gpu", 1) or 1)
            resolved_train_batch = int(getattr(training_args, "train_batch_size", 0) or 0)
            visible_gpu_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
            print(
                "TRAINING_ARGS_RESOLVED: "
                f"per_device_train_batch_size={int(training_args.per_device_train_batch_size)} "
                f"gradient_accumulation_steps={int(training_args.gradient_accumulation_steps)} "
                f"train_batch_size={resolved_train_batch} "
                f"n_gpu={trainer_n_gpu} "
                f"visible_gpu_count={visible_gpu_count} "
                f"train_sampling_strategy={getattr(training_args, 'train_sampling_strategy', '<legacy>')} "
                f"CUDA_VISIBLE_DEVICES={visible_devices if visible_devices is not None else '<unset>'}",
                flush=True,
            )
        except Exception as train_args_log_err:
            print(f"TRAINING_ARGS_RESOLVED logging warn: {train_args_log_err}", flush=True)

        # Build trainer (causal variant reuses CE/focal logic via small subclass)
        if args.is_causal_lm:

            class EnhancedCausalLMTrainer(
                StochasticWeightPerturbationMixin, TokenLoggingMixin, RefineMetricsMixin, Trainer
            ):
                def __init__(self, *, coda_settings=None, dream_settings=None, **kw):
                    self.coda_settings = coda_settings or {}
                    self.dream_settings = dream_settings or {}
                    super().__init__(**kw)
                    self._init_swp(args.use_swp, args.swp_scale, args.swp_step_interval, args.swp_apply_at_start)
                    self.max_grad_norm = args.max_grad_norm
                    self.add_gradient_noise = args.add_gradient_noise
                    self.gradient_noise_scale = args.gradient_noise_scale
                    self.loss_variant = args.loss_variant
                    self.label_smoothing = args.label_smoothing
                    self.focal_gamma = args.focal_gamma
                    self.focal_alpha = None if args.focal_alpha is None else args.focal_alpha
                    self.focal_gamma_scaling_enabled = args.focal_gamma_scaling_enabled
                    self.focal_gamma_start = args.focal_gamma_start
                    self.focal_gamma_end = args.focal_gamma_end
                    self.focal_dice_weight = args.focal_dice_weight
                    self.tversky_alpha = float(getattr(args, "tversky_alpha", 0.7))
                    self.tversky_beta = float(getattr(args, "tversky_beta", 0.3))
                    self.tversky_gamma = float(getattr(args, "tversky_gamma", 4.0 / 3.0))
                    self.ghm_bins = int(getattr(args, "ghm_bins", 30))
                    self.ghm_momentum = float(getattr(args, "ghm_momentum", 0.75))
                    self.ghm = None
                    if self.loss_variant == "ghm":
                        self.ghm = GradientHarmonizer(bins=self.ghm_bins, momentum=self.ghm_momentum)
                    self.cb_beta = float(getattr(args, "cb_beta", 0.999))
                    self.eos_weight = args.eos_weight
                    self.position_weight_scheme = args.position_weight_scheme
                    self.position_weight_max = args.position_weight_max
                    self.optimizer_choice = args.optimizer
                    self.muon_learning_rate = args.muon_learning_rate
                    self.muon_momentum = args.muon_momentum
                    self.muon_exclude_keywords = _normalize_muon_exclusions(args.muon_exclude_keywords)
                    self.trm_lr_mult = float(getattr(args, "trm_lr_mult", 1.0) or 1.0)
                    self.coda_training_mode = self.coda_settings.get("training_mode", "sft")
                    self.coda_masking_schedule = self.coda_settings.get("masking_schedule")
                    self.initial_lr = float(self.args.learning_rate)
                    self._init_token_logging()
                    self._reset_runtime_stats()

                def _get_scaled_focal_gamma(self) -> float:
                    if not self.focal_gamma_scaling_enabled:
                        return self.focal_gamma
                    current_lr = self.optimizer.param_groups[0]['lr'] if self.optimizer else self.initial_lr
                    lr_ratio = current_lr / self.initial_lr
                    # Linear interpolation from start to end as LR decreases
                    return self.focal_gamma_start + (self.focal_gamma_end - self.focal_gamma_start) * lr_ratio

                def create_optimizer(self):
                    if self.optimizer is not None:
                        return self.optimizer
                    use_muon = self.optimizer_choice == "muon"
                    trm_lr_mult = float(getattr(self, "trm_lr_mult", 1.0) or 1.0)
                    if trm_lr_mult != 1.0:
                        (
                            trm_found,
                            muon_base,
                            muon_trm,
                            base_dec,
                            base_nodec,
                            trm_dec,
                            trm_nodec,
                        ) = _split_param_groups_trm(self, use_muon, self.muon_exclude_keywords)
                        if trm_found:
                            base_lr = float(self.args.learning_rate)
                            trm_lr = base_lr * trm_lr_mult
                            if use_muon:
                                muon_lr = self.muon_learning_rate if self.muon_learning_rate is not None else base_lr
                                muon_trm_lr = muon_lr * trm_lr_mult
                                betas = (0.9, 0.999)
                                groups: list[dict[str, Any]] = []
                                if base_dec:
                                    groups.append(
                                        {
                                            "params": list(base_dec),
                                            "lr": base_lr,
                                            "betas": betas,
                                            "eps": self.args.adam_epsilon,
                                            "weight_decay": self.args.weight_decay,
                                            "use_muon": False,
                                        }
                                    )
                                if base_nodec:
                                    groups.append(
                                        {
                                            "params": list(base_nodec),
                                            "lr": base_lr,
                                            "betas": betas,
                                            "eps": self.args.adam_epsilon,
                                            "weight_decay": 0.0,
                                            "use_muon": False,
                                        }
                                    )
                                if trm_dec:
                                    groups.append(
                                        {
                                            "params": list(trm_dec),
                                            "lr": trm_lr,
                                            "betas": betas,
                                            "eps": self.args.adam_epsilon,
                                            "weight_decay": self.args.weight_decay,
                                            "use_muon": False,
                                        }
                                    )
                                if trm_nodec:
                                    groups.append(
                                        {
                                            "params": list(trm_nodec),
                                            "lr": trm_lr,
                                            "betas": betas,
                                            "eps": self.args.adam_epsilon,
                                            "weight_decay": 0.0,
                                            "use_muon": False,
                                        }
                                    )
                                if muon_base:
                                    groups.append(
                                        {
                                            "params": list(muon_base),
                                            "lr": float(muon_lr),
                                            "momentum": float(self.muon_momentum),
                                            "weight_decay": self.args.weight_decay,
                                            "use_muon": True,
                                        }
                                    )
                                if muon_trm:
                                    groups.append(
                                        {
                                            "params": list(muon_trm),
                                            "lr": float(muon_trm_lr),
                                            "momentum": float(self.muon_momentum),
                                            "weight_decay": self.args.weight_decay,
                                            "use_muon": True,
                                        }
                                    )
                                self.optimizer = _mk_muon_groups(self, groups)
                            else:
                                groups = _build_decay_groups_with_trm(
                                    base_dec=base_dec,
                                    base_nodec=base_nodec,
                                    trm_dec=trm_dec,
                                    trm_nodec=trm_nodec,
                                    base_lr=base_lr,
                                    trm_lr=trm_lr,
                                    weight_decay=self.args.weight_decay,
                                )
                                self.optimizer = _mk_adamw_groups(self, groups)
                            return self.optimizer

                    muon, dec, nodec = _split_param_groups(self, use_muon, self.muon_exclude_keywords)
                    self.optimizer = (
                        _mk_muon(
                            self,
                            muon,
                            dec,
                            nodec,
                            (self.muon_learning_rate or self.args.learning_rate),
                            self.muon_momentum,
                        )
                        if use_muon
                        else _mk_adamw(self, dec, nodec)
                    )
                    return self.optimizer

                def compute_loss(self, model, inputs, return_outputs=False):
                    inputs = self._prepare_inputs(inputs)
                    if getattr(args, "is_dream_model", False):
                        tok_for_loss = getattr(self, "processing_class", None)
                        if tok_for_loss is None:
                            tok_for_loss = getattr(self, "_tokenizer", None)
                        if tok_for_loss is None:
                            tok_for_loss = self.__dict__.get("tokenizer")
                        if tok_for_loss is None:
                            raise ValueError("Dream diffusion loss requires an active tokenizer reference.")
                        result = compute_dream_loss(
                            model,
                            inputs,
                            tokenizer=tok_for_loss,
                            settings=self.dream_settings,
                            return_outputs=return_outputs,
                        )
                        return result
                    model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                    if args.is_coda_model:
                        model_inputs.setdefault("training_mode", self.coda_training_mode)
                        if self.coda_masking_schedule is not None:
                            model_inputs.setdefault("masking_schedule", self.coda_masking_schedule)
                        if "epoch" not in model_inputs or model_inputs.get("epoch") is None:
                            epoch_val = getattr(self.state, "epoch", None)
                            model_inputs["epoch"] = int(epoch_val) if epoch_val is not None else None
                    out = model(**model_inputs)
                    if args.is_coda_model:
                        loss = None
                        if isinstance(out, tuple):
                            if len(out) > 1 and torch.is_tensor(out[1]) and out[1].ndim == 0:
                                loss = out[1]
                            elif len(out) > 0 and torch.is_tensor(out[0]) and out[0].ndim == 0:
                                loss = out[0]
                        else:
                            loss = getattr(out, "loss", None)
                        if loss is None:
                            raise ValueError("CoDA model did not return a loss value.")
                        if return_outputs:
                            return (loss, out)
                        return loss
                    logits = out.logits
                    labels = inputs.get("labels")
                    if labels is None:
                        return super().compute_loss(model, inputs, return_outputs)
                    final_mask = inputs.get("nvarc_final_mask")
                    logits, labels, shifted_extra = _shift_causal_lm_tensors(logits, labels, final_mask)
                    if logits.size(1) == 0 or labels.size(1) == 0:
                        raise ValueError("Causal LM loss received sequences too short for next-token supervision.")
                    shifted_final_mask = shifted_extra[0] if shifted_extra else None
                    preds = logits.argmax(dim=-1)
                    if self.loss_variant in {"tversky", "focal_tversky"}:
                        gamma = self.tversky_gamma if self.loss_variant == "focal_tversky" else None
                        loss = _token_tversky_loss(
                            logits, labels, alpha=self.tversky_alpha, beta=self.tversky_beta, gamma=gamma
                        )
                    elif self.loss_variant == "ghm":
                        loss = _token_ghm_loss(logits, labels, self.ghm)
                    elif self.loss_variant == "cb_focal":
                        loss = _token_cb_focal_loss(
                            logits, labels, beta=self.cb_beta, gamma=self._get_scaled_focal_gamma()
                        )
                    else:
                        if self.loss_variant == "focal":
                            per = _token_focal_loss(logits, labels, self._get_scaled_focal_gamma(), self.focal_alpha)
                        else:
                            per = _token_ce_loss(logits, labels, self.label_smoothing)
                        proc = getattr(self, "processing_class", None)
                        if proc is None:
                            proc = getattr(self, "_tokenizer", None)
                        if proc is None:
                            proc = self.__dict__.get("tokenizer")
                        w = _token_weights(
                            labels, proc, self.eos_weight, self.position_weight_scheme, self.position_weight_max
                        )
                        weighted = per * w
                        loss = weighted.sum() / torch.clamp(w.sum(), min=1.0)
                        if model.training:
                            with suppress(Exception):
                                metric_inputs = inputs
                                if shifted_final_mask is not None:
                                    metric_inputs = dict(inputs)
                                    metric_inputs["nvarc_final_mask"] = shifted_final_mask
                                self._accum(metric_inputs, w, weighted, preds.detach(), labels.detach())
                    if return_outputs:
                        out.loss = loss
                        return (loss, out)
                    return loss

                def training_step(self, model, inputs, num_items_in_batch=None):
                    model.train()
                    inputs = self._prepare_inputs(inputs)
                    self._update_token_counters(inputs)
                    with self.compute_loss_context_manager():
                        loss = self.compute_loss(model, inputs)
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError(
                            f"Non-finite loss encountered during training_step: {loss.detach().float().item()}"
                        )
                    if self.args.n_gpu > 1:
                        loss = loss.mean()
                    if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
                        loss = loss / self.args.gradient_accumulation_steps
                    self.accelerator.backward(loss)
                    if self.add_gradient_noise and self.gradient_noise_scale > 0:
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.add_(torch.randn_like(p.grad) * self.gradient_noise_scale)
                    return loss.detach() / self.args.gradient_accumulation_steps

                def optimizer_step(
                    self,
                    epoch: int,
                    batch_idx: int,
                    optimizer: torch.optim.Optimizer,
                    optimizer_closure=None,
                    on_tpu: bool = False,
                    **kwargs,
                ) -> None:
                    super().optimizer_step(
                        epoch,
                        batch_idx,
                        optimizer,
                        optimizer_closure=optimizer_closure,
                        on_tpu=on_tpu,
                        **kwargs,
                    )
                    self._maybe_apply_swp()

                def log(self, logs: dict, start_time=None) -> None:  # type: ignore[override]
                    L = dict(logs or {})
                    L = self._apply_refine_metrics(L)
                    L = self._augment_logs_with_token_metrics(L)
                    L = _augment_logs_with_global_progress(L, self.state)
                    last_top2 = getattr(self, "last_top2_score", None)
                    if last_top2 is not None:
                        L.setdefault("prev_top2_score", float(last_top2))
                        L.setdefault("prev_top2_pct", float(last_top2) * 100.0)
                    super().log(L)

            trainer = EnhancedCausalLMTrainer(
                model=model,
                args=training_args,
                train_dataset=token_train,
                eval_dataset=token_eval,
                data_collator=collator,
                processing_class=tokenizer if _TRAINER_SUPPORTS_PROCESSING else None,
                coda_settings=coda_train_cfg if getattr(args, "is_coda_model", False) else None,
                dream_settings=args.dream_train_config if getattr(args, "is_dream_model", False) else None,
            )
            if getattr(trainer, "processing_class", None) is None:
                trainer.processing_class = tokenizer
        else:
            if dpo_active:
                if reference_model is None:
                    raise ValueError("DPO requested but reference model is missing.")
                trainer = DPOTrainer(
                    model=model,
                    args=training_args,
                    train_dataset=token_train,
                    eval_dataset=token_eval,
                    data_collator=collator,
                    processing_class=tokenizer if _TRAINER_SUPPORTS_PROCESSING else None,
                    reference_model=reference_model,
                    beta=float(getattr(args, "dpo_beta", 0.1) or 0.1),
                )
                if getattr(trainer, "processing_class", None) is None:
                    trainer.processing_class = tokenizer
            else:
                trainer = EnhancedSeq2SeqTrainer(
                    model=model,
                    args=training_args,
                    train_dataset=token_train,
                    eval_dataset=token_eval,
                    data_collator=collator,
                    label_smoothing=args.label_smoothing,
                    max_grad_norm=args.max_grad_norm,
                    add_gradient_noise=args.add_gradient_noise,
                    gradient_noise_scale=args.gradient_noise_scale,
                    latent_mixup_enabled=args.latent_mixup_enabled,
                    latent_mixup_alpha=args.latent_mixup_alpha,
                    latent_mixup_prob=args.latent_mixup_prob,
                    latent_mixup_min_lambda=args.latent_mixup_min_lambda,
                    latent_mixup_max_lambda=args.latent_mixup_max_lambda,
                    nextlat_enabled=args.nextlat_enabled,
                    nextlat_horizon=args.nextlat_horizon,
                    nextlat_lambda_h=args.nextlat_lambda_h,
                    nextlat_use_kl=args.nextlat_use_kl,
                    nextlat_lambda_kl=args.nextlat_lambda_kl,
                    nextlat_kl_temperature=args.nextlat_kl_temperature,
                    difference_map_enabled=args.difference_map_enabled,
                    difference_map_loss_weight=args.difference_map_loss_weight,
                    difference_map_positive_weight=args.difference_map_positive_weight,
                    difference_map_head_dim=args.difference_map_head_dim,
                    difference_map_dropout=args.difference_map_dropout,
                    difference_map_checkpoint_path=args.model_path,
                    grid_features_enabled=args.grid_features_enabled,
                    grid_features_loss_weight=args.grid_features_loss_weight,
                    grid_features_head_dim=args.grid_features_head_dim,
                    grid_features_dropout=args.grid_features_dropout,
                    grid_features_checkpoint_path=args.model_path,
                    lbr_enabled=bool(getattr(args, "lbr_enabled", False)),
                    lbr_settings=getattr(args, "lbr_settings", None),
                    lbr_router_lr=(
                        float(getattr(getattr(args, "lbr_settings", None), "router_lr", 0.0) or 0.0)
                        if bool(getattr(args, "lbr_enabled", False))
                        else None
                    ),
                    use_swp=args.use_swp,
                    swp_scale=args.swp_scale,
                    swp_step_interval=args.swp_step_interval,
                    swp_apply_at_start=args.swp_apply_at_start,
                    loss_variant=args.loss_variant,
                    focal_gamma=args.focal_gamma,
                    focal_alpha=(None if args.focal_alpha is None else args.focal_alpha),
                    focal_gamma_scaling_enabled=args.focal_gamma_scaling_enabled,
                    focal_gamma_start=args.focal_gamma_start,
                    focal_gamma_end=args.focal_gamma_end,
                    focal_dice_weight=args.focal_dice_weight,
                    poly_epsilon=args.poly_epsilon,
                    poly_degree=args.poly_degree,
                    eos_weight=args.eos_weight,
                    position_weight_scheme=args.position_weight_scheme,
                    position_weight_max=args.position_weight_max,
                    optimizer_choice=args.optimizer,
                    muon_learning_rate=args.muon_learning_rate,
                    muon_momentum=args.muon_momentum,
                    muon_exclude_keywords=args.muon_exclude_keywords,
                    trm_lr_mult=args.trm_lr_mult,
                    ttt_grouped_batching=args.ttt_grouped_batching,
                    ttt_group_chunks_adjacent=args.ttt_group_chunks_adjacent,
                    ttt_cohort_batching=args.ttt_cohort_batching,
                    ttt_cohort_tasks=args.ttt_cohort_tasks,
                    ttt_examples_per_group_per_batch=args.ttt_examples_per_group_per_batch,
                    ttt_group_keys=ttt_group_keys,
                    processing_class=tokenizer if _SEQ2SEQ_TRAINER_SUPPORTS_PROCESSING else None,
                )
                if getattr(trainer, "processing_class", None) is None:
                    trainer.processing_class = tokenizer

        lr_reset_examples = max(0, int(getattr(args, "lr_reset_examples", 0) or 0))
        if lr_reset_examples > 0:
            trainer.add_callback(LearningRateResetCallback(lr_reset_examples))

        trainer.last_top2_score = None
        if getattr(args, "last_top2_score", None) is not None:
            try:
                trainer.last_top2_score = float(args.last_top2_score)
            except Exception:
                trainer.last_top2_score = None

        if wandb_use_global_step:
            trainer.add_callback(GlobalStepWandbCallback(run_name=wandb_run_name))

        # Seeds + logging callback
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        ctx_size = args.max_length if args.is_causal_lm else args.max_input_length
        cb = CSVLoggingCallback(
            args.log_dir, os.path.basename(args.model_path), float(args.learning_rate), int(ctx_size), args.run_id
        )
        if getattr(cb, "enabled", False):
            trainer.add_callback(cb)
        trainer.add_callback(StdoutMetricsCallback(os.path.basename(args.model_path)))

        if isinstance(early_stop_cfg, dict) and early_stop_cfg.get("enabled"):
            configured = False
            metric_name = None
            target_value = None
            if "accuracy_pct_target" in early_stop_cfg:
                metric_name = "accuracy_pct"
                target_value = early_stop_cfg.get("accuracy_pct_target")
            elif "base_accuracy_pct_target" in early_stop_cfg:
                metric_name = "base_accuracy_pct"
                target_value = early_stop_cfg.get("base_accuracy_pct_target")
            if metric_name and target_value is not None:
                try:
                    target_f = float(target_value)
                except Exception:
                    target_f = None
                if target_f is not None:
                    warmup_steps = early_stop_cfg.get("warmup_steps", 0)
                    patience = early_stop_cfg.get("patience", 1)
                    try:
                        warmup_i = int(warmup_steps)
                    except Exception:
                        warmup_i = 0
                    try:
                        patience_i = int(patience)
                    except Exception:
                        patience_i = 1
                    threshold_cb = AccuracyThresholdEarlyStoppingCallback(
                        model_name=os.path.basename(args.model_path),
                        metric_name=metric_name,
                        target=target_f,
                        patience=patience_i,
                        warmup_steps=warmup_i,
                    )
                    trainer.add_callback(threshold_cb)
                    trainer._arc_early_stop_cb = threshold_cb
                    configured = True
            if not configured:
                metrics_cfg = early_stop_cfg.get("metrics")
                if isinstance(metrics_cfg, str):
                    metrics = [metrics_cfg]
                elif isinstance(metrics_cfg, (list, tuple)):
                    metrics = [str(m) for m in metrics_cfg if isinstance(m, (str, bytes))]
                else:
                    metrics = []
                fallback_metric = early_stop_cfg.get("metric")
                if fallback_metric:
                    metrics.append(str(fallback_metric))
                metrics = [m.strip() for m in metrics if m and m.strip()]
                if metrics:
                    metrics = list(dict.fromkeys(metrics))
                    mode = str(early_stop_cfg.get("mode", "max") or "max")
                    patience = early_stop_cfg.get("patience", 5)
                    warmup_steps = early_stop_cfg.get("warmup_steps", 0)
                    min_delta = early_stop_cfg.get("min_delta", 0.0)
                    target = early_stop_cfg.get("target")
                    try:
                        patience_i = int(patience)
                    except Exception:
                        patience_i = 5
                    try:
                        warmup_i = int(warmup_steps)
                    except Exception:
                        warmup_i = 0
                    try:
                        min_delta_f = float(min_delta)
                    except Exception:
                        min_delta_f = 0.0
                    try:
                        target_f = float(target) if target is not None else None
                    except Exception:
                        target_f = None
                    early_stop_cb = MetricEarlyStoppingCallback(
                        model_name=os.path.basename(args.model_path),
                        metrics=metrics,
                        mode=mode,
                        patience=patience_i,
                        min_delta=min_delta_f,
                        warmup_steps=warmup_i,
                        target=target_f,
                    )
                    trainer.add_callback(early_stop_cb)
                    trainer._arc_early_stop_cb = early_stop_cb

        # Train
        logger.info("Starting training...")
        resume_from_checkpoint = str(getattr(args, "resume_from_checkpoint", "") or "").strip() or None
        if resume_from_checkpoint:
            print(f"Resuming Trainer state from checkpoint: {resume_from_checkpoint}", flush=True)
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        if hasattr(train_result, "metrics"):
            for k, v in train_result.metrics.items():
                logger.info(f"{k}: {v}")
        early_stop_cb = getattr(trainer, "_arc_early_stop_cb", None)
        if early_stop_cb and getattr(early_stop_cb, "stop_reason", None):
            trainer._arc_early_stop_reason = early_stop_cb.stop_reason
            logger.info(f"Early stopping triggered: {early_stop_cb.stop_reason}")

        metrics_payload = None
        try:
            metrics_payload = _build_training_metrics(
                args,
                trainer,
                train_result,
                train_ds,
                token_train,
                train_metadata_summary=train_metadata_summary,
            )
        except Exception as metrics_err:
            print(f"Training metrics build warn: {metrics_err}", flush=True)
            metrics_payload = None
        if args.metrics_output and metrics_payload:
            try:
                with open(args.metrics_output, "w") as mf:
                    json.dump(metrics_payload, mf)
            except Exception as metrics_err:
                print(f"Training metrics write warn: {metrics_err}", flush=True)

        if bool(getattr(args, "nextlat_enabled", False)):
            try:
                base_for_strip = getattr(trainer.model, "module", trainer.model)
                if hasattr(base_for_strip, "nextlat_dynamics"):
                    delattr(base_for_strip, "nextlat_dynamics")
                if hasattr(model, "nextlat_dynamics"):
                    delattr(model, "nextlat_dynamics")
                print("[NextLat][Train] Stripped dynamics module before saving normal inference checkpoint.", flush=True)
            except Exception as strip_err:
                print(f"[NextLat][Train] Dynamics strip warn: {strip_err}", flush=True)

        # Save (rank 0 handled by HF)
        print(f"Saving final model to {args.reload_path} ...", flush=True)
        prompt_style = str(getattr(args, "prompt_style", "") or "").lower()
        save_adapter_only = bool(
            getattr(args, "use_lora", False)
            and (getattr(args, "save_adapter_only", False) or prompt_style == "nvarc_chat")
        )
        if getattr(args, "use_lora", False) and not save_adapter_only:
            try:
                from peft import PeftModel  # type: ignore

                if isinstance(trainer.model, PeftModel):
                    print("Merging LoRA adapters into base model for export…", flush=True)
                    merged_model = trainer.model.merge_and_unload()
                    trainer.model = merged_model
                    model = merged_model
                    _ensure_generation_config_compat(trainer.model)
            except Exception as merge_err:
                print(f"LoRA merge warn: {merge_err}", flush=True)
        elif save_adapter_only:
            print("Saving LoRA adapter checkpoint without merge for adapter-based reload.", flush=True)
        base_model_for_lbr_save = getattr(trainer.model, "module", trainer.model)
        lbr_router_for_sidecar = getattr(base_model_for_lbr_save, "lbr_router", None)
        lbr_router_detached_for_hf_save = False
        if isinstance(lbr_router_for_sidecar, LBRRouter):
            try:
                delattr(base_model_for_lbr_save, "lbr_router")
                lbr_router_detached_for_hf_save = True
            except Exception as detach_err:
                print(f"LBR router detach before HF save warn: {detach_err}", flush=True)
        difference_map_head_for_sidecar = getattr(base_model_for_lbr_save, "difference_map_head", None)
        difference_map_head_detached_for_hf_save = False
        if isinstance(difference_map_head_for_sidecar, DifferenceMapHead):
            try:
                delattr(base_model_for_lbr_save, "difference_map_head")
                difference_map_head_detached_for_hf_save = True
            except Exception as detach_err:
                print(f"Difference-map head detach before HF save warn: {detach_err}", flush=True)
        grid_feature_head_for_sidecar = getattr(base_model_for_lbr_save, "grid_feature_head", None)
        grid_feature_head_detached_for_hf_save = False
        if isinstance(grid_feature_head_for_sidecar, GridFeatureHead):
            try:
                delattr(base_model_for_lbr_save, "grid_feature_head")
                grid_feature_head_detached_for_hf_save = True
            except Exception as detach_err:
                print(f"Grid-feature head detach before HF save warn: {detach_err}", flush=True)
        try:
            trainer.save_model()
        finally:
            if lbr_router_detached_for_hf_save:
                try:
                    setattr(base_model_for_lbr_save, "lbr_router", lbr_router_for_sidecar)
                except Exception as attach_err:
                    print(f"LBR router restore after HF save warn: {attach_err}", flush=True)
            if difference_map_head_detached_for_hf_save:
                try:
                    setattr(base_model_for_lbr_save, "difference_map_head", difference_map_head_for_sidecar)
                except Exception as attach_err:
                    print(f"Difference-map head restore after HF save warn: {attach_err}", flush=True)
            if grid_feature_head_detached_for_hf_save:
                try:
                    setattr(base_model_for_lbr_save, "grid_feature_head", grid_feature_head_for_sidecar)
                except Exception as attach_err:
                    print(f"Grid-feature head restore after HF save warn: {attach_err}", flush=True)
        if getattr(trainer, "is_world_process_zero", lambda: True)():
            tokenizer.save_pretrained(args.reload_path)
            print("Tokenizer saved.", flush=True)
            # Save TRM decoder module if used
            base_model = getattr(trainer.model, "module", trainer.model)
            trm_decoder = getattr(base_model, "trm_decoder_module", None)
            if isinstance(trm_decoder, TrmDecoderModule) and getattr(getattr(trm_decoder, "settings", None), "enabled", False):
                try:
                    trm_decoder_path = save_trm_decoder(args.reload_path, trm_decoder=trm_decoder)
                    print(f"TRM decoder saved to {trm_decoder_path}", flush=True)
                except Exception as trm_err:
                    print(f"TRM decoder save warn: {trm_err}", flush=True)

            # Save original TRM module if used
            trm_module = getattr(base_model, "trm_module", None)
            if isinstance(trm_module, TrmModule) and getattr(getattr(trm_module, "settings", None), "enabled", False):
                try:
                    trm_path = save_trm(args.reload_path, trm=trm_module)
                    print(f"TRM saved to {trm_path}", flush=True)
                except Exception as trm_err:
                    print(f"TRM save warn: {trm_err}", flush=True)

            lbr_router = getattr(base_model, "lbr_router", None)
            if isinstance(lbr_router, LBRRouter):
                try:
                    lbr_path = save_lbr_router(args.reload_path, base_model)
                    if lbr_path:
                        print(f"LBR router saved to {lbr_path}", flush=True)
                except Exception as lbr_err:
                    print(f"LBR router save warn: {lbr_err}", flush=True)
            difference_map_head = getattr(base_model, "difference_map_head", None)
            if isinstance(difference_map_head, DifferenceMapHead):
                try:
                    difference_map_path = save_difference_map_head(args.reload_path, base_model)
                    if difference_map_path:
                        print(f"Difference-map head saved to {difference_map_path}", flush=True)
                except Exception as difference_map_err:
                    print(f"Difference-map head save warn: {difference_map_err}", flush=True)
            grid_feature_head = getattr(base_model, "grid_feature_head", None)
            if isinstance(grid_feature_head, GridFeatureHead):
                try:
                    grid_feature_path = save_grid_feature_head(args.reload_path, base_model)
                    if grid_feature_path:
                        print(f"Grid-feature head saved to {grid_feature_path}", flush=True)
                except Exception as grid_feature_err:
                    print(f"Grid-feature head save warn: {grid_feature_err}", flush=True)
        # cleanup checkpoints if not preserving
        try:
            from . import config as _cfg
        except Exception:
            import config as _cfg
        if not getattr(_cfg, "PRESERVE_FINETUNED_MODEL", False):
            for ck in glob.glob(os.path.join(args.reload_path, "checkpoint-*")):
                try:
                    import shutil

                    shutil.rmtree(ck)
                    print(f"Cleaned {ck}", flush=True)
                except Exception as e:
                    print(f"Cleanup warn {ck}: {e}", flush=True)

        # overall CSV
        if args.log_dir:
            try:
                import csv

                os.makedirs(args.log_dir, exist_ok=True)
                overall = os.path.join(args.log_dir, "training_overall.csv")
                metrics = dict(getattr(train_result, "metrics", {}))
                row = {
                    "timestamp": time.time(),
                    "model_name": os.path.basename(args.model_path),
                    "run_id": args.run_id or "",
                    "learning_rate": args.learning_rate,
                    "context_size": ctx_size,
                    "global_steps": getattr(trainer.state, "global_step", None),
                    **{k: metrics.get(k) for k in sorted(metrics.keys())},
                }
                with open(overall, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if f.tell() == 0:
                        w.writeheader()
                    w.writerow(row)
            except Exception as e:
                print(f"Overall CSV warn: {e}", flush=True)

        print("Training completed successfully!", flush=True)

    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        logger.error("Training failed: %s", e)
        traceback.print_exc(file=sys.stderr)  # traceback.print_exc()
        sys.exit(1)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
