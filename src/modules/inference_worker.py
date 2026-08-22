#!/usr/bin/env python3
from collections import defaultdict
from contextlib import suppress, contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
import copy
import glob
import json
import logging
import math
import numpy as np
import os
import re
import signal
import sys
import textwrap
import time
import types
from typing import Any
import warnings


warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*assign=True.*", category=UserWarning)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Import Unsloth compatibility before transformers/peft so Unsloth can patch
# the runtime when the optional dependency is installed.
try:  # noqa: E402 - optional dependency
    from . import unsloth_compat as _unsloth_compat
except Exception:  # pragma: no cover - script mode fallback
    try:
        import unsloth_compat as _unsloth_compat  # type: ignore
    except Exception:
        _unsloth_compat = None

import torch  # noqa: E402
from torch.cuda import empty_cache  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import tqdm  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from transformers.modeling_outputs import BaseModelOutput  # noqa: E402
try:  # noqa: E402 - optional when converting Flax checkpoints into PyTorch
    from transformers.modeling_flax_pytorch_utils import (  # type: ignore
        load_flax_checkpoint_in_pytorch_model,
        load_flax_weights_in_pytorch_model,
    )
except Exception:  # pragma: no cover - optional dependency
    load_flax_checkpoint_in_pytorch_model = None  # type: ignore[assignment]
    load_flax_weights_in_pytorch_model = None  # type: ignore[assignment]


try:
    from .hf_compat import (
        allow_unsafe_torch_load_for_trusted_local_path,
        apply_t5gemma_config_patch,
        configure_tokenizer_context_limits,
        load_auto_tokenizer_with_local_fallback,
        load_seq2seq_model_with_local_bin_fallback,
        resize_token_embeddings_for_tokenizer,
        suppress_hf_progress_bars,
    )
    from .looped_seq2seq_decoder import apply_looped_seq2seq_decoder
except Exception:  # pragma: no cover - script mode fallback
    from hf_compat import (  # type: ignore
        allow_unsafe_torch_load_for_trusted_local_path,
        apply_t5gemma_config_patch,
        configure_tokenizer_context_limits,
        load_auto_tokenizer_with_local_fallback,
        load_seq2seq_model_with_local_bin_fallback,
        resize_token_embeddings_for_tokenizer,
        suppress_hf_progress_bars,
    )
    from looped_seq2seq_decoder import apply_looped_seq2seq_decoder  # type: ignore

apply_t5gemma_config_patch("inference_worker")

if _unsloth_compat is None:  # pragma: no cover - defensive fallback
    raise ImportError("Unable to import unsloth_compat helper module")

load_unsloth_causal_model = _unsloth_compat.load_unsloth_causal_model
load_unsloth_model = _unsloth_compat.load_unsloth_model
prepare_unsloth_for_inference = _unsloth_compat.prepare_unsloth_for_inference
resolve_unsloth_max_seq_length = _unsloth_compat.resolve_unsloth_max_seq_length
unsloth_available = _unsloth_compat.unsloth_available
unsloth_requested = _unsloth_compat.unsloth_requested
unsloth_unavailable_reason = _unsloth_compat.unsloth_unavailable_reason

try:
    from . import config
    from .giotto import run_giotto_batch_inference, run_giotto_task_inference
    from .grid_utils import (
        grid_to_nvarc_string,
        grid_to_string,
        is_grid,
        makeprompt,
        output_prefix,
        output_to_grid,
        prompt_style_uses_compact_suffix,
    )
    from .grid_features import (
        GridFeatureHead,
        attach_grid_feature_head,
        load_grid_feature_head,
        predict_grid_features,
        rank_grid_candidates,
    )
    from .legacy_output_metadata import (
        build_legacy_token_confidence_sidecar,
        extract_legacy_output_metadata,
        rank_texts_by_legacy_metadata,
    )
    from .refine_utils import ensure_general_prompt_prefix
    from .generation.lbr import LBRRouter, LBRSettings, attach_lbr_router, lbr_generate_texts, load_lbr_router
    from .symbolic_filters import passes_symbolic_filters
    from .span_corruption_refine import SpanCorruptionRefineSettings, refine_span_corruption_batch
    from .trm import (
        TrmModule,
        TrmDecoderModule,
        TrmSettings,
        build_trm_settings_from_config,
        load_trm,
        load_trm_decoder,
        trm_generate,
        trm_decoder_generate,
    )
    from .transformations import apply_decoder_description, mix_augms
    from .quantization_utils import build_bitsandbytes_kwargs
except Exception:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import config
    from giotto import run_giotto_batch_inference, run_giotto_task_inference  # type: ignore
    from grid_utils import (
        grid_to_nvarc_string,
        grid_to_string,
        is_grid,
        makeprompt,
        output_prefix,
        output_to_grid,
        prompt_style_uses_compact_suffix,
    )
    from grid_features import (  # type: ignore
        GridFeatureHead,
        attach_grid_feature_head,
        load_grid_feature_head,
        predict_grid_features,
        rank_grid_candidates,
    )
    from legacy_output_metadata import (  # type: ignore
        build_legacy_token_confidence_sidecar,
        extract_legacy_output_metadata,
        rank_texts_by_legacy_metadata,
    )
    from refine_utils import ensure_general_prompt_prefix
    from generation.lbr import LBRRouter, LBRSettings, attach_lbr_router, lbr_generate_texts, load_lbr_router  # type: ignore
    from symbolic_filters import passes_symbolic_filters  # type: ignore
    from span_corruption_refine import SpanCorruptionRefineSettings, refine_span_corruption_batch
    from trm import (
        TrmModule,
        TrmDecoderModule,
        TrmSettings,
        build_trm_settings_from_config,
        load_trm,
        load_trm_decoder,
        trm_generate,
        trm_decoder_generate,
    )
    from transformations import apply_decoder_description, mix_augms
    from quantization_utils import build_bitsandbytes_kwargs

try:
    from .terminal_vis import draw_grid_terminal  # type: ignore
except Exception:  # pragma: no cover - optional import
    try:
        from terminal_vis import draw_grid_terminal  # type: ignore
    except Exception:
        draw_grid_terminal = None

logger = logging.getLogger(__name__)

_GRAPH_NN_HELPERS: dict[str, Any] = {}

MAX_SIGNAL_SECONDS = (1 << 31) - 1

# Track models that have encountered mixed-precision failures so we can auto-disable
# MP for the remainder of the worker lifetime.
_MP_DISABLED_MODELS: set[int] = set()


_SPECIAL_TOKEN_PATTERN = re.compile(r"<\|[^>]+?\|>")


def _directory_has_model_weights(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    direct_files = (
        "pytorch_model.bin",
        "model.safetensors",
        "pytorch_model.safetensors",
        "model.bin",
    )
    if any(os.path.exists(os.path.join(path, name)) for name in direct_files):
        return True
    if glob.glob(os.path.join(path, "model-*.safetensors")):
        return True
    if os.path.exists(os.path.join(path, "model.safetensors.index.json")):
        return True
    if glob.glob(os.path.join(path, "pytorch_model-*.bin")):
        return True
    return os.path.exists(os.path.join(path, "pytorch_model.bin.index.json"))


def _resolve_peft_adapter_source(path: str) -> tuple[str | None, dict[str, Any] | None]:
    if not path or not os.path.isdir(path):
        return None, None
    adapter_cfg_path = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(adapter_cfg_path):
        return None, None
    if _directory_has_model_weights(path):
        return None, None
    has_adapter_weights = any(
        os.path.exists(os.path.join(path, candidate))
        for candidate in ("adapter_model.bin", "adapter_model.safetensors")
    )
    if not has_adapter_weights:
        return None, None
    try:
        with open(adapter_cfg_path, "r") as f:
            adapter_cfg = json.load(f)
    except Exception as exc:
        logger.warning("Adapter config read warn (%s): %s", path, exc)
        return None, None
    base_model = adapter_cfg.get("base_model_name_or_path")
    if not base_model or not str(base_model).strip():
        logger.warning("Adapter config missing base_model_name_or_path at %s", adapter_cfg_path)
        return None, None
    return str(base_model).strip(), adapter_cfg


def _retie_seq2seq_embeddings(model) -> bool:
    repaired = False
    try:
        shared = getattr(model, "shared", None)
        if shared is None or not hasattr(shared, "weight"):
            model_type = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
            if "t5gemma" in model_type or "gemma" in model_type:
                logger.info(
                    "Skipping seq2seq embedding retie: no shared table (preserving checkpoint embed separation)."
                )
            return False
        lm_head = getattr(model, "lm_head", None)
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
                cfg = getattr(model, "config", None)
                if cfg is not None:
                    try:
                        setattr(cfg, "tie_word_embeddings", False)
                    except Exception:
                        pass
                logger.info("Preserving distinct lm_head.weight and shared.weight; tie_word_embeddings=False.")
        if not skip_full_tie and hasattr(model, "tie_weights"):
            model.tie_weights()
        shared = getattr(model, "shared", None)
        for emb in (
            getattr(getattr(model, "encoder", None), "embed_tokens", None),
            getattr(getattr(model, "decoder", None), "embed_tokens", None),
        ):
            if emb is None or getattr(getattr(emb, "weight", None), "is_meta", False):
                continue
            if (
                shared is not None
                and not getattr(shared.weight, "is_meta", False)
                and emb.weight.data_ptr() != shared.weight.data_ptr()
            ):
                emb.weight = shared.weight
                repaired = True
    except Exception as exc:
        logger.warning("Seq2seq embedding repair failed: %s", exc)
    return repaired


@contextmanager
def _mc_dropout_mode(model):
    try:
        was_training = bool(getattr(model, "training", False))
    except Exception:
        was_training = None
    try:
        if hasattr(model, "train"):
            model.train()
        yield
    finally:
        if was_training is not None and hasattr(model, "train"):
            with suppress(Exception):
                model.train(was_training)


def _sanitize_model_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = _SPECIAL_TOKEN_PATTERN.sub(" ", str(text))
    cleaned = re.sub(r"<im_(start|end)>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+\n", "\n", cleaned)
    cleaned = re.sub(r"\n\s+", "\n", cleaned)
    cleaned = re.sub(r"[\t\r]", " ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip()

# =============================== OOM utils ===============================
OOM_KEYWORDS = (
    "out of memory",
    "oom",
    "cuda out of memory",
    "cuda error: out of memory",
    "memory allocation",
    "insufficient memory",
    "memory error",
    "device memory",
    "failed to allocate",
    "memory limit exceeded",
    "torch.cuda.outofmemoryerror",
    "resource exhausted",
)


def is_gpu_oom_error(e) -> bool:
    return any(k in str(e).lower() for k in OOM_KEYWORDS)


def calculate_reduced_batch_size_gpu(bs: int, factor=0.5, min_bs=1) -> int:
    return max(int(bs * float(factor)), int(min_bs))


def wait_and_clear_gpu_memory(attempt: int, base_wait=1.0, max_wait=30.0) -> None:
    w = min(base_wait * (2**attempt), max_wait)
    logger.info(f"GPU OOM backoff {w:.1f}s")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        with suppress(Exception):
            torch.cuda.synchronize()
    time.sleep(w)


@dataclass
class GenerationConfig:
    num_beams: int = 1
    num_return_sequences: int = 1
    top_k: int | None = None
    top_p: float | None = None
    temperature: float = 1.0
    max_generation_length: int = 600
    max_input_length: int = 2048
    generation_use_cache: bool | None = None
    use_mixed_precision: bool = False
    use_diverse_beam_search: bool = False
    diverse_num_groups: int = 2
    diverse_penalty: float = 0.5
    model_type: str = "seq2seq"
    is_causal_lm: bool = False
    max_length: int = 4096
    prompt_format: str = "legacy"
    generation_mode: str = "standard"
    nvarc_notebook_dfs_fallback_mode: str = "standard"
    diffusion_steps: int | None = None
    diffusion_eps: float | None = None
    diffusion_alg: str | None = None
    diffusion_alg_temp: float | None = None
    coda_quality_profile: str | None = None
    coda_quality_presets: dict | None = None
    dfs_min_prob: float | None = None
    dfs_min_prob_greedy: float | None = None
    dfs_max_expansions: int | None = None
    dfs_suppress_tokens: tuple[int, ...] | None = None
    mc_dropout_enabled: bool = False
    mc_dropout_passes: int = 0
    mc_dropout_seed: int | None = None
    force_single_char_decoding: bool = False
    single_char_allowed_chars: str = "0123456789 .\\n"
    single_char_min_new_tokens: int = 0
    llada_block_length: int | None = None
    llada_remasking: str = "low_confidence"
    llada_cfg_scale: float = 0.0
    llada_mask_token_id: int | None = None
    llada_logits_eos_inf: bool = False
    llada_confidence_eos_eot_inf: bool = False
    # Graph decoding support removed.
    # Refinement mode: "none", "span", "latent", "both" (latent=TRM)
    refine_mode: str = "none"
    # TRM (Tiny Recursive Model) settings
    trm_enabled: bool = False
    trm_max_steps: int = 32
    trm_n_latent: int = 6
    trm_use_halt: bool = False
    trm_halt_threshold: float = 0.99
    lbr: dict[str, Any] | None = None


@dataclass
class AdaptiveConfig:
    min_batch_size: int = 1
    max_oom_retries: int = 3
    oom_reduction_factor: float = 0.5


@dataclass
class PreviewController:
    enabled: bool
    interval: int
    max_samples: int
    rank: int
    batches: int = 0
    total: int = 0
    non_empty: int = 0
    sample_offset: int = 0

    def process_batch(
        self,
        payloads: list[dict[str, Any]],
        texts_batch: list[list[str]],
        worker_settings: dict[str, Any],
        baseline_batch: list[list[str]] | None = None,
        refine_prompts: list[str] | None = None,
        trm_raw_batch: list[str] | None = None,
        trm_token_ids_batch: list[list[int]] | None = None,
    ) -> None:
        if not self.enabled:
            return
        batch_total = len(texts_batch)
        self.batches += 1
        self.total += batch_total
        self.non_empty += sum(
            1 for seqs in texts_batch if seqs and _sanitize_model_text(seqs[0])
        )
        if not self.interval or self.batches % self.interval or not payloads:
            return
        pct = (self.non_empty / self.total) * 100.0 if self.total else 0.0
        print(
            f"\n[Preview][Rank {self.rank}] Batch {self.batches}: "
            f"processed {self.total} prompts; non-empty {self.non_empty} ({pct:.1f}%)"
        )
        sample_span = min(self.max_samples, len(payloads))
        for offset in range(sample_span):
            idx = (self.sample_offset + offset) % len(payloads)
            raw_text = texts_batch[idx][0] if idx < len(texts_batch) and texts_batch[idx] else ""
            baseline_text = None
            if baseline_batch is not None and idx < len(baseline_batch) and baseline_batch[idx]:
                baseline_text = baseline_batch[idx][0]
            refine_prompt = None
            if refine_prompts is not None and idx < len(refine_prompts):
                refine_prompt = refine_prompts[idx]
            trm_raw_text = None
            if trm_raw_batch is not None and idx < len(trm_raw_batch):
                trm_raw_text = trm_raw_batch[idx]
            trm_token_ids = None
            if trm_token_ids_batch is not None and idx < len(trm_token_ids_batch):
                trm_token_ids = trm_token_ids_batch[idx]
            payload = payloads[idx]
            label = payload.get("display") or payload.get("base_key") or f"idx{idx}"
            _emit_preview_sample(
                label,
                payload.get("prompt", ""),
                raw_text,
                baseline_text,
                trm_raw_text,
                trm_token_ids,
                refine_prompt,
                payload.get("expected_text"),
                payload.get("expected_grid"),
                worker_settings,
            )
        self.sample_offset = (self.sample_offset + sample_span) % max(1, len(payloads))
        sys.stdout.flush()


def _expand_escaped_chars(raw: Any) -> str:
    text = "" if raw is None else str(raw)
    return text.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")


def _single_character_allowed_token_ids(tokenizer, allowed_chars: Any) -> tuple[int, ...]:
    ids: list[int] = []
    for ch in _expand_escaped_chars(allowed_chars or "0123456789 .\\n"):
        try:
            encoded = tokenizer.encode(ch, add_special_tokens=False)
        except Exception:
            encoded = []
        if len(encoded) == 1:
            ids.append(int(encoded[0]))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        ids.append(int(eos_id))
    return tuple(dict.fromkeys(ids))


def _single_character_prefix_allowed_tokens_fn(tokenizer, cfg: GenerationConfig):
    allowed = list(_single_character_allowed_token_ids(tokenizer, cfg.single_char_allowed_chars))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    non_terminal = [tok for tok in allowed if eos_id is None or int(tok) != int(eos_id)]
    if not non_terminal:
        non_terminal = allowed
    min_new_tokens = max(0, int(cfg.single_char_min_new_tokens or 0))

    def _prefix_allowed_tokens(_batch_id: int, beam_input_ids: torch.Tensor) -> list[int]:
        if eos_id is not None and min_new_tokens > 0:
            try:
                generated_len = max(0, int(beam_input_ids.shape[-1]) - 1)
            except Exception:
                generated_len = 0
            if generated_len < min_new_tokens:
                return non_terminal
        return allowed

    return _prefix_allowed_tokens


@dataclass
class RefineContext:
    enabled: bool
    settings: SpanCorruptionRefineSettings | None = None
    generation: GenerationConfig | None = None
    worker_settings: dict[str, Any] | None = None
    replace_original: bool = True
    always_use_original: bool = False

    def emit_banner(self, rank: int) -> None:
        if not self.enabled or self.worker_settings is None or self.settings is None:
            return
        if self.worker_settings.get("_refine_banner_emitted"):
            return
        self.worker_settings["_refine_banner_emitted"] = True
        print(
            f"[Rank {rank}] Refinement mode=span_corruption "
            f"(steps={self.settings.steps}, mask={self.settings.min_mask_pct:.1f}→{self.settings.max_mask_pct:.1f}%, "
            f"top_k={self.settings.top_k})"
        )

    def apply(
        self,
        model,
        tokenizer,
        device,
        prompts: list[str],
        texts_batch: list[list[str]],
        adaptive_cfg: AdaptiveConfig,  # kept for signature compatibility
    ) -> tuple[list[list[str]], list[str] | None]:
        if not self.enabled or not self.worker_settings or self.settings is None or self.generation is None:
            return texts_batch, None
        try:
            gen_kwargs = _generation_config_to_kwargs(self.generation)
            refined, debug_prompts = refine_span_corruption_batch(
                model,
                tokenizer,
                device,
                prompts,
                texts_batch,
                settings=self.settings,
                generation_kwargs=gen_kwargs,
            )
            return refined, debug_prompts
        except Exception as exc:
            logger.warning(
                "Refine pass failed; using drafts. Error: %s",
                exc,
                exc_info=True,
            )
            return texts_batch, None


@dataclass
class TrmContext:
    """Context for TRM iterative inference (x/y/z recursion)."""

    enabled: bool
    trm: TrmModule | None = None
    trm_decoder: TrmDecoderModule | None = None  # New decoder module (simple GRU)
    settings: TrmSettings | None = None
    generation: GenerationConfig | None = None
    worker_settings: dict[str, Any] | None = None

    def emit_banner(self, rank: int) -> None:
        if not self.enabled or self.worker_settings is None or self.settings is None:
            return
        if self.worker_settings.get("_trm_banner_emitted"):
            return
        self.worker_settings["_trm_banner_emitted"] = True
        module_type = "decoder" if self.trm_decoder is not None else "attention"
        print(
            f"[Rank {rank}] TRM enabled (type={module_type}, max_steps={self.settings.max_steps}, "
            f"n_latent={self.settings.n_latent}, use_halt={self.settings.use_halt}, "
            f"threshold={self.settings.halt_threshold})",
            flush=True,
        )

    def apply(
        self,
        model,
        tokenizer,
        device,
        prompts: list[str],
        texts_batch: list[list[str]],
        adaptive_cfg: AdaptiveConfig,  # kept for signature compatibility
    ) -> tuple[list[list[str]], dict[str, Any] | None, list[str] | None, list[list[int]] | None]:
        # Check if we have either the old or new TRM module
        has_trm = self.trm is not None or self.trm_decoder is not None
        if (
            not self.enabled
            or not self.worker_settings
            or self.settings is None
            or self.generation is None
            or not has_trm
            or not prompts
        ):
            return texts_batch, None, None, None

        try:
            max_gen = int(self.generation.max_generation_length)
            allow_unparseable = bool(getattr(self.settings, "trm_only_inference", False))
            seed_texts = None
            if getattr(self.settings, "seed_from_decoder", False):
                seed_texts = [row[0] if row else "" for row in texts_batch]
                if len(seed_texts) != len(prompts):
                    seed_texts = None

            # Determine which module to use and get max length
            if self.trm_decoder is not None:
                max_len = getattr(getattr(self.trm_decoder, "pos_emb", None), "num_embeddings", None)
            else:
                max_len = getattr(getattr(self.trm, "pos_emb", None), "num_embeddings", None)

            if isinstance(max_len, int) and max_len > 0:
                max_gen = min(max_gen, max_len)

            with torch.no_grad(), _maybe_autocast(self.generation.use_mixed_precision):
                # Use the appropriate generate function
                trm_token_ids: list[list[int]] = []
                if self.trm_decoder is not None:
                    trm_texts, trm_token_ids = trm_decoder_generate(
                        base_model=model,
                        trm_decoder=self.trm_decoder,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        device=device,
                        max_input_length=int(self.generation.max_input_length),
                        max_generation_length=max_gen,
                        num_return_sequences=1,
                        seed_texts=seed_texts,
                        return_token_ids=True,
                    )
                else:
                    trm_texts, trm_token_ids = trm_generate(
                        base_model=model,
                        trm=self.trm,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        device=device,
                        max_input_length=int(self.generation.max_input_length),
                        max_generation_length=max_gen,
                        num_return_sequences=1,
                        seed_texts=seed_texts,
                        return_token_ids=True,
                    )

            replaced = 0
            skipped_unparseable = 0
            sample_trm_output = None  # For debug logging
            sample_trm_token_ids = None
            trm_raw_texts: list[str] = []
            trm_raw_token_ids: list[list[int]] = []
            merged: list[list[str]] = []
            for idx, baseline in enumerate(texts_batch):
                trm_raw = trm_texts[idx][0] if idx < len(trm_texts) and trm_texts[idx] else ""
                trm_raw_texts.append(trm_raw or "")
                token_ids = trm_token_ids[idx] if idx < len(trm_token_ids) else []
                trm_raw_token_ids.append(list(token_ids))
                trm_text = _sanitize_model_text(trm_raw)
                # Capture first TRM output for debug logging
                if sample_trm_output is None and trm_text:
                    sample_trm_output = trm_text[:200]  # First 200 chars
                if sample_trm_token_ids is None:
                    sample_trm_token_ids = list(token_ids[:12])
                parse_ok = False
                if trm_text:
                    if allow_unparseable:
                        parse_ok = True
                    else:
                        parse_ok = output_to_grid(trm_text) is not None
                if trm_text and parse_ok:
                    replaced += 1
                    keep_tail = list(baseline[1:]) if baseline else []
                    out = [trm_text] + keep_tail
                else:
                    if trm_text and not allow_unparseable:
                        skipped_unparseable += 1
                    out = list(baseline) if baseline else []
                # Deduplicate while preserving order
                seen: set[str] = set()
                deduped: list[str] = []
                for t in out:
                    if t in seen:
                        continue
                    seen.add(t)
                    deduped.append(t)
                merged.append(deduped)
            debug_info = {
                "replaced_first": replaced,
                "skipped_unparseable": skipped_unparseable,
                "total": len(texts_batch),
                "sample_trm_output": sample_trm_output,
                "sample_trm_token_ids": sample_trm_token_ids,
            }
            return merged, debug_info, trm_raw_texts, trm_raw_token_ids
        except Exception as exc:
            logger.warning("TRM inference pass failed; using drafts. Error: %s", exc, exc_info=True)
            return texts_batch, None, None, None


def timeout_handler(*_):
    rank = os.getenv("LOCAL_RANK", "N/A")
    print(f"[Rank {rank}] Inference timeout, preserving partial outputs.", flush=True)
    raise TimeoutError(f"[Rank {rank}] Inference timeout")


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


def _maybe_autocast(enabled: bool):
    from contextlib import nullcontext

    force_cpu = str(os.environ.get("ARC_FORCE_CPU_INFERENCE", "")).strip().lower() in ("1", "true", "yes", "on")
    if enabled and not force_cpu and torch.cuda.is_available():
        dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _truthy(v) -> bool:
    return v if isinstance(v, bool) else (str(v).strip().lower() in ("1", "true", "yes", "on"))


def _symbolic_filter_config(worker_settings: dict[str, Any]) -> tuple[bool, bool, Any]:
    raw = worker_settings.get("symbolic_filters")
    if not isinstance(raw, dict):
        raw = worker_settings.get("symbolic_filtering")
    cfg = raw if isinstance(raw, dict) else {}
    enabled = _truthy(cfg.get("enabled", worker_settings.get("symbolic_filters_enabled", False)))
    fallback_enabled = _truthy(
        cfg.get(
            "fallback_enabled",
            cfg.get("filtering_fallback_enabled", worker_settings.get("symbolic_filters_fallback_enabled", False)),
        )
    )
    rules = cfg.get("rules", worker_settings.get("symbolic_filter_rules"))
    return enabled, fallback_enabled, rules


def _safe_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return None


def _resolve_torch_dtype_name(value: Any) -> torch.dtype | None:
    if isinstance(value, torch.dtype):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    aliases = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "fp32": "float32",
    }
    text = aliases.get(text, text)
    candidate = getattr(torch, text, None)
    return candidate if isinstance(candidate, torch.dtype) else None


# =============================== Model load ===============================
def _coerce_generation_config(cfg) -> None:
    """Ensure HF configs expose attributes expected by modern generation helpers."""
    if cfg is None:
        return
    try:
        if getattr(cfg, "is_encoder_decoder", False):
            if not hasattr(cfg, "encoder_layers") and hasattr(cfg, "num_layers"):
                cfg.encoder_layers = cfg.num_layers
            if not hasattr(cfg, "decoder_layers") and hasattr(cfg, "num_decoder_layers"):
                cfg.decoder_layers = cfg.num_decoder_layers
        if not hasattr(cfg, "num_hidden_layers"):
            if hasattr(cfg, "num_layers"):
                cfg.num_hidden_layers = cfg.num_layers
            elif hasattr(cfg, "encoder_layers"):
                cfg.num_hidden_layers = cfg.encoder_layers
        if not hasattr(cfg, "num_attention_heads") and hasattr(cfg, "num_heads"):
            cfg.num_attention_heads = cfg.num_heads
    except Exception as err:
        logger.debug("Config patch skipped: %s", err)


def _safe_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_pct(value, default_pct: float) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default_pct
    if val <= 1.0:
        return val * 100.0
    return val


def _indent_lines(text: str, prefix: str = "    ") -> str:
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def _count_grid_differences(grid_a: list[list[int]], grid_b: list[list[int]]) -> int | None:
    if not (is_grid(grid_a) and is_grid(grid_b)):
        return None
    rows = max(len(grid_a), len(grid_b))
    cols = max(len(grid_a[0]), len(grid_b[0])) if rows else 0
    diff = 0
    for r in range(rows):
        for c in range(cols):
            va = grid_a[r][c] if r < len(grid_a) and c < len(grid_a[r]) else None
            vb = grid_b[r][c] if r < len(grid_b) and c < len(grid_b[r]) else None
            if va != vb:
                diff += 1
    return diff


def _emit_preview_sample(
    label: str,
    prompt: str,
    raw_text: str,
    baseline_text: str | None,
    trm_raw_text: str | None,
    trm_token_ids: list[int] | None,
    refine_prompt: str | None,
    expected_text: str | None,
    expected_grid: list[list[int]] | None,
    worker_settings: dict[str, Any],
) -> None:
    snippet_width = _safe_int(worker_settings.get("preview_snippet_chars", 160), 160)
    prompt_width = _safe_int(worker_settings.get("preview_prompt_chars", 160), 160)
    include_prompt = _truthy(worker_settings.get("preview_include_prompt_snippet", False))
    show_grid = _truthy(worker_settings.get("preview_show_terminal_grid", False))

    cleaned_text = _sanitize_model_text(raw_text)
    summary_source = cleaned_text.replace("\n", " ")
    summary = textwrap.shorten(summary_source, width=snippet_width, placeholder="…") if summary_source else "<empty>"
    print(f"  • {label}: {summary}")
    if trm_raw_text is not None:
        trm_summary_source = (trm_raw_text or "").replace("\n", " ")
        trm_summary = (
            textwrap.shorten(trm_summary_source, width=snippet_width, placeholder="…")
            if trm_summary_source
            else "<empty>"
        )
        print(f"    TRM raw: {trm_summary}")
        token_limit = _safe_int(worker_settings.get("preview_trm_token_count", 12), 12)
        token_limit = max(1, token_limit)
        token_preview = list(trm_token_ids or [])[:token_limit]
        print(f"    TRM ids: {token_preview}")

    cleaned_expected = _sanitize_model_text(expected_text)
    expected_line = cleaned_expected.replace("\n", " ") if cleaned_expected else ""
    if expected_line:
        target_preview = textwrap.shorten(expected_line, width=snippet_width, placeholder="…")
        print(f"    Target: {target_preview}")

    if include_prompt:
        prompt_s = " ".join((prompt or "").split())
        prompt_preview = textwrap.shorten(prompt_s, width=prompt_width, placeholder="…") if prompt_s else ""
        if prompt_preview:
            print(f"    Prompt: {prompt_preview}")
    if refine_prompt:
        print("    Refine prompt:")
        print(f"    {refine_prompt}")

    if show_grid:
        if not draw_grid_terminal:
            print("    [Preview] Terminal visualization unavailable in this environment.")
        else:
            baseline_clean = _sanitize_model_text(baseline_text)
            current_clean = cleaned_text

            baseline_grid = output_to_grid(baseline_clean) if baseline_clean else None
            current_grid = output_to_grid(current_clean) if current_clean else None
            show_baseline = bool(baseline_clean and baseline_clean != current_clean)

            if show_baseline:
                if baseline_grid is not None:
                    rendered_base = draw_grid_terminal(baseline_grid, title=f"Baseline grid (initial) ({label})")
                    print(_indent_lines(rendered_base))
                else:
                    print("    [Preview] Baseline grid unavailable (output_to_grid failed).")
                    print(f"    Baseline text: {repr(baseline_clean or baseline_text)}")

            if current_grid is not None:
                rendered_current = draw_grid_terminal(current_grid, title=f"Current grid ({label})")
                print(_indent_lines(rendered_current))
                if show_baseline and baseline_grid is not None:
                    diff = _count_grid_differences(baseline_grid, current_grid)
                    if diff is not None:
                        print(f"    Δ pixels baseline→current: {diff}")
            elif raw_text:
                print("    [Preview] Current grid unavailable (output_to_grid failed).")
                print(f"    Current text: {repr(current_clean or raw_text)}")

            if expected_grid:
                rendered_target = draw_grid_terminal(expected_grid, title=f"Target grid ({label})")
                print(_indent_lines(rendered_target))


def get_model(
    model_path,
    rank,
    use_torch_compile=False,
    model_type="seq2seq",
    is_causal_lm=False,
    tokenizer_dropout_enabled=False,
    tokenizer_dropout_rate=0.1,
    attn_implementation=None,
    general_settings_override=None,
):
    loader = _ModelLoader(
        model_path=model_path,
        rank=rank,
        use_torch_compile=use_torch_compile,
        model_type=model_type,
        is_causal_lm=is_causal_lm,
        tokenizer_dropout_enabled=tokenizer_dropout_enabled,
        tokenizer_dropout_rate=tokenizer_dropout_rate,
        attn_implementation=attn_implementation,
        general_settings_override=general_settings_override,
    )
    return loader.load()


class _ModelLoader:
    def __init__(
        self,
        *,
        model_path: str,
        rank: int,
        use_torch_compile: bool,
        model_type: str,
        is_causal_lm: bool,
        tokenizer_dropout_enabled: bool,
        tokenizer_dropout_rate: float,
        attn_implementation: str | None,
        general_settings_override: dict[str, Any] | None,
    ) -> None:
        self.model_path = model_path
        self.rank = rank
        self.use_torch_compile = use_torch_compile
        self.requested_model_type = model_type
        self.is_causal_lm = is_causal_lm
        self.tokenizer_dropout_enabled = tokenizer_dropout_enabled
        self.tokenizer_dropout_rate = tokenizer_dropout_rate
        self.attn_implementation = attn_implementation
        self.settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
        self.general_settings = copy.deepcopy(general_settings_override) if isinstance(general_settings_override, dict) else (self.settings.get("general", {}) or {})
        self.force_cpu = str(os.environ.get("ARC_FORCE_CPU_INFERENCE", "")).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() and not self.force_cpu else "cpu")
        prompt_settings = self.general_settings.get("prompt_settings") or {}
        self.prompt_general_prefix = str(prompt_settings.get("general_prefix") or "")
        self.prompt_refine_prefix = str(prompt_settings.get("refine_prefix") or self.prompt_general_prefix)
        self.prompt_format = str(self.general_settings.get("prompt_format") or "legacy").lower()
        self._prompt_tokens_added = False
        self._quantization_info: dict[str, Any] | None = None
        self._using_unsloth = False
        self._adapter_path: str | None = None
        self._adapter_config: dict[str, Any] | None = None
        bb_cfg = self.general_settings.get("bitsandbytes") if isinstance(self.general_settings, dict) else None
        self._quantization_requested = bool(isinstance(bb_cfg, dict) and bb_cfg.get("enabled"))

    def load(self):
        load_path = self._resolve_load_path()
        tokenizer = self._initialize_tokenizer(load_path)
        model_kwargs = self._build_model_kwargs(load_path)
        model = self._create_model(load_path, model_kwargs, tokenizer)
        self._resize_token_embeddings_if_needed(model, tokenizer)
        if self._quantization_requested and self._quantization_info and not self._quantization_info.get("enabled"):
            message = self._quantization_info.get("message")
            if message:
                print(
                    f"[Quantization] {message}. Falling back to standard precision for {self.model_path}.",
                    flush=True,
                )
        model = self._finalize_model(model_kwargs, model)
        return model, tokenizer, self.device

    # ---- path & tokenizer -------------------------------------------------

    def _resolve_load_path(self) -> str:
        base_model_path, adapter_cfg = _resolve_peft_adapter_source(self.model_path)
        if base_model_path:
            self._adapter_path = self.model_path
            self._adapter_config = adapter_cfg or {}
            logger.info(
                "Detected PEFT adapter checkpoint at %s; base model -> %s",
                self._adapter_path,
                base_model_path,
            )
            return base_model_path
        return self.model_path

    def _initialize_tokenizer(self, load_path: str):
        sampling = self.tokenizer_dropout_enabled and self.tokenizer_dropout_rate > 0
        extra = {"enable_sampling": True, "alpha": float(self.tokenizer_dropout_rate)} if sampling else {}
        tokenizer_source = self._adapter_path or load_path
        tokenizer = load_auto_tokenizer_with_local_fallback(tokenizer_source, **extra)
        left_truncation = bool(self.general_settings.get("left_truncation", False))
        max_input_raw = self.general_settings.get("max_input_length")
        max_input_length = _safe_int(max_input_raw, 2048) if max_input_raw is not None else 2048
        max_target_raw = self.general_settings.get("max_target_length")
        max_target_length = _safe_int(max_target_raw, 0) if max_target_raw is not None else None
        configure_tokenizer_context_limits(
            tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length if max_target_length and max_target_length > 0 else None,
            left_truncation=left_truncation,
        )
        if left_truncation:
            logger.info("Using tokenizer truncation_side='left' for inference prompts.")
        logger.info("Tokenizer model_max_length=%s", getattr(tokenizer, "model_max_length", None))
        special_tokens = self._collect_prompt_special_tokens()
        if special_tokens:
            tokens_to_add = [tok for tok in special_tokens if tok not in tokenizer.get_vocab()]
            if tokens_to_add:
                with suppress(Exception):
                    tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
                    self._prompt_tokens_added = True
        return tokenizer

    def _collect_prompt_special_tokens(self) -> list[str]:
        tokens: list[str] = []
        if self.prompt_format == "nvarc_chat":
            for marker in ("<|im_start|>", "<|im_end|>"):
                if marker and marker not in tokens:
                    tokens.append(marker)
        for prefix in (self.prompt_general_prefix, self.prompt_refine_prefix):
            trimmed = str(prefix or "").strip()
            if not trimmed:
                continue
            token = trimmed.split()[0]
            if token and token.startswith("<") and token.endswith(">") and token not in tokens:
                tokens.append(token)
        return tokens

    # ---- model kwargs -----------------------------------------------------

    def _build_model_kwargs(self, load_path: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if "codet5" in str(load_path).lower() and not os.path.isdir(str(load_path)):
            os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
            kwargs["use_safetensors"] = False
            print(
                "Remote CodeT5 load: forcing use_safetensors=False to avoid slow safetensors auto-conversion.",
                flush=True,
            )
        quant_cfg = self.general_settings.get("bitsandbytes")
        quant_kwargs, quant_info = build_bitsandbytes_kwargs(
            quant_cfg,
            rank=self.rank,
            for_training=False,
        )
        self._quantization_info = quant_info
        if quant_info.get("enabled"):
            kwargs.update(quant_kwargs)
            mode = "4bit" if quant_cfg and quant_cfg.get("load_in_4bit") else "8bit"
            print(
                f"[Quantization] Loading {self.model_path} with bitsandbytes ({mode}).",
                flush=True,
            )
        else:
            dtype = _resolve_torch_dtype_name(self.general_settings.get("torch_dtype"))
            if dtype is not None:
                kwargs["torch_dtype"] = dtype
        # Explicitly prevent device_map to ensure model stays on single device unless quantization overrode it
        # This prevents accelerate from automatically distributing the model across GPUs
        if "device_map" not in kwargs:
            kwargs["device_map"] = None
        # Also disable low_cpu_mem_usage when device_map is None to ensure standard loading
        if "low_cpu_mem_usage" not in kwargs:
            kwargs["low_cpu_mem_usage"] = False
        self._maybe_enable_flax_bridge(load_path, kwargs)
        config = self._safe_load_config(load_path)
        if config is not None:
            kwargs.setdefault("config", config)
            self.is_causal_lm = not bool(getattr(config, "is_encoder_decoder", False))
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        return kwargs

    def _maybe_enable_flax_bridge(self, load_path: str, kwargs: dict[str, Any]) -> None:
        if not os.path.isdir(load_path):
            return
        has_direct, has_sharded = self._weight_presence_flags(load_path)
        if has_direct or has_sharded:
            return
        kwargs["from_flax"] = True
        kwargs.setdefault("low_cpu_mem_usage", False)

    def _weight_presence_flags(self, load_path: str) -> tuple[bool, bool]:
        direct_files = (
            "pytorch_model.bin",
            "model.safetensors",
            "pytorch_model.safetensors",
            "model.bin",
        )
        has_direct = any(os.path.exists(os.path.join(load_path, name)) for name in direct_files)
        has_sharded = bool(glob.glob(os.path.join(load_path, "model-*.safetensors")))
        has_sharded |= os.path.exists(os.path.join(load_path, "model.safetensors.index.json"))
        has_sharded |= bool(glob.glob(os.path.join(load_path, "pytorch_model-*.bin")))
        has_sharded |= os.path.exists(os.path.join(load_path, "pytorch_model.bin.index.json"))
        return has_direct, has_sharded

    def _safe_load_config(self, load_path: str):
        with suppress(Exception):
            config = AutoConfig.from_pretrained(load_path, trust_remote_code=True)
            if "tie_word_embeddings" in self.general_settings:
                try:
                    setattr(config, "tie_word_embeddings", bool(self.general_settings["tie_word_embeddings"]))
                except Exception:
                    pass
            return config
        return None

    # ---- model creation ---------------------------------------------------

    def _create_model(self, load_path: str, model_kwargs: dict[str, Any], tokenizer):
        if self.is_causal_lm:
            model = self._load_causal_model(load_path, model_kwargs)
            self._resize_token_embeddings_if_needed(model, tokenizer)
            model = self._attach_lora_adapter_if_needed(model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            diffusion_enabled = bool(
                self.general_settings.get("coda_enabled") or self.general_settings.get("dream_enabled")
            )
            tokenizer.padding_side = "right" if diffusion_enabled else "left"
            return model
        model = self._load_seq2seq_model(load_path, model_kwargs)
        looped_decoder = apply_looped_seq2seq_decoder(model, self.general_settings.get("looped_decoder"))
        if looped_decoder:
            logger.info(
                "Applied recurrent seq2seq decoder: source_layers=%s repeats=%s effective_layers=%s "
                "tokenizer_contract=original_seq2seq_input_and_output",
                looped_decoder["source_layer_indices"],
                looped_decoder["repeats"],
                looped_decoder["effective_layer_count"],
            )
        self._resize_token_embeddings_if_needed(model, tokenizer)
        return self._attach_lora_adapter_if_needed(model)

    def _attach_lora_adapter_if_needed(self, model):
        if not self._adapter_path:
            return model
        try:
            from peft import PeftModel  # type: ignore
            try:
                from .peft_compat import disable_incompatible_torchao_for_peft
            except Exception:  # pragma: no cover - script mode fallback
                from peft_compat import disable_incompatible_torchao_for_peft  # type: ignore
            try:
                from .t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model
            except Exception:  # pragma: no cover - script mode fallback
                from t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model  # type: ignore

            self._ensure_prepare_inputs_for_generation_compat(model)
            disable_incompatible_torchao_for_peft()
            with suppress_hf_progress_bars(), t5gemma2_lora_adapter_namespace_for_model(
                model,
                self._adapter_path,
            ) as adapter_load_path:
                model = PeftModel.from_pretrained(model, adapter_load_path, is_trainable=False)
            logger.info("Loaded LoRA adapters from %s for inference.", self._adapter_path)
            prompt_style = str(self.general_settings.get("prompt_format") or "").strip().lower()
            if prompt_style == "nvarc_chat" and self._using_unsloth:
                logger.info(
                    "Keeping LoRA adapters unmerged on the Unsloth-backed model for notebook-faithful NVARC inference."
                )
            elif prompt_style == "nvarc_chat" and hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
                self._using_unsloth = False
                logger.info(
                    "Merged LoRA adapters into the base model for notebook-faithful NVARC inference."
                )
        except Exception as exc:
            logger.warning("Adapter load failed (%s): %s", self._adapter_path, exc)
            raise
        return model

    def _ensure_prepare_inputs_for_generation_compat(self, model) -> None:
        if hasattr(model, "prepare_inputs_for_generation"):
            return

        def _prepare_inputs_for_generation(self_model, input_ids, past_key_values=None, attention_mask=None, **kwargs):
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

        try:
            model.prepare_inputs_for_generation = types.MethodType(_prepare_inputs_for_generation, model)
        except AttributeError:
            # Lightweight adapter-loader test doubles and immutable wrappers
            # may not permit attaching the compatibility method. Real HF
            # models are mutable and still receive the patch above.
            return

    def _resize_token_embeddings_if_needed(self, model, tokenizer) -> None:
        try:
            resize_token_embeddings_for_tokenizer(model, tokenizer, source=self._adapter_path or self.model_path)
        except Exception as exc:
            logger.warning("Token embedding resize warn (%s): %s", self._adapter_path or self.model_path, exc)

    def _load_causal_model(self, load_path: str, model_kwargs: dict[str, Any]):
        logger.info("Loading model weights from %s", os.path.basename(load_path) or load_path)
        allow_unsafe_torch_load_for_trusted_local_path(load_path)
        config = model_kwargs.get("config")
        config_class_name = getattr(config, "__class__", None).__name__ if config else ""
        model_type_name = str(getattr(config, "model_type", "") or "").lower()
        is_coda = bool(config) and ("coda" in model_type_name or "coda" in config_class_name.lower())
        is_dream = bool(config) and ("dream" in model_type_name or "dream" in config_class_name.lower())
        use_unsloth = unsloth_requested(
            self.general_settings,
            model_type="causal_lm",
            is_coda_model=is_coda,
            is_dream_model=is_dream,
        )
        prompt_style = str(self.general_settings.get("prompt_format") or "").strip().lower()
        if use_unsloth and model_kwargs.get("from_flax"):
            logger.info("Unsloth fast backend skipped for %s because the model requires a Flax bridge.", load_path)
            use_unsloth = False
        if use_unsloth and not unsloth_available():
            logger.info("Unsloth fast backend requested for %s but unavailable: %s", load_path, unsloth_unavailable_reason())
            use_unsloth = False
        if use_unsloth:
            try:
                logger.info("Using Unsloth fast causal loader for %s", load_path)
                model, _ = load_unsloth_model(
                    load_path,
                    general_settings=self.general_settings,
                    model_type="causal_lm",
                    max_seq_length=int(self.general_settings.get("max_length") or 4096),
                    load_in_4bit=bool((self.general_settings.get("bitsandbytes") or {}).get("load_in_4bit")),
                    use_gradient_checkpointing=False,
                )
                self._using_unsloth = True
                return model
            except Exception as exc:
                logger.info("Unsloth fast causal load failed for %s; falling back to Transformers. Error: %s", load_path, exc)
        if is_coda or is_dream:
            from transformers import AutoModel

            model_kwargs_with_trust = {**model_kwargs, "trust_remote_code": True}
            try:
                with suppress_hf_progress_bars():
                    return AutoModel.from_pretrained(load_path, **model_kwargs_with_trust)
            except Exception as base_exc:
                if is_dream:
                    raise
                logger.info("AutoModel load failed for %s; falling back to causal loader. Error: %s", load_path, base_exc)
        try:
            with suppress_hf_progress_bars():
                return AutoModelForCausalLM.from_pretrained(load_path, **model_kwargs)
        except Exception as exc:
            if is_gpu_oom_error(exc):
                raise
            logger.info(
                "PyTorch checkpoint load failed for %s; attempting Flax fallback. Error: %s",
                load_path,
                exc,
            )
            # Check if this is a CoDA model - needs AutoModel instead of AutoModelForCausalLM
            if config and ("CoDA" in config_class_name or "coda" in config_class_name.lower()):
                from transformers import AutoModel

                model_kwargs_with_trust = {**model_kwargs, "trust_remote_code": True}
                try:
                    with suppress_hf_progress_bars():
                        return AutoModel.from_pretrained(load_path, **model_kwargs_with_trust)
                except Exception:
                    pass  # Fall through to manual_from_flax
            if config is None:
                raise
            return self._manual_from_flax(
                load_fn=lambda p: __import__("transformers").FlaxAutoModelForCausalLM.from_pretrained(p),
                build_fn=lambda cfg: AutoModelForCausalLM.from_config(cfg),
                load_path=load_path,
                config=config,
            )

    def _load_seq2seq_model(self, load_path: str, model_kwargs: dict[str, Any]):
        logger.info("Loading model weights from %s", os.path.basename(load_path) or load_path)
        allow_unsafe_torch_load_for_trusted_local_path(load_path)
        use_unsloth = unsloth_requested(
            self.general_settings,
            model_type="seq2seq",
            is_coda_model=False,
            is_dream_model=False,
        )
        if use_unsloth and model_kwargs.get("from_flax"):
            logger.info("Unsloth fast backend skipped for %s because the model requires a Flax bridge.", load_path)
            use_unsloth = False
        if use_unsloth and not unsloth_available():
            logger.info("Unsloth fast backend requested for %s but unavailable: %s", load_path, unsloth_unavailable_reason())
            use_unsloth = False
        if use_unsloth:
            try:
                resolved_max_seq_length = resolve_unsloth_max_seq_length(
                    self.general_settings,
                    model_type="seq2seq",
                    fallback=int(self.general_settings.get("max_input_length") or 4096),
                )
                logger.info("Using Unsloth fast seq2seq loader for %s", load_path)
                logger.info("Unsloth seq2seq max_seq_length=%s for %s", resolved_max_seq_length, load_path)
                model, _ = load_unsloth_model(
                    load_path,
                    general_settings=self.general_settings,
                    model_type="seq2seq",
                    max_seq_length=resolved_max_seq_length,
                    load_in_4bit=bool((self.general_settings.get("bitsandbytes") or {}).get("load_in_4bit")),
                    use_gradient_checkpointing=False,
                )
                self._using_unsloth = True
                if _retie_seq2seq_embeddings(model):
                    logger.info("Repaired encoder/decoder token embeddings from shared.weight after model load for %s", load_path)
                return model
            except Exception as exc:
                logger.info("Unsloth fast seq2seq load failed for %s; falling back to Transformers. Error: %s", load_path, exc)
        try:
            with suppress_hf_progress_bars():
                model = load_seq2seq_model_with_local_bin_fallback(load_path, **model_kwargs)
        except Exception as exc:
            logger.info(
                "PyTorch checkpoint load failed for %s; attempting Flax fallback. Error: %s",
                load_path,
                exc,
            )
            config = model_kwargs.get("config")
            if getattr(config, "__class__", None).__name__ == "T5GemmaConfig":
                from transformers import T5GemmaForConditionalGeneration

                with suppress_hf_progress_bars():
                    return T5GemmaForConditionalGeneration.from_pretrained(load_path, **model_kwargs)
            if config is None:
                raise
            try:
                model = self._manual_from_flax(
                    load_fn=lambda p: __import__("transformers").FlaxAutoModelForSeq2SeqLM.from_pretrained(p),
                    build_fn=lambda cfg: AutoModelForSeq2SeqLM.from_config(cfg),
                    load_path=load_path,
                    config=config,
                )
            except Exception as manual_err:
                raise exc from manual_err
        if _retie_seq2seq_embeddings(model):
            logger.info("Repaired encoder/decoder token embeddings from shared.weight after model load for %s", load_path)
        return model

    def _manual_from_flax(self, *, load_fn, build_fn, load_path: str, config):
        os.environ.setdefault("ACCELERATE_DISABLE_DEVICE_MAP", "1")
        model = build_fn(config)
        flax_checkpoint = self._discover_flax_checkpoint(load_path)
        if flax_checkpoint:
            if load_flax_checkpoint_in_pytorch_model is None:
                raise RuntimeError("Flax checkpoint conversion utilities are unavailable in this transformers build.")
            load_flax_checkpoint_in_pytorch_model(model, flax_checkpoint)
        else:
            with suppress_hf_progress_bars():
                flax_model = load_fn(load_path)
            try:
                flax_params = getattr(flax_model, "params", None)
                if flax_params is None:
                    raise RuntimeError("Flax model params unavailable for manual conversion")
                if hasattr(flax_params, "keys") and "params" in flax_params:
                    payload = flax_params
                else:
                    payload = {"params": flax_params}
                if load_flax_weights_in_pytorch_model is None:
                    raise RuntimeError("Flax weight conversion utilities are unavailable in this transformers build.")
                load_flax_weights_in_pytorch_model(model, payload)
            finally:
                del flax_model
        with suppress(Exception):
            _retie_seq2seq_embeddings(model)
        return model

    def _discover_flax_checkpoint(self, load_path: str) -> str | None:
        if os.path.isdir(load_path):
            candidate = os.path.join(load_path, "flax_model.msgpack")
            if os.path.exists(candidate):
                return candidate
        with suppress(Exception):
            from transformers.utils.hub import cached_file

            return cached_file(load_path, "flax_model.msgpack")
        return None

    # ---- final touches ----------------------------------------------------

    def _finalize_model(self, model_kwargs: dict[str, Any], model):
        model = self._place_model_on_device(model_kwargs, model)
        cfg = getattr(model, "config", None)
        _coerce_generation_config(cfg)
        if self._using_unsloth:
            try:
                model = prepare_unsloth_for_inference(model)
            except Exception as exc:
                logger.info("Unsloth inference preparation failed for %s: %s", self.model_path, exc)
                self._using_unsloth = False
        if self.use_torch_compile and hasattr(torch, "compile"):
            with suppress(Exception):
                compiled = torch.compile(model, mode="reduce-overhead")
                if compiled is not None:
                    model = compiled
        return model

    def _place_model_on_device(self, model_kwargs: dict[str, Any], model):
        # Skip manual device placement if device_map is set to a truthy non-None value
        # (e.g., "auto", "balanced", "sequential", etc.)
        device_map_value = model_kwargs.get("device_map")
        # device_map_value can be None (manual placement), a string like "auto", or a dict
        # Only skip if it's a truthy value (not None, not empty dict)
        if self.force_cpu or not torch.cuda.is_available():
            return model
        if device_map_value is not None and device_map_value:
            # device_map is explicitly set to something like "auto"
            return model
        # Manually place model on the device assigned to this worker (use self.rank, not LOCAL_RANK)
        dev = f"cuda:{self.rank}"
        try:
            model.to(dev)
        except NotImplementedError as exc:
            if "meta tensor" in str(exc):
                model = model.to_empty(device=dev)
            else:
                raise
        return model


# =============================== Generation ===============================
def _build_coda_generation_config(model, tokenizer, cfg: GenerationConfig, input_ids, attention_mask):
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        try:
            generation_config = copy.deepcopy(generation_config)
        except Exception:
            # Fall back to using the existing config instance but avoid mutating shared state.
            generation_config = generation_config.clone() if hasattr(generation_config, "clone") else generation_config
    else:
        generation_config = None
    if generation_config is None:
        # Attempt to load from the model package
        DLMGenerationConfig = None
        try:
            module = __import__(model.__module__.rsplit(".", 1)[0] + ".generation_utils", fromlist=["DLMGenerationConfig"])
            DLMGenerationConfig = getattr(module, "DLMGenerationConfig", None)
        except Exception:
            DLMGenerationConfig = None
        if DLMGenerationConfig is not None:
            generation_config = DLMGenerationConfig()
        else:
            # Minimal fallback object with attribute assignment support
            class _FallbackConfig:
                pass

            generation_config = _FallbackConfig()

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    mask_token_id = getattr(model.config, "mask_token_id", getattr(tokenizer, "mask_token_id", None))

    prompt_lengths = attention_mask.sum(dim=1, dtype=torch.int64)
    prompt_len_max = int(prompt_lengths.max().item()) if prompt_lengths.numel() else input_ids.shape[-1]
    max_length = min(
        cfg.max_length or (prompt_len_max + cfg.max_generation_length),
        int(getattr(model.config, "max_position_embeddings", prompt_len_max + cfg.max_generation_length)),
    )

    setattr(generation_config, "max_new_tokens", int(cfg.max_generation_length))
    setattr(generation_config, "temperature", float(max(cfg.temperature or 0.0, 0.0)))
    setattr(generation_config, "top_p", None if cfg.top_p is None else float(cfg.top_p))
    setattr(generation_config, "top_k", None if cfg.top_k is None else int(cfg.top_k))
    setattr(generation_config, "steps", int(cfg.diffusion_steps or 128))
    setattr(generation_config, "eps", float(cfg.diffusion_eps or getattr(generation_config, "eps", 1e-3)))
    if cfg.diffusion_alg:
        setattr(generation_config, "alg", str(cfg.diffusion_alg))
    if cfg.diffusion_alg_temp is not None:
        setattr(generation_config, "alg_temp", float(cfg.diffusion_alg_temp))
    setattr(generation_config, "num_return_sequences", int(cfg.num_return_sequences))
    setattr(generation_config, "return_dict_in_generate", True)
    setattr(generation_config, "output_history", False)
    if pad_token_id is not None:
        setattr(generation_config, "pad_token_id", int(pad_token_id))
    if mask_token_id is not None:
        setattr(generation_config, "mask_token_id", int(mask_token_id))
    if tokenizer.eos_token_id is not None:
        setattr(generation_config, "eos_token_id", int(tokenizer.eos_token_id))
    if getattr(tokenizer, "bos_token_id", None) is not None:
        setattr(generation_config, "bos_token_id", int(tokenizer.bos_token_id))
    setattr(generation_config, "max_length", int(max_length))
    return generation_config


def multipredict_coda(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []
    cfg = generation or GenerationConfig()
    if not hasattr(model, "diffusion_generate"):
        logger.warning("CoDA generation requested but model lacks diffusion_generate; falling back to causal LM path.")
        return multipredict_causal_lm(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )
    max_prompt_length = cfg.max_input_length or cfg.max_length or 4096
    try:
        tokenized = tokenizer(
            prompts_for_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
        )
        input_ids = tokenized.input_ids.to(device)
        attention_mask = tokenized.attention_mask.to(device) if "attention_mask" in tokenized else None
    except Exception as exc:
        logger.error(f"Tokenize fail (CoDA): {exc}")
        empty = [""] * int(cfg.num_return_sequences)
        return [empty for _ in prompts_for_batch]

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    prompt_lengths = attention_mask.sum(dim=1, dtype=torch.int64)

    gen_config = _build_coda_generation_config(model, tokenizer, cfg, input_ids, attention_mask)

    with torch.no_grad(), _maybe_autocast(cfg.use_mixed_precision):
        outputs = model.diffusion_generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_config,
        )

    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    if sequences is None:
        logger.error("CoDA diffusion_generate returned no sequences.")
        empty = [""] * int(cfg.num_return_sequences)
        return [empty for _ in prompts_for_batch]
    sequences = sequences.to("cpu")
    prompt_lengths = prompt_lengths.to("cpu")

    batch_size = len(prompts_for_batch)
    nrs = int(cfg.num_return_sequences)
    try:
        sequences = sequences.view(batch_size, nrs, -1)
    except Exception as exc:
        logger.error(f"CoDA reshape failure: {exc}")
        sequences = sequences.reshape(batch_size, nrs, -1)

    pad_token_id = getattr(gen_config, "pad_token_id", tokenizer.pad_token_id)
    mask_token_id = getattr(gen_config, "mask_token_id", getattr(model.config, "mask_token_id", None))

    decoded_batches: list[list[str]] = []
    for idx in range(batch_size):
        prompt_len = int(prompt_lengths[idx].item())
        samples: list[str] = []
        for j in range(nrs):
            tokens = sequences[idx, j]
            tokens = tokens[prompt_len:]
            if pad_token_id is not None:
                tokens = tokens[tokens != pad_token_id]
            if mask_token_id is not None:
                tokens = tokens[tokens != mask_token_id]
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            if not text:
                # Fallback to original prompt slice if decoding produced empty output
                text = tokenizer.decode(tokens, skip_special_tokens=False).strip()
            samples.append(text)
        decoded_batches.append(samples)
    return decoded_batches


def _llada_add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if not temperature or temperature <= 0:
        return logits
    logits64 = logits.to(torch.float64)
    noise = torch.rand_like(logits64, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise.clamp_min(1e-12))) ** float(temperature)
    return logits64.exp() / gumbel_noise.clamp_min(1e-12)


def _llada_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    steps = max(1, int(steps))
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for row_idx in range(mask_num.size(0)):
        rem = int(remainder[row_idx].item())
        if rem > 0:
            num_transfer_tokens[row_idx, :rem] += 1
    return num_transfer_tokens


def _llada_normalize_block_length(gen_length: int, block_length: int | None) -> int:
    gen_length = max(1, int(gen_length))
    block = int(block_length or gen_length)
    if block <= 0 or block > gen_length:
        block = gen_length
    while block > 1 and gen_length % block != 0:
        block -= 1
    return max(1, block)


def _llada_mask_logits_to_allowed(logits: torch.Tensor, allowed_token_ids: list[int] | None) -> torch.Tensor:
    if not allowed_token_ids:
        return logits
    allowed_index = torch.tensor(allowed_token_ids, dtype=torch.long, device=logits.device)
    allowed_index = allowed_index[(allowed_index >= 0) & (allowed_index < logits.shape[-1])]
    if allowed_index.numel() == 0:
        return logits
    masked = torch.full_like(logits, float("-inf"))
    selected = logits.index_select(-1, allowed_index)
    masked.index_copy_(-1, allowed_index, selected)
    return masked


def _resolve_llada_mask_token_id(model, tokenizer, cfg: GenerationConfig) -> int:
    for candidate in (
        cfg.llada_mask_token_id,
        getattr(model.config, "mask_token_id", None),
        getattr(tokenizer, "mask_token_id", None),
    ):
        if candidate is None:
            continue
        try:
            return int(candidate)
        except Exception:
            pass
    mask_token = getattr(tokenizer, "mask_token", None)
    if mask_token:
        token_id = tokenizer.convert_tokens_to_ids(mask_token)
        if token_id is not None:
            return int(token_id)
    raise ValueError("LLaDA generation requires llada_mask_token_id, model.config.mask_token_id, or tokenizer.mask_token_id.")


def _trim_llada_generated_ids(token_ids: list[int], *, eos_id: int | None, pad_id: int | None, mask_id: int) -> list[int]:
    trimmed: list[int] = []
    stop_ids = {int(mask_id)}
    if eos_id is not None:
        stop_ids.add(int(eos_id))
    if pad_id is not None:
        stop_ids.add(int(pad_id))
    for token_id in token_ids:
        if int(token_id) in stop_ids:
            break
        trimmed.append(int(token_id))
    return trimmed


@torch.no_grad()
def multipredict_llada(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
) -> list[list[str]]:
    if not prompts_for_batch:
        return []
    cfg = generation or GenerationConfig()
    nrs = max(1, int(cfg.num_return_sequences))
    max_prompt_length = max(1, int((cfg.max_length or 8192) - max(1, int(cfg.max_generation_length or 1))))
    max_prompt_length = min(max_prompt_length, max(1, int(cfg.max_input_length or max_prompt_length)))
    old_padding_side = getattr(tokenizer, "padding_side", "right")
    try:
        tokenizer.padding_side = "left"
        tokenized = tokenizer(
            prompts_for_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
            add_special_tokens=False,
        )
    except Exception as exc:
        logger.error(f"Tokenize fail (LLaDA): {exc}")
        empty = [""] * nrs
        return [empty for _ in prompts_for_batch]
    finally:
        with suppress(Exception):
            tokenizer.padding_side = old_padding_side

    input_ids = tokenized.input_ids.to(device)
    attention_mask = tokenized.attention_mask.to(device) if "attention_mask" in tokenized else torch.ones_like(input_ids)
    if nrs > 1:
        input_ids = input_ids.repeat_interleave(nrs, dim=0)
        attention_mask = attention_mask.repeat_interleave(nrs, dim=0)

    mask_id = _resolve_llada_mask_token_id(model, tokenizer, cfg)
    gen_length = max(1, int(cfg.max_generation_length))
    block_length = _llada_normalize_block_length(gen_length, cfg.llada_block_length)
    num_blocks = max(1, gen_length // block_length)
    total_steps = max(1, int(cfg.diffusion_steps or gen_length))
    steps_per_block = max(1, math.ceil(total_steps / num_blocks))
    remasking = str(cfg.llada_remasking or "low_confidence").strip().lower()
    min_new_tokens = min(gen_length, max(0, int(cfg.single_char_min_new_tokens or 0)))
    allowed_token_ids = (
        list(_single_character_allowed_token_ids(tokenizer, cfg.single_char_allowed_chars))
        if cfg.force_single_char_decoding
        else None
    )

    prompt_width = int(input_ids.shape[1])
    x = torch.full(
        (input_ids.shape[0], prompt_width + gen_length),
        int(mask_id),
        dtype=torch.long,
        device=device,
    )
    x[:, :prompt_width] = input_ids
    full_attention_mask = torch.cat(
        [
            attention_mask,
            torch.ones((attention_mask.shape[0], gen_length), dtype=attention_mask.dtype, device=device),
        ],
        dim=-1,
    )
    prompt_index = torch.zeros_like(x, dtype=torch.bool, device=device)
    prompt_index[:, :prompt_width] = attention_mask.to(torch.bool)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id

    with _maybe_autocast(cfg.use_mixed_precision):
        for block_idx in range(num_blocks):
            block_start = prompt_width + block_idx * block_length
            block_end = prompt_width + (block_idx + 1) * block_length
            block_mask_index = x[:, block_start:block_end].eq(int(mask_id))
            num_transfer_tokens = _llada_num_transfer_tokens(block_mask_index, steps_per_block)
            for step_idx in range(steps_per_block):
                mask_index = x.eq(int(mask_id))
                if cfg.llada_cfg_scale and cfg.llada_cfg_scale > 0.0:
                    uncond = x.clone()
                    uncond[prompt_index] = int(mask_id)
                    model_input = torch.cat([x, uncond], dim=0)
                    attn = torch.cat([full_attention_mask, full_attention_mask], dim=0)
                    logits = model(model_input, attention_mask=attn).logits
                    logits, uncond_logits = torch.chunk(logits, 2, dim=0)
                    logits = uncond_logits + (float(cfg.llada_cfg_scale) + 1.0) * (logits - uncond_logits)
                else:
                    logits = model(x, attention_mask=full_attention_mask).logits

                if cfg.llada_logits_eos_inf and eos_id is not None and 0 <= int(eos_id) < logits.shape[-1]:
                    logits[:, :, int(eos_id)] = -torch.inf
                logits = _llada_mask_logits_to_allowed(logits, allowed_token_ids)
                if min_new_tokens > 0 and eos_id is not None and 0 <= int(eos_id) < logits.shape[-1]:
                    logits[:, prompt_width : prompt_width + min_new_tokens, int(eos_id)] = -torch.inf
                logits_with_noise = _llada_add_gumbel_noise(logits, float(cfg.temperature or 0.0))
                x0 = torch.argmax(logits_with_noise, dim=-1)

                confidence_logits = logits
                if cfg.llada_confidence_eos_eot_inf and eos_id is not None and 0 <= int(eos_id) < logits.shape[-1]:
                    confidence_logits = confidence_logits.clone()
                    confidence_logits[:, :, int(eos_id)] = -torch.inf

                if remasking == "low_confidence":
                    probs = F.softmax(confidence_logits, dim=-1)
                    x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                elif remasking == "random":
                    x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
                else:
                    raise NotImplementedError(f"Unsupported LLaDA remasking strategy: {cfg.llada_remasking}")

                x0_p[:, block_end:] = -np.inf
                x0 = torch.where(mask_index, x0, x)
                confidence = torch.where(mask_index, x0_p, -np.inf)
                transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=device)
                for row_idx in range(confidence.shape[0]):
                    k = int(num_transfer_tokens[row_idx, step_idx].item())
                    if k <= 0:
                        continue
                    k = min(k, int(confidence.shape[1]))
                    _, selected = torch.topk(confidence[row_idx], k=k)
                    transfer_index[row_idx, selected] = True
                x[transfer_index] = x0[transfer_index]

    suffixes = x[:, prompt_width:].detach().cpu().tolist()
    decoded: list[str] = []
    for suffix in suffixes:
        trimmed = _trim_llada_generated_ids(suffix, eos_id=eos_id, pad_id=pad_id, mask_id=mask_id)
        decoded.append(tokenizer.decode(trimmed, skip_special_tokens=True).strip())

    return [decoded[i * nrs : (i + 1) * nrs] for i in range(len(prompts_for_batch))]


def _iter_model_wrappers(model):
    stack = [model]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None:
            continue
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)
        yield current
        for attr in ("base_model", "model", "module"):
            child = getattr(current, attr, None)
            if child is not None and child is not current:
                stack.append(child)


def _is_t5gemma2_sliding_decoder_model(model) -> bool:
    for obj in _iter_model_wrappers(model):
        class_name = obj.__class__.__name__.lower()
        module_name = obj.__class__.__module__.lower()
        name_or_path = str(getattr(obj, "name_or_path", "") or "").lower()
        config_obj = getattr(obj, "config", None)
        config_name = config_obj.__class__.__name__.lower() if config_obj is not None else ""
        model_type = str(getattr(config_obj, "model_type", "") or "").lower()
        looks_like_t5gemma2 = (
            "t5gemma2" in model_type
            or "t5gemma2" in config_name
            or "t5gemma2" in class_name
            or "t5gemma2" in module_name
            or "t5gemma-2-" in name_or_path
        )
        if not looks_like_t5gemma2:
            continue
        decoder_cfg = getattr(config_obj, "decoder", None)
        if getattr(decoder_cfg, "sliding_window", None):
            return True
        if "t5gemma2" in model_type or "t5gemma2" in config_name or "t5gemma2" in module_name:
            return True
    return False


def _resolve_generation_use_cache(model, cfg: GenerationConfig) -> bool | None:
    if cfg.generation_use_cache is not None:
        return bool(cfg.generation_use_cache)
    if _is_t5gemma2_sliding_decoder_model(model):
        return False
    return None


def _resolve_decoder_start_token_id(model, tokenizer) -> int:
    for obj in _iter_model_wrappers(model):
        generation_config = getattr(obj, "generation_config", None)
        for cfg_obj in (generation_config, getattr(obj, "config", None)):
            if cfg_obj is None:
                continue
            for attr in ("decoder_start_token_id", "bos_token_id"):
                token_id = getattr(cfg_obj, attr, None)
                if token_id is not None:
                    return int(token_id)
            decoder_cfg = getattr(cfg_obj, "decoder", None)
            if decoder_cfg is not None:
                for attr in ("decoder_start_token_id", "bos_token_id"):
                    token_id = getattr(decoder_cfg, attr, None)
                    if token_id is not None:
                        return int(token_id)
    if getattr(tokenizer, "bos_token_id", None) is not None:
        return int(tokenizer.bos_token_id)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return int(tokenizer.pad_token_id)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _filter_logits_for_sampling(logits: torch.Tensor, cfg: GenerationConfig) -> torch.Tensor:
    scores = logits / max(float(cfg.temperature or 1.0), 1e-6)
    if cfg.top_k and cfg.top_k > 0 and cfg.top_k < scores.shape[-1]:
        threshold = torch.topk(scores, int(cfg.top_k), dim=-1).values[..., -1, None]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    if cfg.top_p and 0.0 < cfg.top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        cumulative_probs = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        sorted_remove = cumulative_probs > float(cfg.top_p)
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(scores, dtype=torch.bool)
        remove.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        scores = scores.masked_fill(remove, float("-inf"))
    return scores


def _manual_t5gemma2_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cfg: GenerationConfig,
) -> list[list[str]]:
    batch_size = int(input_ids.shape[0])
    nrs = max(1, int(cfg.num_return_sequences))
    if nrs > 1:
        input_ids = input_ids.repeat_interleave(nrs, dim=0)
        attention_mask = attention_mask.repeat_interleave(nrs, dim=0)

    device = input_ids.device
    total_batch = int(input_ids.shape[0])
    start_id = _resolve_decoder_start_token_id(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = start_id
    eos_id = tokenizer.eos_token_id

    max_generation_steps = max(1, int(cfg.max_generation_length))
    generated = torch.full(
        (total_batch, max_generation_steps + 1),
        int(pad_id),
        dtype=torch.long,
        device=device,
    )
    generated[:, 0] = int(start_id)
    generated_len = 1
    unfinished = torch.ones(total_batch, dtype=torch.bool, device=device)
    encoder_outputs = None
    past_key_values = None
    use_cache = True if cfg.generation_use_cache is None else bool(cfg.generation_use_cache)
    do_sample = bool(cfg.temperature and cfg.temperature > 0)
    allowed_token_ids: list[int] | None = None
    allowed_non_terminal_ids: list[int] | None = None
    allowed_token_index: torch.Tensor | None = None
    allowed_non_terminal_index: torch.Tensor | None = None
    min_new_tokens = max(0, int(cfg.single_char_min_new_tokens or 0))
    if cfg.force_single_char_decoding:
        allowed_token_ids = list(_single_character_allowed_token_ids(tokenizer, cfg.single_char_allowed_chars))
        allowed_non_terminal_ids = [tok for tok in allowed_token_ids if eos_id is None or int(tok) != int(eos_id)]
        if not allowed_non_terminal_ids:
            allowed_non_terminal_ids = list(allowed_token_ids)
        if allowed_token_ids:
            allowed_token_index = torch.tensor(allowed_token_ids, dtype=torch.long, device=device)
        if allowed_non_terminal_ids:
            allowed_non_terminal_index = torch.tensor(allowed_non_terminal_ids, dtype=torch.long, device=device)

    with torch.inference_mode(), _maybe_autocast(cfg.use_mixed_precision):
        for _ in range(max_generation_steps):
            if use_cache and past_key_values is not None:
                step_input_ids = generated[:, generated_len - 1 : generated_len]
            else:
                step_input_ids = generated[:, :generated_len]
            model_kwargs = {
                "attention_mask": attention_mask,
                "decoder_input_ids": step_input_ids,
                "decoder_attention_mask": None,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "return_dict": True,
            }
            if encoder_outputs is None:
                model_kwargs["input_ids"] = input_ids
            else:
                model_kwargs["encoder_outputs"] = encoder_outputs
            try:
                outputs = model(**model_kwargs, logits_to_keep=1)
            except TypeError:
                outputs = model(**model_kwargs)

            if encoder_outputs is None and getattr(outputs, "encoder_last_hidden_state", None) is not None:
                encoder_outputs = BaseModelOutput(last_hidden_state=outputs.encoder_last_hidden_state)
            past_key_values = getattr(outputs, "past_key_values", None) if use_cache else None

            logits = outputs.logits[:, -1, :].float()
            if allowed_token_index is not None:
                new_token_count = max(0, generated_len - 1)
                allowed_index = (
                    allowed_non_terminal_index
                    if new_token_count < min_new_tokens and allowed_non_terminal_index is not None
                    else allowed_token_index
                )
                allowed_index = allowed_index[(allowed_index >= 0) & (allowed_index < logits.shape[-1])]
                if allowed_index.numel() > 0:
                    masked_logits = torch.full_like(logits, float("-inf"))
                    masked_logits.index_copy_(1, allowed_index, logits.index_select(1, allowed_index))
                    logits = masked_logits

            if do_sample:
                scores = _filter_logits_for_sampling(logits, cfg)
                probs = torch.softmax(scores, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                bad_rows = row_sums.squeeze(-1) <= 0
                if bool(bad_rows.any()):
                    probs[bad_rows] = torch.softmax(logits[bad_rows], dim=-1)
                    row_sums = probs.sum(dim=-1, keepdim=True)
                next_tokens = torch.multinomial(probs / row_sums.clamp_min(1e-12), num_samples=1).squeeze(-1)
            else:
                next_tokens = torch.argmax(logits, dim=-1)

            next_tokens = torch.where(unfinished, next_tokens, torch.full_like(next_tokens, int(pad_id)))
            generated[:, generated_len] = next_tokens
            generated_len += 1
            if eos_id is not None:
                unfinished = unfinished & next_tokens.ne(int(eos_id))
                if not bool(unfinished.any()):
                    break

    decoded = tokenizer.batch_decode(generated[:, :generated_len], skip_special_tokens=True)
    return [decoded[i * nrs : (i + 1) * nrs] for i in range(batch_size)]


def multipredict_causal_lm(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []
    cfg = generation or GenerationConfig()
    max_in_length = (
        max(1, cfg.max_length - cfg.max_generation_length)
        if cfg.max_generation_length < cfg.max_length
        else cfg.max_length // 2
    )
    try:
        tokenized = tokenizer(
            prompts_for_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_in_length,
        )
        input_ids = tokenized.input_ids.to(device)
        attention_mask = tokenized.attention_mask.to(device)
    except Exception as exc:
        logger.error(f"Tokenize fail (causal): {exc}")
        empty = [""] * int(cfg.num_return_sequences)
        return [empty for _ in prompts_for_batch]

    gen_kwargs = {
        "max_new_tokens": cfg.max_generation_length,
        "pad_token_id": tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": int(cfg.num_return_sequences),
    }
    if cfg.generation_use_cache is not None:
        gen_kwargs["use_cache"] = bool(cfg.generation_use_cache)
    if cfg.num_beams > 1:
        gen_kwargs.update(num_beams=int(cfg.num_beams), do_sample=False, early_stopping=True)
    else:
        gen_kwargs["do_sample"] = True
        if cfg.temperature and cfg.temperature > 0:
            gen_kwargs["temperature"] = float(cfg.temperature)
        if cfg.top_k and cfg.top_k > 0:
            gen_kwargs["top_k"] = int(cfg.top_k)
        if cfg.top_p and 0.0 < cfg.top_p < 1.0:
            gen_kwargs["top_p"] = float(cfg.top_p)

    with torch.inference_mode(), _maybe_autocast(cfg.use_mixed_precision):
        sequences = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
    if hasattr(sequences, "sequences"):
        sequences = sequences.sequences
    prompt_length = input_ids.shape[1]
    generated_only = [seq[prompt_length:] for seq in sequences]
    decoded = tokenizer.batch_decode(generated_only, skip_special_tokens=True)
    nrs = int(cfg.num_return_sequences)
    return [decoded[i * nrs : (i + 1) * nrs] for i in range(len(prompts_for_batch))]


def _resolve_nvarc_notebook_token_spec(tokenizer) -> dict[str, Any] | None:
    def _single_token_id(text: str) -> int | None:
        try:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception as exc:
            logger.debug("NVARC notebook DFS token probe skipped %r: %s", text, exc)
            return None
        if len(token_ids) != 1:
            return None
        return int(token_ids[0])

    def _collect_digit_token_ids() -> list[int]:
        ids: list[int] = []
        for digit in "0123456789":
            token_id = _single_token_id(digit)
            if token_id is not None:
                ids.append(token_id)
            token_id = _single_token_id(f" {digit}")
            if token_id is not None and token_id not in ids:
                ids.append(token_id)
        return ids

    digit_token_ids = _collect_digit_token_ids()
    if not digit_token_ids:
        return None

    newline_id = _single_token_id("\n")
    im_end_id = _single_token_id("<|im_end|>")
    if im_end_id is None:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is None:
            return None
        im_end_id = int(eos_token_id)
        logger.debug("NVARC token spec fallback using EOS token id %s as the sequence end token.", im_end_id)
    if newline_id is None or im_end_id is None:
        return None

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = im_end_id

    return {
        "constraint_mode": "nvarc_grid",
        "candidate_token_ids": tuple(dict.fromkeys(list(digit_token_ids) + [int(newline_id), int(im_end_id)])),
        "digit_token_ids": tuple(dict.fromkeys(digit_token_ids)),
        "newline_id": int(newline_id),
        "im_end_id": int(im_end_id),
        "pad_id": int(pad_id),
    }


_NVARC_GRID_MAX_DIM = 30
_NVARC_GRID_STATE_UNKNOWN_WIDTH = 0
_NVARC_GRID_STATE = tuple[int, int, int]


def _nvarc_grid_state_can_end(state: _NVARC_GRID_STATE) -> bool:
    completed_rows, current_width, expected_width = state
    if current_width == 0:
        return completed_rows > 0
    if completed_rows >= _NVARC_GRID_MAX_DIM:
        return False
    return expected_width == _NVARC_GRID_STATE_UNKNOWN_WIDTH or current_width == expected_width


def _nvarc_grid_state_advance(
    state: _NVARC_GRID_STATE,
    token_id: int,
    *,
    digit_token_ids: frozenset[int],
    newline_id: int,
) -> _NVARC_GRID_STATE | None:
    completed_rows, current_width, expected_width = state
    if int(token_id) in digit_token_ids:
        if completed_rows >= _NVARC_GRID_MAX_DIM or current_width >= _NVARC_GRID_MAX_DIM:
            return None
        if expected_width != _NVARC_GRID_STATE_UNKNOWN_WIDTH and current_width >= expected_width:
            return None
        return (completed_rows, current_width + 1, expected_width)

    if int(token_id) == int(newline_id):
        if current_width <= 0 or completed_rows >= _NVARC_GRID_MAX_DIM:
            return None
        if expected_width != _NVARC_GRID_STATE_UNKNOWN_WIDTH and current_width != expected_width:
            return None
        return (completed_rows + 1, 0, expected_width or current_width)

    return None


def _decode_nvarc_notebook_tokens(tokenizer, token_ids: list[int], im_end_id: int) -> str:
    decoded_tokens = list(token_ids)
    if decoded_tokens and int(decoded_tokens[-1]) == int(im_end_id):
        decoded_tokens = decoded_tokens[:-1]
    if not decoded_tokens:
        return ""
    return tokenizer.decode(decoded_tokens, skip_special_tokens=False).strip()


_LEGACY_DFS_STATUS_INVALID = 0
_LEGACY_DFS_STATUS_PREFIX = 1
_LEGACY_DFS_STATUS_TERMINAL = 2
_LEGACY_DFS_MAX_DIM = 30
_LEGACY_DFS_MAX_SIZE = _LEGACY_DFS_MAX_DIM * _LEGACY_DFS_MAX_DIM + _LEGACY_DFS_MAX_DIM - 1


@lru_cache(maxsize=None)
def _positive_int_prefixes(max_value: int) -> frozenset[str]:
    prefixes: set[str] = set()
    for value in range(1, int(max_value) + 1):
        text = str(value)
        for end in range(1, len(text) + 1):
            prefixes.add(text[:end])
    return frozenset(prefixes)


def _legacy_positive_int_field_status(text: str, max_value: int, *, complete: bool) -> bool:
    if not text or not text.isdigit():
        return False
    if complete:
        if len(text) > 1 and text.startswith("0"):
            return False
        try:
            value = int(text)
        except Exception:
            return False
        return 1 <= value <= int(max_value)
    return text in _positive_int_prefixes(int(max_value))


def _legacy_output_first_seen_colors(rows: list[str]) -> str:
    seen: list[str] = []
    for row in rows:
        for ch in row:
            if ch not in seen:
                seen.append(ch)
    return "".join(seen)


def _legacy_output_body_is_valid(body: str) -> bool:
    fields = body.split()
    if len(fields) < 5:
        return False
    size_s, height_s, width_s, colors, *rows = fields
    if not (
        _legacy_positive_int_field_status(size_s, _LEGACY_DFS_MAX_SIZE, complete=True)
        and _legacy_positive_int_field_status(height_s, _LEGACY_DFS_MAX_DIM, complete=True)
        and _legacy_positive_int_field_status(width_s, _LEGACY_DFS_MAX_DIM, complete=True)
    ):
        return False
    size = int(size_s)
    height = int(height_s)
    width = int(width_s)
    if size != width * height + height - 1:
        return False
    if len(rows) != height:
        return False
    if not colors or not colors.isdigit() or len(colors) > 10 or len(set(colors)) != len(colors):
        return False
    for row in rows:
        if not row.isdigit() or len(row) != width:
            return False
    return colors == _legacy_output_first_seen_colors(rows)


@lru_cache(maxsize=200000)
def _legacy_output_prefix_status(text: str) -> int:
    if not text:
        return _LEGACY_DFS_STATUS_PREFIX
    if re.search(r"[^0-9 .]", text):
        return _LEGACY_DFS_STATUS_INVALID

    if "." in text:
        stripped = text.strip()
        if text.count(".") != 1 or not stripped.endswith("."):
            return _LEGACY_DFS_STATUS_INVALID
        body = stripped[:-1].strip()
        return _LEGACY_DFS_STATUS_TERMINAL if _legacy_output_body_is_valid(body) else _LEGACY_DFS_STATUS_INVALID

    stripped = text.strip()
    if not stripped:
        return _LEGACY_DFS_STATUS_PREFIX

    ends_with_space = text[-1].isspace()
    fields = stripped.split()
    complete_count = len(fields) if ends_with_space else max(0, len(fields) - 1)
    partial = "" if ends_with_space else fields[-1]

    parsed_size: int | None = None
    parsed_height: int | None = None
    parsed_width: int | None = None
    completed_rows: list[str] = []

    for field_idx, field in enumerate(fields[:complete_count]):
        if field_idx == 0:
            if not _legacy_positive_int_field_status(field, _LEGACY_DFS_MAX_SIZE, complete=True):
                return _LEGACY_DFS_STATUS_INVALID
            parsed_size = int(field)
        elif field_idx == 1:
            if not _legacy_positive_int_field_status(field, _LEGACY_DFS_MAX_DIM, complete=True):
                return _LEGACY_DFS_STATUS_INVALID
            parsed_height = int(field)
        elif field_idx == 2:
            if not _legacy_positive_int_field_status(field, _LEGACY_DFS_MAX_DIM, complete=True):
                return _LEGACY_DFS_STATUS_INVALID
            parsed_width = int(field)
            if parsed_size is not None and parsed_height is not None:
                if parsed_size != parsed_width * parsed_height + parsed_height - 1:
                    return _LEGACY_DFS_STATUS_INVALID
        elif field_idx == 3:
            if not field.isdigit() or len(field) > 10 or len(set(field)) != len(field):
                return _LEGACY_DFS_STATUS_INVALID
        else:
            if parsed_height is not None and len(completed_rows) >= parsed_height:
                return _LEGACY_DFS_STATUS_INVALID
            if parsed_width is None or not field.isdigit() or len(field) != parsed_width:
                return _LEGACY_DFS_STATUS_INVALID
            completed_rows.append(field)

    partial_idx = complete_count
    if partial:
        if partial_idx == 0:
            if not _legacy_positive_int_field_status(partial, _LEGACY_DFS_MAX_SIZE, complete=False):
                return _LEGACY_DFS_STATUS_INVALID
        elif partial_idx == 1:
            if not _legacy_positive_int_field_status(partial, _LEGACY_DFS_MAX_DIM, complete=False):
                return _LEGACY_DFS_STATUS_INVALID
        elif partial_idx == 2:
            if not _legacy_positive_int_field_status(partial, _LEGACY_DFS_MAX_DIM, complete=False):
                return _LEGACY_DFS_STATUS_INVALID
        elif partial_idx == 3:
            if not partial.isdigit() or len(partial) > 10 or len(set(partial)) != len(partial):
                return _LEGACY_DFS_STATUS_INVALID
        else:
            if parsed_height is not None and len(completed_rows) >= parsed_height:
                return _LEGACY_DFS_STATUS_INVALID
            if parsed_width is None or not partial.isdigit() or len(partial) > parsed_width:
                return _LEGACY_DFS_STATUS_INVALID

    return _LEGACY_DFS_STATUS_PREFIX


def _token_piece_text_for_legacy_dfs(tokenizer, token_id: int) -> str | None:
    try:
        token = tokenizer.convert_ids_to_tokens([int(token_id)])[0]
    except Exception:
        token = None
    if token is not None:
        if token in set(getattr(tokenizer, "all_special_tokens", []) or []):
            return None
        piece = str(token).replace("Ġ", " ").replace("▁", " ")
        if re.fullmatch(r"(?: | ?[0-9]{1,30}| ?\.)", piece or ""):
            return piece
    try:
        decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    except Exception:
        return None
    if decoded in set(getattr(tokenizer, "all_special_tokens", []) or []):
        return None
    return decoded if re.fullmatch(r"(?: | ?[0-9]{1,30}| ?\.)", decoded or "") else None


def _resolve_legacy_notebook_token_spec(tokenizer) -> dict[str, Any] | None:
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        return None
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_token_id

    token_text_by_id: dict[int, str] = {}
    candidate_ids: list[int] = []
    try:
        vocab_size = int(len(tokenizer))
    except Exception:
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    for token_id in range(max(0, vocab_size)):
        if int(token_id) in {int(eos_token_id), int(pad_id)}:
            continue
        piece = _token_piece_text_for_legacy_dfs(tokenizer, token_id)
        if piece is None:
            continue
        token_text_by_id[int(token_id)] = piece
        candidate_ids.append(int(token_id))

    if not candidate_ids:
        return None

    candidate_ids.append(int(eos_token_id))
    return {
        "constraint_mode": "legacy",
        "candidate_token_ids": tuple(dict.fromkeys(candidate_ids)),
        "digit_token_ids": tuple(),
        "newline_id": None,
        "im_end_id": int(eos_token_id),
        "pad_id": int(pad_id),
        "token_text_by_id": token_text_by_id,
    }


def _decode_constrained_notebook_tokens(tokenizer, token_ids: list[int], token_spec: dict[str, Any]) -> str:
    if str(token_spec.get("constraint_mode") or "nvarc_grid") == "legacy":
        end_id = int(token_spec["im_end_id"])
        token_text_by_id = token_spec.get("token_text_by_id") or {}
        pieces: list[str] = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == end_id:
                break
            piece = token_text_by_id.get(token_id)
            if piece is not None:
                pieces.append(str(piece))
        return "".join(pieces).strip()
    return _decode_nvarc_notebook_tokens(tokenizer, token_ids, int(token_spec["im_end_id"]))


def _constrained_dfs_initial_state(token_spec: dict[str, Any]) -> Any:
    if str(token_spec.get("constraint_mode") or "nvarc_grid") == "legacy":
        return ""
    return (0, 0, _NVARC_GRID_STATE_UNKNOWN_WIDTH)


def _constrained_dfs_advance(
    state: Any,
    token_id: int,
    *,
    token_spec: dict[str, Any],
    digit_token_ids: frozenset[int] | None = None,
    newline_id: int | None = None,
) -> tuple[Any, bool] | None:
    mode = str(token_spec.get("constraint_mode") or "nvarc_grid")
    end_id = int(token_spec["im_end_id"])
    token_id = int(token_id)
    if mode == "legacy":
        text = str(state or "")
        if token_id == end_id:
            return (text, True) if _legacy_output_prefix_status(text) == _LEGACY_DFS_STATUS_TERMINAL else None
        piece = (token_spec.get("token_text_by_id") or {}).get(token_id)
        if piece is None:
            return None
        next_text = f"{text}{piece}"
        status = _legacy_output_prefix_status(next_text)
        if status == _LEGACY_DFS_STATUS_INVALID:
            return None
        return next_text, False

    if token_id == end_id:
        return (state, True) if _nvarc_grid_state_can_end(state) else None
    next_state = _nvarc_grid_state_advance(
        state,
        token_id,
        digit_token_ids=digit_token_ids or frozenset(),
        newline_id=int(newline_id),
    )
    if next_state is None:
        return None
    return next_state, False


def _constrained_dfs_state_is_terminal(state: Any, token_spec: dict[str, Any]) -> bool:
    if str(token_spec.get("constraint_mode") or "nvarc_grid") == "legacy":
        return _legacy_output_prefix_status(str(state or "")) == _LEGACY_DFS_STATUS_TERMINAL
    return False


def _normalize_nvarc_notebook_dfs_fallback_mode(raw: Any) -> str:
    mode = str(raw or "standard").strip().lower()
    aliases = {
        "batched": "standard",
        "generate": "standard",
        "hf": "standard",
        "serial_dfs": "dfs",
        "generic_dfs": "dfs",
        "off": "none",
        "disabled": "none",
        "empty": "none",
    }
    return aliases.get(mode, mode if mode in {"standard", "dfs", "none"} else "standard")


def _nvarc_notebook_dfs_prompts_look_compatible(prompts_for_batch: list[str]) -> bool:
    sample = [str(prompt or "") for prompt in prompts_for_batch[: min(4, len(prompts_for_batch))]]
    return bool(sample) and all("<|im_start|>assistant" in prompt for prompt in sample)


def _nvarc_notebook_fallback_predict(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    cfg: GenerationConfig,
    payloads_for_batch: list[dict[str, Any]] | None,
    reason: str,
):
    mode = _normalize_nvarc_notebook_dfs_fallback_mode(
        getattr(cfg, "nvarc_notebook_dfs_fallback_mode", "standard")
    )
    nrs = max(1, int(getattr(cfg, "num_return_sequences", 1) or 1))
    if mode == "none":
        logger.warning("NVARC notebook DFS unavailable (%s); returning empty rows.", reason)
        return [[""] * nrs for _ in prompts_for_batch]
    if mode == "dfs":
        logger.warning("NVARC notebook DFS unavailable (%s); falling back to generic DFS.", reason)
        fallback_cfg = replace(cfg, generation_mode="dfs", dfs_min_prob=cfg.dfs_min_prob or 0.2)
        return multipredict_dfs(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=fallback_cfg,
            payloads_for_batch=payloads_for_batch,
        )

    logger.warning("NVARC notebook DFS unavailable (%s); falling back to standard batched generation.", reason)
    fallback_cfg = replace(
        cfg,
        generation_mode="standard",
        dfs_min_prob=None,
        dfs_min_prob_greedy=None,
        dfs_max_expansions=None,
        dfs_suppress_tokens=None,
    )
    return multipredict(
        model,
        tokenizer,
        device,
        prompts_for_batch,
        generation=fallback_cfg,
        payloads_for_batch=payloads_for_batch,
    )


_NVARC_NOTEBOOK_SCORE_CACHE: dict[tuple[str, tuple[tuple[int, ...], ...]], tuple[float, ...]] = {}


def _nvarc_grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _nvarc_format_query(task: dict[str, Any]) -> str:
    pieces: list[str] = []
    for example in task.get("train", []) or []:
        if not (isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output"))):
            continue
        pieces.append(
            f"<|im_start|>user\n{grid_to_nvarc_string(example['input'])}"
            f"<|im_end|><|im_start|>assistant\n{grid_to_nvarc_string(example['output'])}<|im_end|>"
        )
    test_examples = task.get("test", []) or []
    if test_examples:
        test_example = test_examples[0]
        if isinstance(test_example, dict) and is_grid(test_example.get("input")):
            pieces.append(
                f"<|im_start|>user\n{grid_to_nvarc_string(test_example['input'])}"
                "<|im_end|><|im_start|>assistant\n"
            )
    return "".join(pieces)


def _nvarc_format_reply(grid: list[list[int]]) -> str:
    return f"{grid_to_nvarc_string(grid)}<|im_end|>"


def _nvarc_parse_candidate_text(text: str, *, limit_rows: int = 30) -> list[list[int]] | None:
    if not text:
        return None
    try:
        rows: list[list[int]] = []
        for line in str(text).strip().splitlines():
            row = [int(ch) for ch in line if ch.isdigit()]
            if row:
                rows.append(row)
        if not rows:
            return None
        rows = rows[: max(1, int(limit_rows))]
        return rows if is_grid(rows) else None
    except Exception:
        return None


def _nvarc_grid_shape(grid: Any) -> tuple[int, int] | None:
    if not is_grid(grid):
        return None
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows <= 0 or cols <= 0:
        return None
    return int(rows), int(cols)


def _estimate_nvarc_notebook_output_token_cap(task: dict[str, Any]) -> int | None:
    shapes: list[tuple[int, int]] = []
    same_shape_train = True
    for example in task.get("train", []) or []:
        if not isinstance(example, dict):
            continue
        input_shape = _nvarc_grid_shape(example.get("input"))
        output_shape = _nvarc_grid_shape(example.get("output"))
        if input_shape is not None and output_shape is not None and input_shape != output_shape:
            same_shape_train = False
        elif input_shape is None or output_shape is None:
            same_shape_train = False
        if output_shape is not None:
            shapes.append(output_shape)
    test_input_shapes: list[tuple[int, int]] = []
    for example in task.get("test", []) or []:
        if not isinstance(example, dict):
            continue
        input_shape = _nvarc_grid_shape(example.get("input"))
        if input_shape is not None:
            test_input_shapes.append(input_shape)
            shapes.append(input_shape)
    if not shapes:
        return None

    if same_shape_train and test_input_shapes:
        row_cap = max(rows for rows, _ in test_input_shapes)
        col_cap = max(cols for _, cols in test_input_shapes)
    else:
        output_shapes = [
            _nvarc_grid_shape(example.get("output"))
            for example in task.get("train", []) or []
            if isinstance(example, dict)
        ]
        output_shapes = [shape for shape in output_shapes if shape is not None]
        if output_shapes and len(set(output_shapes)) == 1:
            row_cap, col_cap = output_shapes[0]
        else:
            max_rows = max(rows for rows, _ in shapes)
            max_cols = max(cols for _, cols in shapes)
            row_cap = min(_NVARC_GRID_MAX_DIM, max(max_rows + 1, int(math.ceil(max_rows * 1.15))))
            col_cap = min(_NVARC_GRID_MAX_DIM, max(max_cols + 1, int(math.ceil(max_cols * 1.15))))
    # digits + optional row separators/trailing newline + end token
    return max(16, int(row_cap * col_cap + row_cap + 1))


def _nvarc_transform_grid(
    grid: list[list[int]],
    *,
    transpose: bool = False,
    rot_quarter_turns: int = 0,
    permutation: list[int] | None = None,
) -> list[list[int]]:
    arr = np.asarray(grid, dtype=int)
    if transpose:
        arr = np.swapaxes(arr, 0, 1)
    rot_k = int(rot_quarter_turns) % 4
    if rot_k:
        arr = np.rot90(arr, k=rot_k)
    if permutation is not None:
        arr = np.asarray(permutation, dtype=int)[arr]
    return arr.astype(int).tolist()


def _nvarc_inverse_grid(
    grid: list[list[int]],
    *,
    transpose: bool = False,
    rot_quarter_turns: int = 0,
    permutation: list[int] | None = None,
) -> list[list[int]]:
    arr = np.asarray(grid, dtype=int)
    if permutation is not None:
        inverse = np.argsort(np.asarray(permutation, dtype=int))
        arr = inverse[arr]
    rot_k = int(rot_quarter_turns) % 4
    if rot_k:
        arr = np.rot90(arr, k=(4 - rot_k) % 4)
    if transpose:
        arr = np.swapaxes(arr, 0, 1)
    return arr.astype(int).tolist()


def _nvarc_transform_task(
    task: dict[str, Any],
    *,
    transpose: bool = False,
    rot_quarter_turns: int = 0,
    permutation: list[int] | None = None,
    train_perm: list[int] | None = None,
) -> dict[str, Any]:
    train_examples = list(task.get("train", []) or [])
    if train_perm is not None and train_examples:
        train_examples = [train_examples[idx] for idx in train_perm if 0 <= idx < len(train_examples)]

    transformed_train: list[dict[str, Any]] = []
    for example in train_examples:
        if not isinstance(example, dict):
            continue
        transformed_example = dict(example)
        if is_grid(example.get("input")):
            transformed_example["input"] = _nvarc_transform_grid(
                example["input"],
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
        if is_grid(example.get("output")):
            transformed_example["output"] = _nvarc_transform_grid(
                example["output"],
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
        transformed_train.append(transformed_example)

    transformed_test: list[dict[str, Any]] = []
    for example in list(task.get("test", []) or []):
        if not isinstance(example, dict):
            continue
        transformed_example = dict(example)
        if is_grid(example.get("input")):
            transformed_example["input"] = _nvarc_transform_grid(
                example["input"],
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
        if is_grid(example.get("output")):
            transformed_example["output"] = _nvarc_transform_grid(
                example["output"],
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
        transformed_test.append(transformed_example)

    return {"train": transformed_train, "test": transformed_test}


def _build_nvarc_notebook_scoring_tasks(base_task: dict[str, Any], solution_grid: list[list[int]], *, seed: int) -> list[dict[str, Any]]:
    test_examples = list(base_task.get("test", []) or [])
    if not test_examples:
        return []
    base_query = {
        "train": copy.deepcopy(list(base_task.get("train", []) or [])),
        "test": [{"input": copy.deepcopy(test_examples[0].get("input")), "output": copy.deepcopy(solution_grid)}],
    }

    orientation_plan = [
        (False, 0),
        (True, 0),
        (False, 1),
        (True, 1),
        (False, 2),
        (True, 2),
        (False, 3),
        (True, 3),
    ]
    rng = np.random.RandomState(int(seed) % (1024**2))
    scoring_tasks: list[dict[str, Any]] = []
    train_count = len(base_query.get("train", []) or [])

    for transpose, rot_quarter_turns in orientation_plan:
        permutation = rng.permutation(10).astype(int).tolist()
        scoring_tasks.append(
            _nvarc_transform_task(
                base_query,
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
        )
    train_perms = [
        (
            rng.permutation(train_count).astype(int).tolist()
            if train_count > 1
            else (list(range(train_count)) if train_count == 1 else [])
        )
        for _ in range(len(scoring_tasks))
    ]
    return [
        _nvarc_transform_task(task, train_perm=train_perm)
        for task, train_perm in zip(scoring_tasks, train_perms, strict=False)
    ]


def _trim_nvarc_scoring_task(task: dict[str, Any], tokenizer, max_query_tokens: int) -> tuple[dict[str, Any], str]:
    working_task = {
        "train": copy.deepcopy(list(task.get("train", []) or [])),
        "test": copy.deepcopy(list(task.get("test", []) or [])),
    }
    query_text = _nvarc_format_query(working_task)
    while len(tokenizer.encode(query_text)) > max_query_tokens and working_task["train"]:
        working_task["train"] = working_task["train"][1:]
        query_text = _nvarc_format_query(working_task)
    return working_task, query_text


@torch.no_grad()
def _nvarc_notebook_calc_scores(
    queries: list[str],
    answers: list[str],
    tokenizer,
    model,
    *,
    device: torch.device,
    use_mixed_precision: bool,
    cfg: GenerationConfig,
) -> list[float]:
    if not queries or not answers:
        return []

    is_encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))
    max_length = int(cfg.max_length or cfg.max_input_length or 3072)
    max_generation_length = int(cfg.max_generation_length or 0)
    max_query_tokens = max(1, max_length - max(1, max_generation_length))
    max_answer_tokens = max(1, max_generation_length if max_generation_length > 0 else max(cfg.max_target_length, 64))

    if is_encoder_decoder:
        encoder_inputs = tokenizer(
            queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_query_tokens,
        )
        target_inputs = tokenizer(
            answers,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_answer_tokens,
        )
        model_inputs = {key: value.to(device) for key, value in encoder_inputs.items()}
        labels = target_inputs["input_ids"].to(device)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0
        labels = labels.masked_fill(labels.eq(int(pad_id)), -100)

        with _maybe_autocast(use_mixed_precision):
            outputs = model(**model_inputs, labels=labels, return_dict=True)
        logits = outputs.logits.float()
        log_probs = logits.log_softmax(dim=-1)
        safe_labels = labels.masked_fill(labels.eq(-100), 0)
        gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        token_scores = gathered.masked_fill(~mask, 0.0)
        return [float(-score.item()) for score in token_scores.sum(dim=-1).detach().cpu()]

    batch_query_tokens: list[list[int]] = []
    batch_answer_tokens: list[list[int]] = []
    batch_tokens: list[list[int]] = []
    batch_lengths: list[int] = []

    for query, answer in zip(queries, answers, strict=False):
        query_tokens = tokenizer.encode(query)
        answer_tokens = tokenizer.encode(answer)
        tokens = list(query_tokens) + list(answer_tokens)
        batch_query_tokens.append(list(query_tokens))
        batch_answer_tokens.append(list(answer_tokens))
        batch_tokens.append(tokens)
        batch_lengths.append(len(tokens))

    if not batch_lengths:
        return []

    max_len = max(batch_lengths)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    padded_tokens = [tokens + [int(pad_id)] * (max_len - len(tokens)) for tokens in batch_tokens]
    input_ids = torch.tensor(padded_tokens, device=device, dtype=torch.long)

    with _maybe_autocast(use_mixed_precision):
        outputs = model(input_ids=input_ids, return_dict=True, use_cache=True)
    batch_logits = outputs.logits.float().cpu().log_softmax(-1)

    scores: list[float] = []
    for logits, query_tokens, answer_tokens in zip(
        batch_logits,
        batch_query_tokens,
        batch_answer_tokens,
        strict=False,
    ):
        if not query_tokens or not answer_tokens:
            scores.append(float("inf"))
            continue
        query_length = len(query_tokens)
        answer_length = len(answer_tokens)
        answer_logits = logits[query_length - 1 : query_length - 1 + answer_length]
        if int(answer_logits.size(0)) < answer_length:
            scores.append(float("inf"))
            continue
        token_index = torch.arange(answer_length, dtype=torch.long)
        answer_ids = torch.tensor(answer_tokens, dtype=torch.long)
        answer_score = answer_logits[token_index, answer_ids].sum()
        scores.append(-float(answer_score.item()))
    return scores


def _score_nvarc_notebook_candidate(
    *,
    base_key: str,
    base_task: dict[str, Any],
    solution_grid: list[list[int]],
    tokenizer,
    model,
    device: torch.device,
    cfg: GenerationConfig,
) -> list[float]:
    cache_key = (str(base_key), _nvarc_grid_key(solution_grid))
    cached = _NVARC_NOTEBOOK_SCORE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    max_length = int(cfg.max_length or cfg.max_input_length or 3072)
    max_generation_length = int(cfg.max_generation_length or 0)
    max_query_tokens = max(1, max_length - max(1, max_generation_length))
    scoring_tasks = _build_nvarc_notebook_scoring_tasks(
        base_task,
        solution_grid,
        seed=hash(str(base_key)) % (1024**2),
    )
    if not scoring_tasks:
        return []

    queries: list[str] = []
    answers: list[str] = []
    for scoring_task in scoring_tasks:
        trimmed_task, query_text = _trim_nvarc_scoring_task(scoring_task, tokenizer, max_query_tokens)
        test_examples = trimmed_task.get("test", []) or []
        if not test_examples:
            continue
        candidate_output = test_examples[0].get("output")
        if not is_grid(candidate_output):
            continue
        queries.append(query_text)
        answers.append(_nvarc_format_reply(candidate_output))

    scores: list[float] = []
    for start in range(0, len(queries), 4):
        scores.extend(
            _nvarc_notebook_calc_scores(
                queries[start : start + 4],
                answers[start : start + 4],
                tokenizer,
                model,
                device=device,
                use_mixed_precision=bool(cfg.use_mixed_precision),
                cfg=cfg,
            )
        )

    if scores:
        _NVARC_NOTEBOOK_SCORE_CACHE[cache_key] = tuple(float(score) for score in scores)
    return scores


def _normalize_nvarc_rerank_score_mode(value: Any) -> str:
    text = str(value or "full").strip().lower()
    if text in {"generation", "generated", "reuse_generation", "reuse_inference", "observed", "beam", "fast"}:
        return "generation"
    if text in {"none", "off", "disabled"}:
        return "none"
    return "full"


def _nvarc_use_generation_score_rerank(*, selection_algorithm: Any, score_mode: Any) -> bool:
    return (
        str(selection_algorithm or "score_kgmon").strip().lower() == "score_kgmon"
        and _normalize_nvarc_rerank_score_mode(score_mode) == "generation"
    )


def _nvarc_observed_score_aug(value: Any) -> list[float]:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return []
    if not np.isfinite(score):
        return []
    return [score]


def _rank_nvarc_notebook_candidates(
    *,
    base_key: str,
    base_task: dict[str, Any] | None,
    decoder: dict[str, Any],
    beam_records: list[tuple[float, list[int]]],
    tokenizer,
    model,
    device: torch.device,
    cfg: GenerationConfig,
    token_spec: dict[str, Any],
    candidate_limit: int,
    selection_algorithm: str,
    rerank_score_mode: str,
    symbolic_filters_enabled: bool = False,
    symbolic_filter_rules: Any = None,
) -> list[dict[str, Any]]:
    candidate_records: list[dict[str, Any]] = []
    valid_candidate_limit = max(1, int(candidate_limit))
    scan_limit = max(valid_candidate_limit, valid_candidate_limit * 4)
    use_generation_score_rerank = _nvarc_use_generation_score_rerank(
        selection_algorithm=selection_algorithm,
        score_mode=rerank_score_mode,
    )

    for beam_score, token_ids in beam_records[:scan_limit]:
        decoded_text = _decode_constrained_notebook_tokens(tokenizer, token_ids, token_spec)
        if str(token_spec.get("constraint_mode") or "nvarc_grid") == "legacy":
            parsed_grid = output_to_grid(decoded_text)
        else:
            parsed_grid = _nvarc_parse_candidate_text(decoded_text)
        base_solution = None
        if parsed_grid is not None:
            try:
                if isinstance(decoder, dict) and decoder.get("type") == "nvarc_notebook_inverse":
                    decoded_grid = _nvarc_inverse_grid(
                        parsed_grid,
                        transpose=bool(decoder.get("transpose", False)),
                        rot_quarter_turns=int(decoder.get("rot_quarter_turns", 0) or 0),
                        permutation=decoder.get("permutation"),
                    )
                else:
                    decoded_grid = apply_decoder_description(parsed_grid, decoder)
                if is_grid(decoded_grid):
                    base_solution = decoded_grid
            except Exception:
                base_solution = None

        if base_solution is None:
            continue
        if symbolic_filters_enabled and not passes_symbolic_filters(
            base_task,
            base_solution,
            rules=symbolic_filter_rules,
        ):
            continue

        score_aug: list[float] = []
        if use_generation_score_rerank:
            score_aug = _nvarc_observed_score_aug(beam_score)
        elif base_task:
            try:
                score_aug = _score_nvarc_notebook_candidate(
                    base_key=str(base_key),
                    base_task=base_task,
                    solution_grid=base_solution,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    cfg=cfg,
                )
            except Exception as exc:
                logger.warning("NVARC notebook candidate scoring failed for %s: %s", base_key, exc)
                score_aug = []

        candidate_records.append(
            {
                "raw_text": decoded_text,
                "beam_score": float(beam_score),
                "score_aug": score_aug,
                "solution": base_solution,
                "legacy_output_metadata": (
                    extract_legacy_output_metadata(decoded_text)
                    if str(token_spec.get("constraint_mode") or "nvarc_grid") == "legacy"
                    else None
                ),
            }
        )
        if len(candidate_records) >= valid_candidate_limit:
            break
    return candidate_records


def _rank_nvarc_candidate_texts(
    *,
    base_key: str,
    base_task: dict[str, Any] | None,
    decoder: dict[str, Any],
    text_records: list[tuple[float, str]],
    tokenizer,
    model,
    device: torch.device,
    cfg: GenerationConfig,
    candidate_limit: int,
    selection_algorithm: str,
    rerank_score_mode: str,
    symbolic_filters_enabled: bool = False,
    symbolic_filter_rules: Any = None,
) -> list[dict[str, Any]]:
    candidate_records: list[dict[str, Any]] = []
    valid_candidate_limit = max(1, int(candidate_limit))
    use_generation_score_rerank = _nvarc_use_generation_score_rerank(
        selection_algorithm=selection_algorithm,
        score_mode=rerank_score_mode,
    )
    prompt_format = str(getattr(cfg, "prompt_format", "") or "").strip().lower()

    for beam_score, decoded_text in text_records:
        parsed_grid = output_to_grid(decoded_text) if prompt_format in {"", "legacy"} else _nvarc_parse_candidate_text(decoded_text)
        base_solution = None
        if parsed_grid is not None:
            try:
                if isinstance(decoder, dict) and decoder.get("type") == "nvarc_notebook_inverse":
                    decoded_grid = _nvarc_inverse_grid(
                        parsed_grid,
                        transpose=bool(decoder.get("transpose", False)),
                        rot_quarter_turns=int(decoder.get("rot_quarter_turns", 0) or 0),
                        permutation=decoder.get("permutation"),
                    )
                else:
                    decoded_grid = apply_decoder_description(parsed_grid, decoder)
                if is_grid(decoded_grid):
                    base_solution = decoded_grid
            except Exception:
                base_solution = None

        if base_solution is None:
            continue
        if symbolic_filters_enabled and not passes_symbolic_filters(
            base_task,
            base_solution,
            rules=symbolic_filter_rules,
        ):
            continue

        score_aug: list[float] = []
        if use_generation_score_rerank:
            score_aug = _nvarc_observed_score_aug(beam_score)
        elif base_task:
            try:
                score_aug = _score_nvarc_notebook_candidate(
                    base_key=str(base_key),
                    base_task=base_task,
                    solution_grid=base_solution,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    cfg=cfg,
                )
            except Exception as exc:
                logger.warning("CodeT5 candidate scoring failed for %s: %s", base_key, exc)
                score_aug = []

        candidate_records.append(
            {
                "raw_text": decoded_text,
                "beam_score": float(beam_score),
                "score_aug": score_aug,
                "solution": base_solution,
                "legacy_output_metadata": (
                    extract_legacy_output_metadata(decoded_text)
                    if prompt_format in {"", "legacy"}
                    else None
                ),
            }
        )
        if len(candidate_records) >= valid_candidate_limit:
            break
    return candidate_records


def _nvarc_notebook_solution_score(
    guesses: list[dict[str, Any]],
    *,
    selection_algorithm: str,
) -> float:
    algo = str(selection_algorithm or "score_kgmon").strip().lower()
    if algo == "score_full_probmul_3":
        baseline = 3.0
        inf_score = sum(baseline - float(g.get("beam_score", baseline)) for g in guesses)
        aug_score = float(
            np.mean(
                [
                    sum(baseline - float(score) for score in (g.get("score_aug") or []))
                    if (g.get("score_aug") or [])
                    else (baseline - float(g.get("beam_score", baseline)))
                    for g in guesses
                ]
            )
        )
        return inf_score + aug_score

    inf_score = float(len(guesses))
    aug_values = [
        float(np.mean(g.get("score_aug") or [float(g.get("beam_score", 0.0))]))
        for g in guesses
    ]
    aug_score = float(np.mean(aug_values)) if aug_values else float("inf")
    return inf_score - aug_score


def _assemble_predictions_nvarc_notebook(
    registry: list[dict[str, Any]],
    texts_map: dict[tuple[str, int], list[str]],
    worker_settings: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    symbolic_filters_enabled, symbolic_fallback_enabled, symbolic_filter_rules = _symbolic_filter_config(worker_settings)
    raw_assembled = _assemble_predictions(registry, texts_map)
    assembled = copy.deepcopy(raw_assembled) if (not symbolic_filters_enabled or symbolic_fallback_enabled) else {}
    num_guesses = max(1, _safe_int(worker_settings.get("nvarc_notebook_num_guesses", 2), 2))
    emit_candidate_limit = _safe_int(
        worker_settings.get("nvarc_notebook_rerank_emit_candidates", num_guesses),
        num_guesses,
    )
    selection_algorithm = str(worker_settings.get("nvarc_notebook_selection_algorithm") or "score_kgmon")
    by_task: dict[str, dict[tuple[tuple[int, ...], ...], dict[str, Any]]] = defaultdict(dict)

    def _add_solution(
        base_key: str,
        solution: Any,
        guess: dict[str, Any],
        base_task: dict[str, Any] | None,
    ) -> None:
        if not is_grid(solution):
            return
        if symbolic_filters_enabled and not passes_symbolic_filters(
            base_task,
            solution,
            rules=symbolic_filter_rules,
        ):
            return
        grid_key = _nvarc_grid_key(solution)
        bucket = by_task[base_key].setdefault(
            grid_key,
            {"solution": copy.deepcopy(solution), "guesses": []},
        )
        bucket["guesses"].append(guess)

    for entry in registry:
        base_key = entry.get("base_key")
        if not base_key:
            continue
        base_task = entry.get("base_task")
        nvarc_candidates = entry.get("nvarc_candidates") or []
        for candidate in nvarc_candidates:
            solution = candidate.get("solution")
            _add_solution(str(base_key), solution, candidate, base_task)
        if symbolic_filters_enabled and not nvarc_candidates:
            out_index = entry.get("out_index")
            decoder = entry.get("decoder") or {}
            for text in texts_map.get((base_key, out_index), []) or []:
                parsed = output_to_grid(text)
                if parsed is None:
                    continue
                try:
                    solution = apply_decoder_description(parsed, decoder)
                except Exception:
                    continue
                _add_solution(
                    str(base_key),
                    solution,
                    {
                        "raw_text": text,
                        "beam_score": 0.0,
                        "score_aug": [],
                        "solution": solution,
                        "source": "raw_symbolic_filter",
                    },
                    base_task,
                )

    for base_key, grouped in by_task.items():
        if not grouped:
            continue
        ranked = sorted(
            (
                {
                    "score": _nvarc_notebook_solution_score(
                        bucket["guesses"],
                        selection_algorithm=selection_algorithm,
                    ),
                    "solution": bucket["solution"],
                    "guesses": copy.deepcopy(bucket["guesses"]),
                }
                for bucket in grouped.values()
            ),
            key=lambda item: item["score"],
            reverse=True,
        )
        keep = len(ranked) if emit_candidate_limit <= 0 else min(
            len(ranked),
            max(num_guesses, emit_candidate_limit),
        )
        selected_ranked = [item for item in ranked if is_grid(item["solution"])][:keep]
        texts = [grid_to_nvarc_string(item["solution"]) for item in selected_ranked]
        grids = [copy.deepcopy(item["solution"]) for item in selected_ranked]
        candidate_metadata = [
            {
                "selection_rank": rank_idx,
                "selection_score": float(item["score"]),
                "selection_algorithm": selection_algorithm,
                "effective_votes": len(item["guesses"]),
                "samples": item["guesses"],
            }
            for rank_idx, item in enumerate(selected_ranked, start=1)
        ]
        if not texts or not grids:
            continue
        assembled[base_key] = [
            {
                "prompt": "[nvarc_notebook_rerank]",
                "texts": texts,
                "decoder": {},
                "predecoded_grids": grids,
                "predecoded_candidate_metadata": candidate_metadata,
            }
        ]

    return assembled


def _nvarc_notebook_allowed_tokens(
    generated_tokens: list[int],
    *,
    token_spec: dict[str, Any],
    max_new_tokens: int,
) -> list[int]:
    digit_token_ids = frozenset(int(token_id) for token_id in (token_spec.get("digit_token_ids") or ()))
    newline_raw = token_spec.get("newline_id")
    newline_id = None if newline_raw is None else int(newline_raw)
    end_id = int(token_spec["im_end_id"])
    state: Any = _constrained_dfs_initial_state(token_spec)
    finished = False

    for token_id in generated_tokens:
        advanced = _constrained_dfs_advance(
            state,
            int(token_id),
            token_spec=token_spec,
            digit_token_ids=digit_token_ids,
            newline_id=newline_id,
        )
        if advanced is None:
            return [end_id]
        state, finished = advanced
        if finished:
            return [end_id]

    if len(generated_tokens) >= max_new_tokens:
        return [end_id]

    allowed: list[int] = []
    for token_id in token_spec["candidate_token_ids"]:
        token_id = int(token_id)
        advanced = _constrained_dfs_advance(
            state,
            token_id,
            token_spec=token_spec,
            digit_token_ids=digit_token_ids,
            newline_id=newline_id,
        )
        if advanced is None:
            continue
        _next_state, is_end = advanced
        if is_end:
            if token_id == end_id:
                allowed.append(token_id)
            continue
        if len(generated_tokens) >= max_new_tokens - 1:
            continue
        allowed.append(token_id)

    return allowed or [end_id]


def _nvarc_notebook_generate_beams(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    token_spec: dict[str, Any],
    row_token_budgets: list[int],
    beam_limit: int,
) -> dict[int, list[tuple[float, list[int]]]]:
    batch_size = int(input_ids.size(0))
    if batch_size <= 0:
        return {}

    prompt_length = int(input_ids.size(1))
    row_token_budgets = [max(1, int(value)) for value in row_token_budgets[:batch_size]]
    if len(row_token_budgets) < batch_size:
        row_token_budgets.extend([max(row_token_budgets or [1])] * (batch_size - len(row_token_budgets)))
    max_new_tokens = max(row_token_budgets)
    # Unsloth's tuple-style KV cache does not support beam reorder_cache here.
    # Diversity still comes from the notebook AIRV views; keep this path greedy.
    num_sequences = 1

    def _prefix_allowed_tokens(batch_id: int, beam_input_ids: torch.Tensor) -> list[int]:
        local_batch_id = int(batch_id) % batch_size
        generated = [int(token_id) for token_id in beam_input_ids[prompt_length:].detach().cpu().tolist()]
        return _nvarc_notebook_allowed_tokens(
            generated,
            token_spec=token_spec,
            max_new_tokens=row_token_budgets[local_batch_id],
        )

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=int(max_new_tokens),
        num_beams=1,
        num_return_sequences=num_sequences,
        do_sample=False,
        early_stopping=False,
        length_penalty=0.0,
        pad_token_id=int(token_spec["pad_id"]),
        eos_token_id=int(token_spec["im_end_id"]),
        return_dict_in_generate=True,
        output_scores=True,
        use_cache=True,
        prefix_allowed_tokens_fn=_prefix_allowed_tokens,
    )
    sequences = outputs.sequences
    sequence_scores = getattr(outputs, "sequences_scores", None)

    suffixes: dict[int, list[tuple[float, list[int]]]] = defaultdict(list)
    for row_idx in range(batch_size):
        start = row_idx * num_sequences
        end = start + num_sequences
        for seq_idx, seq in enumerate(sequences[start:end]):
            generated = [int(token_id) for token_id in seq[prompt_length:].detach().cpu().tolist()]
            if sequence_scores is not None:
                raw_score = float(sequence_scores[start + seq_idx].detach().cpu().item())
                score = -raw_score if np.isfinite(raw_score) else float(seq_idx)
            else:
                score = float(seq_idx)
            suffixes[row_idx].append((score, generated))
    return suffixes


def _nvarc_notebook_generate_seq2seq_beams(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    tokenizer,
    cfg: GenerationConfig,
    token_spec: dict[str, Any],
    row_token_budgets: list[int],
    beam_limit: int,
) -> dict[int, list[tuple[float, list[int]]]]:
    batch_size = int(input_ids.size(0))
    if batch_size <= 0:
        return {}

    row_token_budgets = [max(1, int(value)) for value in row_token_budgets[:batch_size]]
    if len(row_token_budgets) < batch_size:
        row_token_budgets.extend([max(row_token_budgets or [1])] * (batch_size - len(row_token_budgets)))
    max_new_tokens = max(row_token_budgets)
    start_token_id = _resolve_decoder_start_token_id(model, tokenizer)
    num_sequences = 1

    def _generated_suffix(beam_input_ids: torch.Tensor) -> list[int]:
        generated = [int(token_id) for token_id in beam_input_ids.detach().cpu().tolist()]
        if generated and int(generated[0]) == int(start_token_id):
            generated = generated[1:]
        return generated

    def _prefix_allowed_tokens(batch_id: int, beam_input_ids: torch.Tensor) -> list[int]:
        local_batch_id = int(batch_id) % batch_size
        return _nvarc_notebook_allowed_tokens(
            _generated_suffix(beam_input_ids),
            token_spec=token_spec,
            max_new_tokens=row_token_budgets[local_batch_id],
        )

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "num_beams": 1,
        "num_return_sequences": num_sequences,
        "do_sample": False,
        "early_stopping": False,
        "length_penalty": 0.0,
        "pad_token_id": int(token_spec["pad_id"]),
        "eos_token_id": int(token_spec["im_end_id"]),
        "decoder_start_token_id": int(start_token_id),
        "return_dict_in_generate": True,
        "output_scores": True,
        "prefix_allowed_tokens_fn": _prefix_allowed_tokens,
    }
    use_cache = _resolve_generation_use_cache(model, cfg)
    if use_cache is not None:
        gen_kwargs["use_cache"] = bool(use_cache)

    outputs = model.generate(**gen_kwargs)
    sequences = outputs.sequences
    sequence_scores = getattr(outputs, "sequences_scores", None)

    suffixes: dict[int, list[tuple[float, list[int]]]] = defaultdict(list)
    for row_idx in range(batch_size):
        start = row_idx * num_sequences
        end = start + num_sequences
        for seq_idx, seq in enumerate(sequences[start:end]):
            generated = _generated_suffix(seq)
            if sequence_scores is not None:
                raw_score = float(sequence_scores[start + seq_idx].detach().cpu().item())
                score = -raw_score if np.isfinite(raw_score) else float(seq_idx)
            else:
                score = float(seq_idx)
            suffixes[row_idx].append((score, generated))
        if beam_limit is not None and len(suffixes[row_idx]) > int(beam_limit):
            suffixes[row_idx] = sorted(suffixes[row_idx], key=lambda item: item[0])[: int(beam_limit)]
    return suffixes


def _nvarc_notebook_turbo_dfs(
    model,
    logits: torch.Tensor,
    *,
    max_new_tokens: int,
    max_score: float,
    scores: list[float],
    pos: int,
    cache,
    candidate_token_ids: tuple[int, ...],
    digit_token_ids: tuple[int, ...],
    newline_id: int | None,
    im_end_id: int,
    pad_id: int,
    token_spec: dict[str, Any] | None = None,
    is_encoder_decoder: bool = False,
    encoder_kwargs: dict[str, Any] | None = None,
    decoder_attention_mask: torch.Tensor | None = None,
    beam_limit: int | None = None,
    states: list[Any] | None = None,
    remaining_tokens: list[int] | None = None,
) -> dict[int, list[tuple[float, list[int]]]]:
    batch_size = int(logits.size(0))
    if batch_size <= 0 or max_new_tokens <= 0:
        return {}

    beam_limit = max(1, int(beam_limit)) if beam_limit is not None else None
    digit_token_id_set = frozenset(int(token_id) for token_id in digit_token_ids)
    if token_spec is None:
        token_spec = {
            "constraint_mode": "nvarc_grid",
            "candidate_token_ids": candidate_token_ids,
            "digit_token_ids": digit_token_ids,
            "newline_id": newline_id,
            "im_end_id": im_end_id,
            "pad_id": pad_id,
        }
    if states is None or len(states) != batch_size:
        states = [_constrained_dfs_initial_state(token_spec) for _ in range(batch_size)]
    if remaining_tokens is None or len(remaining_tokens) != batch_size:
        remaining_tokens = [int(max_new_tokens)] * batch_size
    else:
        remaining_tokens = [max(0, min(int(max_new_tokens), int(value))) for value in remaining_tokens]
    if not any(value > 0 for value in remaining_tokens):
        return {}
    nll = torch.tensor(scores, dtype=torch.float32).view(batch_size, 1) - logits.float().cpu().log_softmax(-1)
    suffixes: dict[int, list[tuple[float, list[int]]]] = defaultdict(list)
    candidates: dict[int, list[tuple[float, int, Any]]] = {}

    def _trim_finished(row_idx: int) -> None:
        if beam_limit is not None and len(suffixes[row_idx]) > beam_limit:
            suffixes[row_idx] = sorted(suffixes[row_idx], key=lambda item: item[0])[:beam_limit]

    def _finished_cutoff(row_idx: int) -> float | None:
        if beam_limit is None or len(suffixes[row_idx]) < beam_limit:
            return None
        return max(float(score) for score, _ in suffixes[row_idx])

    for row_idx in range(batch_size):
        state = states[row_idx]
        row_remaining = int(remaining_tokens[row_idx])
        if row_remaining <= 0:
            candidates[row_idx] = []
            continue
        row_candidates: list[tuple[float, int, Any]] = []
        for token_id in candidate_token_ids:
            score = float(nll[row_idx, int(token_id)].item())
            if score >= max_score:
                continue
            advanced = _constrained_dfs_advance(
                state,
                int(token_id),
                token_spec=token_spec,
                digit_token_ids=digit_token_id_set,
                newline_id=newline_id,
            )
            if advanced is None:
                continue
            next_state, is_end = advanced
            if is_end:
                suffixes[row_idx].append((score, [int(token_id)]))
                _trim_finished(row_idx)
            elif row_remaining > 1:
                if _constrained_dfs_state_is_terminal(next_state, token_spec):
                    suffixes[row_idx].append((score, [int(token_id)]))
                    _trim_finished(row_idx)
                    continue
                row_candidates.append((score, int(token_id), next_state))
        row_candidates.sort(key=lambda item: item[0])
        cutoff = _finished_cutoff(row_idx)
        if cutoff is not None:
            row_candidates = [item for item in row_candidates if item[0] < cutoff]
        candidates[row_idx] = row_candidates

    while True:
        batch_tokens: list[int] = []
        batch_scores: list[float] = []
        batch_states: list[_NVARC_GRID_STATE] = []
        batch_remaining_tokens: list[int] = []
        num_alive = 0

        for row_idx in range(batch_size):
            cutoff = _finished_cutoff(row_idx)
            if cutoff is not None and candidates[row_idx] and candidates[row_idx][0][0] >= cutoff:
                candidates[row_idx] = []
            if not candidates[row_idx]:
                batch_tokens.append(int(pad_id))
                batch_scores.append(float("inf"))
                batch_states.append(states[row_idx])
                batch_remaining_tokens.append(0)
                continue
            score, token_id, next_state = candidates[row_idx].pop(0)
            batch_tokens.append(int(token_id))
            batch_scores.append(float(score))
            batch_states.append(next_state)
            batch_remaining_tokens.append(max(0, int(remaining_tokens[row_idx]) - 1))
            num_alive += 1

        if num_alive == 0:
            break

        next_input_ids = torch.tensor(batch_tokens, device=logits.device, dtype=torch.long).view(-1, 1)
        if is_encoder_decoder:
            if decoder_attention_mask is None:
                decoder_attention_mask = torch.ones(
                    (batch_size, 1),
                    device=logits.device,
                    dtype=torch.long,
                )
            else:
                decoder_attention_mask = torch.cat(
                    [decoder_attention_mask, torch.ones((batch_size, 1), device=logits.device, dtype=decoder_attention_mask.dtype)],
                    dim=1,
                )
            outputs = model(
                decoder_input_ids=next_input_ids,
                decoder_attention_mask=decoder_attention_mask.clone(),
                past_key_values=cache,
                return_dict=True,
                use_cache=True,
                **(encoder_kwargs or {}),
            )
            next_mask = decoder_attention_mask
        else:
            position_ids = torch.full((batch_size, 1), int(pos), device=logits.device, dtype=torch.long)
            outputs = model(
                input_ids=next_input_ids,
                position_ids=position_ids,
                past_key_values=cache,
                return_dict=True,
                use_cache=True,
            )
            next_mask = position_ids[:, -1:]

        next_suffixes = _nvarc_notebook_turbo_dfs(
            model,
            outputs.logits[:, -1],
            max_new_tokens=max_new_tokens - 1,
            max_score=max_score,
            scores=batch_scores,
            pos=pos + 1,
            cache=outputs.past_key_values,
            candidate_token_ids=candidate_token_ids,
            digit_token_ids=digit_token_ids,
            newline_id=newline_id,
            im_end_id=im_end_id,
            pad_id=pad_id,
            token_spec=token_spec,
            is_encoder_decoder=is_encoder_decoder,
            encoder_kwargs=encoder_kwargs,
            decoder_attention_mask=next_mask if is_encoder_decoder else None,
            beam_limit=beam_limit,
            states=batch_states,
            remaining_tokens=batch_remaining_tokens,
        )
        for row_idx, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffixes[row_idx].append((score, [batch_tokens[row_idx], *suffix_tokens]))
            _trim_finished(row_idx)

    return suffixes


def multipredict_nvarc_notebook_dfs(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []

    cfg = generation or GenerationConfig()
    if cfg.use_mixed_precision:
        logger.info("Disabling mixed-precision autocast for NVARC notebook DFS to avoid Unsloth dtype mismatches.")
        cfg = replace(cfg, use_mixed_precision=False)
    prompt_format = str(getattr(cfg, "prompt_format", "") or "").strip().lower()
    prompts_look_nvarc_chat = _nvarc_notebook_dfs_prompts_look_compatible(prompts_for_batch)
    if prompt_format == "nvarc_chat" or prompts_look_nvarc_chat:
        token_spec = _resolve_nvarc_notebook_token_spec(tokenizer)
        constraint_mode = "nvarc_grid"
    elif prompt_format in {"", "legacy"}:
        token_spec = _resolve_legacy_notebook_token_spec(tokenizer)
        constraint_mode = "legacy"
    else:
        return _nvarc_notebook_fallback_predict(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            cfg=cfg,
            payloads_for_batch=payloads_for_batch,
            reason=f"prompt_format={prompt_format or 'unknown'} is not supported by constrained DFS",
        )
    if token_spec is None:
        return _nvarc_notebook_fallback_predict(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            cfg=cfg,
            payloads_for_batch=payloads_for_batch,
            reason=f"tokenizer does not expose compatible {constraint_mode} tokens",
        )

    encoded_prompts: list[list[int]] = []
    for prompt in prompts_for_batch:
        try:
            prompt_ids = tokenizer(prompt, truncation=True, max_length=cfg.max_input_length, add_special_tokens=False)[
                "input_ids"
            ]
        except Exception as exc:
            logger.error(f"Tokenize fail (nvarc_notebook_dfs): {exc}")
            empty = [""] * int(cfg.num_return_sequences)
            return [empty for _ in prompts_for_batch]
        if not prompt_ids:
            encoded_prompts.append([])
            continue
        encoded_prompts.append([int(tok) for tok in prompt_ids])

    outputs_by_prompt: list[list[str]] = [[""] * int(cfg.num_return_sequences) for _ in prompts_for_batch]
    prompt_token_budgets: list[int] = []
    for batch_idx in range(len(encoded_prompts)):
        payload_budget = None
        if payloads_for_batch and batch_idx < len(payloads_for_batch):
            payload_budget = payloads_for_batch[batch_idx].get("nvarc_notebook_max_new_tokens")
        prompt_token_budgets.append(
            max(
                1,
                min(
                    int(cfg.max_generation_length),
                    _safe_int(payload_budget, int(cfg.max_generation_length)),
                ),
            )
        )
    grouped_prompts: dict[tuple[int, int], list[tuple[int, list[int]]]] = defaultdict(list)
    for batch_idx, token_ids in enumerate(encoded_prompts):
        if token_ids:
            grouped_prompts[(len(token_ids), prompt_token_budgets[batch_idx])].append((batch_idx, token_ids))

    prob_floor = cfg.dfs_min_prob if cfg.dfs_min_prob is not None else 0.2
    prob_floor = max(min(float(prob_floor), 0.999999), 1e-8)
    max_score = -math.log(prob_floor)
    nrs = max(1, int(cfg.num_return_sequences))
    rerank_candidate_limit = nrs
    if payloads_for_batch:
        with suppress(Exception):
            rerank_candidate_limit = max(
                nrs,
                max(
                    int(payload.get("nvarc_notebook_rerank_candidates", nrs) or nrs)
                    for payload in payloads_for_batch
                    if isinstance(payload, dict)
                ),
            )
    dfs_beam_limit = max(nrs, min(max(int(rerank_candidate_limit) * 2, nrs), 8))

    try:
        with torch.no_grad(), _maybe_autocast(cfg.use_mixed_precision):
            is_encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))

            for group in grouped_prompts.values():
                for start in range(0, len(group), 4):
                    sub_group = group[start : start + 4]
                    group_batch_ids = [batch_idx for batch_idx, _ in sub_group]
                    group_tokens = [token_ids for _, token_ids in sub_group]
                    row_token_budgets: list[int] = []
                    for batch_idx in group_batch_ids:
                        row_token_budgets.append(prompt_token_budgets[batch_idx])
                    input_ids = torch.tensor(group_tokens, device=device, dtype=torch.long)
                    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
                    if is_encoder_decoder:
                        suffixes = _nvarc_notebook_generate_seq2seq_beams(
                            model,
                            input_ids,
                            attention_mask,
                            tokenizer=tokenizer,
                            cfg=cfg,
                            token_spec=token_spec,
                            row_token_budgets=row_token_budgets,
                            beam_limit=dfs_beam_limit,
                        )
                    else:
                        suffixes = _nvarc_notebook_generate_beams(
                            model,
                            input_ids,
                            attention_mask,
                            token_spec=token_spec,
                            row_token_budgets=row_token_budgets,
                            beam_limit=dfs_beam_limit,
                        )
                    for local_batch_idx, beams in suffixes.items():
                        sorted_beams = sorted(beams, key=lambda item: item[0])
                        payload = (
                            payloads_for_batch[group_batch_ids[local_batch_idx]]
                            if payloads_for_batch and group_batch_ids[local_batch_idx] < len(payloads_for_batch)
                            else None
                        )
                        candidate_records: list[dict[str, Any]] = []
                        if (
                            isinstance(payload, dict)
                            and payload.get("nvarc_notebook_rerank_enabled")
                            and payload.get("base_task")
                        ):
                            candidate_records = _rank_nvarc_notebook_candidates(
                                base_key=str(payload.get("base_key") or ""),
                                base_task=payload.get("base_task"),
                                decoder=payload.get("decoder") or {},
                                beam_records=sorted_beams,
                                tokenizer=tokenizer,
                                model=model,
                                device=device,
                                cfg=cfg,
                                token_spec=token_spec,
                                candidate_limit=payload.get("nvarc_notebook_rerank_candidates") or rerank_candidate_limit,
                                selection_algorithm=str(
                                    payload.get("nvarc_notebook_selection_algorithm") or "score_kgmon"
                                ),
                                rerank_score_mode=str(
                                    payload.get("nvarc_notebook_rerank_score_mode") or "full"
                                ),
                                symbolic_filters_enabled=bool(payload.get("symbolic_filters_enabled", False)),
                                symbolic_filter_rules=payload.get("symbolic_filter_rules"),
                            )
                            payload["nvarc_candidates"] = candidate_records
                        decoded_rows = [
                            candidate.get("raw_text", "")
                            for candidate in candidate_records[:nrs]
                        ] if candidate_records else [
                            _decode_constrained_notebook_tokens(tokenizer, token_ids, token_spec)
                            for _, token_ids in sorted_beams[:nrs]
                        ]
                        while len(decoded_rows) < nrs:
                            decoded_rows.append("")
                        outputs_by_prompt[group_batch_ids[local_batch_idx]] = decoded_rows
    except Exception as exc:
        return _nvarc_notebook_fallback_predict(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            cfg=cfg,
            payloads_for_batch=payloads_for_batch,
            reason=f"decoder failed: {exc}",
        )

    if all(not any(bool(row_text.strip()) for row_text in rows) for rows in outputs_by_prompt):
        return _nvarc_notebook_fallback_predict(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            cfg=cfg,
            payloads_for_batch=payloads_for_batch,
            reason="constrained decoder returned only empty candidate rows",
        )

    return outputs_by_prompt


def _dfs_generate_single(
    model,
    tokenizer,
    encoder_input_ids: torch.Tensor,
    encoder_attention: torch.Tensor,
    cfg: GenerationConfig,
) -> list[str] | None:
    """Depth-first search decoding inspired by the ARC Prize 2024 solution from Daniel Franzen & Jan Disselhoff (The ARChitects)."""
    # Reference: https://www.kaggle.com/code/dfranzen/arc-prize-2024-solution-by-the-architects
    min_prob = cfg.dfs_min_prob
    if min_prob is None or min_prob <= 0.0 or cfg.max_generation_length <= 0:
        return None

    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else getattr(model.config, "eos_token_id", None)
    if eos_token_id is None:
        return None

    temperature = cfg.temperature if cfg.temperature and cfg.temperature > 0 else 1.0
    max_score = -math.log(max(min_prob, 1e-8))
    greedy_prob = cfg.dfs_min_prob_greedy if cfg.dfs_min_prob_greedy is not None else min_prob
    max_score_greedy = max_score if greedy_prob is None else max(max_score, -math.log(max(greedy_prob, 1e-8)))
    max_nodes = int(cfg.dfs_max_expansions) if cfg.dfs_max_expansions else None
    suppress_tokens = set(int(t) for t in (cfg.dfs_suppress_tokens or ()) if t is not None)
    if tokenizer.pad_token_id is not None:
        suppress_tokens.add(int(tokenizer.pad_token_id))

    device = encoder_input_ids.device
    results: list[tuple[float, list[int]]] = []
    expansions = 0
    is_encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))

    def _is_shape_mismatch_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "size of tensor" in msg and "must match" in msg

    # Trim any right padding from the prompt to keep cache/mask lengths aligned.
    if encoder_attention is not None and encoder_attention.numel():
        prompt_len = int(encoder_attention.sum().item())
        if prompt_len > 0 and prompt_len < encoder_input_ids.shape[0]:
            encoder_input_ids = encoder_input_ids[:prompt_len]
            encoder_attention = encoder_attention[:prompt_len]

    prompt_attention_mask = encoder_attention.unsqueeze(0) if encoder_attention is not None else None

    with torch.no_grad(), _maybe_autocast(cfg.use_mixed_precision):
        if is_encoder_decoder:
            enc_out = model.get_encoder()(
                input_ids=encoder_input_ids.unsqueeze(0),
                attention_mask=encoder_attention.unsqueeze(0),
                return_dict=True,
            )
            start_token_id = getattr(model.config, "decoder_start_token_id", None)
            if start_token_id is None:
                start_token_id = getattr(model.config, "bos_token_id", None)
            if start_token_id is None and tokenizer.pad_token_id is not None:
                start_token_id = tokenizer.pad_token_id
            if start_token_id is None:
                start_token_id = eos_token_id
            decoder_start_token_id = int(start_token_id)
            decoder_input_ids = torch.tensor([[decoder_start_token_id]], device=device, dtype=torch.long)
            decoder_attention_mask = torch.ones_like(decoder_input_ids, device=device)
            outputs = model(
                encoder_outputs=enc_out,
                attention_mask=encoder_attention.unsqueeze(0),
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                use_cache=True,
                return_dict=True,
            )
            logits = outputs.logits[:, -1, :]
            past = outputs.past_key_values
            stack: list[tuple[float, list[int], torch.Tensor, Any, torch.Tensor, int]] = [
                (0.0, [], logits, past, decoder_attention_mask, int(cfg.max_generation_length))
            ]
            encoder_kwargs = {"encoder_outputs": enc_out, "attention_mask": encoder_attention.unsqueeze(0)}
        else:
            attention_mask = encoder_attention.unsqueeze(0)
            outputs = model(
                input_ids=encoder_input_ids.unsqueeze(0),
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )
            logits = outputs.logits[:, -1, :]
            past = outputs.past_key_values
            stack = [(0.0, [], logits, past, attention_mask, int(cfg.max_generation_length))]
            encoder_kwargs = {}

        while stack:
            score, tokens, logits, past, attn_mask, steps_remaining = stack.pop()
            expansions += 1
            if max_nodes and expansions > max_nodes:
                break

            log_probs = torch.nn.functional.log_softmax(logits / temperature, dim=-1).squeeze(0)
            if not torch.isfinite(log_probs).all():
                log_probs = torch.nan_to_num(log_probs, nan=-1e4, neginf=-1e4, posinf=0.0)
            greedy_idx = int(torch.argmax(log_probs).item())

            base_thresh = -(max_score - score)
            greedy_thresh = -(max_score_greedy - score)
            candidate_indices = torch.nonzero(log_probs >= base_thresh, as_tuple=False).flatten().tolist()
            if log_probs[greedy_idx] >= greedy_thresh and greedy_idx not in candidate_indices:
                candidate_indices.append(greedy_idx)

            if cfg.top_k and cfg.top_k > 0:
                candidate_indices = sorted(candidate_indices, key=lambda i: float(log_probs[i]), reverse=True)[: int(cfg.top_k)]
            else:
                candidate_indices = sorted(candidate_indices, key=lambda i: float(log_probs[i]), reverse=True)

            for idx in candidate_indices:
                if idx in suppress_tokens:
                    continue
                next_score = score - float(log_probs[idx].item())
                allow = max_score_greedy if idx == greedy_idx else max_score
                if next_score > allow:
                    continue
                next_tokens = tokens + [idx]
                if idx == eos_token_id or steps_remaining <= 1:
                    results.append((next_score, next_tokens))
                    continue

                if is_encoder_decoder:
                    new_decoder_mask = torch.cat(
                        [attn_mask, torch.ones((1, 1), device=device, dtype=attn_mask.dtype)],
                        dim=1,
                    )
                    try:
                        out = model(
                            decoder_input_ids=torch.tensor([[idx]], device=device),
                            decoder_attention_mask=new_decoder_mask,
                            past_key_values=past,
                            use_cache=True,
                            return_dict=True,
                            **encoder_kwargs,
                        )
                    except RuntimeError as exc:
                        if not _is_shape_mismatch_error(exc):
                            raise
                        # Rebuild the full decoded prefix to realign cache shapes.
                        full_decoder_ids = torch.tensor(
                            [[decoder_start_token_id] + next_tokens],
                            device=device,
                            dtype=torch.long,
                        )
                        new_decoder_mask = torch.ones_like(full_decoder_ids, device=device)
                        out = model(
                            decoder_input_ids=full_decoder_ids,
                            decoder_attention_mask=new_decoder_mask,
                            use_cache=True,
                            return_dict=True,
                            **encoder_kwargs,
                        )
                else:
                    new_attn_mask = torch.cat(
                        [attn_mask, torch.ones((1, 1), device=device, dtype=attn_mask.dtype)],
                        dim=1,
                    )
                    try:
                        out = model(
                            input_ids=torch.tensor([[idx]], device=device),
                            attention_mask=new_attn_mask,
                            past_key_values=past,
                            use_cache=True,
                            return_dict=True,
                        )
                        new_decoder_mask = new_attn_mask
                    except RuntimeError as exc:
                        if not _is_shape_mismatch_error(exc):
                            raise
                        # Re-run without incremental cache to recover from shape drift.
                        gen_tokens = torch.tensor([next_tokens], device=device, dtype=torch.long)
                        full_ids = torch.cat([encoder_input_ids.unsqueeze(0), gen_tokens], dim=1)
                        if prompt_attention_mask is not None:
                            new_decoder_mask = torch.cat(
                                [
                                    prompt_attention_mask,
                                    torch.ones(
                                        (1, gen_tokens.shape[1]),
                                        device=device,
                                        dtype=prompt_attention_mask.dtype,
                                    ),
                                ],
                                dim=1,
                            )
                        else:
                            new_decoder_mask = None
                        out = model(
                            input_ids=full_ids,
                            attention_mask=new_decoder_mask,
                            use_cache=True,
                            return_dict=True,
                        )

                next_logits = out.logits[:, -1, :]
                next_past = out.past_key_values
                stack.append((next_score, next_tokens, next_logits, next_past, new_decoder_mask, steps_remaining - 1))

    if not results:
        return None
    nrs = max(1, int(cfg.num_return_sequences))
    results.sort(key=lambda x: x[0])
    decoded = [tokenizer.decode(tokens, skip_special_tokens=True).strip() for _, tokens in results[:nrs]]
    return decoded if decoded else None


def multipredict_dfs(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []
    cfg = generation or GenerationConfig()
    try:
        tokenized = tokenizer(
            prompts_for_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_input_length,
        )
        input_ids = tokenized.input_ids.to(device)
        attention_mask = tokenized.attention_mask.to(device) if "attention_mask" in tokenized else None
    except Exception as exc:
        logger.error(f"Tokenize fail (dfs): {exc}")
        empty = [""] * int(cfg.num_return_sequences)
        return [empty for _ in prompts_for_batch]

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

    outputs: list[list[str]] = []
    for idx in range(len(prompts_for_batch)):
        try:
            decoded = _dfs_generate_single(
                model,
                tokenizer,
                encoder_input_ids=input_ids[idx],
                encoder_attention=attention_mask[idx],
                cfg=cfg,
            )
        except Exception as exc:  # defensive fallback if DFS blows up
            logger.warning(f"DFS decode failed; falling back to standard generation. Err: {exc}")
            decoded = None
        if decoded is None or len(decoded) < int(cfg.num_return_sequences):
            # Fallback to standard generation if DFS pruned everything
            fallback_cfg = replace(
                cfg,
                generation_mode="standard",
                dfs_min_prob=None,
                dfs_min_prob_greedy=None,
            )
            decoded = multipredict(
                model,
                tokenizer,
                device,
                [prompts_for_batch[idx]],
                generation=fallback_cfg,
                payloads_for_batch=payloads_for_batch[idx : idx + 1] if payloads_for_batch else None,
            )[0]
        outputs.append(decoded)
    return outputs


def multipredict(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []
    cfg = generation or GenerationConfig()
    if cfg.generation_mode == "llada_diffusion":
        return multipredict_llada(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )
    if cfg.generation_mode == "diffusion":
        return multipredict_coda(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )
    if cfg.generation_mode == "nvarc_notebook_dfs":
        return multipredict_nvarc_notebook_dfs(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )
    use_dfs = cfg.generation_mode == "dfs" and cfg.dfs_min_prob is not None and cfg.dfs_min_prob > 0.0
    if use_dfs:
        return multipredict_dfs(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )
    if cfg.is_causal_lm or cfg.model_type == "causal_lm":
        return multipredict_causal_lm(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=cfg,
            payloads_for_batch=payloads_for_batch,
        )

    try:
        tokenized = tokenizer(
            prompts_for_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_input_length,
        )
        input_ids = tokenized.input_ids.to(device)
        attention_mask = tokenized.attention_mask.to(device)
    except Exception as exc:
        logger.error(f"Tokenize fail: {exc}")
        empty = [""] * int(cfg.num_return_sequences)
        return [empty for _ in prompts_for_batch]

    max_prompt_length = cfg.max_input_length

    if _is_t5gemma2_sliding_decoder_model(model) and int(cfg.num_beams) <= 1:
        return _manual_t5gemma2_generate(model, tokenizer, input_ids, attention_mask, cfg)

    if cfg.generation_mode == "lbr":
        lbr_cfg = cfg.lbr or {}
        if not isinstance(lbr_cfg, dict):
            lbr_cfg = {}
        lbr_cfg = {**lbr_cfg, "enabled": True}
        with torch.inference_mode(), _maybe_autocast(cfg.use_mixed_precision):
            return lbr_generate_texts(model, tokenizer, input_ids, attention_mask, cfg, lbr_cfg)

    standard_rerank_enabled = bool(
        payloads_for_batch
        and any(
            isinstance(payload, dict)
            and payload.get("nvarc_notebook_rerank_enabled")
            and payload.get("base_task")
            for payload in payloads_for_batch
        )
    )
    capture_token_confidence = bool(
        payloads_for_batch
        and any(
            isinstance(payload, dict)
            and payload.get("legacy_output_metadata_enabled")
            and payload.get("legacy_output_capture_token_confidence")
            for payload in payloads_for_batch
        )
    )
    rerank_candidate_limit = int(cfg.num_return_sequences)
    if standard_rerank_enabled:
        with suppress(Exception):
            rerank_candidate_limit = max(
                rerank_candidate_limit,
                max(
                    int(payload.get("nvarc_notebook_rerank_candidates", rerank_candidate_limit) or rerank_candidate_limit)
                    for payload in payloads_for_batch or []
                    if isinstance(payload, dict)
                ),
            )
    generation_return_sequences = max(int(cfg.num_return_sequences), int(rerank_candidate_limit)) if standard_rerank_enabled else int(cfg.num_return_sequences)
    generation_num_beams = max(int(cfg.num_beams), generation_return_sequences) if standard_rerank_enabled else int(cfg.num_beams)

    gen_kwargs = {
        "max_new_tokens": cfg.max_generation_length,
        "num_beams": generation_num_beams,
        "num_return_sequences": generation_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "early_stopping": False,
    }
    generation_use_cache = _resolve_generation_use_cache(model, cfg)
    if generation_use_cache is not None:
        gen_kwargs["use_cache"] = bool(generation_use_cache)
    gen_kwargs["do_sample"] = cfg.num_beams <= 1
    if gen_kwargs["do_sample"]:
        if cfg.temperature and cfg.temperature > 0:
            gen_kwargs["temperature"] = float(cfg.temperature)
        if cfg.top_k and cfg.top_k > 0:
            gen_kwargs["top_k"] = int(cfg.top_k)
        if cfg.top_p and 0.0 < cfg.top_p < 1.0:
            gen_kwargs["top_p"] = float(cfg.top_p)
    if cfg.use_diverse_beam_search and cfg.num_beams > 1:
        gen_kwargs.update(
            num_beam_groups=int(cfg.diverse_num_groups),
            diversity_penalty=float(cfg.diverse_penalty),
            do_sample=False,
            early_stopping=True,
        )
    elif gen_kwargs["num_beams"] > 1:
        gen_kwargs["early_stopping"] = True
    if standard_rerank_enabled or capture_token_confidence:
        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs["output_scores"] = True
    if cfg.force_single_char_decoding:
        gen_kwargs["prefix_allowed_tokens_fn"] = _single_character_prefix_allowed_tokens_fn(tokenizer, cfg)

    with torch.inference_mode(), _maybe_autocast(cfg.use_mixed_precision):
        outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        sequence_scores = getattr(outputs, "sequences_scores", None)
    decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    nrs = int(cfg.num_return_sequences)
    gen_nrs = int(generation_return_sequences)
    decoded_rows = [decoded[i * gen_nrs : (i + 1) * gen_nrs] for i in range(len(prompts_for_batch))]
    if capture_token_confidence:
        transition_scores = None
        try:
            transition_scores = model.compute_transition_scores(
                sequences,
                outputs.scores,
                getattr(outputs, "beam_indices", None),
                normalize_logits=True,
            )
        except Exception as exc:
            logger.warning("Legacy token-confidence capture failed for batch: %s", exc)
        raw_sequence_scores = getattr(outputs, "sequences_scores", None)
        transition_length = int(transition_scores.shape[1]) if transition_scores is not None else 0
        generated_token_ids = sequences[:, -transition_length:] if transition_length > 0 else None
        for batch_idx, payload in enumerate(payloads_for_batch or []):
            records: list[dict[str, Any]] = []
            start = batch_idx * gen_nrs
            row = decoded_rows[batch_idx] if batch_idx < len(decoded_rows) else []
            for local_idx, text in enumerate(row):
                sequence_idx = start + local_idx
                token_ids: list[int] = []
                token_logprobs: list[float] = []
                if generated_token_ids is not None and transition_scores is not None:
                    token_ids = [int(value) for value in generated_token_ids[sequence_idx].detach().cpu().tolist()]
                    token_logprobs = [
                        float(value) for value in transition_scores[sequence_idx].detach().cpu().tolist()
                    ]
                sequence_score = None
                if raw_sequence_scores is not None and sequence_idx < len(raw_sequence_scores):
                    value = raw_sequence_scores[sequence_idx]
                    sequence_score = float(value.detach().cpu().item()) if hasattr(value, "detach") else float(value)
                records.append(
                    build_legacy_token_confidence_sidecar(
                        text,
                        token_ids,
                        token_logprobs,
                        tokenizer,
                        sequence_score=sequence_score,
                        generation_index=local_idx,
                        beam_rank=local_idx + 1,
                    )
                )
            payload["legacy_output_token_confidence"] = records
    if not standard_rerank_enabled:
        return [row[:nrs] for row in decoded_rows]

    score_values: list[float] = []
    if sequence_scores is not None:
        score_values = [
            (
                -float(score.detach().cpu().item())
                if hasattr(score, "detach")
                else -float(score)
            )
            for score in sequence_scores
        ]
    if len(score_values) < len(decoded):
        score_values.extend(float(idx) for idx in range(len(score_values), len(decoded)))

    output_rows: list[list[str]] = []
    symbolic_filters_enabled, _symbolic_fallback_enabled, symbolic_filter_rules = _symbolic_filter_config(
        payloads_for_batch[0] if payloads_for_batch and isinstance(payloads_for_batch[0], dict) else {}
    )
    for batch_idx, row in enumerate(decoded_rows):
        payload = payloads_for_batch[batch_idx] if payloads_for_batch and batch_idx < len(payloads_for_batch) else None
        start = batch_idx * gen_nrs
        text_records = [
            (float(score_values[start + local_idx]), text)
            for local_idx, text in enumerate(row)
            if start + local_idx < len(score_values)
        ]
        candidate_records: list[dict[str, Any]] = []
        if isinstance(payload, dict) and payload.get("nvarc_notebook_rerank_enabled") and payload.get("base_task"):
            candidate_records = _rank_nvarc_candidate_texts(
                base_key=str(payload.get("base_key") or ""),
                base_task=payload.get("base_task"),
                decoder=payload.get("decoder") or {},
                text_records=text_records,
                tokenizer=tokenizer,
                model=model,
                device=device,
                cfg=cfg,
                candidate_limit=payload.get("nvarc_notebook_rerank_candidates") or rerank_candidate_limit,
                selection_algorithm=str(payload.get("nvarc_notebook_selection_algorithm") or "score_kgmon"),
                rerank_score_mode=str(payload.get("nvarc_notebook_rerank_score_mode") or "full"),
                symbolic_filters_enabled=bool(payload.get("symbolic_filters_enabled", symbolic_filters_enabled)),
                symbolic_filter_rules=payload.get("symbolic_filter_rules", symbolic_filter_rules),
            )
            payload["nvarc_candidates"] = candidate_records
        selected = [candidate.get("raw_text", "") for candidate in candidate_records[:nrs]] if candidate_records else row[:nrs]
        while len(selected) < nrs:
            selected.append("")
        output_rows.append(selected)
    return output_rows


def multipredict_adaptive(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig,
    adaptive: AdaptiveConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    if not prompts_for_batch:
        return []
    if generation.mc_dropout_enabled and generation.mc_dropout_passes:
        return _multipredict_mc_dropout(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            generation=generation,
            adaptive=adaptive,
            payloads_for_batch=payloads_for_batch,
        )
    return _multipredict_adaptive_single(
        model,
        tokenizer,
        device,
        prompts_for_batch,
        generation=generation,
        adaptive=adaptive,
        payloads_for_batch=payloads_for_batch,
    )


def _multipredict_adaptive_single(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig,
    adaptive: AdaptiveConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    adaptive = adaptive or AdaptiveConfig()
    current_generation = generation
    cur_bs = len(prompts_for_batch)
    nrs = min(int(current_generation.num_return_sequences), int(current_generation.num_beams or 1))
    model_id = id(model)

    if current_generation.use_mixed_precision and model_id in _MP_DISABLED_MODELS:
        current_generation = replace(current_generation, use_mixed_precision=False)

    if cur_bs <= adaptive.min_batch_size:
        return multipredict(model, tokenizer, device, prompts_for_batch, generation=current_generation)

    outputs: list[list[str]] = []
    index, retries, total = 0, 0, len(prompts_for_batch)
    max_retries = adaptive.max_oom_retries
    mp_fallback_used = False

    while index < total:
        size = min(cur_bs, total - index)
        subset = prompts_for_batch[index : index + size]
        payload_subset = (
            payloads_for_batch[index : index + size]
            if payloads_for_batch is not None
            else None
        )
        try:
            result = multipredict(
                model,
                tokenizer,
                device,
                subset,
                generation=current_generation,
                payloads_for_batch=payload_subset,
            )
            outputs.extend(result)
            index += size
            retries = 0
            continue
        except Exception as exc:
            cur_bs, index, retries, handled = _handle_oom_generation_error(
                exc,
                adaptive_cfg=adaptive,
                outputs=outputs,
                nrs=nrs,
                size=size,
                cur_bs=cur_bs,
                index=index,
                retries=retries,
                max_retries=max_retries,
            )
            if handled:
                continue

            current_generation, mp_fallback_used, index, retries, handled = _handle_non_oom_generation_error(
                exc,
                current_generation=current_generation,
                model=model,
                mp_fallback_used=mp_fallback_used,
                outputs=outputs,
                nrs=nrs,
                size=size,
                index=index,
                retries=retries,
                max_retries=max_retries,
                subset_prompts=subset,
            )
            if handled:
                continue
            raise
    return outputs


def _multipredict_mc_dropout(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    *,
    generation: GenerationConfig,
    adaptive: AdaptiveConfig | None = None,
    payloads_for_batch: list[dict[str, Any]] | None = None,
):
    passes = max(1, int(generation.mc_dropout_passes or 0))
    seed_base = generation.mc_dropout_seed
    base_generation = replace(generation, mc_dropout_enabled=False, mc_dropout_passes=0)
    aggregated: list[list[str]] = [[] for _ in prompts_for_batch]

    with _mc_dropout_mode(model):
        for pass_idx in range(passes):
            if seed_base is not None:
                try:
                    seed_value = int(seed_base + pass_idx)
                    torch.manual_seed(seed_value)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed_value)
                except Exception:
                    pass

            pass_outputs = _multipredict_adaptive_single(
                model,
                tokenizer,
                device,
                prompts_for_batch,
                generation=base_generation,
                adaptive=adaptive,
                payloads_for_batch=payloads_for_batch,
            )

            for idx, seqs in enumerate(pass_outputs):
                if idx >= len(aggregated):
                    break
                aggregated[idx].extend(list(seqs))
    return aggregated


def _handle_oom_generation_error(
    exc: Exception,
    *,
    adaptive_cfg: AdaptiveConfig,
    outputs: list[list[str]],
    nrs: int,
    size: int,
    cur_bs: int,
    index: int,
    retries: int,
    max_retries: int,
):
    if not is_gpu_oom_error(exc):
        return cur_bs, index, retries, False
    if cur_bs <= adaptive_cfg.min_batch_size:
        outputs.extend([["GPU_OOM_ERROR"] * nrs for _ in range(size)])
        index += size
        retries = 0
    else:
        cur_bs = calculate_reduced_batch_size_gpu(
            cur_bs,
            adaptive_cfg.oom_reduction_factor,
            adaptive_cfg.min_batch_size,
        )
        retries += 1
        if retries <= max_retries:
            wait_and_clear_gpu_memory(retries - 1)
        else:
            outputs.extend([["MAX_RETRIES_EXCEEDED"] * nrs for _ in range(size)])
            index += size
            retries = 0
    return cur_bs, index, retries, True


def _handle_non_oom_generation_error(
    exc: Exception,
    *,
    current_generation: GenerationConfig,
    model,
    mp_fallback_used: bool,
    outputs: list[list[str]],
    nrs: int,
    size: int,
    index: int,
    retries: int,
    max_retries: int,
    subset_prompts: list[str] | None = None,
):
    model_identifier = id(model)
    if current_generation.use_mixed_precision and not mp_fallback_used:
        mp_fallback_used = True
        _MP_DISABLED_MODELS.add(model_identifier)
        current_generation = replace(current_generation, use_mixed_precision=False)
        logger.warning(
            "Mixed-precision generation failed for model %s; retrying without MP. Error: %s",
            getattr(model, "name_or_path", model.__class__.__name__),
            exc,
            exc_info=True,
        )
        retries = 0
        return current_generation, mp_fallback_used, index, retries, True

    retries += 1
    if retries <= max_retries:
        logger.warning(
            "Generation retry %d/%d for model %s after error: %s",
            retries,
            max_retries,
            getattr(model, "name_or_path", model.__class__.__name__),
            exc,
        )
        wait_and_clear_gpu_memory(retries - 1)
        return current_generation, mp_fallback_used, index, retries, True

    logger.error(
        "Generation failed after %d retries for model %s: %s",
        retries,
        getattr(model, "name_or_path", model.__class__.__name__),
        exc,
        exc_info=True,
    )
    if subset_prompts:
        logger.debug("Failed prompts sample: %s", subset_prompts[:min(3, len(subset_prompts))])
    outputs.extend([["ERROR_GENERATING"] * nrs for _ in range(size)])
    index += size
    retries = 0
    return current_generation, mp_fallback_used, index, retries, True


# =============================== Batching ===============================
def dynamic_batch_worker(
    items_with_prompts,
    max_tokens_per_batch: int,
    max_batch_size: int = 0,
):
    """Greedy pack by tokenizer prompt length while preserving order."""
    batches, cur, cur_toks = [], [], 0
    for payload, prompt in items_with_prompts:
        est = _safe_int(payload.get("prompt_token_count"), 0) if isinstance(payload, dict) else 0
        if est <= 0:
            est = max(1, len(str(prompt).split()))
        batch_full = bool(max_batch_size and len(cur) >= max_batch_size)
        token_full = bool(cur and cur_toks + est > max_tokens_per_batch)
        if cur and (token_full or batch_full):
            batches.append(cur)
            cur, cur_toks = [(payload, prompt)], est
        else:
            cur.append((payload, prompt))
            cur_toks += est
    if cur:
        batches.append(cur)
    return batches


# =============================== Refine ===============================


# =============================== Worker ===============================
def _build_batches_global(
    all_items: list[tuple[dict, str]],
    use_dynamic: bool,
    max_tokens_per_batch: int,
    fixed_bs: int,
    max_batch_size: int = 0,
):
    """all_items: list[(payload_dict, prompt_str)] -> batches of same tuples"""
    if use_dynamic:
        return dynamic_batch_worker(all_items, max_tokens_per_batch, max_batch_size=max_batch_size)
    # fixed sized
    return [all_items[i : i + fixed_bs] for i in range(0, len(all_items), fixed_bs)]


def _normalize_generation_mode(raw: Any) -> str:
    value = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
    return str(value or "standard").strip().lower()


def _build_generation_configs(worker_settings) -> tuple[GenerationConfig, AdaptiveConfig]:
    top_k_raw = worker_settings.get("top_k", 50)
    top_p_raw = worker_settings.get("top_p", 0.95)
    temperature = _safe_float(worker_settings.get("temperature", 0.1), 0.1)
    generation_mode = _normalize_generation_mode(worker_settings.get("generation_mode", "standard"))
    presets_raw = worker_settings.get("coda_quality_presets")
    presets_copy = copy.deepcopy(presets_raw) if isinstance(presets_raw, dict) else None
    coda_profile = worker_settings.get("coda_quality_profile")
    coda_profile = str(coda_profile).strip().lower() if coda_profile else None
    dfs_suppress_raw = worker_settings.get("dfs_suppress_tokens")
    if isinstance(dfs_suppress_raw, (list, tuple, set)):
        dfs_suppress_tokens = tuple(int(tok) for tok in dfs_suppress_raw if tok is not None)
    elif dfs_suppress_raw is None:
        dfs_suppress_tokens = None
    else:
        token_val = _safe_int(dfs_suppress_raw, None)
        dfs_suppress_tokens = None if token_val is None else (int(token_val),)
    mc_dropout_cfg = worker_settings.get("mc_dropout") if isinstance(worker_settings, dict) else None
    lbr_cfg = worker_settings.get("lbr") if isinstance(worker_settings, dict) else None
    mc_dropout_enabled = bool(worker_settings.get("mc_dropout_enabled", False))
    mc_dropout_passes = _safe_int(worker_settings.get("mc_dropout_passes"), 0)
    mc_dropout_seed = _safe_int(worker_settings.get("mc_dropout_seed"), None)
    if isinstance(mc_dropout_cfg, dict):
        mc_dropout_enabled = bool(mc_dropout_cfg.get("enabled", mc_dropout_enabled))
        mc_dropout_passes = _safe_int(mc_dropout_cfg.get("passes"), mc_dropout_passes)
        mc_dropout_seed = _safe_int(mc_dropout_cfg.get("seed", mc_dropout_seed), mc_dropout_seed)

    generation = GenerationConfig(
        num_beams=_safe_int(worker_settings.get("num_beams", 1), 1),
        num_return_sequences=_safe_int(worker_settings.get("num_return_sequences", 1), 1),
        top_k=None if top_k_raw is None else _safe_int(top_k_raw, 0),
        top_p=None if top_p_raw is None else _safe_float(top_p_raw, 0.0),
        temperature=temperature,
        max_generation_length=_safe_int(worker_settings.get("max_generation_length", 600), 600),
        max_input_length=_safe_int(worker_settings.get("max_input_length", 2048), 2048),
        generation_use_cache=_safe_optional_bool(worker_settings.get("generation_use_cache")),
        use_mixed_precision=bool(worker_settings.get("use_mixed_precision_inference", False)),
        use_diverse_beam_search=bool(worker_settings.get("use_diverse_beam_search", False)),
        diverse_num_groups=_safe_int(worker_settings.get("diverse_num_groups", 2), 2),
        diverse_penalty=_safe_float(worker_settings.get("diverse_penalty", 0.5), 0.5),
        model_type=str(worker_settings.get("model_type", "seq2seq")),
        is_causal_lm=bool(worker_settings.get("is_causal_lm", False)),
        max_length=_safe_int(worker_settings.get("max_length", 4096), 4096),
        prompt_format=str(worker_settings.get("prompt_format") or "legacy").strip().lower(),
        generation_mode=generation_mode,
        nvarc_notebook_dfs_fallback_mode=_normalize_nvarc_notebook_dfs_fallback_mode(
            worker_settings.get("nvarc_notebook_dfs_fallback_mode", "standard")
        ),
        diffusion_steps=_safe_int(worker_settings.get("diffusion_steps"), None),
        diffusion_eps=_safe_float(worker_settings.get("diffusion_eps"), None),
        diffusion_alg=(str(worker_settings.get("diffusion_alg")).strip().lower() if worker_settings.get("diffusion_alg") else None),
        diffusion_alg_temp=_safe_float(worker_settings.get("diffusion_alg_temp"), None),
        coda_quality_profile=coda_profile,
        coda_quality_presets=presets_copy,
        dfs_min_prob=_safe_float(worker_settings.get("dfs_min_prob"), None),
        dfs_min_prob_greedy=_safe_float(worker_settings.get("dfs_min_prob_greedy"), None),
        dfs_max_expansions=_safe_int(worker_settings.get("dfs_max_expansions"), None),
        dfs_suppress_tokens=dfs_suppress_tokens,
        mc_dropout_enabled=mc_dropout_enabled,
        mc_dropout_passes=max(0, mc_dropout_passes or 0),
        mc_dropout_seed=mc_dropout_seed,
        force_single_char_decoding=bool(worker_settings.get("force_single_char_decoding", False)),
        single_char_allowed_chars=str(worker_settings.get("single_char_allowed_chars") or "0123456789 .\\n"),
        single_char_min_new_tokens=_safe_int(worker_settings.get("single_char_min_new_tokens"), 0),
        llada_block_length=_safe_int(worker_settings.get("llada_block_length"), None),
        llada_remasking=str(worker_settings.get("llada_remasking") or "low_confidence"),
        llada_cfg_scale=_safe_float(worker_settings.get("llada_cfg_scale"), 0.0) or 0.0,
        llada_mask_token_id=_safe_int(worker_settings.get("llada_mask_token_id"), None),
        llada_logits_eos_inf=bool(worker_settings.get("llada_logits_eos_inf", False)),
        llada_confidence_eos_eot_inf=bool(worker_settings.get("llada_confidence_eos_eot_inf", False)),
        lbr=copy.deepcopy(lbr_cfg) if isinstance(lbr_cfg, dict) else None,
    )

    if generation_mode not in {"dfs", "nvarc_notebook_dfs"}:
        generation.dfs_min_prob = None
        generation.dfs_min_prob_greedy = None
        generation.dfs_max_expansions = None
        generation.dfs_suppress_tokens = None

    if generation.generation_mode in {"diffusion", "llada_diffusion"}:
        presets = generation.coda_quality_presets or {}
        profile = generation.coda_quality_profile or worker_settings.get("coda_quality_profile")
        if generation.generation_mode == "diffusion" and profile and isinstance(presets, dict):
            preset_vals = presets.get(profile)
            if isinstance(preset_vals, dict):
                if preset_vals.get("diffusion_steps") is not None:
                    generation.diffusion_steps = _safe_int(preset_vals.get("diffusion_steps"), generation.diffusion_steps)
                if preset_vals.get("temperature") is not None:
                    generation.temperature = _safe_float(preset_vals.get("temperature"), generation.temperature)
                if preset_vals.get("top_p") is not None:
                    generation.top_p = _safe_float(preset_vals.get("top_p"), generation.top_p)
                if preset_vals.get("top_k") is not None:
                    generation.top_k = _safe_int(preset_vals.get("top_k"), generation.top_k or 0)
        if generation.diffusion_steps is None:
            generation.diffusion_steps = 128
        if generation.diffusion_eps is None:
            generation.diffusion_eps = 1e-3
        if generation.generation_mode == "diffusion" and not generation.diffusion_alg:
            generation.diffusion_alg = "origin"

    adaptive = AdaptiveConfig(
        min_batch_size=_safe_int(worker_settings.get("min_batch_size", 1), 1),
        max_oom_retries=_safe_int(worker_settings.get("max_oom_retries", 3), 3),
        oom_reduction_factor=_safe_float(worker_settings.get("oom_reduction_factor", 0.5), 0.5),
    )
    return generation, adaptive


def _generation_config_to_kwargs(cfg: GenerationConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "num_beams": int(cfg.num_beams),
        "num_return_sequences": 1,
        "early_stopping": False,
    }
    if cfg.generation_use_cache is not None:
        kwargs["use_cache"] = bool(cfg.generation_use_cache)
    do_sample = cfg.num_beams <= 1
    kwargs["do_sample"] = do_sample
    if do_sample:
        if cfg.temperature and cfg.temperature > 0:
            kwargs["temperature"] = float(cfg.temperature)
        if cfg.top_k and cfg.top_k > 0:
            kwargs["top_k"] = int(cfg.top_k)
        if cfg.top_p and 0.0 < cfg.top_p < 1.0:
            kwargs["top_p"] = float(cfg.top_p)
    else:
        kwargs["early_stopping"] = True
    return kwargs


def _merge_refined_texts(baseline: list[str], refined: list[str], *, dedupe: bool = True) -> list[str]:
    combined: list[str] = list(baseline) if baseline else []
    if refined:
        for text in refined:
            if dedupe and text in combined:
                continue
            combined.append(text)
    return combined


def _prepare_refine_inputs(
    refine_context: RefineContext,
    baseline_batch: list[list[str]],
    current_batch: list[list[str]],
) -> list[list[str]]:
    if not refine_context.enabled or not refine_context.always_use_original:
        return current_batch
    prepared: list[list[str]] = []
    for baseline_texts in baseline_batch:
        if baseline_texts:
            first = baseline_texts[0]
            prepared.append([first] * len(baseline_texts))
        else:
            prepared.append([])
    return prepared


def _build_refine_configs(
    worker_settings,
    base_generation: GenerationConfig,
) -> tuple[SpanCorruptionRefineSettings, GenerationConfig]:
    default_settings = SpanCorruptionRefineSettings()
    steps = max(1, _safe_int(worker_settings.get("refine_steps", default_settings.steps), default_settings.steps))
    min_mask = _to_pct(
        worker_settings.get(
            "refine_mask_frac_start",
            worker_settings.get("mask_frac_start", default_settings.min_mask_pct / 100.0),
        ),
        default_settings.min_mask_pct,
    )
    max_mask = _to_pct(
        worker_settings.get(
            "refine_mask_frac_end",
            worker_settings.get("mask_frac_end", default_settings.max_mask_pct / 100.0),
        ),
        default_settings.max_mask_pct,
    )
    schedule = str(worker_settings.get("refine_schedule", default_settings.schedule) or default_settings.schedule).strip().lower()
    mean_span = max(1, _safe_int(worker_settings.get("refine_mean_span_len", default_settings.mean_span_len), default_settings.mean_span_len))
    retry_factor = max(0.0, _safe_float(worker_settings.get("refine_retry_p_factor", default_settings.retry_p_factor), default_settings.retry_p_factor))
    retry_floor = max(1e-4, _safe_float(worker_settings.get("refine_retry_p_floor", default_settings.retry_p_floor), default_settings.retry_p_floor))
    batch_size = max(
        1,
        _safe_int(
            worker_settings.get("refine_batch_size", worker_settings.get("eval_batch_size", default_settings.batch_size)),
            default_settings.batch_size,
        ),
    )
    protect_header = _truthy(worker_settings.get("refine_protect_header", default_settings.protect_header))
    answer_only = _truthy(worker_settings.get("refine_answer_only", default_settings.answer_only))
    place_tag = _truthy(worker_settings.get("refine_place_tag_after_prefix", default_settings.place_tag_after_prefix))
    use_time_tag = _truthy(worker_settings.get("refine_use_time_tag", default_settings.use_time_tag))
    top_k_candidates = max(1, _safe_int(worker_settings.get("refine_top_k", default_settings.top_k), default_settings.top_k))
    max_gen_default = max(
        1,
        _safe_int(
            worker_settings.get("refine_max_gen_tokens_default", default_settings.max_gen_tokens_default),
            default_settings.max_gen_tokens_default,
        ),
    )
    max_input_length = _safe_int(
        worker_settings.get("refine_max_input_length", base_generation.max_input_length),
        base_generation.max_input_length,
    )
    debug_mode = _truthy(worker_settings.get("refine_debug", default_settings.debug))
    settings = SpanCorruptionRefineSettings(
        steps=steps,
        min_mask_pct=min_mask,
        max_mask_pct=max_mask,
        schedule=schedule or default_settings.schedule,
        mean_span_len=mean_span,
        protect_header=protect_header,
        answer_only=answer_only,
        place_tag_after_prefix=place_tag,
        use_time_tag=use_time_tag,
        retry_p_factor=retry_factor,
        retry_p_floor=retry_floor,
        max_gen_tokens_default=max_gen_default,
        batch_size=batch_size,
        debug=debug_mode,
        show_raw_generations=_truthy(worker_settings.get("refine_show_raw_generations", default_settings.show_raw_generations)),
        top_k=top_k_candidates,
        max_input_length=max_input_length,
    )

    top_k_sampling_raw = worker_settings.get("refine_top_k_sampling", base_generation.top_k)
    top_p_raw = worker_settings.get("refine_top_p", base_generation.top_p)

    refine_num_beams = _safe_int(worker_settings.get("refine_num_beams", base_generation.num_beams), base_generation.num_beams)
    refine_top_k = None if top_k_sampling_raw is None else _safe_int(top_k_sampling_raw, base_generation.top_k or 0)
    refine_top_p = None if top_p_raw is None else _safe_float(top_p_raw, base_generation.top_p or 0.0)
    refine_temperature = _safe_float(worker_settings.get("refine_temperature", base_generation.temperature), base_generation.temperature)
    refine_max_generation_length = _safe_int(
        worker_settings.get("refine_max_generation_length", base_generation.max_generation_length),
        base_generation.max_generation_length,
    )
    refine_use_mp = bool(worker_settings.get("refine_use_mixed_precision", base_generation.use_mixed_precision))
    refine_max_length = _safe_int(
        worker_settings.get("refine_max_length", base_generation.max_length),
        base_generation.max_length,
    )
    refine_generation_mode = str(
        worker_settings.get("refine_generation_mode", base_generation.generation_mode or "standard") or "standard"
    ).strip().lower()
    refine_diffusion_alg = worker_settings.get("refine_diffusion_alg", base_generation.diffusion_alg)

    refine_generation = replace(
        base_generation,
        num_beams=refine_num_beams,
        num_return_sequences=1,
        top_k=refine_top_k,
        top_p=refine_top_p,
        temperature=refine_temperature,
        max_generation_length=refine_max_generation_length,
        max_input_length=max_input_length,
        use_mixed_precision=refine_use_mp,
        max_length=refine_max_length,
        generation_mode=refine_generation_mode,
        diffusion_steps=_safe_int(worker_settings.get("refine_diffusion_steps", base_generation.diffusion_steps), base_generation.diffusion_steps),
        diffusion_eps=_safe_float(worker_settings.get("refine_diffusion_eps", base_generation.diffusion_eps), base_generation.diffusion_eps),
        diffusion_alg=(str(refine_diffusion_alg).strip().lower() if refine_diffusion_alg else refine_diffusion_alg),
        diffusion_alg_temp=_safe_float(worker_settings.get("refine_diffusion_alg_temp", base_generation.diffusion_alg_temp), base_generation.diffusion_alg_temp),
        coda_quality_profile=worker_settings.get("refine_coda_quality_profile", base_generation.coda_quality_profile),
        coda_quality_presets=worker_settings.get("refine_coda_quality_presets", base_generation.coda_quality_presets),
    )
    return settings, refine_generation


def _configure_cuda_device(rank: int) -> None:
    if str(os.environ.get("ARC_FORCE_CPU_INFERENCE", "")).strip().lower() in ("1", "true", "yes", "on"):
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.set_device(rank % max(1, torch.cuda.device_count()))
    except Exception as exc:
        logger.warning("[Rank %s] set_device failed: %s", rank, exc)


def _resolve_attention_impl(model_path_for_worker: str | None):
    if not model_path_for_worker:
        return None
    with suppress(Exception):
        model_settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path_for_worker, {})
        general_settings = model_settings.get("general") or {}
        return general_settings.get("attn_implementation")
    return None


def _update_worker_model_flags(model, worker_settings: dict[str, Any]) -> None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    is_encoder_decoder = bool(getattr(cfg, "is_encoder_decoder", False))
    worker_settings["model_type"] = "seq2seq" if is_encoder_decoder else "causal_lm"
    worker_settings["is_causal_lm"] = not is_encoder_decoder
    coda_flag = bool(worker_settings.get("coda_enabled"))
    dream_flag = bool(worker_settings.get("dream_enabled"))
    model_type_name = str(getattr(cfg, "model_type", "") or "").lower()
    if not coda_flag:
        coda_flag = model_type_name == "coda"
    if not dream_flag:
        dream_flag = model_type_name in {"dream", "llada", "illada"}
    worker_settings["is_coda_model"] = coda_flag
    worker_settings["is_dream_model"] = dream_flag
    diffusion_mode = str(worker_settings.get("generation_mode", "")).lower()
    diffusion_active = coda_flag or dream_flag or diffusion_mode in {"diffusion", "llada_diffusion"}
    if diffusion_active and worker_settings.get("generation_mode") is None:
        worker_settings["generation_mode"] = "diffusion"
    if diffusion_active:
        worker_settings["is_causal_lm"] = True


def _extract_infer_data(data_subsets_for_spawn, rank: int) -> dict:
    infer_data = data_subsets_for_spawn.get(rank, {}) or {}
    return infer_data if isinstance(infer_data, dict) else {}


def _extract_expected_output(task: dict, prompt_style: str = "legacy") -> tuple[str | None, list[list[int]] | None]:
    """
    Extract the reference output (if available) from a task.
    Returns a tuple of (textual_representation, grid).
    """
    try:
        test_examples = task.get("test", [])
        if not isinstance(test_examples, list):
            return None, None
        for example in test_examples:
            if not isinstance(example, dict) or "output" not in example:
                continue
            target = example["output"]
            if is_grid(target):
                if prompt_style == "arc_diffusion":
                    rows = [row for row in grid_to_string(target).split(" ") if row]
                    text_repr = "\n".join(rows) if rows else None
                elif prompt_style == "nvarc_chat":
                    rows = grid_to_nvarc_string(target)
                    text_repr = f"{rows}<|im_end|>" if rows else None
                elif prompt_style == "digits_holdout":
                    text_repr = grid_to_nvarc_string(target)
                else:
                    text_repr = f"{output_prefix(target)}{grid_to_string(target)}"
                return text_repr, target
            if isinstance(target, str):
                cleaned = target.strip()
                return (cleaned or None), None
            if isinstance(target, list):
                flattened = " ".join(str(item) for item in target if item is not None)
                cleaned = flattened.strip()
                return (cleaned or None), None
        return None, None
    except Exception:
        return None, None


def _collect_inference_payloads(
    infer_data: dict,
    worker_settings: dict[str, Any],
    rank: int,
    tokenizer=None,
) -> tuple[list[dict[str, Any]], list[str]]:
    registry: list[dict[str, Any]] = []
    prompts_global: list[str] = []
    general_prefix = str(worker_settings.get("prompt_general_prefix") or "")
    refine_prefix = str(worker_settings.get("prompt_refine_prefix") or general_prefix)
    prompt_style = str(worker_settings.get("prompt_format") or "legacy").lower()
    nvarc_rerank_enabled = bool(worker_settings.get("nvarc_notebook_rerank_enabled", False))
    nvarc_rerank_candidates = _safe_int(worker_settings.get("nvarc_notebook_rerank_candidates", 2), 2)
    nvarc_selection_algorithm = str(worker_settings.get("nvarc_notebook_selection_algorithm") or "score_kgmon")
    nvarc_rerank_score_mode = _normalize_nvarc_rerank_score_mode(
        worker_settings.get("nvarc_notebook_rerank_score_mode")
    )
    symbolic_filters_enabled, symbolic_fallback_enabled, symbolic_filter_rules = _symbolic_filter_config(worker_settings)
    generation_mode = _normalize_generation_mode(worker_settings.get("generation_mode", "standard"))
    max_input_length = _safe_int(worker_settings.get("max_input_length", 2048), 2048)

    def _prompt_token_count(prompt: str) -> int | None:
        if tokenizer is None:
            return None
        try:
            encoded = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_input_length,
            )
            input_ids = encoded.get("input_ids") if hasattr(encoded, "get") else encoded["input_ids"]
            if hasattr(input_ids, "tolist"):
                input_ids = input_ids.tolist()
            if input_ids and isinstance(input_ids[0], list):
                input_ids = input_ids[0]
            return max(1, len(input_ids))
        except Exception:
            return None

    enable_nvarc_rerank_payload = (
        nvarc_rerank_enabled
        and generation_mode in {"standard", "nvarc_notebook_dfs"}
        and prompt_style in {"nvarc_chat", "legacy", ""}
    )
    items = infer_data.items()
    iterator = tqdm.tqdm(items, desc="Rank 0 Collect", unit="task") if rank == 0 else items
    for task_key, task_data in iterator:
        base_key = task_data.get("__original_task_key__", task_key)
        shard_idx = task_data.get("__shard_index__")
        display_key = (
            f"{base_key}#shard{shard_idx}" if shard_idx is not None and base_key != task_key else task_key
        )
        aug_tasks, decs = task_data.get("tasks", []), task_data.get("decs", [])
        if prompt_style == "nvarc_chat":
            mixed_tasks, mixed_decs = list(aug_tasks), list(decs)
        else:
            mixed_tasks, mixed_decs = mix_augms(
                aug_tasks,
                decs,
                worker_settings.get("expand_factor", 0.0),
                worker_settings.get("prune_factor", 0.0),
            )
        if not mixed_tasks:
            continue
        for index, task in enumerate(mixed_tasks):
            prompt_raw = makeprompt(task, style=prompt_style)
            prompt_prefixed = ensure_general_prompt_prefix(prompt_raw, general_prefix, refine_prefix).rstrip()
            prompt = (
                prompt_prefixed
                if prompt_style_uses_compact_suffix(prompt_style)
                else f"{prompt_prefixed} "
            )
            if not prompt or "[prompt_error]" in prompt:
                continue
            expected_text, expected_grid = _extract_expected_output(task, prompt_style=prompt_style)
            test_examples = task.get("test", []) if isinstance(task, dict) else []
            query_input = (
                test_examples[-1].get("input")
                if test_examples and isinstance(test_examples[-1], dict)
                else None
            )
            nvarc_max_new_tokens = None
            if enable_nvarc_rerank_payload and prompt_style == "nvarc_chat":
                nvarc_max_new_tokens = _estimate_nvarc_notebook_output_token_cap(task)
            prompt_token_count = _prompt_token_count(prompt)
            registry.append(
                {
                    "base_key": base_key,
                    "out_index": index,
                    "decoder": mixed_decs[index],
                    "prompt": prompt,
                    "prompt_token_count": prompt_token_count,
                    "display": display_key,
                    "expected_text": expected_text,
                    "expected_grid": expected_grid,
                    "query_input": query_input,
                    "base_task": task_data.get("base_task"),
                    "nvarc_notebook_rerank_enabled": bool(
                        enable_nvarc_rerank_payload,
                    ),
                    "nvarc_notebook_rerank_candidates": nvarc_rerank_candidates,
                    "nvarc_notebook_selection_algorithm": nvarc_selection_algorithm,
                    "nvarc_notebook_rerank_score_mode": nvarc_rerank_score_mode,
                    "nvarc_notebook_max_new_tokens": nvarc_max_new_tokens,
                    "symbolic_filters_enabled": symbolic_filters_enabled,
                    "symbolic_filters_fallback_enabled": symbolic_fallback_enabled,
                    "symbolic_filter_rules": symbolic_filter_rules,
                }
            )
            prompts_global.append(prompt)
    return registry, prompts_global


def _build_preview_controller(worker_settings: dict[str, Any], rank: int) -> PreviewController:
    interval = _safe_int(worker_settings.get("preview_interval_batches", 0), 0)
    enabled_all_ranks = _truthy(worker_settings.get("preview_all_ranks", False))
    enabled = interval > 0 and (rank == 0 or enabled_all_ranks)
    max_samples = max(1, _safe_int(worker_settings.get("preview_max_samples", 1), 1))
    return PreviewController(enabled=enabled, interval=interval, max_samples=max_samples, rank=rank)


def _build_refine_context(
    worker_settings: dict[str, Any],
    base_generation: GenerationConfig,
) -> RefineContext:
    if not worker_settings.get("use_refine_predict"):
        return RefineContext(enabled=False)
    settings, refine_generation = _build_refine_configs(worker_settings, base_generation)
    replace_original = _truthy(worker_settings.get("refine_replace_original", True))
    always_use_original = _truthy(worker_settings.get("refine_always_use_original", False))
    return RefineContext(
        enabled=True,
        settings=settings,
        generation=refine_generation,
        worker_settings=worker_settings,
        replace_original=replace_original,
        always_use_original=always_use_original,
    )


def _build_trm_context(
    worker_settings: dict[str, Any],
    base_generation: GenerationConfig,
    *,
    model,
    model_path: str,
    device: torch.device,
    rank: int,
) -> TrmContext:
    """Build TRM inference context from worker settings and load weights."""
    refine_mode = str(worker_settings.get("refine_mode", "none")).lower()
    trm_cfg = worker_settings.get("trm", {}) if isinstance(worker_settings, dict) else {}
    trm_enabled_cfg = bool(trm_cfg.get("enabled", False)) if isinstance(trm_cfg, dict) else False
    if refine_mode not in ("latent", "both"):
        if trm_enabled_cfg:
            raise ValueError(
                f"TRM enabled but refine_mode={refine_mode!r}. Set refine_mode to 'latent'/'both' or disable TRM."
            )
        return TrmContext(enabled=False)
    if trm_enabled_cfg and not isinstance(trm_cfg, dict):
        raise ValueError("TRM settings must be a dict when TRM is enabled.")
    trm_settings = build_trm_settings_from_config({"inference": {"trm": trm_cfg}}, section="inference")
    if not trm_settings.enabled:
        return TrmContext(enabled=False)

    hidden_size = getattr(getattr(model, "config", None), "d_model", None) or getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden_size is None:
        raise ValueError("TRM enabled but could not infer model hidden size; check model config.")

    # Check if we should use the new decoder module
    use_decoder_module = getattr(trm_settings, "use_decoder_module", False)

    if use_decoder_module:
        # Try to load the new TRM decoder module
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        if vocab_size is None:
            raise ValueError("TRM decoder enabled but could not infer vocab_size; check model config.")
        decoder_state_path = os.path.join(model_path, "trm_decoder_state.pt")
        if not os.path.exists(decoder_state_path):
            logger.warning(
                "TRM decoder requested but `%s` not found. Skipping TRM for this run.",
                decoder_state_path,
            )
            if rank == 0:
                print(
                    f"[Rank 0] TRM decoder requested but `{decoder_state_path}` not found; skipping TRM.",
                    flush=True,
                )
            return TrmContext(enabled=False)

        trm_decoder_loaded = load_trm_decoder(
            model_path,
            device=device,
            hidden_size=int(hidden_size),
            vocab_size=int(vocab_size),
        )
        if trm_decoder_loaded is None:
            raise RuntimeError(f"TRM decoder enabled but failed to load `{decoder_state_path}`.")
        if rank == 0:
            print(f"[Rank 0] Loaded TRM decoder weights from {model_path}/trm_decoder_state.pt", flush=True)

        # Apply inference-time overrides
        trm_decoder_loaded.settings.enabled = True
        trm_decoder_loaded.settings.n_latent = int(trm_settings.n_latent)
        trm_decoder_loaded.settings.max_steps = int(trm_settings.max_steps)
        trm_decoder_loaded.settings.use_halt = bool(trm_settings.use_halt)
        trm_decoder_loaded.settings.halt_threshold = float(trm_settings.halt_threshold)
        trm_decoder_loaded.settings.trm_only_inference = bool(trm_settings.trm_only_inference)
        trm_decoder_loaded.settings.seed_from_decoder = bool(trm_settings.seed_from_decoder)
        trm_decoder_loaded.settings.seed_from_decoder_blend = float(trm_settings.seed_from_decoder_blend)

        return TrmContext(
            enabled=True,
            trm_decoder=trm_decoder_loaded,
            settings=trm_decoder_loaded.settings,
            generation=base_generation,
            worker_settings=worker_settings,
        )

    # Use original attention-based TRM module
    trm_state_path = os.path.join(model_path, "trm_state.pt")
    if not os.path.exists(trm_state_path):
        logger.warning(
            "TRM requested but `%s` not found. Skipping TRM for this run.",
            trm_state_path,
        )
        if rank == 0:
            print(f"[Rank 0] TRM requested but `{trm_state_path}` not found; skipping TRM.", flush=True)
        return TrmContext(enabled=False)
    trm_loaded = load_trm(model_path, device=device, hidden_size=int(hidden_size))
    if trm_loaded is None:
        raise RuntimeError(f"TRM enabled but failed to load `{trm_state_path}`.")
    if rank == 0:
        print(f"[Rank 0] Loaded TRM weights from {model_path}/trm_state.pt", flush=True)

    # Allow inference-time overrides for runtime knobs (architecture comes from saved weights).
    trm_loaded.settings.enabled = True
    trm_loaded.settings.n_latent = int(trm_settings.n_latent)
    trm_loaded.settings.max_steps = int(trm_settings.max_steps)
    trm_loaded.settings.use_halt = bool(trm_settings.use_halt)
    trm_loaded.settings.halt_threshold = float(trm_settings.halt_threshold)
    trm_loaded.settings.trm_only_inference = bool(trm_settings.trm_only_inference)
    trm_loaded.settings.seed_from_decoder = bool(trm_settings.seed_from_decoder)
    trm_loaded.settings.seed_from_decoder_blend = float(trm_settings.seed_from_decoder_blend)

    return TrmContext(
        enabled=True,
        trm=trm_loaded,
        settings=trm_loaded.settings,
        generation=base_generation,
        worker_settings=worker_settings,
    )


def _format_eta_seconds(total_seconds: float) -> str:
    seconds = max(0, int(round(float(total_seconds))))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def _attach_grid_feature_predictions(
    payloads: list[dict[str, Any]],
    prompts: list[str],
    *,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    worker_settings: dict[str, Any],
) -> None:
    """Predict prompt-conditioned features once per generation batch."""
    if not isinstance(getattr(model, "grid_feature_head", None), GridFeatureHead):
        return
    try:
        feature_cfg = worker_settings.get("grid_features")
        max_input_length = _safe_int(worker_settings.get("max_input_length", 2048), 2048)
        encoded = tokenizer(
            prompts,
            max_length=max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        predicted = predict_grid_features(model, input_ids, attention_mask)
        values = predicted.values
        for row_idx, payload in enumerate(payloads):
            row: dict[str, Any] = {}
            for key, value in values.items():
                array = np.asarray(value)
                if array.ndim > 0 and array.shape[0] == len(payloads):
                    value = array[row_idx]
                if isinstance(value, np.ndarray):
                    row[key] = value.tolist()
                elif isinstance(value, np.generic):
                    row[key] = value.item()
                else:
                    row[key] = value
            payload["grid_feature_prediction"] = row
            if isinstance(feature_cfg, dict):
                payload["grid_feature_dimension_mass"] = float(feature_cfg.get("dimension_mass", 0.995) or 0.995)
    except Exception as exc:
        logger.warning("Grid-feature prediction skipped for batch: %s", exc)


def _rerank_with_grid_features(
    texts: list[str],
    *,
    query_input: Any,
    prediction: Any,
    worker_settings: dict[str, Any],
) -> list[str]:
    if not texts or query_input is None or prediction is None:
        return texts
    feature_cfg = worker_settings.get("grid_features")
    if not isinstance(feature_cfg, dict) or not bool(feature_cfg.get("rerank_enabled", False)):
        return texts
    parsed: list[dict[str, Any]] = []
    unparseable: list[tuple[int, str]] = []
    for index, text in enumerate(texts):
        grid = output_to_grid(text)
        if grid is None:
            unparseable.append((index, text))
            continue
        parsed.append({"grid": grid, "text": text, "generation_index": index})
    if not parsed:
        return texts
    ranked = rank_grid_candidates(
        query_input,
        parsed,
        prediction,
        dimension_mass=float(feature_cfg.get("dimension_mass", 0.995) or 0.995),
        hard_dimensions=bool(feature_cfg.get("hard_dimensions", True)),
    )
    ranked_texts = [str(item["text"]) for item in ranked]
    # Keep parse failures at the tail so malformed generator output remains a
    # fallback when every candidate is malformed.
    ranked_texts.extend(text for _index, text in sorted(unparseable))
    return ranked_texts


def _rerank_with_legacy_output_metadata(
    texts: list[str],
    *,
    worker_settings: dict[str, Any],
) -> list[str]:
    """Apply the optional legacy prefix/body consistency policy."""

    metadata_cfg = worker_settings.get("legacy_output_metadata")
    if not isinstance(metadata_cfg, dict) or not bool(metadata_cfg.get("rerank_enabled", False)):
        return texts
    weights = metadata_cfg.get("weights")
    if not isinstance(weights, dict):
        weights = None
    return rank_texts_by_legacy_metadata(
        list(texts),
        weights=weights,
        hard_filter=bool(metadata_cfg.get("hard_filter", False)),
    )


def _execute_inference_batches(
    batches: list[list[tuple[dict[str, Any], str]]],
    model,
    tokenizer,
    device,
    generation_cfg: GenerationConfig,
    adaptive_cfg: AdaptiveConfig,
    refine_context: RefineContext,
    preview_controller: PreviewController,
    worker_settings: dict[str, Any],
    rank: int,
    trm_context: TrmContext | None = None,
    batch_callback=None,
) -> dict[tuple[str, int], list[str]]:
    texts_map: dict[tuple[str, int], list[str]] = {}
    refine_mode = str(worker_settings.get("refine_mode", "none")).lower()
    use_tqdm = bool(rank == 0 and getattr(sys.stderr, "isatty", lambda: False)())
    total_batches = len(batches)
    total_prompts = sum(len(batch) for batch in batches)
    completed_prompts = 0
    inference_start_time = time.time()
    iterator = enumerate(batches, start=1)
    if use_tqdm:
        iterator = tqdm.tqdm(iterator, total=total_batches, desc="Global batches", unit="batch")
    for batch_idx, batch in iterator:
        payloads = [payload for (payload, _) in batch]
        prompts = [prompt for (_, prompt) in batch]
        batch_prompt_count = len(prompts)
        batch_start_time = time.time()
        if rank == 0 and not use_tqdm:
            print(
                f"[Rank 0] Inference batch {batch_idx}/{total_batches} starting "
                f"(batch_prompts={batch_prompt_count}, completed={completed_prompts}/{total_prompts})",
                flush=True,
            )
        _attach_grid_feature_predictions(
            payloads,
            prompts,
            model=model,
            tokenizer=tokenizer,
            device=device,
            worker_settings=worker_settings,
        )
        legacy_metadata_cfg = worker_settings.get("legacy_output_metadata")
        legacy_metadata_enabled = bool(
            isinstance(legacy_metadata_cfg, dict) and legacy_metadata_cfg.get("enabled", False)
        )
        capture_token_confidence = bool(
            legacy_metadata_enabled
            and isinstance(legacy_metadata_cfg, dict)
            and legacy_metadata_cfg.get("capture_token_confidence", False)
        )
        for payload in payloads:
            payload["legacy_output_metadata_enabled"] = legacy_metadata_enabled
            payload["legacy_output_capture_token_confidence"] = capture_token_confidence
        trm_only = bool(
            trm_context is not None
            and trm_context.enabled
            and getattr(getattr(trm_context, "settings", None), "trm_only_inference", False)
            and refine_mode in ("latent", "both")
        )
        if trm_only:
            texts_batch = [[] for _ in prompts]
        else:
            texts_batch = multipredict_adaptive(
                model,
                tokenizer,
                device,
                prompts,
                generation=generation_cfg,
                adaptive=adaptive_cfg,
                payloads_for_batch=payloads,
            )
        baseline_batch = [row[:] for row in texts_batch]
        trm_raw_batch = None
        trm_token_ids_batch = None

        # Stage 1: TRM inference (if refine_mode is "latent" or "both")
        if refine_mode in ("latent", "both") and trm_context is not None and trm_context.enabled:
            if rank == 0:
                trm_settings = getattr(trm_context, "settings", None)
                step_desc = ""
                if trm_settings is not None:
                    step_desc = f", max_steps={getattr(trm_settings, 'max_steps', None)}, n_latent={getattr(trm_settings, 'n_latent', None)}"
                print(
                    f"[Rank {rank}] TRM running for batch {batch_idx}/{len(batches)} "
                    f"(prompts={len(prompts)}){step_desc}...",
                    flush=True,
                )
                t0 = time.time()
            texts_batch, _trm_debug_info, trm_raw_batch, trm_token_ids_batch = trm_context.apply(
                model,
                tokenizer,
                device,
                prompts,
                texts_batch,
                adaptive_cfg,
            )
            if trm_raw_batch is None:
                trm_raw_batch = ["" for _ in prompts]
            if trm_token_ids_batch is None:
                trm_token_ids_batch = [[] for _ in prompts]
            if rank == 0:
                elapsed_s = time.time() - t0
                # Log TRM usage statistics
                if _trm_debug_info:
                    replaced = _trm_debug_info.get("replaced_first", 0)
                    skipped = _trm_debug_info.get("skipped_unparseable", 0)
                    total = _trm_debug_info.get("total", 0)
                    sample = _trm_debug_info.get("sample_trm_output", "")
                    sample_ids = _trm_debug_info.get("sample_trm_token_ids")
                    print(
                        f"[Rank {rank}] TRM done in {elapsed_s:.2f}s - "
                        f"replaced={replaced}/{total}, skipped_unparseable={skipped}",
                        flush=True,
                    )
                    if sample and batch_idx == 1:  # Only log sample for first batch
                        print(f"[Rank {rank}] TRM sample output: {sample!r}", flush=True)
                    if batch_idx == 1 and sample_ids is not None:
                        print(f"[Rank {rank}] TRM sample token ids: {sample_ids}", flush=True)
                else:
                    print(f"[Rank {rank}] TRM done in {elapsed_s:.2f}s", flush=True)

        # Stage 2: Span corruption refinement (if refine_mode is "span" or "both")
        refine_inputs = _prepare_refine_inputs(refine_context, baseline_batch, texts_batch)
        if refine_mode in ("span", "both"):
            refined_batch, debug_prompts = refine_context.apply(
                model,
                tokenizer,
                device,
                prompts,
                refine_inputs,
                adaptive_cfg,
            )
        else:
            refined_batch, debug_prompts = texts_batch, None
        if refine_context.enabled:
            if not refine_context.replace_original:
                merged_batch: list[list[str]] = []
                for idx, refined_texts in enumerate(refined_batch):
                    baseline_texts = baseline_batch[idx] if idx < len(baseline_batch) else []
                    merged_batch.append(_merge_refined_texts(baseline_texts, refined_texts))
                texts_batch = merged_batch
            else:
                texts_batch = refined_batch
        else:
            texts_batch = refined_batch
        preview_controller.process_batch(
            payloads,
            texts_batch,
            worker_settings,
            baseline_batch,
            debug_prompts,
            trm_raw_batch,
            trm_token_ids_batch,
        )
        for idx, payload in enumerate(payloads):
            key = (payload["base_key"], payload["out_index"])
            texts_map[key] = texts_batch[idx] if idx < len(texts_batch) else [""]
        if batch_callback is not None:
            batch_callback(payloads, texts_batch)
        completed_prompts += batch_prompt_count
        if rank == 0:
            elapsed_s = max(0.0, time.time() - inference_start_time)
            batch_elapsed_s = max(0.0, time.time() - batch_start_time)
            prompts_remaining = max(0, total_prompts - completed_prompts)
            eta_s = 0.0
            if completed_prompts > 0 and prompts_remaining > 0:
                eta_s = elapsed_s * (prompts_remaining / completed_prompts)
            status_line = (
                f"[Rank 0] Inference progress: batch {batch_idx}/{total_batches}, "
                f"prompts {completed_prompts}/{total_prompts}, "
                f"batch_time={batch_elapsed_s:.1f}s, elapsed={_format_eta_seconds(elapsed_s)}, "
                f"eta={_format_eta_seconds(eta_s)}"
            )
            if use_tqdm:
                tqdm.tqdm.write(status_line)
            else:
                print(status_line, flush=True)
    return texts_map


def _assemble_predictions(
    registry: list[dict[str, Any]],
    texts_map: dict[tuple[str, int], list[str]],
    worker_settings: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    symbolic_filters_enabled = False
    symbolic_fallback_enabled = False
    symbolic_filter_rules = None
    if isinstance(worker_settings, dict):
        symbolic_filters_enabled, symbolic_fallback_enabled, symbolic_filter_rules = _symbolic_filter_config(worker_settings)

    worker_predictions_map: dict[str, list[dict[str, Any]]] = {}
    for entry in registry:
        base_key = entry["base_key"]
        out_index = entry["out_index"]
        texts = texts_map.get((base_key, out_index), [""])
        original_texts = list(texts)
        original_confidence = entry.get("legacy_output_token_confidence")
        if not isinstance(original_confidence, list):
            original_confidence = []
        texts = _rerank_with_grid_features(
            list(texts),
            query_input=entry.get("query_input"),
            prediction=entry.get("grid_feature_prediction"),
            worker_settings=worker_settings or {},
        )
        texts = _rerank_with_legacy_output_metadata(
            list(texts),
            worker_settings=worker_settings or {},
        )
        if symbolic_filters_enabled and not symbolic_fallback_enabled:
            filtered_texts: list[str] = []
            decoder = entry.get("decoder") or {}
            base_task = entry.get("base_task")
            for text in texts:
                parsed_grid = output_to_grid(text)
                if parsed_grid is None:
                    continue
                try:
                    decoded_grid = apply_decoder_description(parsed_grid, decoder)
                except Exception:
                    continue
                if is_grid(decoded_grid) and passes_symbolic_filters(
                    base_task,
                    decoded_grid,
                    rules=symbolic_filter_rules,
                ):
                    filtered_texts.append(text)
            texts = filtered_texts
        ordered_confidence: list[dict[str, Any] | None] = []
        unused_indices = list(range(len(original_texts)))
        for text in texts:
            match_index = next(
                (index for index in unused_indices if original_texts[index] == text),
                None,
            )
            if match_index is None:
                ordered_confidence.append(None)
                continue
            unused_indices.remove(match_index)
            record = original_confidence[match_index] if match_index < len(original_confidence) else None
            ordered_confidence.append(copy.deepcopy(record) if isinstance(record, dict) else None)
        worker_predictions_map.setdefault(base_key, []).append(
            {
                "prompt": entry["prompt"],
                "texts": texts,
                "decoder": entry["decoder"],
                "query_input": entry.get("query_input"),
                "grid_feature_prediction": entry.get("grid_feature_prediction"),
                "legacy_output_token_confidence": ordered_confidence,
                "legacy_output_metadata_enabled": bool(
                    isinstance((worker_settings or {}).get("legacy_output_metadata"), dict)
                    and (worker_settings or {}).get("legacy_output_metadata", {}).get("enabled", False)
                ),
            }
        )
    return worker_predictions_map


def _append_batch_predictions(
    worker_predictions_map: dict[str, list[dict[str, Any]]],
    payloads: list[dict[str, Any]],
    texts_batch: list[list[str]],
) -> None:
    for idx, payload in enumerate(payloads):
        base_key = payload["base_key"]
        texts = texts_batch[idx] if idx < len(texts_batch) else [""]
        worker_predictions_map.setdefault(base_key, []).append(
            {
                "prompt": payload["prompt"],
                "texts": texts,
                "decoder": payload["decoder"],
                "query_input": payload.get("query_input"),
                "grid_feature_prediction": payload.get("grid_feature_prediction"),
            }
        )


def _build_worker_failure_payload(exc: Exception, rank: int) -> dict[str, Any]:
    return {
        "__worker_failure__": True,
        "__error_message__": str(exc),
        "__error_type__": type(exc).__name__,
        "__rank__": rank,
        "__gpu_count__": (torch.cuda.device_count() if torch.cuda.is_available() else 0),
    }


def _publish_worker_predictions(
    return_dict_mp,
    rank: int,
    worker_predictions_map: dict[str, list[dict[str, Any]]],
    *,
    completed: bool = False,
    failure: Exception | None = None,
) -> None:
    payload: dict[str, Any] = {
        "__predictions__": dict(worker_predictions_map),
        "__worker_complete__": bool(completed),
    }
    if failure is not None:
        payload.update(_build_worker_failure_payload(failure, rank))
    return_dict_mp[rank] = payload


def predict_with_loaded_model(
    rank,
    model,
    tokenizer,
    device,
    infer_data,
    model_path_for_worker,
    worker_settings,
    return_dict_mp,
):
    worker_predictions_map: dict[str, list[dict[str, Any]]] = {}
    try:
        _update_worker_model_flags(model, worker_settings)
        grid_feature_cfg = worker_settings.get("grid_features")
        if isinstance(grid_feature_cfg, dict) and (
            bool(grid_feature_cfg.get("enabled", False))
            or bool(grid_feature_cfg.get("rerank_enabled", False))
        ):
            try:
                feature_head_config_path = os.path.join(
                    str(model_path_for_worker),
                    "grid_feature_head_config.json",
                )
                head_dim = 256
                if os.path.isfile(feature_head_config_path):
                    with open(feature_head_config_path, "r", encoding="utf-8") as handle:
                        head_dim = int(json.load(handle).get("head_dim", head_dim))
                feature_head = attach_grid_feature_head(
                    model,
                    head_dim=head_dim,
                    dropout=0.0,
                    checkpoint_path=str(model_path_for_worker),
                )
                loaded = load_grid_feature_head(str(model_path_for_worker), model)
                feature_head.eval()
                if rank == 0:
                    print(
                        f"[GridFeatures] Inference head {'loaded' if loaded else 'not found'} "
                        f"(head_dim={feature_head.head_dim}, rerank={bool(grid_feature_cfg.get('rerank_enabled', False))}).",
                        flush=True,
                    )
                if not loaded:
                    delattr(getattr(model, "module", model), "grid_feature_head")
            except Exception as exc:
                logger.warning("Grid-feature inference head unavailable: %s", exc)
        if not infer_data:
            logger.info(f"[Rank {rank}] No tasks assigned.")
            return_dict_mp[rank] = {}
            return

        if worker_settings.get("giotto_enabled") or worker_settings.get("giotti_enabled"):
            logger.info(f"[Rank {rank}] Giotto inference enabled for {len(infer_data)} task(s).")
            try:
                batch_results = run_giotto_batch_inference(
                    model,
                    tokenizer,
                    device,
                    {str(key): payload for key, payload in infer_data.items() if isinstance(payload, dict)},
                    worker_settings,
                )
            except Exception:
                logger.exception("[Rank %s] Batched Giotto inference failed; falling back to per-task mode.", rank)
                batch_results = {}
                for base_key, payload in infer_data.items():
                    result = run_giotto_task_inference(
                        model,
                        tokenizer,
                        device,
                        base_key,
                        payload if isinstance(payload, dict) else {},
                        worker_settings,
                    )
                    batch_results[str(base_key)] = result
            for base_key, result in batch_results.items():
                worker_predictions_map.setdefault(base_key, []).append(result)
                _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map)
            logger.info(f"[Rank {rank}] Giotto inference complete for {len(worker_predictions_map)} task keys.")
            _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map, completed=True)
            return

        generation_cfg, adaptive_cfg = _build_generation_configs(worker_settings)
        if generation_cfg.generation_mode == "lbr":
            lbr_settings = LBRSettings.from_config(generation_cfg.lbr or {}, enabled_default=True)
            loaded_router = load_lbr_router(model, str(model_path_for_worker), lbr_settings, device=device)
            if rank == 0:
                has_router = isinstance(getattr(model, "lbr_router", None), LBRRouter)
                source = "trained sidecar" if loaded_router is not None else ("attached router" if has_router else "probability fallback")
                print(
                    f"[Rank 0] LBR generation enabled L={lbr_settings.depth} K={lbr_settings.width} "
                    f"policy={lbr_settings.router_policy} source={source}",
                    flush=True,
                )
        refine_context = _build_refine_context(worker_settings, generation_cfg)
        trm_context = _build_trm_context(
            worker_settings,
            generation_cfg,
            model=model,
            model_path=str(model_path_for_worker),
            device=device,
            rank=rank,
        )
        preview_controller = _build_preview_controller(worker_settings, rank)

        if rank == 0:
            refine_mode = str(worker_settings.get("refine_mode", "none")).lower()
            if refine_mode in ("latent", "both"):
                trm_cfg = worker_settings.get("trm", {})
                enabled_flag = isinstance(trm_cfg, dict) and bool(trm_cfg.get("enabled", False))
                if not enabled_flag:
                    print(
                        "[Rank 0] TRM requested via refine_mode but `trm.enabled` is false/missing; skipping TRM.",
                        flush=True,
                    )
                elif trm_context.enabled:
                    print("[Rank 0] TRM enabled.", flush=True)
                else:
                    print("[Rank 0] TRM requested but weights are unavailable; skipping TRM.", flush=True)

        eval_bs = int(worker_settings.get("eval_batch_size", 16))
        use_dynamic = bool(worker_settings.get("use_dynamic_batching", False))
        max_tok_batch = int(worker_settings.get("max_tokens_per_batch", 8192))
        dynamic_max_batch_size = max(0, _safe_int(worker_settings.get("dynamic_max_batch_size"), 0))

        registry, prompts_global = _collect_inference_payloads(infer_data, worker_settings, rank, tokenizer=tokenizer)
        if not prompts_global:
            logger.warning(f"[Rank {rank}] No valid prompts.")
            return_dict_mp[rank] = {}
            return

        def _publish_batch(payloads: list[dict[str, Any]], texts_batch: list[list[str]]) -> None:
            _append_batch_predictions(worker_predictions_map, payloads, texts_batch)
            _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map)

        all_items = list(zip(registry, prompts_global, strict=False))
        batches = _build_batches_global(
            all_items,
            use_dynamic,
            max_tok_batch,
            eval_bs,
            max_batch_size=dynamic_max_batch_size,
        )
        if rank == 0:
            if use_dynamic:
                prompt_tokens = [
                    _safe_int(payload.get("prompt_token_count"), 0)
                    for payload in registry
                    if isinstance(payload, dict)
                ]
                token_min = min(prompt_tokens) if prompt_tokens else 0
                token_max = max(prompt_tokens) if prompt_tokens else 0
                token_avg = (sum(prompt_tokens) / len(prompt_tokens)) if prompt_tokens else 0.0
                print(
                    "[Rank 0] Inference batching: "
                    f"dynamic=true max_tokens_per_batch={max_tok_batch} "
                    f"dynamic_max_batch_size={dynamic_max_batch_size or 'none'} "
                    f"prompt_tokens_min/avg/max={token_min}/{token_avg:.1f}/{token_max} "
                    f"batches={len(batches)} prompts={len(all_items)}",
                    flush=True,
                )
            else:
                print(
                    f"[Rank 0] Inference batching: dynamic=false eval_batch_size={eval_bs} "
                    f"batches={len(batches)} prompts={len(all_items)}",
                    flush=True,
                )

        refine_context.emit_banner(rank)
        if trm_context.enabled:
            trm_context.emit_banner(rank)
        texts_map = _execute_inference_batches(
            batches,
            model,
            tokenizer,
            device,
            generation_cfg,
            adaptive_cfg,
            refine_context,
            preview_controller,
            worker_settings,
            rank,
            trm_context=trm_context,
            batch_callback=_publish_batch,
        )

        if (
            _normalize_generation_mode(worker_settings.get("generation_mode", "standard"))
            in {"standard", "nvarc_notebook_dfs"}
            and bool(worker_settings.get("nvarc_notebook_rerank_enabled", False))
        ):
            worker_predictions_map = _assemble_predictions_nvarc_notebook(registry, texts_map, worker_settings)
        else:
            worker_predictions_map = _assemble_predictions(registry, texts_map, worker_settings)
        logger.info(f"[Rank {rank}] Inference complete for {len(worker_predictions_map)} task keys.")
        _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map, completed=True)

    except Exception as exc:
        logger.error(f"[Rank {rank}] CRITICAL: {exc}", exc_info=True)
        _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map, failure=exc)
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()


def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    setup_timeout(int(worker_settings.get("timeout", 3600)))
    worker_predictions_map: dict[str, list[dict[str, Any]]] = {}
    try:
        _configure_cuda_device(rank)
        attn_impl = _resolve_attention_impl(model_path_for_worker)

        model, tokenizer, device = get_model(
            model_path_for_worker,
            rank,
            worker_settings.get("use_torch_compile", False),
            worker_settings.get("model_type", "seq2seq"),
            worker_settings.get("is_causal_lm", False),
            worker_settings.get("tokenizer_dropout_enabled", False),
            worker_settings.get("tokenizer_dropout_rate", 0.1),
            attn_impl,
            worker_settings.get("general_settings_override"),
        )

        infer_data = _extract_infer_data(data_subsets_for_spawn, rank)
        return predict_with_loaded_model(
            rank,
            model,
            tokenizer,
            device,
            infer_data,
            model_path_for_worker,
            worker_settings,
            return_dict_mp,
        )

    except Exception as exc:
        logger.error(f"[Rank {rank}] CRITICAL: {exc}", exc_info=True)
        _publish_worker_predictions(return_dict_mp, rank, worker_predictions_map, failure=exc)
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()
