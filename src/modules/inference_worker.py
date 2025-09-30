#!/usr/bin/env python3
"""
Refactored static inference worker:
- Fewer lines & simpler flow
- Global batching across tasks/augs (fixes single-batch-by-id slow path)
- Preserves public API (function names, call signatures, returns)

Public functions preserved:
  is_gpu_oom_error, calculate_reduced_batch_size_gpu, wait_and_clear_gpu_memory,
  multipredict_causal_lm, multipredict, multipredict_adaptive,
  refine_predict_iterative_batch, dynamic_batch_worker, get_model, predict_worker
"""

from contextlib import suppress
import glob
import hashlib
import logging
import os
import re
import shutil
import signal
import sys
import textwrap
import time
from typing import Any
import warnings


warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*assign=True.*", category=UserWarning)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch  # noqa: E402
from torch.cuda import empty_cache  # noqa: E402
import tqdm  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402
from transformers.modeling_flax_pytorch_utils import (  # noqa: E402
    load_flax_checkpoint_in_pytorch_model,
    load_flax_weights_in_pytorch_model,
)


try:
    from .hf_compat import apply_t5gemma_config_patch
except Exception:  # pragma: no cover - script mode fallback
    from hf_compat import apply_t5gemma_config_patch  # type: ignore

apply_t5gemma_config_patch("inference_worker")

try:
    from . import config
    from .grid_refine_uncertainty import refine_grid_uncertainty_guided
    from .grid_utils import grid_to_string, makeprompt, output_prefix, output_to_grid
    from .refine_utils import build_refine_prompt
    from .transformations import mix_augms
except Exception:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import config
    from grid_refine_uncertainty import refine_grid_uncertainty_guided
    from grid_utils import grid_to_string, makeprompt, output_prefix, output_to_grid
    from refine_utils import build_refine_prompt
    from transformations import mix_augms

try:
    from .terminal_vis import draw_grid_terminal  # type: ignore
except Exception:  # pragma: no cover - optional import
    try:
        from terminal_vis import draw_grid_terminal  # type: ignore
    except Exception:
        draw_grid_terminal = None

logger = logging.getLogger(__name__)

# Track models that have encountered mixed-precision failures so we can auto-disable
# MP for the remainder of the worker lifetime.
_MP_DISABLED_MODELS: set[int] = set()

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


def timeout_handler(*_):
    print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Inference timeout, exiting.")
    sys.exit(1)


def setup_timeout(seconds: int):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(seconds))


def _maybe_autocast(enabled: bool):
    from contextlib import nullcontext

    if enabled and torch.cuda.is_available():
        dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _truthy(v) -> bool:
    return v if isinstance(v, bool) else (str(v).strip().lower() in ("1", "true", "yes", "on"))


def _sanitize_model_cache_name(model_id: str) -> str:
    c = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (model_id or "").strip())
    return c if c else f"model_{hashlib.sha256((model_id or 'unknown').encode()).hexdigest()[:10]}"


def _ensure_flax_weights(src: str, cache_dir: str, *, rank: int | None = None, trust_remote_code=True) -> str:
    marker = os.path.join(cache_dir, "flax_model.msgpack")
    if os.path.exists(marker):
        if rank is not None:
            print(f"[Rank {rank}] Reusing Flax weights at {cache_dir}", flush=True)
        return cache_dir
    tmp = os.path.join(cache_dir, f".tmp_flax_{os.getpid()}_{int(time.time())}")
    os.makedirs(tmp, exist_ok=True)
    try:
        from transformers import FlaxAutoModelForSeq2SeqLM

        print(f"{'[Rank ' + str(rank) + '] ' if rank is not None else ''}Converting PT→Flax at {cache_dir}", flush=True)
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code)
        fm = FlaxAutoModelForSeq2SeqLM.from_pretrained(src, from_pt=True, trust_remote_code=trust_remote_code)
        fm.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        shutil.copytree(tmp, cache_dir, dirs_exist_ok=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not os.path.exists(marker):
        raise RuntimeError("Flax conversion failed")
    return cache_dir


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


def _indent_lines(text: str, prefix: str = "    ") -> str:
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def _emit_preview_sample(label: str, prompt: str, raw_text: str, worker_settings: dict[str, Any]) -> None:
    snippet_width = _safe_int(worker_settings.get("preview_snippet_chars", 160), 160)
    prompt_width = _safe_int(worker_settings.get("preview_prompt_chars", 160), 160)
    include_prompt = _truthy(worker_settings.get("preview_include_prompt_snippet", False))
    show_grid = _truthy(worker_settings.get("preview_show_terminal_grid", False))

    sanitized = (raw_text or "").replace("\n", " ").strip()
    summary = textwrap.shorten(sanitized, width=snippet_width, placeholder="…") if sanitized else "<empty>"
    print(f"  • {label}: {summary}")

    if include_prompt:
        prompt_s = " ".join((prompt or "").split())
        prompt_preview = textwrap.shorten(prompt_s, width=prompt_width, placeholder="…") if prompt_s else ""
        if prompt_preview:
            print(f"    Prompt: {prompt_preview}")

    if show_grid and draw_grid_terminal and raw_text:
        grid = output_to_grid(raw_text)
        if grid is not None:
            rendered = draw_grid_terminal(grid, title=f"Prediction grid ({label})")
            print(_indent_lines(rendered))
        else:
            print("    [Preview] Parsed grid unavailable (output_to_grid failed).")
    elif show_grid and not draw_grid_terminal:
        print("    [Preview] Terminal visualization unavailable in this environment.")


def get_model(
    model_path,
    rank,
    use_torch_compile=False,
    model_type="seq2seq",
    is_causal_lm=False,
    tokenizer_dropout_enabled=False,
    tokenizer_dropout_rate=0.1,
    attn_implementation=None,
):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ms = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
    gs = ms.get("general", {}) or {}

    # Optional: force-from-flax
    load_path = model_path
    if gs.get("force_from_flax"):
        has_flax = os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "flax_model.msgpack"))
        if not has_flax and gs.get("force_from_flax_convert_from_pt", True):
            cache_dir = os.path.abspath(
                gs.get("force_from_flax_cache_dir")
                or os.path.join(".cache", "flax", _sanitize_model_cache_name(model_path))
            )
            os.makedirs(cache_dir, exist_ok=True)
            load_path = _ensure_flax_weights(model_path, cache_dir, rank=rank)
        else:
            load_path = model_path

    sp = (
        {"enable_sampling": True, "alpha": float(tokenizer_dropout_rate)}
        if (tokenizer_dropout_enabled and tokenizer_dropout_rate > 0)
        else {}
    )
    tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=True, **sp)

    model_kwargs = {"trust_remote_code": True}
    if os.path.isdir(load_path):
        direct_weight_files = ("pytorch_model.bin", "model.safetensors", "pytorch_model.safetensors", "model.bin")
        has_direct_weight = any(os.path.exists(os.path.join(load_path, f)) for f in direct_weight_files)
        has_sharded_safetensors = bool(glob.glob(os.path.join(load_path, "model-*.safetensors"))) or os.path.exists(
            os.path.join(load_path, "model.safetensors.index.json")
        )
        has_sharded_pt = bool(glob.glob(os.path.join(load_path, "pytorch_model-*.bin"))) or os.path.exists(
            os.path.join(load_path, "pytorch_model.bin.index.json")
        )
    else:
        has_direct_weight = has_sharded_safetensors = has_sharded_pt = False
    if load_path != model_path or (
        os.path.isdir(load_path) and not (has_direct_weight or has_sharded_safetensors or has_sharded_pt)
    ):
        model_kwargs["from_flax"] = True
        model_kwargs.setdefault("low_cpu_mem_usage", False)

    hf_cfg = None
    with suppress(Exception):
        hf_cfg = AutoConfig.from_pretrained(load_path, trust_remote_code=True)
        model_kwargs.setdefault("config", hf_cfg)
        is_causal_lm = not bool(getattr(hf_cfg, "is_encoder_decoder", False))

    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    def _manual_from_flax(load_fn, build_fn, cfg):
        os.environ.setdefault("ACCELERATE_DISABLE_DEVICE_MAP", "1")

        model = build_fn(cfg)

        flax_checkpoint = None
        if os.path.isdir(load_path):
            candidate = os.path.join(load_path, "flax_model.msgpack")
            if os.path.exists(candidate):
                flax_checkpoint = candidate
        if flax_checkpoint is None:
            try:
                from transformers.utils.hub import cached_file

                flax_checkpoint = cached_file(load_path, "flax_model.msgpack")
            except Exception:
                flax_checkpoint = None

        if flax_checkpoint and os.path.exists(flax_checkpoint):
            load_flax_checkpoint_in_pytorch_model(model, flax_checkpoint)
        else:
            fm = load_fn(load_path)
            try:
                flax_params = getattr(fm, "params", None)
                if flax_params is None:
                    raise RuntimeError("Flax model params unavailable for manual conversion")
                payload = (
                    flax_params
                    if (hasattr(flax_params, "keys") and "params" in flax_params)
                    else {"params": flax_params}
                )
                load_flax_weights_in_pytorch_model(model, payload)
            finally:
                del fm

        if hasattr(model, "tie_weights"):
            with suppress(Exception):
                model.tie_weights()
        return model

    # Load model
    if is_causal_lm:
        try:
            model = AutoModelForCausalLM.from_pretrained(load_path, **model_kwargs)
        except Exception:
            if hf_cfg is None:
                raise
            model = _manual_from_flax(
                lambda p: __import__("transformers").FlaxAutoModelForCausalLM.from_pretrained(p),
                lambda cfg: AutoModelForCausalLM.from_config(cfg),
                hf_cfg,
            )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    else:
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(load_path, **model_kwargs)
        except Exception as auto_err:
            cfg_cls = hf_cfg.__class__.__name__ if hf_cfg is not None else None
            if cfg_cls == "T5GemmaConfig":
                from transformers import T5GemmaForConditionalGeneration

                model = T5GemmaForConditionalGeneration.from_pretrained(load_path, **model_kwargs)
            else:
                try:
                    if hf_cfg is None:
                        raise auto_err
                    model = _manual_from_flax(
                        lambda p: __import__("transformers").FlaxAutoModelForSeq2SeqLM.from_pretrained(p),
                        lambda cfg: AutoModelForSeq2SeqLM.from_config(cfg),
                        hf_cfg,
                    )
                except Exception as manual_err:
                    raise auto_err from manual_err

    # Place model
    if model_kwargs.get("device_map") is None:
        try:
            model.to(device)
        except NotImplementedError as e:
            if "meta tensor" in str(e):
                model = model.to_empty(device=device)
            else:
                raise
    model.eval()
    if hasattr(model, "tie_weights"):
        with suppress(Exception):
            model.tie_weights()

    cfg = getattr(model, "config", None)
    _coerce_generation_config(cfg)

    if use_torch_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            logger.warning(f"torch.compile skipped: {e}")
    return model, tokenizer, device


# =============================== Generation ===============================
def multipredict_causal_lm(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    num_beams=1,
    num_return_sequences=1,
    top_k=None,
    top_p=None,
    temperature=1.0,
    max_generation_length=600,
    max_length=4096,
    use_mixed_precision=False,
):
    if not prompts_for_batch:
        return []
    try:
        max_in = max(1, (max_length - max_generation_length)) if max_generation_length < max_length else max_length // 2
        tok = tokenizer(prompts_for_batch, return_tensors="pt", padding=True, truncation=True, max_length=max_in)
        input_ids, attn = tok.input_ids.to(device), tok.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenize fail (causal): {e}")
        return [[""] * num_return_sequences for _ in prompts_for_batch]

    gen = {
        "max_new_tokens": max_generation_length,
        "pad_token_id": tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": int(num_return_sequences),
    }
    if num_beams and num_beams > 1:
        gen.update(num_beams=int(num_beams), do_sample=False, early_stopping=True)
    else:
        gen["do_sample"] = True
        if temperature and temperature > 0:
            gen["temperature"] = float(temperature)
        if top_k and top_k > 0:
            gen["top_k"] = int(top_k)
        if top_p and 0.0 < top_p < 1.0:
            gen["top_p"] = float(top_p)

    with torch.no_grad(), _maybe_autocast(use_mixed_precision):
        seqs = model.generate(input_ids, attention_mask=attn, **gen)
    ilen = input_ids.shape[1]
    gen_only = [s[ilen:] for s in seqs]
    dec = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
    nrs = int(num_return_sequences)
    B = len(prompts_for_batch)
    return [dec[i * nrs : (i + 1) * nrs] for i in range(B)]


def multipredict(
    model,
    tokenizer,
    device,
    prompts_for_batch,
    num_beams=1,
    num_return_sequences=1,
    top_k=None,
    top_p=None,
    temperature=1.0,
    max_generation_length=600,
    max_input_length=2048,
    use_mixed_precision=False,
    use_diverse_beam_search=False,
    diverse_num_groups=2,
    diverse_penalty=0.5,
    model_type="seq2seq",
    is_causal_lm=False,
    max_length=4096,
):
    if not prompts_for_batch:
        return []
    if is_causal_lm or model_type == "causal_lm":
        return multipredict_causal_lm(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            num_beams,
            num_return_sequences,
            top_k,
            top_p,
            temperature,
            max_generation_length,
            max_length,
            use_mixed_precision,
        )
    try:
        tok = tokenizer(
            prompts_for_batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_length
        )
        input_ids, attn = tok.input_ids.to(device), tok.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenize fail (seq2seq): {e}")
        nrs = min(num_return_sequences, num_beams)
        return [[""] * nrs for _ in prompts_for_batch]

    nrs = min(int(num_return_sequences), int(num_beams))
    do_sample = (num_beams == 1) and (
        (top_k and top_k > 0) or (top_p and 0 < top_p < 1) or (temperature and temperature > 0)
    )
    gen = {
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_length": max_generation_length,
        "num_beams": int(max(1, num_beams)),
        "num_return_sequences": int(nrs),
        "do_sample": bool(do_sample),
    }
    if do_sample:
        if temperature and temperature > 0:
            gen["temperature"] = float(temperature)
        if top_k and top_k > 0:
            gen["top_k"] = int(top_k)
        if top_p and 0.0 < top_p < 1.0:
            gen["top_p"] = float(top_p)
    if use_diverse_beam_search and num_beams > 1:
        gen.update(
            num_beam_groups=int(diverse_num_groups),
            diversity_penalty=float(diverse_penalty),
            do_sample=False,
            early_stopping=True,
        )
    elif gen["num_beams"] > 1:
        gen["early_stopping"] = True

    with torch.no_grad(), _maybe_autocast(use_mixed_precision):
        seqs = model.generate(input_ids, attention_mask=attn, **gen)
        if hasattr(seqs, "sequences"):
            seqs = seqs.sequences
    dec = tokenizer.batch_decode(seqs, skip_special_tokens=True)
    return [dec[i * nrs : (i + 1) * nrs] for i in range(len(prompts_for_batch))]


def multipredict_adaptive(model, tokenizer, device, prompts_for_batch, **kw):
    """Retry with shrinking batch size on OOM; preserves signature via **kw."""
    if not prompts_for_batch:
        return []
    cur_bs = len(prompts_for_batch)
    min_bs = int(kw.get("min_batch_size", 1))
    nrs = min(int(kw.get("num_return_sequences", 1)), int(kw.get("num_beams", 1)))
    model_id = id(model)

    # Strip adaptive-only kwargs before delegating to the plain multipredict helper.
    forward_keys = {
        "num_beams",
        "num_return_sequences",
        "top_k",
        "top_p",
        "temperature",
        "max_generation_length",
        "max_input_length",
        "use_mixed_precision",
        "use_diverse_beam_search",
        "diverse_num_groups",
        "diverse_penalty",
        "model_type",
        "is_causal_lm",
        "max_length",
    }
    mp_kwargs = {k: kw[k] for k in forward_keys if k in kw}

    # Automatically disable mixed precision if we have marked this model as unstable.
    if mp_kwargs.get("use_mixed_precision") and model_id in _MP_DISABLED_MODELS:
        kw["use_mixed_precision"] = False
        mp_kwargs["use_mixed_precision"] = False

    mp_fallback_used = False

    if cur_bs <= min_bs:
        return multipredict(model, tokenizer, device, prompts_for_batch, **mp_kwargs)
    out, i, retries, total = [], 0, 0, len(prompts_for_batch)
    max_retries = int(kw.get("max_oom_retries", 3))
    while i < total:
        size = min(cur_bs, total - i)
        sl = slice(i, i + size)
        sub = prompts_for_batch[sl]
        try:
            res = multipredict(model, tokenizer, device, sub, **mp_kwargs)
            out.extend(res)
            i += size
            retries = 0
        except Exception as e:
            if is_gpu_oom_error(e):
                if cur_bs <= min_bs:
                    out.extend([["GPU_OOM_ERROR"] * nrs for _ in range(size)])
                    i += size
                    retries = 0
                else:
                    cur_bs = calculate_reduced_batch_size_gpu(cur_bs, kw.get("oom_reduction_factor", 0.5), min_bs)
                    retries += 1
                    if retries <= max_retries:
                        wait_and_clear_gpu_memory(retries - 1)
                    else:
                        out.extend([["MAX_RETRIES_EXCEEDED"] * nrs for _ in range(size)])
                        i += size
                        retries = 0
            else:
                if kw.get("use_mixed_precision") and not mp_fallback_used:
                    mp_fallback_used = True
                    _MP_DISABLED_MODELS.add(model_id)
                    kw["use_mixed_precision"] = False
                    mp_kwargs["use_mixed_precision"] = False
                    logger.warning(
                        "Mixed-precision generation failed for model %s; retrying without MP. Error: %s",
                        getattr(model, "name_or_path", model.__class__.__name__),
                        e,
                        exc_info=True,
                    )
                    retries = 0
                    continue
                retries += 1
                if retries <= max_retries:
                    logger.warning(
                        "Generation retry %d/%d for model %s after error: %s",
                        retries,
                        max_retries,
                        getattr(model, "name_or_path", model.__class__.__name__),
                        e,
                    )
                    wait_and_clear_gpu_memory(retries - 1)
                else:
                    logger.error(
                        "Generation failed after %d retries for model %s: %s",
                        retries,
                        getattr(model, "name_or_path", model.__class__.__name__),
                        e,
                        exc_info=True,
                    )
                    out.extend([["ERROR_GENERATING"] * nrs for _ in range(size)])
                    i += size
                    retries = 0
    return out


# =============================== Batching ===============================
def dynamic_batch_worker(items_with_prompts, max_tokens_per_batch: int):
    """Greedy pack by rough token estimate (space-split) while preserving order."""
    batches, cur, cur_toks = [], [], 0
    for payload, prompt in items_with_prompts:
        est = len(prompt.split())
        if cur and cur_toks + est > max_tokens_per_batch:
            batches.append(cur)
            cur, cur_toks = [(payload, prompt)], est
        else:
            cur.append((payload, prompt))
            cur_toks += est
    if cur:
        batches.append(cur)
    return batches


# =============================== Refine ===============================
def refine_predict_iterative_batch(
    model,
    tokenizer,
    device,
    base_prompts,
    drafts,
    steps=2,
    *,
    num_beams=1,
    temperature=0.0,
    top_k=None,
    top_p=None,
    max_generation_length=600,
    max_input_length=2048,
    use_mixed_precision=False,
    model_type="seq2seq",
    is_causal_lm=False,
    max_length=4096,
    stop_if_stable_for=2,
):
    """Iterative refine; accepts drafts as flat list or list-of-lists; returns same layout."""
    if not base_prompts or not drafts:
        return drafts
    # normalize drafts layout
    grouped = drafts if (drafts and isinstance(drafts[0], (list, tuple))) else [[d] for d in drafts]
    B = len(grouped)
    prev = [row[:] for row in grouped]
    cur = [row[:] for row in grouped]
    stable = [[1] * len(row) for row in grouped]
    active = [[True] * len(row) for row in grouped]

    total_steps = max(1, int(steps))
    min_steps = 1 if total_steps <= 1 else min(2, total_steps)
    for s in range(total_steps):
        any_active = False
        max_cols = max(len(row) for row in cur)
        for c in range(max_cols):
            batch_prompts, back = [], []
            for i in range(B):
                if c >= len(cur[i]) or not active[i][c]:
                    continue
                any_active = True
                batch_prompts.append(build_refine_prompt(base_prompts[i], cur[i][c]))
                back.append((i, c))
            if not batch_prompts:
                continue
            outs = multipredict_adaptive(
                model,
                tokenizer,
                device,
                batch_prompts,
                num_beams=num_beams,
                num_return_sequences=1,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                max_generation_length=max_generation_length,
                max_input_length=max_input_length,
                use_mixed_precision=use_mixed_precision,
                use_diverse_beam_search=False,
                diverse_num_groups=2,
                diverse_penalty=0.0,
                oom_reduction_factor=0.5,
                min_batch_size=1,
                max_oom_retries=3,
                model_type=model_type,
                is_causal_lm=is_causal_lm,
                max_length=max_length,
            )
            for k, (i, c) in enumerate(back):
                new_txt = outs[k][0] if (k < len(outs) and outs[k] and outs[k][0]) else cur[i][c]
                if new_txt == prev[i][c]:
                    stable[i][c] += 1
                else:
                    stable[i][c] = 1
                prev[i][c] = new_txt
                cur[i][c] = new_txt
                if (s + 1) >= min_steps and stop_if_stable_for and stable[i][c] >= stop_if_stable_for:
                    active[i][c] = False
        if not any_active:
            break
    return [rows[0] if rows else "" for rows in cur] if not isinstance(drafts[0], (list, tuple)) else cur


def _normalize_uncertainty_windows(value) -> tuple[int, ...]:
    if value is None:
        return (5, 4, 3, 2, 1)
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for v in value:
            try:
                iv = int(v)
            except (TypeError, ValueError):
                continue
            if iv > 0:
                out.append(iv)
        return tuple(out) if out else (5, 4, 3, 2, 1)
    try:
        iv = int(value)
        return (iv,) if iv > 0 else (5, 4, 3, 2, 1)
    except (TypeError, ValueError):
        return (5, 4, 3, 2, 1)


def _refine_single_candidate_uncertainty(
    model,
    tokenizer,
    base_prompt: str,
    prev_text: str,
    *,
    params=None,
    percentile: float,
    windows: tuple[int, ...],
    max_mask_frac: float,
    max_segments: int | None,
    agg: str,
    trimmed: int,
    max_new_tokens: int,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
):
    if not prev_text or not isinstance(prev_text, str):
        return prev_text
    grid = output_to_grid(prev_text)
    if grid is None:
        return prev_text
    grid_str = grid_to_string(grid)
    if not grid_str:
        return prev_text
    try:
        final_grid_str, info = refine_grid_uncertainty_guided(
            model,
            tokenizer,
            base_prompt,
            grid_str,
            params=params,
            percentile=percentile,
            windows=windows,
            max_mask_frac=max_mask_frac,
            max_segments=max_segments,
            agg=agg,
            trimmed=trimmed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        final_grid = info.get("grid") if isinstance(info, dict) else None
        if final_grid is None:
            final_grid = grid
        prefix = output_prefix(final_grid)
        refined_text = f"{prefix}{final_grid_str}."
        return refined_text if refined_text.strip() else prev_text
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.debug("Uncertainty-guided refine failed; using original output. Error: %s", exc)
        return prev_text


def _apply_uncertainty_refine_batch(model, tokenizer, prompts, texts_batch, worker_settings):
    cfg = worker_settings.get("refine_uncertainty") or {}
    if not cfg:
        return texts_batch

    stats = cfg.setdefault("_stats", {"processed": 0, "changed": 0, "fallback": 0})

    percentile = float(cfg.get("percentile", 10.0))
    percentile = max(0.0, min(percentile, 100.0))
    windows = _normalize_uncertainty_windows(cfg.get("windows"))
    max_mask_frac = float(cfg.get("max_mask_frac", cfg.get("train_mask_frac", 0.18)))
    max_mask_frac = max(1e-3, min(max_mask_frac, 0.9))
    max_segments = cfg.get("max_segments")
    try:
        max_segments = int(max_segments) if max_segments is not None else None
    except (TypeError, ValueError):
        max_segments = None
    agg = str(cfg.get("agg", "mean"))
    trimmed = int(cfg.get("trimmed", cfg.get("train_trimmed", 1) or 0))
    max_new_tokens = int(cfg.get("max_new_tokens", worker_settings.get("max_generation_length", 256)))
    temperature = cfg.get("temperature", worker_settings.get("temperature"))
    try:
        temperature = float(temperature) if temperature is not None else None
    except (TypeError, ValueError):
        temperature = None

    top_p = cfg.get("top_p", worker_settings.get("top_p"))
    try:
        top_p = float(top_p) if top_p is not None else None
    except (TypeError, ValueError):
        top_p = None

    top_k = cfg.get("top_k", worker_settings.get("top_k"))
    try:
        top_k = int(top_k) if top_k is not None else None
    except (TypeError, ValueError):
        top_k = None
    params = cfg.get("params")
    candidates_per_prompt = cfg.get("candidates_per_prompt", cfg.get("max_candidates", 1))
    try:
        candidates_per_prompt = int(candidates_per_prompt)
    except (TypeError, ValueError):
        candidates_per_prompt = 1
    if candidates_per_prompt <= 0:
        candidates_per_prompt = 1

    refined_batches = []
    fallback_temperature = worker_settings.get("temperature", 0.0)
    try:
        fallback_temperature = float(fallback_temperature)
    except (TypeError, ValueError):
        fallback_temperature = 0.0

    for prompt, outputs in zip(prompts, texts_batch, strict=False):
        if not outputs:
            refined_batches.append(outputs)
            continue

        refined_candidates = []
        for idx, candidate in enumerate(outputs):
            if idx >= candidates_per_prompt:
                refined_candidates.extend(outputs[idx:])
                break
            refined_val = _refine_single_candidate_uncertainty(
                model,
                tokenizer,
                prompt,
                candidate,
                params=params,
                percentile=percentile,
                windows=windows,
                max_mask_frac=max_mask_frac,
                max_segments=max_segments,
                agg=agg,
                trimmed=trimmed,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature is not None else fallback_temperature,
                top_p=top_p,
                top_k=top_k,
            )
            stats["processed"] += 1
            if refined_val != candidate:
                stats["changed"] += 1
            else:
                stats["fallback"] += 1
            refined_candidates.append(refined_val)
        else:
            # Completed all outputs without break
            pass

        if refined_candidates:
            refined_batches.append(refined_candidates)
        else:
            refined_batches.append(outputs)

    return refined_batches


# =============================== Worker ===============================
def _build_batches_global(
    all_items: list[tuple[dict, str]], use_dynamic: bool, max_tokens_per_batch: int, fixed_bs: int
):
    """all_items: list[(payload_dict, prompt_str)] -> batches of same tuples"""
    if use_dynamic:
        return dynamic_batch_worker(all_items, max_tokens_per_batch)
    # fixed sized
    return [all_items[i : i + fixed_bs] for i in range(0, len(all_items), fixed_bs)]


def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    setup_timeout(int(worker_settings.get("timeout", 3600)))
    try:
        # CUDA device selection
        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(rank % max(1, torch.cuda.device_count()))
            except Exception as e:
                logger.warning(f"[Rank {rank}] set_device failed: {e}")

        # Attention impl (optional, from config)
        attn_impl = None
        with suppress(Exception):
            ms = getattr(config, "MODEL_SETTINGS", {}).get(model_path_for_worker, {})
            attn_impl = (ms.get("general") or {}).get("attn_implementation")

        model, tokenizer, device = get_model(
            model_path_for_worker,
            rank,
            worker_settings.get("use_torch_compile", False),
            worker_settings.get("model_type", "seq2seq"),
            worker_settings.get("is_causal_lm", False),
            worker_settings.get("tokenizer_dropout_enabled", False),
            worker_settings.get("tokenizer_dropout_rate", 0.1),
            attn_impl,
        )
        cfg = getattr(model, "config", None)
        if cfg is not None:
            worker_settings["model_type"] = (
                "seq2seq" if bool(getattr(cfg, "is_encoder_decoder", False)) else "causal_lm"
            )
            worker_settings["is_causal_lm"] = not bool(getattr(cfg, "is_encoder_decoder", False))

        # ---------------- Collect & flatten all prompts globally ----------------
        infer_data = data_subsets_for_spawn.get(rank, {}) or {}
        if not infer_data:
            logger.info(f"[Rank {rank}] No tasks assigned.")
            return_dict_mp[rank] = {}
            return

        # generation defaults
        gen_args = dict(
            num_beams=worker_settings.get("num_beams", 1),
            num_return_sequences=worker_settings.get("num_return_sequences", 1),
            top_k=worker_settings.get("top_k", 50),
            top_p=worker_settings.get("top_p", 0.95),
            temperature=worker_settings.get("temperature", 0.1),
            max_generation_length=worker_settings.get("max_generation_length", 600),
            max_input_length=worker_settings.get("max_input_length", 2048),
            use_mixed_precision=worker_settings.get("use_mixed_precision_inference", False),
            use_diverse_beam_search=worker_settings.get("use_diverse_beam_search", False),
            diverse_num_groups=worker_settings.get("diverse_num_groups", 2),
            diverse_penalty=worker_settings.get("diverse_penalty", 0.5),
            oom_reduction_factor=worker_settings.get("oom_reduction_factor", 0.5),
            min_batch_size=worker_settings.get("min_batch_size", 1),
            max_oom_retries=worker_settings.get("max_oom_retries", 3),
            model_type=worker_settings.get("model_type", "seq2seq"),
            is_causal_lm=worker_settings.get("is_causal_lm", False),
            max_length=worker_settings.get("max_length", 4096),
        )

        use_refine = bool(worker_settings.get("use_refine_predict", False))
        refine_params = dict(
            steps=int(worker_settings.get("refine_steps", 2)),
            num_beams=int(worker_settings.get("refine_num_beams", 1)),
            temperature=float(worker_settings.get("refine_temperature", 0.0)),
            top_k=worker_settings.get("refine_top_k", None),
            top_p=worker_settings.get("refine_top_p", None),
            max_generation_length=int(
                worker_settings.get("refine_max_generation_length", worker_settings.get("max_generation_length", 600))
            ),
            max_input_length=int(
                worker_settings.get("refine_max_input_length", worker_settings.get("max_input_length", 2048))
            ),
            use_mixed_precision=bool(
                worker_settings.get(
                    "refine_use_mixed_precision", worker_settings.get("use_mixed_precision_inference", False)
                )
            ),
            model_type=gen_args["model_type"],
            is_causal_lm=gen_args["is_causal_lm"],
            max_length=gen_args["max_length"],
            stop_if_stable_for=int(worker_settings.get("refine_stop_if_stable_for", 0)),
        )

        eval_bs = int(worker_settings.get("eval_batch_size", 16))
        use_dynamic = bool(worker_settings.get("use_dynamic_batching", False))
        max_tok_batch = int(worker_settings.get("max_tokens_per_batch", 8192))

        # Payload registry for mapping outputs back
        # payload = dict(base_key, out_index, decoder, prompt, task_display_key)
        registry: list[dict[str, Any]] = []
        prompts_global: list[str] = []

        for task_key, task_data in (
            tqdm.tqdm(infer_data.items(), desc="Rank 0 Collect", unit="task") if rank == 0 else infer_data.items()
        ):
            base_key = task_data.get("__original_task_key__", task_key)
            shard_idx = task_data.get("__shard_index__")
            display_key = f"{base_key}#shard{shard_idx}" if shard_idx is not None and base_key != task_key else task_key
            aug_tasks, decs = task_data.get("tasks", []), task_data.get("decs", [])
            mixed_tasks, mixed_decs = mix_augms(
                aug_tasks, decs, worker_settings.get("expand_factor", 0.0), worker_settings.get("prune_factor", 0.0)
            )
            if not mixed_tasks:
                continue
            for i, task in enumerate(mixed_tasks):
                p = makeprompt(task).rstrip() + " "
                if not p or "[prompt_error]" in p:
                    continue
                registry.append(
                    {
                        "base_key": base_key,
                        "out_index": i,
                        "decoder": mixed_decs[i],
                        "prompt": p,
                        "display": display_key,
                    }
                )
                prompts_global.append(p)

        if not prompts_global:
            logger.warning(f"[Rank {rank}] No valid prompts.")
            return_dict_mp[rank] = {}
            return

        # ---------------- Global batching ----------------
        all_items = list(zip(registry, prompts_global, strict=False))  # [(payload, prompt)]
        batches = _build_batches_global(all_items, use_dynamic, max_tok_batch, eval_bs)
        batch_iter = tqdm.tqdm(batches, desc="Global batches", unit="batch") if rank == 0 else batches

        # Output accumulation per base_key in original format
        worker_predictions_map: dict[str, list[dict[str, Any]]] = {}
        # We'll temporarily store per (base_key, out_index) texts
        texts_map: dict[tuple[str, int], list[str]] = {}

        preview_interval = _safe_int(worker_settings.get("preview_interval_batches", 0), 0)
        preview_enabled = preview_interval > 0 and (
            rank == 0 or _truthy(worker_settings.get("preview_all_ranks", False))
        )
        preview_max_samples = max(1, _safe_int(worker_settings.get("preview_max_samples", 1), 1))
        preview_stats = {"batches": 0, "total": 0, "non_empty": 0, "sample_offset": 0}

        refine_mode = str(worker_settings.get("refine_mode", "iterative")).strip().lower()

        if use_refine and not worker_settings.get("_refine_banner_emitted"):
            worker_settings["_refine_banner_emitted"] = True
            if refine_mode == "uncertainty_guided":
                unc_cfg = worker_settings.get("refine_uncertainty") or {}
                summary = (
                    f"[Rank {rank}] Refinement mode=uncertainty_guided "
                    f"(percentile={unc_cfg.get('percentile', 10.0)}, "
                    f"windows={unc_cfg.get('windows', (5, 4, 3, 2, 1))}, "
                    f"max_mask_frac={unc_cfg.get('max_mask_frac', unc_cfg.get('train_mask_frac', 0.18))}, "
                    f"trimmed={unc_cfg.get('trimmed', unc_cfg.get('train_trimmed', 1) or 0)}, "
                    f"candidates={unc_cfg.get('candidates_per_prompt', unc_cfg.get('max_candidates', 1))})"
                )
                print(summary)
            else:
                print(
                    f"[Rank {rank}] Refinement mode=iterative (steps={refine_params.get('steps', 1)}, "
                    "temperature="
                    f"{refine_params.get('temperature', 0.0)}, num_beams={refine_params.get('num_beams', 1)})"
                )

        for _batch_idx, batch in enumerate(batch_iter, start=1):
            payloads = [pl for (pl, _) in batch]
            prompts = [pr for (_, pr) in batch]

            texts_batch = multipredict_adaptive(model, tokenizer, device, prompts, **gen_args)

            if use_refine:
                try:
                    if refine_mode == "uncertainty_guided":
                        texts_batch = _apply_uncertainty_refine_batch(
                            model, tokenizer, prompts, texts_batch, worker_settings
                        )
                    else:
                        drafts_groups = [t if isinstance(t, list) else [] for t in texts_batch]
                        refined = refine_predict_iterative_batch(
                            model, tokenizer, device, prompts, drafts_groups, **refine_params
                        )
                        texts_batch = refined
                except Exception as e:
                    logger.warning(f"[Rank {rank}] Refine pass failed; using drafts. Error: {e}", exc_info=True)

            if preview_enabled:
                preview_stats["batches"] += 1
                preview_stats["total"] += len(texts_batch)
                preview_stats["non_empty"] += sum(1 for seqs in texts_batch if seqs and seqs[0] and seqs[0].strip())
                if preview_stats["batches"] % preview_interval == 0 and payloads:
                    total = preview_stats["total"]
                    non_empty = preview_stats["non_empty"]
                    pct = (non_empty / total) * 100.0 if total else 0.0
                    print(
                        f"\n[Preview][Rank {rank}] Batch {preview_stats['batches']}: "
                        f"processed {preview_stats['total']} prompts; non-empty {non_empty} ({pct:.1f}%)"
                    )
                    sample_offset = preview_stats.get("sample_offset", 0)
                    sample_span = min(preview_max_samples, len(payloads))
                    for n in range(sample_span):
                        idx = (sample_offset + n) % len(payloads)
                        raw_text = texts_batch[idx][0] if idx < len(texts_batch) and texts_batch[idx] else ""
                        pl = payloads[idx]
                        label = pl.get("display") or pl.get("base_key") or f"idx{idx}"
                        _emit_preview_sample(label, pl.get("prompt", ""), raw_text, worker_settings)
                    preview_stats["sample_offset"] = (sample_offset + sample_span) % max(1, len(payloads))
                    sys.stdout.flush()

            for k, pl in enumerate(payloads):
                key = (pl["base_key"], pl["out_index"])
                out_k = texts_batch[k] if k < len(texts_batch) else [""]
                texts_map[key] = out_k

        # Reassemble into expected return structure per base_key
        # We also need original per-task prompt string for each aug index
        # Build a small index to retrieve prompts by (base_key, out_index)
        prompt_index: dict[tuple[str, int], str] = {(pl["base_key"], pl["out_index"]): pl["prompt"] for pl in registry}
        decoder_index: dict[tuple[str, int], Any] = {
            (pl["base_key"], pl["out_index"]): pl["decoder"] for pl in registry
        }

        for (base_key, out_idx), texts in texts_map.items():
            worker_predictions_map.setdefault(base_key, []).append(
                {
                    "prompt": prompt_index.get((base_key, out_idx), "PROMPT_NOT_AVAILABLE"),
                    "texts": texts,
                    "decoder": decoder_index.get((base_key, out_idx)),
                }
            )

        logger.info(f"[Rank {rank}] Inference complete for {len(worker_predictions_map)} task keys.")

        if use_refine and refine_mode == "uncertainty_guided":
            unc_cfg = worker_settings.get("refine_uncertainty") or {}
            stats = unc_cfg.get("_stats") or {}
            processed = int(stats.get("processed", 0))
            if processed > 0:
                changed = int(stats.get("changed", 0))
                fallback = int(stats.get("fallback", 0))
                pct = (changed / processed) * 100.0 if processed else 0.0
                print(
                    f"[Rank {rank}] Uncertainty refine summary: processed={processed}, "
                    f"changed={changed} ({pct:.1f}%), fallback={fallback}"
                )

        return_dict_mp[rank] = worker_predictions_map

    except Exception as e:
        logger.error(f"[Rank {rank}] CRITICAL: {e}", exc_info=True)
        return_dict_mp[rank] = {
            "__worker_failure__": True,
            "__error_message__": str(e),
            "__error_type__": type(e).__name__,
            "__rank__": rank,
            "__gpu_count__": (torch.cuda.device_count() if torch.cuda.is_available() else 0),
        }
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()
