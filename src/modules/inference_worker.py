#!/usr/bin/env python3
"""
Static inference worker with adaptive GPU OOM handling and optional diverse beam search.
Behavior preserved; code simplified.

Key utilities:
- is_gpu_oom_error(e): detect OOM-ish errors
- calculate_reduced_batch_size_gpu(bs, factor, min_bs): shrink batch on OOM
- wait_and_clear_gpu_memory(attempt,...): exponential backoff + CUDA cache clear
- multipredict_adaptive(...): wrapper around multipredict with OOM retries

New:
- refine_predict_iterative_batch(...): iterative refine utility for seq2seq/causal models
"""

import os, sys, time, signal, logging, warnings, traceback
import shutil
import tempfile
import hashlib
import re
from random import randint
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
# Suppress PyTorch meta parameter warnings for from_flax model loading
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*assign=True.*", category=UserWarning)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
from torch.cuda import empty_cache
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers.modeling_flax_pytorch_utils import load_flax_weights_in_pytorch_model
import tqdm  # for rank 0 progress

# Fix T5GemmaConfig compatibility with newer transformers versions
try:
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig
    # Monkey patch to add num_hidden_layers to T5GemmaConfig
    def t5gemma_getattribute(self, key):
        if key == 'num_hidden_layers' and hasattr(self, 'decoder') and hasattr(self.decoder, 'num_hidden_layers'):
            return self.decoder.num_hidden_layers
        return object.__getattribute__(self, key)
    T5GemmaConfig.__getattribute__ = t5gemma_getattribute
    print("Applied T5GemmaConfig compatibility fix for num_hidden_layers")
except ImportError:
    print("T5GemmaConfig not found, skipping compatibility fix")

# Note: Diverse beam search is handled via built-in generate() params
# (num_beam_groups + diversity_penalty). No custom module needed.

try:
    from .grid_utils import (
        makeprompt,
        prompt_to_arc_task,
        grid_to_string,
        is_grid,
        text_to_grid_string,
        grid_string_to_grid,
    )
    from .transformations import mix_augms
    from . import config  # noqa: F401
    from .refine_utils import build_refine_prompt, build_grid_state_refine_prompt
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import makeprompt, prompt_to_arc_task, grid_to_string, is_grid, text_to_grid_string, grid_string_to_grid
    from transformations import mix_augms
    import config  # noqa: F401
    from refine_utils import build_refine_prompt, build_grid_state_refine_prompt

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# OOM & misc utils
# -----------------------------------------------------------------------------
OOM_KEYWORDS = (
    "out of memory",
    "oom",
    "cuda out of memory",
    "cuda error: out of memory",
    "memory allocation",
    "insufficient memory",
    "memory error",
    "device memory",
    "gpu memory",
    "failed to allocate",
    "memory limit exceeded",
    "torch.cuda.outofmemoryerror",
    "resource exhausted",
)


def is_gpu_oom_error(error) -> bool:
    return any(k in str(error).lower() for k in OOM_KEYWORDS)


def calculate_reduced_batch_size_gpu(current_batch_size: int, reduction_factor=0.5, min_batch_size=1) -> int:
    return max(int(current_batch_size * float(reduction_factor)), int(min_batch_size))


def wait_and_clear_gpu_memory(attempt: int, base_wait: float = 1.0, max_wait: float = 30.0) -> None:
    wait_s = min(base_wait * (2 ** attempt), max_wait)
    logger.info(f"Clearing GPU memory and waiting {wait_s:.1f}s before retry (attempt {attempt + 1})")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # synchronize can help when fragmentation/backlog exists
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
    time.sleep(wait_s)


def timeout_handler(signum, frame):
    print(f"[Rank {os.getenv('LOCAL_RANK','N/A')}] Inference timeout reached, exiting...")
    sys.exit(1)


def setup_timeout(timeout_seconds: int):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))


def _maybe_autocast(enabled: bool):
    """Return a context manager for CUDA autocast (fp16/bf16) or a no-op."""
    if enabled and torch.cuda.is_available():
        dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    # simple no-op context
    from contextlib import nullcontext

    return nullcontext()


def _try_import_flash_patch():
    """Best-effort imports for flash attention patch without verbose branching."""
    candidates = (
        "modules.flash_attention_patch",
        "src.modules.flash_attention_patch",
        "flash_attention_patch",
    )
    for mod in candidates:
        try:
            module = __import__(mod, fromlist=["enable_flash_attention_for_model"])
            return module.enable_flash_attention_for_model
        except Exception:
            continue
    raise ImportError("enable_flash_attention_for_model not found in known locations")


def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _ensure_bitsandbytes_available(allow_install: bool = False) -> bool:
    """Return True if BitsAndBytesConfig is importable. Optionally try to install.
    Never raises; logs and returns False on failure.
    """
    try:
        from transformers import BitsAndBytesConfig  # noqa: F401
        return True
    except Exception:
        if not allow_install:
            return False
        try:
            import subprocess, sys as _sys
            subprocess.run([_sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
            from transformers import BitsAndBytesConfig  # noqa: F401
            return True
        except Exception as e:
            logger.warning(f"bitsandbytes auto-install failed or unavailable: {e}")
            return False


def _sanitize_model_cache_name(model_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id.strip()) if model_id else ""
    if cleaned:
        return cleaned
    digest = hashlib.sha256(model_id.encode("utf-8") if model_id else b"unknown").hexdigest()[:10]
    return f"model_{digest}"


def _ensure_flax_weights(
    source_path: str,
    cache_dir: str,
    *,
    rank: Optional[int] = None,
    trust_remote_code: bool = True,
) -> str:
    """Ensure a Flax checkpoint exists for the given source path.

    When cache_dir is provided, conversions are written there once and reused.
    Returns the directory containing the Flax weights.
    """
    marker = os.path.join(cache_dir, "flax_model.msgpack")
    if os.path.exists(marker):
        rank_info = f"[Rank {rank}] " if rank is not None else ""
        print(f"{rank_info}Reusing cached Flax weights at {cache_dir}", flush=True)
        return cache_dir

    tmp_dir = os.path.join(
        cache_dir,
        f".tmp_flax_{os.getpid()}_{int(time.time())}",
    )
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        from transformers import FlaxAutoModelForSeq2SeqLM

        rank_info = f"[Rank {rank}] " if rank is not None else ""
        msg = f"{rank_info}Converting PyTorch checkpoint to Flax at {cache_dir} ..."
        logger.info(msg)
        print(msg, flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            source_path,
            trust_remote_code=trust_remote_code,
        )
        flax_model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
            source_path,
            from_pt=True,
            trust_remote_code=trust_remote_code,
        )
        flax_model.save_pretrained(tmp_dir)
        tokenizer.save_pretrained(tmp_dir)

        shutil.copytree(tmp_dir, cache_dir, dirs_exist_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not os.path.exists(marker):
        raise RuntimeError(f"Flax conversion failed; missing {marker}")

    return cache_dir


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------
def get_model(
    model_path,
    rank,
    use_torch_compile=False,
    model_type="seq2seq",
    is_causal_lm=False,
    tokenizer_dropout_enabled=False,
    tokenizer_dropout_rate=0.1,
    flash_attention_enabled=False,
    flash_attention_require_fp16_bf16=True,
    flash_attention_fallback_on_error=True,
    attn_implementation=None,
):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    model_settings_entry: Dict[str, Any] = {}
    general_settings: Dict[str, Any] = {}
    try:
        model_settings_entry = getattr(config, 'MODEL_SETTINGS', {}).get(model_path, {}) or {}
        general_settings = model_settings_entry.get('general', {}) or {}
    except Exception as cfg_err:
        logger.debug(f"[Rank {rank}] Model settings lookup failed for '{model_path}': {cfg_err}")
        model_settings_entry = {}
        general_settings = {}

    force_from_flax = bool(general_settings.get('force_from_flax'))
    convert_from_pt = bool(general_settings.get('force_from_flax_convert_from_pt', force_from_flax))
    cache_dir_setting = general_settings.get('force_from_flax_cache_dir')
    load_model_path = model_path

    force_from_flax_active = False
    if force_from_flax:
        source_has_flax = False
        try:
            if os.path.isdir(model_path):
                source_has_flax = os.path.exists(os.path.join(model_path, 'flax_model.msgpack'))
        except Exception:
            source_has_flax = False

        if not source_has_flax and convert_from_pt:
            if cache_dir_setting:
                cache_dir = os.path.abspath(str(cache_dir_setting))
            else:
                cache_dir = os.path.join(
                    os.getcwd(),
                    ".cache",
                    "flax",
                    _sanitize_model_cache_name(model_path),
                )
            os.makedirs(cache_dir, exist_ok=True)
            load_model_path = _ensure_flax_weights(
                model_path,
                cache_dir,
                rank=rank,
                trust_remote_code=True,
            )
            force_from_flax_active = True
        elif source_has_flax:
            load_model_path = model_path
            force_from_flax_active = True
        else:
            logger.info(
                f"[Rank {rank}] force_from_flax enabled but no Flax weights located; proceeding with original checkpoint."
            )

        if load_model_path != model_path:
            logger.info(f"[Rank {rank}] Using Flax-converted checkpoint located at {load_model_path}")

    sp_kwargs = {"enable_sampling": True, "alpha": float(tokenizer_dropout_rate)} if (tokenizer_dropout_enabled and tokenizer_dropout_rate > 0) else {}
    if sp_kwargs:
        logger.info(f"[Rank {rank}] Tokenizer BPE dropout enabled: {sp_kwargs}")
    tokenizer = AutoTokenizer.from_pretrained(
        load_model_path,
        trust_remote_code=True,
        **sp_kwargs,
    )

    # Prepare model loading kwargs
    model_kwargs = {"trust_remote_code": True}

    if force_from_flax_active:
        model_kwargs['from_flax'] = True
        model_kwargs.setdefault('low_cpu_mem_usage', False)

    # Resolve model architecture with AutoConfig when available. We only adjust
    # the loader choice if the incoming settings look like defaults (e.g. seq2seq
    # + is_causal_lm=False) but the checkpoint is decoder-only, or vice-versa.
    initial_model_type = model_type
    initial_is_causal = bool(is_causal_lm or (model_type == "causal_lm"))
    try:
        hf_config = AutoConfig.from_pretrained(load_model_path, trust_remote_code=True)
        model_kwargs.setdefault('config', hf_config)
        is_encoder_decoder = bool(getattr(hf_config, "is_encoder_decoder", False))
        inferred_model_type = "seq2seq" if is_encoder_decoder else "causal_lm"

        if (not is_encoder_decoder) and not initial_is_causal:
            logger.info(
                f"[Rank {rank}] AutoConfig shows decoder-only architecture; overriding model_type to 'causal_lm'"
            )
            model_type = "causal_lm"
            is_causal_lm = True
        elif is_encoder_decoder and initial_is_causal:
            logger.info(
                f"[Rank {rank}] AutoConfig shows encoder-decoder architecture; overriding model_type to 'seq2seq'"
            )
            model_type = "seq2seq"
            is_causal_lm = False
        else:
            model_type = inferred_model_type
            is_causal_lm = not is_encoder_decoder
    except Exception as cfg_err:
        logger.debug(f"[Rank {rank}] AutoConfig inspection failed; using provided model_type='{model_type}': {cfg_err}")

    # Helper: decide if from_flax should be used (local directory case)
    def _should_from_flax(path: str) -> bool:
        try:
            if os.path.isdir(path):
                torch_files = (
                    'pytorch_model.bin',
                    'model.safetensors',
                    'pytorch_model.safetensors',
                    'model.bin',
                )
                has_torch = any(os.path.exists(os.path.join(path, f)) for f in torch_files)
                has_flax = os.path.exists(os.path.join(path, 'flax_model.msgpack'))
                return (not has_torch) and has_flax
        except Exception:
            pass
        return False

    # Optional: bitsandbytes 4-bit quantization (per-model config)
    # Config path: MODEL_SETTINGS[model_path]['general']['bitsandbytes']
    # Example:
    #   'bitsandbytes': {
    #       'enabled': True,
    #       'load_in_4bit': True,
    #       'compute_dtype': 'bfloat16',  # or 'float16'
    #       'quant_type': 'nf4',          # or 'fp4'
    #       'use_double_quant': True,
    #       'device_map': 'auto'          # 'auto' | None (we map to rank by default)
    #   }
    bnb_enabled = False
    try:
        _bb = (model_settings_entry.get('general', {}) or {}).get('bitsandbytes', {}) or {}
        want_4bit = bool(_bb.get('enabled') or _bb.get('load_in_4bit'))
        # Global runtime kill-switch via environment
        if _truthy(os.getenv('ARC_DISABLE_BNB', '0')):
            want_4bit = False
            logger.info(f"[Rank {rank}] ARC_DISABLE_BNB set; skipping bitsandbytes.")
        if want_4bit:
            # Require CUDA for bitsandbytes
            if not torch.cuda.is_available() or not getattr(torch.version, 'cuda', None):
                logger.warning(f"[Rank {rank}] bitsandbytes 4-bit requested but CUDA is unavailable; continuing without 4-bit.")
                want_4bit = False
        if want_4bit:
            try:
                # Optionally attempt install if requested
                allow_install = _truthy(_bb.get('install_if_missing')) or _truthy(os.getenv('ARC_AUTO_INSTALL_BNB', '0'))
                if not _ensure_bitsandbytes_available(allow_install=allow_install):
                    raise ImportError("BitsAndBytesConfig not available")
                from transformers import BitsAndBytesConfig
                compute = str(_bb.get('compute_dtype', 'bfloat16')).lower()
                dtype = torch.bfloat16 if compute in ('bfloat16', 'bf16') else torch.float16
                quant_type = str(_bb.get('quant_type', 'nf4')).lower()
                use_double = bool(_bb.get('use_double_quant', True))
                # Map everything to the local rank GPU for this worker
                dm = _bb.get('device_map', None)
                if dm == 'auto':
                    device_map = {"": f"cuda:{rank}"} if torch.cuda.is_available() else None
                elif isinstance(dm, dict):
                    device_map = dm
                else:
                    device_map = {"": f"cuda:{rank}"} if torch.cuda.is_available() else None

                qconf = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type=quant_type,
                    bnb_4bit_use_double_quant=use_double,
                )
                model_kwargs.update({
                    'quantization_config': qconf,
                    'device_map': device_map,
                    'torch_dtype': dtype,
                })
                bnb_enabled = True
                logger.info(f"[Rank {rank}] bitsandbytes 4-bit enabled (dtype={dtype}, quant_type={quant_type}, double={use_double})")
            except Exception as _e:
                logger.warning(f"[Rank {rank}] bitsandbytes 4-bit requested but unavailable or failed to configure: {_e}")
    except Exception as _e:
        logger.debug(f"[Rank {rank}] bitsandbytes config lookup failed: {_e}")
    if attn_implementation:
        model_kwargs['attn_implementation'] = attn_implementation
        logger.info(f"[Rank {rank}] Using attention implementation: {attn_implementation}")

    # If local directory has only Flax weights, hint from_flax
    if _should_from_flax(load_model_path):
        model_kwargs['from_flax'] = True
        model_kwargs.setdefault('low_cpu_mem_usage', False)
        logger.info(f"[Rank {rank}] No PyTorch weights detected; attempting from_flax=True")

    need_weight_retie = bool(model_kwargs.get('from_flax'))

    torch_weight_files = (
        'pytorch_model.bin',
        'model.safetensors',
        'pytorch_model.safetensors',
        'model.bin',
    )
    has_torch_weights = any(os.path.exists(os.path.join(load_model_path, f)) for f in torch_weight_files)

    manual_flax = bool(model_kwargs.get('from_flax')) and not has_torch_weights
    if manual_flax:
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    if is_causal_lm or model_type == "causal_lm":
        if manual_flax:
            try:
                from transformers import FlaxAutoModelForCausalLM

                flax_model = FlaxAutoModelForCausalLM.from_pretrained(load_model_path)
                model = AutoModelForCausalLM.from_config(hf_config)
                load_flax_weights_in_pytorch_model(model, flax_model.params)
                del flax_model
                logger.info(f"[Rank {rank}] Loaded causal LM via manual Flax→PyTorch conversion")
            except Exception as e:
                logger.error(f"[Rank {rank}] Manual Flax→PyTorch causal load failed: {e}")
                raise
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(load_model_path, **model_kwargs)
            except Exception as e:
                if not model_kwargs.get('from_flax'):
                    logger.info(f"[Rank {rank}] Causal LM load failed, retrying with from_flax=True: {e}")
                    model = AutoModelForCausalLM.from_pretrained(load_model_path, from_flax=True, **model_kwargs)
                else:
                    raise
        logger.info(f"[Rank {rank}] Loaded causal LM")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info(f"[Rank {rank}] pad_token set to eos_token for causal LM")
        tokenizer.padding_side = 'left'
        logger.info(f"[Rank {rank}] padding_side set to 'left' for decoder-only model")
    else:
        if manual_flax:
            try:
                from transformers import FlaxAutoModelForSeq2SeqLM

                flax_model = FlaxAutoModelForSeq2SeqLM.from_pretrained(load_model_path)
                model = AutoModelForSeq2SeqLM.from_config(hf_config)
                load_flax_weights_in_pytorch_model(model, flax_model.params)
                del flax_model
                logger.info(f"[Rank {rank}] Loaded seq2seq LM via manual Flax→PyTorch conversion")
            except Exception as e:
                logger.error(f"[Rank {rank}] Manual Flax→PyTorch seq2seq load failed: {e}")
                raise
        else:
            try:
                model = AutoModelForSeq2SeqLM.from_pretrained(load_model_path, **model_kwargs)
            except Exception as e:
                if not model_kwargs.get('from_flax'):
                    logger.info(f"[Rank {rank}] Seq2Seq load failed, retrying with from_flax=True: {e}")
                    model = AutoModelForSeq2SeqLM.from_pretrained(load_model_path, from_flax=True, **model_kwargs)
                else:
                    raise
        logger.info(f"[Rank {rank}] Loaded seq2seq LM")

    logger.info(f"[Rank {rank}] pad_id={tokenizer.pad_token_id} eos_id={tokenizer.eos_token_id}")

    if flash_attention_enabled:
        logger.info(f"[Rank {rank}] Attempting optimized attention enablement...")
        try:
            enable_flash_attention_for_model = _try_import_flash_patch()
            ok = enable_flash_attention_for_model(
                model,
                {
                    "flash_attention": {
                        "enabled": True,
                        "require_fp16_bf16": bool(flash_attention_require_fp16_bf16),
                        "fallback_on_error": bool(flash_attention_fallback_on_error),
                    },
                    "model_type": model_type,
                },
            )
            logger.info(f"[Rank {rank}] {'✓ Enabled' if ok else '⚠ Not enabled'} optimized attention")
        except Exception as e:
            logger.warning(f"[Rank {rank}] ⚠ Optimized attention setup failed: {e}")
    else:
        logger.info(f"[Rank {rank}] Optimized attention disabled; using standard attention")

    # If using bitsandbytes/device_map, model is already placed; avoid redundant .to(device)
    if not bnb_enabled or ('device_map' not in model_kwargs or model_kwargs.get('device_map') is None):
        # Handle meta tensors properly when moving to device
        try:
            model.to(device)
        except NotImplementedError as e:
            if "Cannot copy out of meta tensor" in str(e):
                logger.info(f"[Rank {rank}] Model has meta tensors, using to_empty() instead of to()")
                model = model.to_empty(device=device)
            else:
                raise
    model.eval()

    try:
        sample_param = next(model.parameters()).device
    except StopIteration:
        sample_param = "NO_PARAMS"
    logger.info(f"[Rank {rank}] Model placed on device {sample_param}")

    if need_weight_retie and hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
            shared = getattr(model, "shared", None)
            enc = getattr(getattr(model, "encoder", None), "embed_tokens", None)
            dec = getattr(getattr(model, "decoder", None), "embed_tokens", None)
            for emb in (enc, dec):
                if emb is None:
                    continue
                if getattr(emb.weight, "is_meta", False):
                    continue
                if shared is not None and not getattr(shared.weight, "is_meta", False):
                    if emb.weight.data_ptr() != shared.weight.data_ptr():
                        setattr(emb, 'weight', shared.weight)
            logger.info(f"[Rank {rank}] Retied embeddings after Flax load")
        except Exception as e:
            logger.warning(f"[Rank {rank}] Failed to retie embeddings after Flax load: {e}")

    # torch.compile typically does not play well with quantized bnb modules
    if use_torch_compile and (not bnb_enabled) and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            logger.info(f"[Rank {rank}] torch.compile(mode='reduce-overhead') active")
        except Exception as e:
            logger.warning(f"[Rank {rank}] torch.compile failed: {e}; continuing uncompiled")

    return model, tokenizer, device


# -----------------------------------------------------------------------------
# Batching
# -----------------------------------------------------------------------------
def dynamic_batch_worker(task_list_with_prompts, max_tokens_per_batch: int):
    """Greedy pack by rough token estimate (space-split) while preserving order."""
    batches, cur, cur_tokens = [], [], 0
    for task_item, prompt, idx in task_list_with_prompts:
        est = len(prompt.split())
        if cur and cur_tokens + est > max_tokens_per_batch:
            batches.append(cur)
            cur, cur_tokens = [(task_item, prompt, idx)], est
        else:
            cur.append((task_item, prompt, idx))
            cur_tokens += est
    if cur:
        batches.append(cur)
    return batches


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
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
    """Causal LM: generate continuations. Preserves prior behavior."""
    if not prompts_for_batch:
        return []
    nrs = num_return_sequences
    defaults = [""] * nrs
    try:
        max_input_len = max(1, (max_length - max_generation_length)) if max_generation_length < max_length else max_length // 2
        toks = tokenizer(prompts_for_batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len)
        input_ids, attn = toks.input_ids.to(device), toks.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenization failed (causal_lm): {e}")
        return [list(defaults) for _ in prompts_for_batch]

    gen = {
        "max_new_tokens": max_generation_length,
        "pad_token_id": tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": True,
        "num_return_sequences": nrs,
    }
    if temperature and temperature > 0:
        gen["temperature"] = float(temperature)
    if top_k and top_k > 0:
        gen["top_k"] = int(top_k)
    if top_p and 0.0 < top_p < 1.0:
        gen["top_p"] = float(top_p)
    if num_beams and num_beams > 1:
        gen["num_beams"] = int(num_beams)
        gen["do_sample"] = False
        gen["early_stopping"] = True

    try:
        with torch.no_grad(), _maybe_autocast(use_mixed_precision):
            seqs = model.generate(input_ids, attention_mask=attn, **gen)
        # Remove prompt tokens (shared padded length)
        input_len = input_ids.shape[1]
        gen_only = [seq[input_len:] for seq in seqs]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        out, B = [], len(prompts_for_batch)
        for i in range(B):
            out.append(decoded[i * nrs : (i + 1) * nrs])
        return out
    except Exception as e:
        logger.error(f"model.generate failed (causal_lm): {e}", exc_info=True)
        return [list(defaults) for _ in prompts_for_batch]


def multipredict(
    model,
    tokenizer,
    device,
    prompts_for_batch,  # list[str]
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
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            max_generation_length=max_generation_length,
            max_length=max_length,
            use_mixed_precision=use_mixed_precision,
        )

    nrs = min(num_return_sequences, num_beams)
    defaults = [""] * nrs
    try:
        toks = tokenizer(prompts_for_batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_length)
        input_ids, attn = toks.input_ids.to(device), toks.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenization failed (seq2seq): {e}")
        return [list(defaults) for _ in prompts_for_batch]

    # sampling vs beams (preserved logic)
    do_sample = False if (temperature is not None and temperature <= 0.0) else (
        (num_beams == 1) and ((top_k and top_k > 0) or (top_p and 0.0 < top_p < 1.0) or (temperature and temperature > 0.0))
    )

    gen = {
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_length": max_generation_length,  # preserving original API
        "num_beams": int(max(1, num_beams)),
        "num_return_sequences": int(nrs),
        "do_sample": bool(do_sample),
    }
    if do_sample:
        if temperature and temperature > 0.0:
            gen["temperature"] = float(temperature)
        if top_k and top_k > 0:
            gen["top_k"] = int(top_k)
        if top_p and 0.0 < top_p < 1.0:
            gen["top_p"] = float(top_p)

    try:
        # Enable built-in diverse beam search via generate parameters
        if use_diverse_beam_search and num_beams > 1:
            gen["num_beam_groups"] = int(diverse_num_groups)
            gen["diversity_penalty"] = float(diverse_penalty)
            gen["do_sample"] = False

        if not gen.get("do_sample") and gen.get("num_beams", 1) > 1:
            gen["early_stopping"] = True

        with torch.no_grad(), _maybe_autocast(use_mixed_precision):
            sequences = model.generate(input_ids, attention_mask=attn, **gen)
            if hasattr(sequences, "sequences"):
                sequences = sequences.sequences
        decoded_flat = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        empty = sum(1 for t in decoded_flat if not t.strip())
        if empty:
            total = len(decoded_flat)
            rank = os.getenv("LOCAL_RANK", "N/A")
            # Debug: log token IDs when all outputs are empty
            if empty == total:
                logger.error(f"[Rank {rank}] ALL outputs empty! Check params/model/tokenizer.")
                logger.debug(f"[Rank {rank}] Sample generated token IDs: {sequences[0][:20].tolist() if len(sequences) > 0 else 'None'}")
                logger.debug(f"[Rank {rank}] Input token IDs sample: {input_ids[0][:10].tolist() if len(input_ids) > 0 else 'None'}")
                logger.debug(f"[Rank {rank}] Tokenizer vocab size: {tokenizer.vocab_size}, pad_token_id: {tokenizer.pad_token_id}, eos_token_id: {tokenizer.eos_token_id}")
            elif empty > total * 0.5:
                logger.warning(f"[Rank {rank}] {empty}/{total} outputs empty (>50%).")
            if empty > total * 0.3:
                logger.debug(f"[Rank {rank}] use_diverse={use_diverse_beam_search}, mixed={use_mixed_precision}")

        B = len(prompts_for_batch)
        return [decoded_flat[i * nrs : (i + 1) * nrs] for i in range(B)]
    except Exception as e:
        logger.error(f"model.generate failed (seq2seq): {e}", exc_info=True)
        return [list(defaults) for _ in prompts_for_batch]


def multipredict_adaptive(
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
    oom_reduction_factor=0.5,
    min_batch_size=1,
    max_oom_retries=3,
    model_type="seq2seq",
    is_causal_lm=False,
    max_length=4096,
):
    """Split + retry with shrinking batches on OOM. Preserved API."""
    if not prompts_for_batch:
        return []

    cur_bs = len(prompts_for_batch)
    nrs = min(num_return_sequences, num_beams)
    defaults = [""] * nrs

    if cur_bs <= min_batch_size:
        return multipredict(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            max_generation_length=max_generation_length,
            max_input_length=max_input_length,
            use_mixed_precision=use_mixed_precision,
            use_diverse_beam_search=use_diverse_beam_search,
            diverse_num_groups=diverse_num_groups,
            diverse_penalty=diverse_penalty,
            model_type=model_type,
            is_causal_lm=is_causal_lm,
            max_length=max_length,
        )

    out, done, retries = [], 0, 0
    total = len(prompts_for_batch)
    while done < total:
        size = min(cur_bs, total - done)
        sl = slice(done, done + size)
        sub = prompts_for_batch[sl]
        try:
            logger.debug(f"Processing GPU batch {sl.start}-{sl.stop - 1} (size={size})")
            res = multipredict(
                model,
                tokenizer,
                device,
                sub,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                max_generation_length=max_generation_length,
                max_input_length=max_input_length,
                use_mixed_precision=use_mixed_precision,
                use_diverse_beam_search=use_diverse_beam_search,
                diverse_num_groups=diverse_num_groups,
                diverse_penalty=diverse_penalty,
                model_type=model_type,
                is_causal_lm=is_causal_lm,
                max_length=max_length,
            )
            out.extend(res)
            done += size
            retries = 0
            logger.debug(f"✅ GPU batch ok. Progress {done}/{total}")
        except Exception as e:
            if is_gpu_oom_error(e):
                logger.warning(f"🔴 GPU OOM on batch {sl.start}-{sl.stop - 1}: {e}")
                if cur_bs <= min_batch_size:
                    logger.error(f"❌ Cannot reduce below min_batch_size={min_batch_size}; emitting OOM placeholders")
                    out.extend([["GPU_OOM_ERROR"] * nrs for _ in range(size)])
                    done += size
                    retries = 0
                else:
                    old = cur_bs
                    cur_bs = calculate_reduced_batch_size_gpu(cur_bs, oom_reduction_factor, min_batch_size)
                    logger.info(f"🔄 Reduce batch size {old} -> {cur_bs}")
                    retries += 1
                    if retries <= max_oom_retries:
                        wait_and_clear_gpu_memory(retries - 1)
                    else:
                        logger.error(f"Max OOM retries exceeded for batch {sl.start}-{sl.stop - 1}")
                        out.extend([["MAX_RETRIES_EXCEEDED"] * nrs for _ in range(size)])
                        done += size
                        retries = 0
            else:
                logger.error(f"❌ Non-OOM error batch {sl.start}-{sl.stop - 1}: {e}", exc_info=True)
                retries += 1
                if retries <= max_oom_retries:
                    logger.info(f"Retrying batch (attempt {retries}/{max_oom_retries})")
                    wait_and_clear_gpu_memory(retries - 1)
                else:
                    logger.error(f"Max retries exceeded for batch {sl.start}-{sl.stop - 1}")
                    out.extend([["ERROR_GENERATING"] * nrs for _ in range(size)])
                    done += size
                    retries = 0
    return out


# -----------------------------------------------------------------------------
# Refine (generic: seq2seq or causal)
# -----------------------------------------------------------------------------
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
    model_type: str = "seq2seq",
    is_causal_lm: bool = False,
    max_length: int = 4096,
    stop_if_stable_for: int = 2,
    mode_b_enabled: bool = False,
    mode_b_init: str = "zero_shot",
    mode_b_initial_states: Optional[List[Any]] = None,
):
    """Iteratively refine drafts with optional Mode-B support and per-item early stopping.

    `drafts` may be a flat list (one draft per prompt) or a list-of-lists (multiple drafts per prompt).
    The returned structure matches the input layout.
    """

    if not base_prompts or not drafts:
        return drafts

    total_steps = max(1, int(steps))
    min_steps = 1 if total_steps <= 1 else min(2, total_steps)
    stop_if_stable_for = max(0, int(stop_if_stable_for))
    mode_b_init = (mode_b_init or "zero_shot").lower()

    def _normalize_drafts(prompts: List[str], raw_drafts: Any) -> Tuple[List[List[str]], str]:
        if len(prompts) != len(raw_drafts):
            raise ValueError("refine: base_prompts and drafts length mismatch")
        if raw_drafts and isinstance(raw_drafts[0], (list, tuple)):
            grouped = [list(d or []) for d in raw_drafts]
            return grouped, "grouped"
        grouped = [[d] for d in raw_drafts]
        return grouped, "flat"

    def _normalize_mode_b_states(states: Optional[List[Any]], grouped_drafts: List[List[str]]) -> List[List[Optional[str]]]:
        normalized: List[List[Optional[str]]] = [[None] * len(row) for row in grouped_drafts]
        if not states:
            return normalized
        if states and isinstance(states[0], (list, tuple)):
            if len(states) != len(grouped_drafts):
                return normalized
            for idx, row in enumerate(states):
                for jdx, val in enumerate(row):
                    if jdx < len(normalized[idx]):
                        normalized[idx][jdx] = val
            return normalized
        flat_iter = iter(states)
        for idx, row in enumerate(normalized):
            for jdx in range(len(row)):
                try:
                    row[jdx] = next(flat_iter)
                except StopIteration:
                    return normalized
        return normalized

    grouped_drafts, drafts_layout = _normalize_drafts(list(base_prompts), drafts)
    if not any(grouped_drafts):
        return [] if drafts_layout == "flat" else grouped_drafts

    num_prompts = len(grouped_drafts)
    cur_outputs = [list(items) for items in grouped_drafts]
    prev_outputs = [list(items) for items in grouped_drafts]
    stable_counts = [[1] * len(items) for items in grouped_drafts]
    active_flags = [[True] * len(items) for items in grouped_drafts]

    mode_b_states = _normalize_mode_b_states(mode_b_initial_states, grouped_drafts)

    def _prepare_mode_b_contexts() -> List[List[Optional[dict]]]:
        contexts: List[List[Optional[dict]]] = [[None] * len(items) for items in grouped_drafts]
        if not mode_b_enabled:
            return contexts
        for idx, base_prompt in enumerate(base_prompts):
            if not grouped_drafts[idx]:
                continue
            ctx_common = {
                'fallback_hw': (1, 1),
                'test_input_str': None,
                'zeros_str': None,
            }
            try:
                task = prompt_to_arc_task(base_prompt)
                test_entry = (task.get('test') or [{}])[0] if task else {}
                test_input = test_entry.get('input') if isinstance(test_entry, dict) else None
                if is_grid(test_input):
                    h, w = len(test_input), len(test_input[0])
                    ctx_common['fallback_hw'] = (h, w)
                    ctx_common['test_input_str'] = grid_to_string(test_input)
                    zeros_grid = [[0] * w for _ in range(h)]
                    ctx_common['zeros_str'] = grid_to_string(zeros_grid) if h and w else ctx_common['test_input_str']
            except Exception:
                pass

            for jdx, _ in enumerate(grouped_drafts[idx]):
                fallback_hw: Tuple[int, int] = ctx_common['fallback_hw']  # type: ignore
                test_input_str = ctx_common['test_input_str']
                zeros_str = ctx_common['zeros_str']
                init_state = None
                candidate_state = mode_b_states[idx][jdx] if jdx < len(mode_b_states[idx]) else None
                if isinstance(candidate_state, list):
                    init_state = grid_to_string(candidate_state)
                elif isinstance(candidate_state, str):
                    init_state = candidate_state
                if not init_state:
                    if mode_b_init == 'zero_shot':
                        init_state = text_to_grid_string(cur_outputs[idx][jdx]) or test_input_str
                    elif mode_b_init == 'from_test_input':
                        init_state = test_input_str
                    elif mode_b_init == 'zeros':
                        init_state = zeros_str
                    else:
                        init_state = test_input_str
                if not init_state or not fallback_hw or not fallback_hw[0] or not fallback_hw[1]:
                    contexts[idx][jdx] = None
                    continue
                contexts[idx][jdx] = {
                    'state': init_state,
                    'fallback_hw': fallback_hw,
                    'test_input_str': test_input_str,
                    'enabled': True,
                }
        return contexts

    mode_b_contexts = _prepare_mode_b_contexts()

    def _resolve_hw(state_str: str, fallback_hw: Tuple[int, int]) -> Tuple[int, int]:
        grid = grid_string_to_grid(state_str)
        if grid:
            return len(grid), len(grid[0])
        return fallback_hw if fallback_hw and fallback_hw[0] and fallback_hw[1] else (1, 1)

    for step_idx in range(total_steps):
        max_candidates = max((len(items) for items in cur_outputs), default=0)
        if max_candidates == 0:
            break

        should_check_stability = stop_if_stable_for and (step_idx + 1) >= min_steps
        any_active = False

        for cand_pos in range(max_candidates):
            batch_prompts: List[str] = []
            batch_map: List[Tuple[int, int]] = []
            mode_b_flags: List[bool] = []

            for idx in range(num_prompts):
                if cand_pos >= len(cur_outputs[idx]):
                    continue
                if cand_pos >= len(active_flags[idx]) or not active_flags[idx][cand_pos]:
                    continue
                draft_text = cur_outputs[idx][cand_pos]
                ctx = mode_b_contexts[idx][cand_pos] if cand_pos < len(mode_b_contexts[idx]) else None
                if ctx and ctx.get('enabled') and ctx.get('state'):
                    hw = _resolve_hw(ctx['state'], ctx['fallback_hw'])
                    batch_prompts.append(build_grid_state_refine_prompt(base_prompts[idx], ctx['state'], hw[0], hw[1]))
                    mode_b_flags.append(True)
                else:
                    batch_prompts.append(build_refine_prompt(base_prompts[idx], draft_text))
                    mode_b_flags.append(False)
                batch_map.append((idx, cand_pos))

            if not batch_prompts:
                continue

            any_active = True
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

            for out_idx, (prompt_idx, cand_idx) in enumerate(batch_map):
                prev = cur_outputs[prompt_idx][cand_idx]
                candidate_out = outs[out_idx] if out_idx < len(outs) else None
                new_text = prev
                if candidate_out and isinstance(candidate_out, list) and candidate_out[0]:
                    new_text = candidate_out[0]
                cur_outputs[prompt_idx][cand_idx] = new_text

                if cand_idx >= len(prev_outputs[prompt_idx]):
                    prev_outputs[prompt_idx].append(new_text)
                    stable_counts[prompt_idx].append(1)
                    active_flags[prompt_idx].append(True)
                else:
                    if prev_outputs[prompt_idx][cand_idx] == new_text:
                        stable_counts[prompt_idx][cand_idx] += 1
                    else:
                        stable_counts[prompt_idx][cand_idx] = 1
                    prev_outputs[prompt_idx][cand_idx] = new_text

                if cand_idx < len(mode_b_contexts[prompt_idx]):
                    ctx = mode_b_contexts[prompt_idx][cand_idx]
                    if mode_b_flags[out_idx] and ctx and ctx.get('enabled'):
                        next_state = text_to_grid_string(new_text)
                        if next_state:
                            ctx['state'] = next_state
                        elif not ctx.get('state'):
                            ctx['state'] = ctx.get('test_input_str')
                        if not ctx.get('state'):
                            ctx['enabled'] = False

                if should_check_stability and stable_counts[prompt_idx][cand_idx] >= stop_if_stable_for:
                    active_flags[prompt_idx][cand_idx] = False

        if not any_active:
            break
        if stop_if_stable_for and should_check_stability:
            if all(all(not flag for flag in row) for row in active_flags):
                break

    if drafts_layout == "flat":
        return [rows[0] if rows else "" for rows in cur_outputs]
    return cur_outputs


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------
def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    timeout_duration = worker_settings.get("timeout", 3600)
    setup_timeout(timeout_duration)
    try:
        model_type = worker_settings.get("model_type", "seq2seq")
        is_causal_flag = worker_settings.get("is_causal_lm", False)

        infer_data = data_subsets_for_spawn.get(rank, {}) or {}
        if not infer_data:
            logger.info(f"[Rank {rank}] No tasks assigned; skipping model load.")
            return_dict_mp[rank] = {}
            return

        if torch.cuda.is_available():
            try:
                gpu_count = torch.cuda.device_count()
                target_gpu = rank % gpu_count if gpu_count else 0
                torch.cuda.set_device(target_gpu)
                logger.info(f"[Rank {rank}] Using CUDA device {target_gpu}")
            except Exception as e:
                logger.warning(f"[Rank {rank}] Failed to set CUDA device: {e}")

        # Get attention implementation from config
        attn_implementation = None
        try:
            model_settings = getattr(config, 'MODEL_SETTINGS', {}).get(model_path_for_worker, {})
            attn_implementation = model_settings.get('general', {}).get('attn_implementation')
        except Exception as e:
            logger.warning(f"[Rank {rank}] Could not retrieve attn_implementation from config: {e}")
        
        model, tokenizer, device = get_model(
            model_path_for_worker,
            rank,
            worker_settings.get("use_torch_compile", False),
            model_type,
            is_causal_flag,
            worker_settings.get("tokenizer_dropout_enabled", False),
            worker_settings.get("tokenizer_dropout_rate", 0.1),
            worker_settings.get("flash_attention_enabled", False),
            worker_settings.get("flash_attention_require_fp16_bf16", True),
            worker_settings.get("flash_attention_fallback_on_error", True),
            attn_implementation,
        )

        model_cfg = getattr(model, "config", None)
        if model_cfg is not None:
            cfg_is_encoder_decoder = bool(getattr(model_cfg, "is_encoder_decoder", False))
            resolved_model_type = "seq2seq" if cfg_is_encoder_decoder else "causal_lm"
            if worker_settings.get("model_type") != resolved_model_type:
                worker_settings["model_type"] = resolved_model_type
                logger.info(f"[Rank {rank}] Resolved model_type='{resolved_model_type}' from loaded config")
            worker_settings["is_causal_lm"] = not cfg_is_encoder_decoder
            model_type = resolved_model_type
        else:
            worker_settings.setdefault("model_type", model_type)
            worker_settings.setdefault("is_causal_lm", bool(worker_settings.get("model_type") == "causal_lm"))

        eval_batch_size = worker_settings.get("eval_batch_size", 16)
        use_dynamic_batching = worker_settings.get("use_dynamic_batching", False)
        max_tokens_batch = worker_settings.get("max_tokens_per_batch", 8192)

        # refine controls
        use_refine_predict = bool(worker_settings.get("use_refine_predict", False))
        refine_steps = int(worker_settings.get("refine_steps", 2))
        refine_num_beams = int(worker_settings.get("refine_num_beams", 1))
        refine_temperature = float(worker_settings.get("refine_temperature", 0.0))
        refine_top_k = worker_settings.get("refine_top_k", None)
        refine_top_p = worker_settings.get("refine_top_p", None)
        refine_max_generation_length = int(worker_settings.get("refine_max_generation_length", worker_settings.get("max_generation_length", 600)))
        refine_max_input_length = int(worker_settings.get("refine_max_input_length", worker_settings.get("max_input_length", 2048)))
        refine_use_mixed_precision = bool(worker_settings.get("refine_use_mixed_precision", worker_settings.get("use_mixed_precision_inference", False)))
        refine_max_length = int(worker_settings.get("max_length", 4096))
        refine_stop_if_stable_for = int(worker_settings.get("refine_stop_if_stable_for", 0))
        refine_mode_b_enable = bool(worker_settings.get("refine_mode_b_enable", False))
        refine_mode_b_init = str(worker_settings.get("refine_mode_b_init", "zero_shot") or "zero_shot")
        if use_refine_predict:
            logger.info(
                f"[Rank {rank}] Refine inference enabled: steps={refine_steps}, beams={refine_num_beams},"
                f" temp={refine_temperature}, top_k={refine_top_k}, top_p={refine_top_p},"
                f" stable_for={refine_stop_if_stable_for}, mode_b={'on' if refine_mode_b_enable else 'off'} (init={refine_mode_b_init})."
            )
        else:
            logger.info(f"[Rank {rank}] Refine inference disabled for this worker.")
        refine_batches = 0
        refine_predictions = 0
        refine_failures = 0

        worker_predictions_map = {}
        items = list(infer_data.items())

        if rank == 0:
            logger.info(f"[Rank 0] Starting inference on {len(items)} tasks...")
            iterator = tqdm.tqdm(items, desc="Rank 0 Processing", unit="task", disable=False)
        else:
            logger.info(f"[Rank {rank}] Starting inference on {len(items)} tasks...")
            iterator = items

        for task_idx, (task_key, task_data) in enumerate(iterator):
            try:
                base_task_key = task_data.get("__original_task_key__", task_key)
                shard_idx = task_data.get("__shard_index__")
                display_key = (
                    f"{base_task_key}#shard{shard_idx}" if shard_idx is not None and base_task_key != task_key else task_key
                )

                aug_tasks = task_data.get("tasks", [])
                decs = task_data.get("decs", [])
                expand_f = worker_settings.get("expand_factor", 0.0)
                prune_f = worker_settings.get("prune_factor", 0.0)

                mixed_tasks, mixed_decs = mix_augms(aug_tasks, decs, expand_f, prune_f)
                if not mixed_tasks:
                    worker_predictions_map.setdefault(base_task_key, [])
                    continue

                enable_token_filtering = worker_settings.get("enable_token_filtering", True)
                filter_tokens_early = worker_settings.get("filter_tokens_early", True)
                max_input_length = worker_settings.get("max_input_length", 2048)

                items_to_batch, prompts_by_idx = [], {}
                for i, task in enumerate(mixed_tasks):
                    prompt = (makeprompt(task).rstrip() + " ")
                    prompts_by_idx[i] = prompt
                    if (not prompt) or ("[prompt_error]" in prompt):
                        logger.warning(f"[Rank {rank}] Invalid prompt for task {display_key}, aug {i}. Skipping.")
                        continue
                    if enable_token_filtering and not filter_tokens_early:
                        try:
                            plen = len(tokenizer(prompt, truncation=False, padding=False)["input_ids"])
                            if plen > max_input_length:
                                logger.warning(
                                    f"[Rank {rank}] Prompt too long ({plen}>{max_input_length}) task {display_key}, aug {i}. Skipping."
                                )
                                continue
                        except Exception as e:
                            logger.warning(
                                f"[Rank {rank}] Prompt length check failed task {display_key}, aug {i}: {e}. Including."
                            )
                    items_to_batch.append((task, prompt, i))

                if not items_to_batch:
                    logger.warning(f"[Rank {rank}] No valid prompts to batch for task {display_key}.")
                    worker_predictions_map.setdefault(base_task_key, [])
                    continue

                # make batches (dynamic or fixed)
                batches = (
                    dynamic_batch_worker(items_to_batch, max_tokens_batch)
                    if use_dynamic_batching
                    else [items_to_batch[i : i + eval_batch_size] for i in range(0, len(items_to_batch), eval_batch_size)]
                )

                # gather raw results in original aug order
                ordered = [None] * len(mixed_tasks)
                batch_iter = batches
                if rank == 0:
                    try:
                        batch_iter = tqdm.tqdm(
                            batches, desc=f"Batches for {display_key}", unit="batch", total=len(batches)
                        )
                    except Exception:
                        pass

                for batch in batch_iter:
                    if not batch:
                        continue
                    prompts = [p for _, p, _ in batch]
                    orig_idx = [i for _, _, i in batch]
                    texts_batch = multipredict_adaptive(
                        model,
                        tokenizer,
                        device,
                        prompts,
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
                        model_type=model_type,
                        is_causal_lm=worker_settings.get("is_causal_lm", False),
                        max_length=worker_settings.get("max_length", 4096),
                    )

                    # -------------------- Optional refine pass (seq2seq/causal) --------------------
                    if use_refine_predict:
                        try:
                            draft_groups = [outs if isinstance(outs, list) else [] for outs in texts_batch]
                            cand_total = sum(len(outs) for outs in draft_groups if outs)
                            if cand_total:
                                refine_batches += 1
                                refine_predictions += cand_total
                                refined = refine_predict_iterative_batch(
                                    model,
                                    tokenizer,
                                    device,
                                    prompts,
                                    draft_groups,
                                    steps=refine_steps,
                                    num_beams=refine_num_beams,
                                    temperature=refine_temperature,
                                    top_k=refine_top_k,
                                    top_p=refine_top_p,
                                    max_generation_length=refine_max_generation_length,
                                    max_input_length=refine_max_input_length,
                                    use_mixed_precision=refine_use_mixed_precision,
                                    model_type=model_type,
                                    is_causal_lm=worker_settings.get("is_causal_lm", False) or (model_type == "causal_lm"),
                                    max_length=refine_max_length,
                                    stop_if_stable_for=refine_stop_if_stable_for,
                                    mode_b_enabled=refine_mode_b_enable,
                                    mode_b_init=refine_mode_b_init,
                                )
                                texts_batch = refined
                        except Exception as e:
                            refine_failures += 1
                            logger.warning(f"[Rank {rank}] Refine pass failed; using drafts. Error: {e}", exc_info=True)
                    # -----------------------------------------------------------------------------

                    for k, idx in enumerate(orig_idx):
                        ordered[idx] = texts_batch[k] if k < len(texts_batch) else [""] * min(
                            worker_settings.get("num_return_sequences", 1), worker_settings.get("num_beams", 1)
                        )

                results = []
                for i in range(len(mixed_tasks)):
                    texts = ordered[i]
                    if texts is None:
                        continue
                    results.append({"prompt": prompts_by_idx.get(i, "PROMPT_NOT_AVAILABLE"), "texts": texts, "decoder": mixed_decs[i]})

                skipped_after = sum(x is None for x in ordered)
                if skipped_after:
                    logger.warning(
                        f"[Rank {rank}] {skipped_after} augmentations for task {display_key} produced no outputs."
                    )

                worker_predictions_map.setdefault(base_task_key, []).extend(results)
            except Exception as e:
                logger.error(f"[Worker Rank {rank}] Error task_key {display_key}: {e}", exc_info=True)
                worker_predictions_map.setdefault(base_task_key, [])
            finally:
                if torch.cuda.is_available():
                    empty_cache()

        if use_refine_predict:
            total_iter = refine_batches * max(0, refine_steps)
            logger.info(
                f"[Rank {rank}] Refine summary: batches={refine_batches}, candidates={refine_predictions},"
                f" total_iterations={total_iter}, failures={refine_failures}."
            )
        logger.info(f"[Rank {rank}] Inference completed. Processed {len(worker_predictions_map)} task keys.")
        return_dict_mp[rank] = worker_predictions_map
    except Exception as e:
        etype, emsg = type(e).__name__, str(e)
        logger.error(f"🔴 [Worker Rank {rank}] CRITICAL FAILURE: {e}", exc_info=True)
        if any(s in emsg for s in ("CUDA", "out of memory", "oom")):
            logger.error(f"🔴 [Worker Rank {rank}] GPU/CUDA ERROR")
        elif any(s in emsg.lower() for s in ("nccl", "distributed")):
            logger.error(f"🔴 [Worker Rank {rank}] DISTRIBUTED ERROR")
        elif any(s in emsg.lower() for s in ("timeout", "signal")):
            logger.error(f"🔴 [Worker Rank {rank}] TIMEOUT ERROR")
        elif any(s in emsg.lower() for s in ("spawn", "process")):
            logger.error(f"🔴 [Worker Rank {rank}] PROCESS ERROR")
        return_dict_mp[rank] = {
            "__worker_failure__": True,
            "__error_message__": emsg,
            "__error_type__": etype,
            "__rank__": rank,
            "__gpu_count__": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()
