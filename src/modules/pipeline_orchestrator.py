"""Pipeline orchestration helpers extracted from `src/main.py`."""

from __future__ import annotations

from contextlib import suppress
import csv
from dataclasses import dataclass, field
import gc
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
from typing import Any

import pandas as pd

from . import config
from .confidence_filter import apply_confidence_filter
from .config import *  # noqa: F403
from .config import RunLogger, get_ensemble_settings, get_nested_setting, get_scaling_settings
from .config import run_logging as _run_logging
from .data_loader import load_data
from .dataset_generator import make_datasets, prep_ttt_dataset
from .distributed_executor import predict_distributed, train_distributed
from .grid_refine_uncertainty import FINAL_PREFIX, REFINE_ANSWER_PREFIX, SEP
from .grid_utils import grid_to_string, is_valid_prediction, output_to_grid
from .refine_utils import build_refine_prompt
from .scaling_logging import SCALING_CSV_COLUMNS, PhaseContext, ScalingMetricsCollector, resolve_task_log_dir
from .scaling_utils import (
    _evaluate_ood_panel,
    build_ttft_task_rows,
    collect_device_summary,
    collect_repo_state,
    export_scaling_artifacts,
    finalize_pretrain_scaling,
    load_ood_panel,
    run_scaling_inference_phase,
)
from .scoring import get_solutions_path, score_if_solutions_available
from .session_logger import finalize_session_logger, get_session_logger, initialize_session_logger
from .submission_handler import make_submission
from .transformations import apply_decoder_description


try:
    from .utils import (
        average_model_weights,
        cleanup_directories,
        cleanup_ensemble_models,
        debug_print,
        display_working_directory_contents,
        get_model_ensemble_paths,
        setup_kaggle_environment,
        setup_multiprocessing,
        validate_models_for_averaging,
    )
except ImportError:
    from .utils import (
        average_model_weights,
        cleanup_directories,
        cleanup_ensemble_models,
        display_working_directory_contents,
        get_model_ensemble_paths,
        setup_kaggle_environment,
        setup_multiprocessing,
        validate_models_for_averaging,
    )

    def debug_print(*args, **kwargs):
        if getattr(config, "DEBUG_MODE", False) or getattr(config, "VERBOSE_LOGGING", False):
            print(*args, **kwargs)


try:  # pragma: no cover - torch optional
    import torch  # type: ignore
except ImportError:  # pragma: no cover - gracefully degrade when torch missing
    torch = None

DISABLE_REFINEMENT = str(os.environ.get("DISABLE_REFINEMENT", "0")).strip().lower() in {"1", "true", "yes", "on"}


def _find_real_task_dir_for_pretrained():
    """Reuse shared resolver so pretrain logic stays consistent."""
    return resolve_task_log_dir()


# ======================================================================================
# Small utilities
# ======================================================================================
MODEL_FILE_PATTERNS = [
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.safetensors",
    "pytorch_model-*.safetensors",
    "model.safetensors",
    "model-*.safetensors",
    "model.bin",
    "flax_model.msgpack",
]


def _safe_gpu_clear() -> None:
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _directory_has_model_weights(directory: str | None) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    return any(glob.glob(os.path.join(directory, pattern)) for pattern in MODEL_FILE_PATTERNS)


def _estimate_global_batch(per_device_bs: int, grad_accum: int) -> int:
    world_size = 1
    try:
        env_ws = os.environ.get("WORLD_SIZE")
        if env_ws:
            world_size = max(1, int(env_ws))
        elif torch and torch.cuda.is_available():
            detected = torch.cuda.device_count()
            if detected:
                world_size = detected
    except Exception:  # pragma: no cover - defensive
        pass
    per_device_bs = max(1, int(per_device_bs or 1))
    grad_accum = max(1, int(grad_accum or 1))
    return max(1, per_device_bs * grad_accum * world_size)


def _apply_pretraining_step_budget(args: dict, dataset_len: int, explicit_steps: int | None) -> int:
    if explicit_steps and explicit_steps > 0:
        args["max_steps"] = int(explicit_steps)
        return int(explicit_steps)
    if dataset_len <= 0:
        return 0
    per_device = int(args.get("per_device_train_batch_size", 1) or 1)
    grad_accum = int(args.get("gradient_accumulation_steps", 1) or 1)
    global_batch = _estimate_global_batch(per_device, grad_accum)
    auto_steps = max(1, math.ceil(dataset_len / global_batch))
    args["max_steps"] = auto_steps
    return auto_steps


def _determine_save_steps(dataset_len: int, args: dict[str, Any], fallback: int | None = None) -> int:
    env_override = getattr(config, "SAVE_STEPS", None)
    base: int | None = None
    for candidate in (env_override, fallback):
        if candidate is None:
            continue
        try:
            candidate_int = int(candidate)
        except Exception:
            continue
        if candidate_int <= 0:
            continue
        base = max(1, candidate_int)
        break

    per_device = int(args.get("per_device_train_batch_size", 1) or 1)
    grad_accum = int(args.get("gradient_accumulation_steps", 1) or 1)
    global_batch = max(1, _estimate_global_batch(per_device, grad_accum))
    epochs_raw = args.get("num_train_epochs", 1)
    try:
        epochs = max(1, math.ceil(float(epochs_raw)))
    except Exception:
        epochs = 1
    total_updates = 1
    if dataset_len > 0:
        total_updates = max(1, math.ceil(dataset_len / global_batch) * epochs)

    if base is None:
        base = 1 if total_updates <= 1 else max(1, total_updates // 2)
    else:
        base = 1 if total_updates <= 1 else min(base, max(1, total_updates - 1))

    return max(1, base)


def _resolve_scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _get_setting(model_settings: dict, model_path: str, name: str, section: str | None = None, default=None):
    if section and section in model_settings and name in model_settings[section]:
        return _resolve_scalar(model_settings[section][name])
    if name in model_settings:
        return _resolve_scalar(model_settings[name])
    return _resolve_scalar(get_nested_setting(name, section, default, model_path))


def _select_mask_token_str(tokenizer) -> str:
    try:
        if hasattr(tokenizer, "mask_token") and tokenizer.mask_token:
            return str(tokenizer.mask_token)
        vocab = {}
        try:
            vocab = tokenizer.get_vocab() or {}
        except Exception:  # pragma: no cover - tokenizer quirks
            vocab = {}
        if "<mask>" in vocab:
            return "<mask>"
        if "<extra_id_0>" in vocab:
            return "<extra_id_0>"
    except Exception:  # pragma: no cover
        pass
    return "[MASK]"


def _mask_answer_text(
    ans: str,
    frac: float,
    add_confidence_masks: bool = False,
    *,
    tokenizer=None,
    mask_token_str: str | None = None,
) -> str:
    try:
        if not isinstance(ans, str):
            ans = str(ans)
        core = ans.strip()
        if core.endswith("."):  # retain older behaviour
            core = core[:-1].rstrip()
        try:
            tok = tokenizer if tokenizer is not None else None
            if tok is not None:
                mask_tok = mask_token_str or _select_mask_token_str(tok)
                tokens = tok(core, return_offsets_mapping=True, add_special_tokens=False)
                offsets = tokens.get("offset_mapping") or []
                token_ids = tokens.get("input_ids") or []
                keep = []
                for idx, offset in enumerate(offsets):
                    span = core[offset[0] : offset[1]]
                    if not span.strip():
                        keep.append(span)
                        continue
                    if len(token_ids) <= idx:
                        keep.append(span)
                        continue
                    if frac <= 0:
                        keep.append(span)
                        continue
                    if frac >= 1 or (idx % max(1, int(1 / frac)) == 0):
                        keep.append(mask_tok)
                    else:
                        keep.append(span)
                masked = " ".join(keep)
            else:
                words = core.split()
                if not words:
                    return core
                replace_every = max(1, int(1 / frac)) if frac > 0 else len(words) + 1
                masked_words = ["[MASK]" if (i % replace_every == 0) else w for i, w in enumerate(words)]
                masked = " ".join(masked_words)
            if add_confidence_masks:
                masked = f"[CONF=LOW] {masked}"
            return masked
        except Exception:  # pragma: no cover
            pass
        return core
    except Exception as exc:
        print(f"[Refine] Warning: mask failed: {exc}", file=sys.stderr)
        return ans


def _resolve_mask_fraction(refine_cfg: dict, default: float = 0.5) -> float:
    if refine_cfg is None:
        return default
    if "mask_fraction" in refine_cfg and refine_cfg.get("mask_fraction") is not None:
        try:
            return float(refine_cfg.get("mask_fraction"))
        except (TypeError, ValueError):
            pass
    start = refine_cfg.get("mask_frac_start")
    end = refine_cfg.get("mask_frac_end")
    try:
        if start is not None and end is not None:
            return float(start + end) / 2.0
        if start is not None:
            return float(start)
        if end is not None:
            return float(end)
    except (TypeError, ValueError):
        return default
    return default


def _normalize_window_tuple(value, default: tuple[int, ...] = (5, 4, 3, 2, 1)) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for v in value:
            try:
                iv = int(v)
            except (TypeError, ValueError):
                continue
            if iv > 0:
                out.append(iv)
        return tuple(out) if out else default
    try:
        iv = int(value)
        return (iv,) if iv > 0 else default
    except (TypeError, ValueError):
        return default


def _build_uncertainty_training_prompt(base_prompt: str, corrupted_answer: str) -> str:
    base = (base_prompt or "").rstrip()
    prompt = f"{base} {SEP} {REFINE_ANSWER_PREFIX} {corrupted_answer} {FINAL_PREFIX}"
    return re.sub(r"\s+", " ", prompt).strip()


def _select_uncertainty_training_spans_for_row(
    row_len: int,
    budget: int,
    windows: tuple[int, ...],
    rng: random.Random,
) -> list[tuple[int, int]]:
    if row_len <= 0 or budget <= 0:
        return []
    viable = [w for w in windows if 0 < w <= row_len]
    if not viable:
        viable = [min(3, max(1, row_len))]
    selected: list[tuple[int, int]] = []
    covered = 0
    for window in viable:
        positions = list(range(0, row_len - window + 1))
        rng.shuffle(positions)
        for start in positions:
            end = start + window
            if any(start < e and end > s for s, e in selected):
                continue
            if covered + window > budget:
                continue
            selected.append((start, end))
            covered += window
            if covered >= budget:
                break
        if covered >= budget:
            break
    if not selected:
        start = rng.randrange(0, row_len)
        selected = [(start, min(row_len, start + 1))]
    selected.sort(key=lambda span: span[0])
    return selected


def _apply_sentinels_to_row_for_training(
    row_str: str,
    spans: list[tuple[int, int]],
    sentinel_id: int,
) -> tuple[str, list[str], int, int]:
    pieces: list[str] = []
    targets: list[str] = []
    cursor = 0
    masked_digits = 0
    base_id = sentinel_id
    for start, end in spans:
        chunk = row_str[cursor:start]
        if chunk:
            pieces.append(chunk)
        pieces.append(f" <extra_id_{sentinel_id}> ")
        targets.append(f"<extra_id_{sentinel_id}>")
        segment = row_str[start:end]
        if segment:
            targets.append(segment)
            masked_digits += len(segment)
        sentinel_id += 1
        cursor = end
    if cursor < len(row_str):
        pieces.append(row_str[cursor:])
    corrupted = re.sub(r"\s+", " ", "".join(pieces)).strip()
    if not corrupted:
        corrupted = " ".join(f"<extra_id_{base_id + idx}>" for idx in range(len(spans))).strip()
    return corrupted, targets, sentinel_id, masked_digits


def _build_uncertainty_training_example(
    grid_str: str,
    *,
    mask_frac: float,
    windows: tuple[int, ...],
    rng: random.Random,
) -> tuple[str, str] | None:
    rows = [row for row in grid_str.split(" ") if row != ""]
    if not rows:
        return None
    total_digits = sum(len(row) for row in rows)
    if total_digits == 0:
        return None

    mask_frac = max(1e-3, min(mask_frac, 0.9))
    total_budget = max(1, round(mask_frac * total_digits))
    remaining_budget = total_budget

    corrupted_rows: list[str] = []
    target_parts: list[str] = []
    sentinel_id = 0

    for _idx, row in enumerate(rows):
        row_len = len(row)
        if row_len == 0:
            corrupted_rows.append(row)
            continue
        if remaining_budget <= 0:
            # No budget left; keep row as-is
            corrupted_rows.append(row)
            continue
        desired_row_budget = max(1, round(mask_frac * row_len))
        row_budget = min(row_len, min(remaining_budget, desired_row_budget))
        spans = _select_uncertainty_training_spans_for_row(row_len, row_budget, windows, rng)
        corrupted_row, row_targets, sentinel_id, masked_in_row = _apply_sentinels_to_row_for_training(
            row, spans, sentinel_id
        )
        corrupted_rows.append(corrupted_row)
        target_parts.extend(row_targets)
        remaining_budget = max(0, remaining_budget - masked_in_row)

    if not target_parts:
        # Fallback: mask first digit of first non-empty row
        first_row = rows[0]
        if first_row:
            corrupted_rows[0] = "<extra_id_0>"
            target_parts = ["<extra_id_0>", first_row[0], "<extra_id_1>"]
            sentinel_id = 1
            return " ".join(corrupted_rows).strip(), " ".join(target_parts).strip()
        return None

    target_parts.append(f"<extra_id_{sentinel_id}>")
    corrupted_text = " ".join(filter(None, corrupted_rows))
    corrupted_text = re.sub(r"\s+", " ", corrupted_text).strip()
    target_text = " ".join(part.strip() for part in target_parts if part)
    target_text = re.sub(r"\s+", " ", target_text).strip()
    return corrupted_text, target_text


def _apply_refine_training_mask(ttt_items, refine_cfg: dict, *, rng: random.Random, train_prob: float):
    tok = None
    mask_frac = _resolve_mask_fraction(refine_cfg, 0.5)
    add_conf = bool(refine_cfg.get("add_confidence_masks"))
    tokenizer_path = refine_cfg.get("tokenizer_path")
    if tokenizer_path and not USE_FLAX:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(tokenizer_path)
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[Refine] Unable to load tokenizer {tokenizer_path}: {exc}")
            tok = None
    mask_tok_str = _select_mask_token_str(tok) if tok is not None else None

    as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
    new_items = []
    for it in ttt_items:
        if as_dict:
            prompt = it.get("prompt")
            target = it.get("correct_answer") or it.get("target")
        else:
            prompt, target = it
        if target is None or rng.random() > train_prob:
            new_items.append(it)
            continue
        draft = _mask_answer_text(
            target,
            mask_frac,
            add_confidence_masks=add_conf,
            tokenizer=tok,
            mask_token_str=mask_tok_str,
        )
        refine_prompt = build_refine_prompt(prompt, draft)
        if as_dict:
            ne = dict(it)
            ne["prompt"] = refine_prompt
            new_items.append(ne)
        else:
            new_items.append((refine_prompt, target))
    return new_items


def _apply_refine_training_uncertainty(ttt_items, refine_cfg: dict, *, rng: random.Random, train_prob: float):
    unc_cfg = refine_cfg.get("uncertainty") or {}
    mask_frac = float(
        unc_cfg.get("train_mask_frac", unc_cfg.get("max_mask_frac", _resolve_mask_fraction(refine_cfg, 0.18)))
    )
    mask_frac = max(1e-3, min(mask_frac, 0.9))
    windows_raw = unc_cfg.get("train_windows") or unc_cfg.get("windows") or (5, 4, 3, 2, 1)
    windows = _normalize_window_tuple(windows_raw)

    as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
    new_items = []
    for it in ttt_items:
        if as_dict:
            prompt = it.get("prompt")
            target = it.get("correct_answer") or it.get("target")
        else:
            prompt, target = it
        if target is None or rng.random() > train_prob:
            new_items.append(it)
            continue
        grid = output_to_grid(target)
        if grid is None:
            new_items.append(it)
            continue
        grid_str = grid_to_string(grid)
        example = _build_uncertainty_training_example(
            grid_str,
            mask_frac=mask_frac,
            windows=windows,
            rng=rng,
        )
        if example is None:
            new_items.append(it)
            continue
        corrupted, target_text = example
        refine_prompt = _build_uncertainty_training_prompt(prompt, corrupted)
        if as_dict:
            ne = dict(it)
            ne["prompt"] = refine_prompt
            ne["target"] = target_text
            ne["correct_answer"] = target_text
            new_items.append(ne)
        else:
            new_items.append((refine_prompt, target_text))
    return new_items


def apply_refine_training(ttt_items, model_path_for_config: str):
    try:
        model_settings = config.MODEL_SETTINGS.get(model_path_for_config, {})
        refine_cfg = model_settings.get("training", {}).get("refine", {})
        if not refine_cfg or not refine_cfg.get("enabled"):
            return ttt_items
        train_prob = float(refine_cfg.get("train_prob", 1.0) or 0.0)
        train_prob = min(max(train_prob, 0.0), 1.0)
        seed = refine_cfg.get("seed")
        rng = random.Random(seed if isinstance(seed, int) else 0)
        mode_raw = refine_cfg.get("mode") or refine_cfg.get("strategy") or "mask"
        mode = str(mode_raw).strip().lower()
        if mode in {"uncertainty", "uncertainty_guided", "uncertainty-guided", "percentile"}:
            return _apply_refine_training_uncertainty(ttt_items, refine_cfg, rng=rng, train_prob=train_prob)
        return _apply_refine_training_mask(ttt_items, refine_cfg, rng=rng, train_prob=train_prob)
    except Exception as exc:
        if getattr(config, "DEBUG_MODE", False) or getattr(config, "VERBOSE_LOGGING", False):
            traceback.print_exc()
        print(f"[Refine] Warning: refine training transformation failed: {exc}", file=sys.stderr)
        return ttt_items


def select_refine_after_vote_source(model_paths: list[str], model_settings: dict) -> tuple[str | None, dict]:
    best = None
    best_priority = -1
    best_cfg = {}
    for path in model_paths:
        cfg = model_settings.get(path, {})
        refine_cfg = cfg.get("inference", {}).get("refine_after_vote", {})
        priority = refine_cfg.get("priority", 0)
        if priority > best_priority:
            best = path
            best_priority = priority
            best_cfg = refine_cfg
    return best, best_cfg


def resolve_refine_model_path(rfv_cfg: dict, default_model_path: str) -> str:
    return rfv_cfg.get("model_path") or default_model_path


def refine_after_vote_enhancement(
    aggregated_predictions: dict,
    all_task_data: dict,
    refine_model_path: str,
    *,
    top_k: int = 1,
    steps: int = 2,
    rfv_settings: dict | None = None,
):
    rfv_settings = rfv_settings or {}
    try:
        from .refine_runner import run_refine_after_vote  # type: ignore
    except ImportError:
        print("[Refine-After-Vote] Refine runner unavailable; skipping.")
        return None
    return run_refine_after_vote(
        aggregated_predictions,
        all_task_data,
        refine_model_path,
        top_k=top_k,
        steps=steps,
        settings=rfv_settings,
    )


def _apply_persistent_overrides(is_kaggle: bool) -> None:
    cfg_file = "/kaggle/working/notebook_config.json" if is_kaggle else "notebook_config.json"
    if os.path.exists(cfg_file):
        try:
            with open(cfg_file) as f:
                persistent = json.load(f)
            if "DATA_PATH" in persistent:
                config.DATA_PATH = persistent["DATA_PATH"]
                print(f"📁 Applied persistent DATA_PATH: {persistent['DATA_PATH']}")
        except Exception as exc:
            print(f"⚠️ Failed to load persistent config: {exc}")
    if os.getenv("ARC_DATA_PATH"):
        config.DATA_PATH = os.getenv("ARC_DATA_PATH")
        print(f"🌍 Applied environment DATA_PATH: {os.getenv('ARC_DATA_PATH')}")
    mp_env = os.getenv("MODEL_PATHS")
    if mp_env:
        try:
            mps = (
                json.loads(mp_env)
                if mp_env.strip().startswith("[")
                else [p.strip() for p in mp_env.split(",") if p.strip()]
            )
            if mps:
                config.MODEL_PATHS[:] = mps
                print(f"🌍 Applied environment MODEL_PATHS: {config.MODEL_PATHS}")
        except Exception as exc:
            print(f"⚠️ Failed to parse MODEL_PATHS env var: {exc}")


def _enable_test_mode_and_overrides(reason: str) -> None:
    global TEST_MODE
    TEST_MODE = True
    for mpath in config.MODEL_SETTINGS:
        if "training" in config.MODEL_SETTINGS[mpath]:
            tr = config.MODEL_SETTINGS[mpath]["training"]
            tr["target_total_ttt_items"] = TEST_MODE_TTT_ITEMS
        if "inference" in config.MODEL_SETTINGS[mpath]:
            config.MODEL_SETTINGS[mpath]["inference"]["target_total_inference_items"] = TEST_MODE_INFERENCE_ITEMS
    config.DATA_PATH = config.get_data_path()
    print(f"🧪 TEST_MODE enabled ({reason})")


def _maybe_enable_test_mode_via_env_or_taskid() -> None:
    env_flag = os.getenv("TEST_MODE")
    if env_flag is not None:
        if env_flag.strip().lower() in ("true", "1", "yes", "t", "y"):
            _enable_test_mode_and_overrides("env var")
        return
    detect_id_flag = os.getenv("DETECT_TEST_MODE_ID")
    if detect_id_flag is not None and detect_id_flag.strip().lower() in ("false", "0", "no", "f", "n"):
        return
    try:
        with open(DATA_PATH) as f:
            ch = json.load(f)
        if "00576224" in ch:
            _enable_test_mode_and_overrides("found task 00576224 in challenges file")
    except Exception as exc:
        print(f"Warning: Could not check for task ID 00576224: {exc}")


def build_inference_settings(model_settings: dict, model_path: str, airv_enabled: bool) -> dict:
    s = {}
    for k in [
        "eval_batch_size",
        "num_beams",
        "num_return_sequences",
        "top_k",
        "top_p",
        "temperature",
        "max_generation_length",
        "use_mixed_precision_inference",
        "use_diverse_beam_search",
        "diverse_num_groups",
        "diverse_penalty",
    ]:
        v = _get_setting(model_settings, model_path, k, "inference")
        if v is not None:
            s[k] = v
    max_input_len = _get_setting(model_settings, model_path, "max_input_length", "general")
    if max_input_len is not None:
        s["max_input_length"] = max_input_len
    s.update(
        {
            "use_torch_compile": _get_setting(model_settings, model_path, "use_torch_compile", "training", False),
            "expand_factor": EXPAND_FACTOR if airv_enabled else 0.0,
            "prune_factor": PRUNE_FACTOR if airv_enabled else 0.0,
            "filter_tokens_early": _get_setting(model_settings, model_path, "filter_tokens_early", "general", True),
        }
    )
    for key in [
        "preview_interval_batches",
        "preview_max_samples",
        "preview_include_prompt_snippet",
        "preview_show_terminal_grid",
        "preview_snippet_chars",
        "preview_prompt_chars",
        "preview_all_ranks",
    ]:
        val = _get_setting(model_settings, model_path, key, "inference")
        if val is not None:
            s[key] = val
    try:
        tr_refine = (model_settings.get("training", {}) or {}).get("refine", {}) or {}
        inf_block = (model_settings.get("inference", {}) or {}).get("refine", {}) or {}
        if isinstance(inf_block, dict) and "during" in inf_block:
            during_cfg = inf_block.get("during") or {}
        else:
            during_cfg = inf_block if isinstance(inf_block, dict) else {}
        ref_cfg = {}
        if isinstance(tr_refine, dict):
            ref_cfg.update(tr_refine)
        if isinstance(during_cfg, dict):
            ref_cfg.update(during_cfg)
        if ref_cfg:
            enabled_val = ref_cfg.get("enabled")
            if enabled_val is None and "refine_during_inference" in ref_cfg:
                enabled_val = ref_cfg.get("refine_during_inference")
            if enabled_val is not None:
                s["use_refine_predict"] = bool(enabled_val)
            if "iterative_steps" in ref_cfg:
                s["refine_steps"] = ref_cfg["iterative_steps"]
            top_k_val = ref_cfg.get("top_k")
            if top_k_val is not None:
                s["refine_top_k"] = top_k_val
            mode_val = ref_cfg.get("mode") or ref_cfg.get("strategy")
            if mode_val is not None:
                s["refine_mode"] = str(mode_val)
            unc_params: dict[str, Any] = {}
            train_unc = tr_refine.get("uncertainty") if isinstance(tr_refine, dict) else None
            during_unc = during_cfg.get("uncertainty") if isinstance(during_cfg, dict) else None
            if isinstance(train_unc, dict):
                unc_params.update(train_unc)
            if isinstance(during_unc, dict):
                unc_params.update(during_unc)
            if unc_params:
                s["refine_uncertainty"] = unc_params
    except Exception:  # pragma: no cover - defensive against malformed configs
        pass
    solutions_path = get_solutions_path(DATA_PATH)
    if solutions_path:
        s["solutions_path"] = solutions_path
    return s


def log_empty_output_sample(task_key, aug_idx, text_idx, model_name, mp_inference, raw_text, prompt, context=""):
    try:
        logger = get_session_logger()
        if logger is None:
            return
        logger.log_empty_output_sample(
            task_id=task_key,
            augmentation_index=aug_idx,
            text_index=text_idx,
            model_name=model_name,
            used_mixed_precision=mp_inference,
            raw_text=raw_text,
            prompt_snippet=prompt[:500],
            context=context,
        )
    except Exception as exc:
        print(f"⚠️ Failed to log empty sample: {exc}")


def update_augmentation_stats(global_stats: dict, dataset_stats: dict) -> None:
    if not dataset_stats:
        return
    global_stats["total_augmentations_generated"] += dataset_stats.get("total_generated", 0)
    global_stats["successful_augmentations"] += dataset_stats.get("successful", 0)
    global_stats["failed_augmentations"] += dataset_stats.get("failed", 0)
    for k, v in dataset_stats.get("by_type", {}).items():
        global_stats["augmentation_type_breakdown"][k] = global_stats["augmentation_type_breakdown"].get(k, 0) + v


def _rebuild_aggregated_predictions(
    per_model_store: dict,
    model_ensemble_flags: list,
    upto_model_idx: int,
    all_task_keys: list,
) -> dict:
    agg = {k: [] for k in all_task_keys}
    for mi in range(0, upto_model_idx + 1):
        if mi not in per_model_store:
            continue
        include = model_ensemble_flags[mi] if mi < len(model_ensemble_flags) else True
        if not include and upto_model_idx > 0:
            continue
        for tk, grids in per_model_store[mi].items():
            if tk in agg and grids:
                agg[tk].extend(grids)
    return agg


def postprocess_predictions(
    raw_pred_complex: dict,
    model_basename: str,
    model_settings: dict,
    per_run_store: dict,
    per_model_store: dict,
    aggregated_store: dict,
    model_idx: int,
    run_idx: int,
    counters: dict,
    enable_self_ensemble: bool,
    enable_model_ensemble: bool,
    averaged_mode: bool = False,
):
    run_delta = {"raw_outputs": 0, "parsed_outputs": 0, "valid_outputs": 0}
    empty_delta = {
        "total_empty_outputs": 0,
        "zero_length_outputs": 0,
        "parsing_failed_outputs": 0,
        "mixed_precision_correlation": {
            "with_mp": 0,
            "without_mp": 0,
            "empty_with_mp": 0,
            "empty_without_mp": 0,
        },
        "by_task": {},
    }
    tgt_run = 0 if averaged_mode else run_idx
    if tgt_run not in per_run_store[model_idx]:
        per_run_store[model_idx][tgt_run] = {k: [] for k in aggregated_store}
    use_mp = _get_setting(model_settings, "", "use_mixed_precision_inference", "inference", True)
    run_contrib = {k: [] for k in aggregated_store}
    for task_key, aug_list in raw_pred_complex.items():
        if task_key not in aggregated_store:
            aggregated_store[task_key] = []
        final_grids_this_task = []
        for aug_idx, aug_res in enumerate(aug_list):
            texts = aug_res.get("texts", [])
            decoder = aug_res.get("decoder", {})
            prompt = aug_res.get("prompt", "PROMPT_NOT_AVAILABLE")
            for text_idx, txt in enumerate(texts):
                counters["total_raw"] += 1
                run_delta["raw_outputs"] += 1
                if use_mp:
                    empty_delta["mixed_precision_correlation"]["with_mp"] += 1
                else:
                    empty_delta["mixed_precision_correlation"]["without_mp"] += 1
                zero_len = len(txt.strip()) == 0
                if zero_len:
                    empty_delta["zero_length_outputs"] += 1
                parsed = output_to_grid(txt)
                if parsed is None:
                    empty_delta["total_empty_outputs"] += 1
                    if not zero_len:
                        empty_delta["parsing_failed_outputs"] += 1
                    empty_delta["by_task"][task_key] = empty_delta["by_task"].get(task_key, 0) + 1
                    if use_mp:
                        empty_delta["mixed_precision_correlation"]["empty_with_mp"] += 1
                    else:
                        empty_delta["mixed_precision_correlation"]["empty_without_mp"] += 1
                    if counters["empty_samples"] < counters["max_empty_samples"]:
                        tag = "(AVERAGED)" if averaged_mode else ""
                        log_empty_output_sample(
                            task_key, aug_idx, text_idx, model_basename, use_mp, txt, prompt, context=tag
                        )
                        counters["empty_samples"] += 1
                    if DEBUG_MODE or VERBOSE_LOGGING:
                        debug_print(
                            f"output_to_grid None for task {task_key} (aug {aug_idx}, text {text_idx}). "
                            f"Prompt: {prompt[:150]}... Raw: {txt[:150]}..."
                        )
                    continue
                counters["total_parsed"] += 1
                run_delta["parsed_outputs"] += 1

                def _extract_mixup_chain(dec):
                    if isinstance(dec, dict) and dec.get("type") == "mixup_combine":
                        return dec, None
                    if isinstance(dec, dict) and dec.get("type") == "chain":
                        seq = dec.get("sequence") or []
                        if seq and isinstance(seq[0], dict) and seq[0].get("type") == "mixup_combine":
                            return seq[0], (seq[1] if len(seq) > 1 else None)
                    return None, None

                mixc_dec, post_split_decoder = _extract_mixup_chain(decoder)
                if mixc_dec is not None:
                    try:
                        from .augmentation_framework import AugmentationManager

                        mgr = AugmentationManager()
                        aug = mgr.augmentations.get("mixup_combine")
                        if aug:
                            decoded_list, _ = aug.apply_decoder_multi_task(parsed, mixc_dec)
                        else:
                            decoded_list = []
                    except Exception as exc:
                        debug_print(f"mixup_combine multi-task decode failed: {exc}")
                        decoded_list = []
                    if not decoded_list:
                        continue
                    if post_split_decoder:
                        with suppress(Exception):
                            decoded_list = [
                                apply_decoder_description(g, post_split_decoder) for g in decoded_list
                            ]
                    split_keys = list(mixc_dec.get("task_keys") or [])
                    while len(split_keys) < len(decoded_list):
                        split_keys.append(None)
                    for i, grid_i in enumerate(decoded_list):
                        if not is_valid_prediction(grid_i):
                            continue
                        dest_key = split_keys[i] or task_key
                        counters["total_valid"] += 1
                        run_delta["valid_outputs"] += 1
                        per_run_store[model_idx][tgt_run][dest_key].append(grid_i)
                        if enable_self_ensemble:
                            per_model_store[model_idx][dest_key].append(grid_i)
                        else:
                            per_model_store[model_idx].setdefault(dest_key, []).append(grid_i)
                        if enable_model_ensemble:
                            aggregated_store[dest_key].append(grid_i)
                        run_contrib[dest_key].append(grid_i)
                    continue
                final_grid = apply_decoder_description(parsed, decoder)
                if not is_valid_prediction(final_grid):
                    if DEBUG_MODE or VERBOSE_LOGGING:
                        debug_print(f"Invalid decoded for {task_key} (aug {aug_idx}, text {text_idx}).")
                    continue
                counters["total_valid"] += 1
                run_delta["valid_outputs"] += 1
                final_grids_this_task.append(final_grid)
        per_run_store[model_idx][tgt_run][task_key].extend(final_grids_this_task)
        if enable_self_ensemble:
            per_model_store[model_idx][task_key].extend(final_grids_this_task)
        else:
            per_model_store[model_idx][task_key] = list(final_grids_this_task)
        if enable_model_ensemble:
            aggregated_store[task_key].extend(final_grids_this_task)
        run_contrib[task_key].extend(final_grids_this_task)
    return run_delta, empty_delta, run_contrib


# ======================================================================================
# Pipeline orchestrator
# ======================================================================================


@dataclass
class TaskLoadResult:
    all_task_data: dict[str, Any]
    submission_keys: list[str]
    loaded_keys: list[str]
    active_keys: list[str]


@dataclass
class PipelineState:
    aggregated_predictions: dict[str, list[Any]]
    counters: dict[str, Any]
    global_aug_stats: dict[str, Any]
    global_filter_stats: dict[str, Any]
    per_run_predictions: dict[int, dict[int, dict[str, list[Any]]]]
    per_model_predictions: dict[int, dict[str, list[Any]]]
    model_paths_for_tracking: list[str]
    model_ensemble_flags: list[bool]
    last_score: float = 0.0
    last_solved: int = 0
    progress_log: list[dict[str, Any]] = field(default_factory=list)
    error_tracker: dict[str, Any] = field(default_factory=dict)
    refine_stage_info: dict[str, Any] | None = None


@dataclass
class RuntimeContext:
    start_time: float
    session_logger: Any
    run_logger: RunLogger
    is_kaggle: bool
    repo_state: dict[str, Any] = field(default_factory=dict)
    device_summary: dict[str, Any] = field(default_factory=dict)
    scaling_collector: ScalingMetricsCollector | None = None
    world_size: int = 1


def initialize_environment(start_time: float) -> RuntimeContext:
    """Setup session logging, environment, and run logger."""
    print("=" * 70 + "\nARC Prize 2025 Solution - MindsAI Team\nAuthors: Jack Cole, Dries Smit\n" + "=" * 70)
    session_logger = initialize_session_logger()
    session_logger.log_custom_event("session_start", "Starting ARC Prize 2025 solution execution")
    _, is_kaggle = setup_kaggle_environment()
    if is_kaggle:
        display_working_directory_contents()
        session_logger.log_custom_event("environment", "Kaggle")
        os.makedirs("/kaggle/working", exist_ok=True)
    else:
        session_logger.log_custom_event("environment", "Local")

    run_logger = RunLogger()
    print(f"🎯 Starting: {RUN_TITLE} | 🆔 Run ID: {run_logger.run_id}")
    session_logger.log_custom_event("run_id", f"Run ID: {run_logger.run_id}")
    _run_logging.current_run_logger = run_logger
    config.current_run_logger = run_logger
    _apply_persistent_overrides(is_kaggle)
    _maybe_enable_test_mode_via_env_or_taskid()
    setup_multiprocessing()

    return RuntimeContext(
        start_time=start_time,
        session_logger=session_logger,
        run_logger=run_logger,
        is_kaggle=is_kaggle,
    )


def load_tasks(runtime: RuntimeContext) -> TaskLoadResult:
    if TEST_MODE:
        print("TEST_MODE: Loading all challenges for submission, subset for processing...")
        all_complete = load_data(DATA_PATH, limit=None)
        if TEST_MODE_TASK_IDS:
            all_proc = load_data(DATA_PATH, task_ids=TEST_MODE_TASK_IDS)
        else:
            all_proc = load_data(DATA_PATH, limit=TEST_MODE_NUM_TASKS, random_seed=42)
        submission_keys = list(all_complete.keys())
        loaded_keys = list(all_proc.keys())
        all_task_data = all_proc
    else:
        all_task_data = load_data(DATA_PATH, limit=None)
        submission_keys = loaded_keys = list(all_task_data.keys())
    active_keys = list(loaded_keys)
    if all_task_data:
        print("Creating initial submission file...")
        make_submission({k: [] for k in submission_keys}, submission_keys, SUBMISSION_PATH)
    return TaskLoadResult(
        all_task_data=all_task_data,
        submission_keys=submission_keys,
        loaded_keys=loaded_keys,
        active_keys=active_keys,
    )


def prepare_initial_state(tasks: TaskLoadResult) -> PipelineState:
    return PipelineState(
        aggregated_predictions={k: [] for k in tasks.submission_keys},
        counters={
            "total_raw": 0,
            "total_parsed": 0,
            "total_valid": 0,
            "empty_samples": 0,
            "max_empty_samples": 5,
        },
        global_aug_stats={
            "total_augmentations_generated": 0,
            "successful_augmentations": 0,
            "failed_augmentations": 0,
            "augmentation_type_breakdown": {},
        },
        global_filter_stats={
            "total_filtering_calls": 0,
            "total_tasks_filtered": 0,
            "total_correct_filtered": 0,
            "total_remaining_tasks": 0,
            "total_correct_remaining": 0,
            "filtering_history": [],
        },
        per_run_predictions={},
        per_model_predictions={},
        model_paths_for_tracking=[],
        model_ensemble_flags=[],
        error_tracker={
            "training_errors": [],
            "inference_errors": [],
            "total_training_attempts": 0,
            "total_inference_attempts": 0,
            "current_run_errors": [],
        },
    )


def prepare_scaling(runtime: RuntimeContext) -> None:
    runtime.repo_state = collect_repo_state()
    runtime.device_summary = collect_device_summary(torch)
    runtime.scaling_collector = None
    print(f"🔍 Debug: SCALING_ENABLED={SCALING_ENABLED} (type: {type(SCALING_ENABLED)})")
    print(f"🔍 Debug: SCALING_ENABLED env var='{os.environ.get('SCALING_ENABLED', 'NOT_SET')}'")
    if SCALING_ENABLED:
        try:
            runtime.scaling_collector = ScalingMetricsCollector()
            print("✅ Scaling metrics collector initialized successfully")
        except Exception as exc:
            print(f"⚠️ Scaling metrics collector initialization failed: {exc}")
            runtime.scaling_collector = None
    else:
        print(f"⚠️ Scaling disabled: SCALING_ENABLED={SCALING_ENABLED}")
    world_size_env = os.environ.get("WORLD_SIZE")
    try:
        runtime.world_size = (
            int(world_size_env)
            if world_size_env
            else (torch.cuda.device_count() if torch and torch.cuda.is_available() else 1)
        )
    except Exception:
        runtime.world_size = 1


def process_models(runtime: RuntimeContext, tasks: TaskLoadResult, state: PipelineState) -> None:
    print(
        f"Starting main loop with {len(MODEL_PATHS)} model(s). "
        f"Total tasks loaded: {len(tasks.loaded_keys)}. Test mode: {TEST_MODE}."
    )
    for model_idx, model_path_current in enumerate(MODEL_PATHS):
        if (time.time() - runtime.start_time + BUFFER_TIME) >= TOTAL_TIME:
            print("Time limit approaching. Stopping.", file=sys.stderr)
            break
        _process_single_model(runtime, tasks, state, model_idx, model_path_current)


def _process_single_model(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    model_idx: int,
    model_path_current: str,
) -> None:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    scaling_collector = runtime.scaling_collector
    repo_state = runtime.repo_state
    device_summary = runtime.device_summary
    world_size = runtime.world_size
    start_time = runtime.start_time
    aggregated_predictions = state.aggregated_predictions
    per_run_predictions = state.per_run_predictions
    per_model_predictions = state.per_model_predictions
    model_paths_for_tracking = state.model_paths_for_tracking
    model_ensemble_flags = state.model_ensemble_flags
    counters = state.counters
    global_aug_stats = state.global_aug_stats
    global_filter_stats = state.global_filter_stats
    progress_log = state.progress_log
    error_tracker = state.error_tracker
    last_score = state.last_score
    last_solved = state.last_solved
    active_task_keys = tasks.active_keys
    all_task_data = tasks.all_task_data
    all_task_keys_for_submission = tasks.submission_keys
    all_task_keys_loaded = tasks.loaded_keys

    model_basename = os.path.basename(model_path_current)
    current_model_settings = MODEL_SETTINGS.get(model_path_current, {})
    logged_model_idx = run_logger.log_model_start(model_path_current, current_model_settings)
    session_logger.log_model_usage(model_basename, current_model_settings)

    def _S(name, section=None, default=None):
        return _get_setting(current_model_settings, model_path_current, name, section, default)

    model_type = _S("model_type", "general", "seq2seq")
    is_causal = model_type == "causal_lm"
    ttt_enabled = _S("ttt_enabled", "general", True) and GLOBAL_TTT_ENABLED
    airv_enabled = _S("airv_enabled", "general", True)
    num_runs = _S("self_ensemble_count", "training", 1)
    task_group_size = _S("task_group_size", "training", None)
    model_avg = _S("model_averaging", "training", False)
    ens = get_ensemble_settings(model_path_current)
    scaling_settings = get_scaling_settings(model_path_current)
    model_scaling_enabled = bool(
        SCALING_ENABLED or (scaling_settings.get("enabled_default") if isinstance(scaling_settings, dict) else False)
    )
    print(
        "🔍 Debug: "
        f"model_scaling_enabled={model_scaling_enabled}, "
        f"SCALING_ENABLED={SCALING_ENABLED}, "
        f"scaling_settings={scaling_settings}"
    )
    print(f"🔍 Debug: scaling_collector is {'None' if scaling_collector is None else 'initialized'}")
    zero_shot_logged = False
    airv_only_logged = False
    ttft_only_logged = False
    ood_panel_info = None
    if model_scaling_enabled:
        ood_panel_cfg = scaling_settings.get("ood_panel") if isinstance(scaling_settings, dict) else {}
        if isinstance(ood_panel_cfg, dict) and ood_panel_cfg.get("enabled"):
            ood_panel_info = load_ood_panel(ood_panel_cfg)
    ttft_phase_context = None
    ttft_train_metrics: dict[str, Any] | None = None
    if model_scaling_enabled and scaling_collector is not None:
        try:
            ttft_phase_context = PhaseContext(
                run_logger.run_id,
                "ttft_airv",
                {
                    "model_name": model_basename,
                    "scaling_enabled": True,
                },
                time_start=time.time(),
            )
            scaling_collector.start_phase(ttft_phase_context)
        except Exception as exc:
            print(f"⚠️ Scaling phase start failed: {exc}")
            ttft_phase_context = None
    enable_self_ens = ens["enable_self_ensemble"]
    enable_model_ens = ens["enable_model_ensemble"]
    enable_run_tracking = ens["enable_run_tracking"]
    iterative_ens = ens.get("iterative_ensemble_mode", False)
    model_ensemble_flags.append(bool(enable_model_ens))
    model_banner = (
        "\n"
        + "=" * 70
        + f"\n🚀 {RUN_TITLE}"
        + f"\n📍 Model {model_idx + 1}/{len(MODEL_PATHS)}: {model_basename}"
        + f"\n Type: {model_type.upper()} ({'decoder-only' if is_causal else 'encoder-decoder'})"
        + f"\n TTT: {ttt_enabled}, AIRV: {airv_enabled}, Self-Ensemble Runs: {num_runs}"
    )
    print(model_banner)
    if task_group_size is not None:
        print(f" Task Group Size: {task_group_size}")
    print(
        f" Model Averaging: {model_avg}\n Ensemble: Self={enable_self_ens}, "
        f"Model={enable_model_ens}, RunTrack={enable_run_tracking}"
    )
    if iterative_ens:
        print(f" Iterative Ensemble Mode: ENABLED (fine-tuned reuse at {RELOAD_PATH})")
    if is_causal:
        print(f" Max Length: {_S('max_length', 'general', 4096)}")
    else:
        print(
            f" Max Input/Target: {_S('max_input_length', 'general', 2048)}, {_S('max_target_length', 'general', 512)}"
        )
    print("=" * 70)
    model_paths_for_tracking.append(model_path_current)
    per_run_predictions[model_idx] = {}
    per_model_predictions[model_idx] = {k: [] for k in all_task_keys_for_submission}
    model_task_groups = None
    grouping_total = None
    alt_state = {"next_use_original": True}

    # ------------------------------------------------------------------
    # Optional: simple pretraining phase (per-model) before everything.
    # If a pretraining file is specified in the model settings, we run a
    # single training pass on that data and switch the base model path to
    # the newly saved weights. The file should have 'prompt' and
    # 'correct_answer' columns already formatted for the model.
    # GPU-only (skipped on TPU/Flax).
    # ------------------------------------------------------------------
    try:
        # Support either a single file, or a directory of pretraining files
        pretrain_file = (
            _S("pretrain_file", "training")
            or _S("pretraining_file", "training")
            or _S("pretrain_file", None)
            or _S("pretraining_file", None)
        )
        pretrain_dir = (
            _S("pretrain_dir", "training")
            or os.environ.get("PRETRAINING_DATA_DIR")
            or os.environ.get("PRETRAIN_DIR")
            or os.environ.get("PRETRAIN_DATA_DIR")
        )
        pretraining_steps = _S("pretraining_steps", "training") or os.environ.get("PRETRAINING_STEPS")
        if isinstance(pretraining_steps, str):
            try:
                pretraining_steps = int(pretraining_steps)
            except Exception:
                pretraining_steps = None

        def _truthy_env(val) -> bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() in ("1", "true", "yes", "on")
            return bool(val)

        def _coerce_int(val):
            if val is None:
                return None
            try:
                return int(val)
            except (TypeError, ValueError):
                return None

        did_rearc_pretrain = False
        rearc_cfg = _S("rearc_pretraining", "training") or {}
        env_toggle = os.environ.get("RE_ARC_PRETRAIN") or os.environ.get("REARC_PRETRAIN")
        if env_toggle is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["enabled"] = _truthy_env(env_toggle)
        env_include = os.environ.get("RE_ARC_INCLUDE_DATASETS") or os.environ.get("REARC_INCLUDE_DATASETS")
        env_exclude = os.environ.get("RE_ARC_EXCLUDE_DATASETS") or os.environ.get("REARC_EXCLUDE_DATASETS")
        env_limit = os.environ.get("RE_ARC_PUZZLE_LIMIT") or os.environ.get("REARC_PUZZLE_LIMIT")
        env_record_limit = os.environ.get("RE_ARC_RECORD_LIMIT") or os.environ.get("REARC_RECORD_LIMIT")
        env_seed = os.environ.get("RE_ARC_SEED") or os.environ.get("REARC_SEED")
        env_shuffle = os.environ.get("RE_ARC_SHUFFLE") or os.environ.get("REARC_SHUFFLE")
        env_use_generators = os.environ.get("RE_ARC_USE_GENERATORS") or os.environ.get("REARC_USE_GENERATORS")
        env_augment = os.environ.get("RE_ARC_AUGMENT") or os.environ.get("REARC_AUGMENT")
        env_train_only = os.environ.get("RE_ARC_TRAIN_ONLY") or os.environ.get("REARC_TRAIN_ONLY")
        env_max_examples = os.environ.get("RE_ARC_MAX_EXAMPLES") or os.environ.get("REARC_MAX_EXAMPLES")
        env_min_examples = os.environ.get("RE_ARC_MIN_EXAMPLES") or os.environ.get("REARC_MIN_EXAMPLES")
        env_epochs = os.environ.get("RE_ARC_EPOCHS") or os.environ.get("REARC_EPOCHS")
        if env_include:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["include"] = env_include
        if env_exclude:
            rearc_cfg = dict(rearc_cfg)
            if env_include:
                print("⚠️ Ignoring RE_ARC_EXCLUDE_DATASETS because include list is provided.")
            else:
                rearc_cfg["exclude"] = env_exclude
        if env_limit is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["limit"] = _coerce_int(env_limit)
        if env_record_limit is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["record_limit"] = _coerce_int(env_record_limit)
        if env_seed is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["seed"] = _coerce_int(env_seed)
        if env_shuffle is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["shuffle"] = _truthy_env(env_shuffle)
        if env_use_generators is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["use_generators"] = _truthy_env(env_use_generators)
        if env_augment is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["augment"] = _truthy_env(env_augment)
        if env_train_only is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["train_only"] = _truthy_env(env_train_only)
        if env_max_examples is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["max_examples_per_puzzle"] = _coerce_int(env_max_examples)
        if env_min_examples is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["min_examples_per_puzzle"] = _coerce_int(env_min_examples)
        if env_epochs is not None:
            rearc_cfg = dict(rearc_cfg)
            rearc_cfg["epochs"] = _coerce_int(env_epochs)

        if rearc_cfg.get("enabled") and not USE_FLAX:
            try:
                from datasets import Dataset as _HFDataset  # type: ignore

                from .rearc_pretraining import build_rearc_pretrain_records

                max_examples = _coerce_int(rearc_cfg.get("max_examples_per_puzzle"))
                if not max_examples or max_examples <= 0:
                    max_examples = 4
                min_examples = _coerce_int(rearc_cfg.get("min_examples_per_puzzle"))
                if not min_examples or min_examples <= 0:
                    min_examples = 2
                shuffle_val = rearc_cfg.get("shuffle")
                use_generators_val = rearc_cfg.get("use_generators")
                augment_val = rearc_cfg.get("augment")
                train_only_val = rearc_cfg.get("train_only")
                epochs_val = _coerce_int(rearc_cfg.get("epochs"))
                shuffle_flag = True if shuffle_val is None else _truthy_env(shuffle_val)
                use_generators_flag = False if use_generators_val is None else _truthy_env(use_generators_val)
                augment_flag = False if augment_val is None else _truthy_env(augment_val)
                train_only_flag = False if train_only_val is None else _truthy_env(train_only_val)
                if epochs_val is not None and epochs_val <= 0:
                    epochs_val = None
                records = build_rearc_pretrain_records(
                    include=rearc_cfg.get("include"),
                    exclude=rearc_cfg.get("exclude"),
                    repo_path=rearc_cfg.get("repo_path"),
                    shuffle=shuffle_flag,
                    use_generators=use_generators_flag,
                    augment=augment_flag,
                    seed=_coerce_int(rearc_cfg.get("seed")),
                    limit=_coerce_int(rearc_cfg.get("limit")),
                    max_examples_per_puzzle=max_examples,
                    min_examples_per_puzzle=min_examples,
                    train_only=train_only_flag,
                    epochs=epochs_val,
                )
            except Exception as rearc_err:
                print(f"⚠️ RE-ARC pretraining skipped: {rearc_err}")
                records = []
            if records:
                record_limit = _coerce_int(rearc_cfg.get("record_limit"))
                if record_limit and record_limit > 0:
                    records = records[:record_limit]
                df_pt = pd.DataFrame.from_records(records)
                missing = {"prompt", "correct_answer"} - set(df_pt.columns)
                if missing:
                    print(f"⚠️ RE-ARC dataset missing columns: {missing}. Skipping.")
                else:
                    before = len(df_pt)
                    df_pt = df_pt[["prompt", "correct_answer"]].dropna().drop_duplicates()
                    if record_limit and record_limit > 0:
                        df_pt = df_pt.head(record_limit)
                    after = len(df_pt)
                    if after < before:
                        print(f" RE-ARC dataset cleanup: {before} -> {after} rows")
                    if after == 0:
                        print("⚠️ RE-ARC pretraining dataset is empty after cleanup. Skipping.")
                    else:
                        did_rearc_pretrain = True
                        pre_dir_base = os.environ.get("ARC_PRETRAINED_DIR")
                        if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                            pre_dir_root = os.path.join(pre_dir_base)
                        else:
                            # Fallback: try to find the real task directory
                            task_dir = _find_real_task_dir_for_pretrained()
                            if task_dir:
                                pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_dir.name}"
                            else:
                                pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or ".", "model_pretrained")
                        os.makedirs(pre_dir_root, exist_ok=True)
                        pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                        if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                            cleanup_directories([pre_out])
                        os.makedirs(pre_out, exist_ok=True)
                        print(f"\n🧪 Pretraining from RE-ARC for {model_basename}: {len(df_pt)} examples")
                        print(f" Starting RE-ARC pretraining on {len(df_pt)} examples -> {pre_out}")
                        try:
                            ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                            args = {
                                k: _S(k, "training")
                                for k in [
                                    "learning_rate",
                                    "weight_decay",
                                    "num_train_epochs",
                                    "gradient_accumulation_steps",
                                    "logging_steps",
                                    "dataloader_num_workers",
                                    "trainable_layer_patterns",
                                    "label_smoothing",
                                    "loss_variant",
                                    "focal_gamma",
                                    "focal_alpha",
                                    "eos_weight",
                                    "position_weight_scheme",
                                    "position_weight_max",
                                ]
                                if _S(k, "training") is not None
                            }
                            args.update(
                                {
                                    k: _S(k, "general")
                                    for k in ["max_input_length", "max_target_length"]
                                    if _S(k, "general") is not None
                                }
                            )
                            use_bf16 = _S("use_bf16", "training", False)
                            use_fp16 = _S("use_fp16", "training", False)
                            args.update(
                                {
                                    "use_mixed_precision": (use_bf16 or use_fp16),
                                    "use_bf16": use_bf16,
                                    "use_fp16": use_fp16,
                                    "use_gradient_checkpointing": _S("gradient_checkpointing", "training", False),
                                    "per_device_train_batch_size": _S("train_batch_size", "training", 1),
                                    "use_torch_compile": _S("use_torch_compile", "training", False),
                                    "seed": int(time.time() * 1000) % 100000 + 13,
                                    "warmup_ratio": _S("warmup_ratio", "training", 0.1),
                                    "save_steps": 10000,
                                    "eval_steps": 10000,
                                    "tokenizer_dropout_enabled": _S("tokenizer_dropout", "general", {})
                                    .get("train", {})
                                    .get("enabled", False),
                                    "tokenizer_dropout_rate": _S("tokenizer_dropout", "general", {})
                                    .get("train", {})
                                    .get("rate", 0.1),
                                    "enable_token_filtering": _S("enable_token_filtering", "general", True),
                                    "filter_tokens_early": _S("filter_tokens_early", "general", True),
                                }
                            )
                            explicit_steps = (
                                pretraining_steps
                                if isinstance(pretraining_steps, int) and pretraining_steps > 0
                                else None
                            )
                            auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                            if explicit_steps:
                                print(f" Using explicit pretraining max_steps={explicit_steps}")
                            else:
                                gbatch = _estimate_global_batch(
                                    args.get("per_device_train_batch_size", 1),
                                    args.get("gradient_accumulation_steps", 1),
                                )
                                print(
                                    " Auto pretraining "
                                    f"max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})"
                                )
                            if hasattr(run_logger, "run_id"):
                                args["run_id"] = run_logger.run_id
                            error_tracker["total_training_attempts"] += 1
                            log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
                                os.environ.get("ARC_LOG_DIR")
                                and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
                            )
                            if log_dir:
                                args["log_dir"] = log_dir
                            pretrain_phase_context = None
                            pretrain_train_metrics = None
                            if model_scaling_enabled and scaling_collector is not None:
                                try:
                                    pretrain_phase_context = PhaseContext(
                                        run_logger.run_id,
                                        "pretrain",
                                        {
                                            "model_name": model_basename,
                                            "scaling_enabled": True,
                                            "scaling_phases": "pretrain",
                                        },
                                        time_start=time.time(),
                                    )
                                    scaling_collector.start_phase(pretrain_phase_context)
                                except Exception as exc:
                                    print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                                    pretrain_phase_context = None
                            pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                            saved = _directory_has_model_weights(pre_out)
                            if saved:
                                print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                                model_path_current = pre_out
                            else:
                                print(
                                    f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}"
                                )
                            finalize_pretrain_scaling(
                                scaling_collector,
                                pretrain_phase_context,
                                repo_state=repo_state,
                                device_summary=device_summary,
                                world_size=world_size,
                                train_metrics=pretrain_train_metrics,
                                model_name=model_basename,
                                success=bool(saved),
                            )
                        except Exception as _e_pt:
                            did_rearc_pretrain = False
                            print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                            traceback.print_exc(file=sys.stderr)
                            finalize_pretrain_scaling(
                                scaling_collector,
                                pretrain_phase_context,
                                repo_state=repo_state,
                                device_summary=device_summary,
                                world_size=world_size,
                                train_metrics=None,
                                model_name=model_basename,
                                success=False,
                                error_message=str(_e_pt),
                            )
                        finally:
                            _safe_gpu_clear()

        # If a directory is specified, it overrides single-file pretrain unless no valid files found
        if not did_rearc_pretrain and pretrain_dir and not USE_FLAX:
            from datasets import Dataset as _HFDataset
            import pandas as _pd

            if os.path.isdir(pretrain_dir):
                # Collect candidate data files
                cand_files = []
                for ext in (".csv", ".jsonl", ".json", ".ndjson"):
                    for root, _, files in os.walk(pretrain_dir):
                        for fn in files:
                            if fn.lower().endswith(ext):
                                cand_files.append(os.path.join(root, fn))
                if not cand_files:
                    print(f"⚠️ No dataset files found in pretrain_dir: {pretrain_dir}")
                else:
                    import random as _random

                    _random.shuffle(cand_files)
                    print(
                        "\n🧪 Pretraining from directory for "
                        f"{model_basename}: {pretrain_dir} ({len(cand_files)} files)"
                    )
                    # Build a combined dataset by reading all files once in random order
                    dfs = []
                    for fp in cand_files:
                        try:
                            if fp.lower().endswith(".csv"):
                                df = _pd.read_csv(fp)
                            else:
                                df = _pd.read_json(fp, lines=fp.lower().endswith(("jsonl", "ndjson")))
                        except Exception as _e_any:
                            print(f"⚠️ Skipping unreadable file {fp}: {_e_any}")
                            continue
                        if not {"prompt", "correct_answer"}.issubset(df.columns):
                            print(f"⚠️ Skipping file missing required columns: {fp}")
                            continue
                        dfs.append(df[["prompt", "correct_answer"]])
                    if not dfs:
                        print("⚠️ No usable pretraining files after scanning. Skipping directory pretraining.")
                    else:
                        df_pt = _pd.concat(dfs, axis=0, ignore_index=True)
                        before = len(df_pt)
                        df_pt = df_pt.dropna().drop_duplicates()
                        after = len(df_pt)
                        if after < before:
                            print(f" Pretraining directory dataset cleanup: {before} -> {after} rows")
                        if after == 0:
                            raise ValueError("Pretraining directory dataset is empty after cleanup")
                        ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                        # Build training args using existing per-model settings
                        args = {
                            k: _S(k, "training")
                            for k in [
                                "learning_rate",
                                "weight_decay",
                                "num_train_epochs",
                                "gradient_accumulation_steps",
                                "logging_steps",
                                "dataloader_num_workers",
                                "trainable_layer_patterns",
                                "label_smoothing",
                                "loss_variant",
                                "focal_gamma",
                                "focal_alpha",
                                "eos_weight",
                                "position_weight_scheme",
                                "position_weight_max",
                            ]
                            if _S(k, "training") is not None
                        }
                        args.update(
                            {
                                k: _S(k, "general")
                                for k in ["max_input_length", "max_target_length"]
                                if _S(k, "general") is not None
                            }
                        )
                        use_bf16 = _S("use_bf16", "training", False)
                        use_fp16 = _S("use_fp16", "training", False)
                        args.update(
                            {
                                "use_mixed_precision": (use_bf16 or use_fp16),
                                "use_bf16": use_bf16,
                                "use_fp16": use_fp16,
                                "use_gradient_checkpointing": _S("gradient_checkpointing", "training", False),
                                "per_device_train_batch_size": _S("train_batch_size", "training", 1),
                                "use_torch_compile": _S("use_torch_compile", "training", False),
                                "seed": int(time.time() * 1000) % 100000 + 17,
                                "warmup_ratio": _S("warmup_ratio", "training", 0.1),
                                "save_steps": 10000,
                                "eval_steps": 10000,
                                "tokenizer_dropout_enabled": _S("tokenizer_dropout", "general", {})
                                .get("train", {})
                                .get("enabled", False),
                                "tokenizer_dropout_rate": _S("tokenizer_dropout", "general", {})
                                .get("train", {})
                                .get("rate", 0.1),
                                "enable_token_filtering": _S("enable_token_filtering", "general", True),
                                "filter_tokens_early": _S("filter_tokens_early", "general", True),
                            }
                        )
                        # Respect training log dir if provided
                        log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
                            os.environ.get("ARC_LOG_DIR")
                            and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
                        )
                        if log_dir:
                            args["log_dir"] = log_dir
                        explicit_steps = (
                            pretraining_steps if isinstance(pretraining_steps, int) and pretraining_steps > 0 else None
                        )
                        auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                        if explicit_steps:
                            print(f" Using explicit pretraining max_steps={explicit_steps}")
                        else:
                            gbatch = _estimate_global_batch(
                                args.get("per_device_train_batch_size", 1), args.get("gradient_accumulation_steps", 1)
                            )
                            print(
                                " Auto pretraining "
                                f"max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})"
                            )
                        # Choose dedicated output dir for pretraining
                        pre_dir_base = os.environ.get("ARC_PRETRAINED_DIR")
                        if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                            pre_dir_root = os.path.join(pre_dir_base)
                        else:
                            # Fallback: try to find the real task directory
                            task_dir = _find_real_task_dir_for_pretrained()
                            if task_dir:
                                pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_dir.name}"
                            else:
                                pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or ".", "model_pretrained")
                        os.makedirs(pre_dir_root, exist_ok=True)
                        pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                        if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                            cleanup_directories([pre_out])
                        os.makedirs(pre_out, exist_ok=True)
                        print(f" Starting directory pretraining on {after} examples -> {pre_out}")
                        try:
                            error_tracker["total_training_attempts"] += 1
                            # Pass run_id for logging continuity
                            if hasattr(run_logger, "run_id"):
                                args["run_id"] = run_logger.run_id
                            pretrain_phase_context = None
                            pretrain_train_metrics = None
                            if model_scaling_enabled and scaling_collector is not None:
                                try:
                                    pretrain_phase_context = PhaseContext(
                                        run_logger.run_id,
                                        "pretrain",
                                        {
                                            "model_name": model_basename,
                                            "scaling_enabled": True,
                                            "scaling_phases": "pretrain",
                                        },
                                        time_start=time.time(),
                                    )
                                    scaling_collector.start_phase(pretrain_phase_context)
                                except Exception as exc:
                                    print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                                    pretrain_phase_context = None
                            pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                            saved = _directory_has_model_weights(pre_out)
                            if saved:
                                print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                                model_path_current = pre_out
                            else:
                                print(
                                    f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}"
                                )
                            finalize_pretrain_scaling(
                                scaling_collector,
                                pretrain_phase_context,
                                repo_state=repo_state,
                                device_summary=device_summary,
                                world_size=world_size,
                                train_metrics=pretrain_train_metrics,
                                model_name=model_basename,
                                success=bool(saved),
                            )
                        except Exception as _e_pt:
                            print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                            traceback.print_exc(file=sys.stderr)
                            finalize_pretrain_scaling(
                                scaling_collector,
                                pretrain_phase_context,
                                repo_state=repo_state,
                                device_summary=device_summary,
                                world_size=world_size,
                                train_metrics=None,
                                model_name=model_basename,
                                success=False,
                                error_message=str(_e_pt),
                            )
                        finally:
                            _safe_gpu_clear()
            else:
                print(f"⚠️ Specified pretrain_dir is not a directory: {pretrain_dir}")
        elif not did_rearc_pretrain and pretrain_file and not USE_FLAX:
            from datasets import Dataset as _HFDataset
            import pandas as _pd

            file_exists = os.path.exists(pretrain_file)
            if not file_exists:
                # Try relative to repo root
                cand = os.path.join(os.getcwd(), pretrain_file)
                file_exists = os.path.exists(cand)
                if file_exists:
                    pretrain_file = cand
            if file_exists:
                print(f"\n🧪 Pretraining detected for {model_basename}: {pretrain_file}")
                try:
                    df_pt = _pd.read_csv(pretrain_file)
                except Exception as _e_csv:
                    print(f"⚠️ Failed reading CSV; attempting JSON: {_e_csv}")
                    df_pt = _pd.read_json(pretrain_file)
                missing = {"prompt", "correct_answer"} - set(df_pt.columns)
                if missing:
                    raise ValueError(f"Pretraining file missing columns: {missing}")
                # Minimal cleanup: drop NaNs/dupes, keep required columns
                before = len(df_pt)
                df_pt = df_pt[["prompt", "correct_answer"]].dropna().drop_duplicates()
                after = len(df_pt)
                if after < before:
                    print(f" Pretraining dataset cleanup: {before} -> {after} rows")
                if after == 0:
                    raise ValueError("Pretraining dataset is empty after cleanup")
                ds_pt = _HFDataset.from_pandas(df_pt, preserve_index=False)
                # Build training args using existing per-model settings
                args = {
                    k: _S(k, "training")
                    for k in [
                        "learning_rate",
                        "weight_decay",
                        "num_train_epochs",
                        "gradient_accumulation_steps",
                        "logging_steps",
                        "dataloader_num_workers",
                        "trainable_layer_patterns",
                        "label_smoothing",
                        "loss_variant",
                        "focal_gamma",
                        "focal_alpha",
                        "eos_weight",
                        "position_weight_scheme",
                        "position_weight_max",
                    ]
                    if _S(k, "training") is not None
                }
                args.update(
                    {
                        k: _S(k, "general")
                        for k in ["max_input_length", "max_target_length"]
                        if _S(k, "general") is not None
                    }
                )
                use_bf16 = _S("use_bf16", "training", False)
                use_fp16 = _S("use_fp16", "training", False)
                args.update(
                    {
                        "use_mixed_precision": (use_bf16 or use_fp16),
                        "use_bf16": use_bf16,
                        "use_fp16": use_fp16,
                        "use_gradient_checkpointing": _S("gradient_checkpointing", "training", False),
                        "per_device_train_batch_size": _S("train_batch_size", "training", 1),
                        "use_torch_compile": _S("use_torch_compile", "training", False),
                        "seed": int(time.time() * 1000) % 100000 + 13,
                        "warmup_ratio": _S("warmup_ratio", "training", 0.1),
                        "save_steps": 10000,
                        "eval_steps": 10000,
                        "tokenizer_dropout_enabled": _S("tokenizer_dropout", "general", {})
                        .get("train", {})
                        .get("enabled", False),
                        "tokenizer_dropout_rate": _S("tokenizer_dropout", "general", {})
                        .get("train", {})
                        .get("rate", 0.1),
                        "enable_token_filtering": _S("enable_token_filtering", "general", True),
                        "filter_tokens_early": _S("filter_tokens_early", "general", True),
                    }
                )
                # Choose a dedicated output dir for pretraining to avoid clobbering TTT runs
                pre_dir_base = os.environ.get("ARC_PRETRAINED_DIR")
                if pre_dir_base and not ("{{" in pre_dir_base and "}}" in pre_dir_base):
                    pre_dir_root = os.path.join(pre_dir_base)
                else:
                    # Fallback: try to construct from SKYPILOT_TASK_ID if available
                    task_id = os.environ.get("SKYPILOT_TASK_ID")
                    if task_id:
                        pre_dir_root = f"/mnt/checkpoints/jack-arc-scaling/{task_id}"
                    else:
                        pre_dir_root = os.path.join(os.path.dirname(RELOAD_PATH) or ".", "model_pretrained")
                os.makedirs(pre_dir_root, exist_ok=True)
                pre_out = os.path.join(pre_dir_root, f"{model_basename}")
                if os.path.exists(pre_out) and not PRESERVE_FINETUNED_MODEL:
                    cleanup_directories([pre_out])
                os.makedirs(pre_out, exist_ok=True)
                print(f" Starting pretraining on {after} examples -> {pre_out}")
                try:
                    error_tracker["total_training_attempts"] += 1
                    # Respect training log dir if provided and pretraining_steps if provided
                    log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
                        os.environ.get("ARC_LOG_DIR") and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
                    )
                    if log_dir:
                        args["log_dir"] = log_dir
                    explicit_steps = (
                        pretraining_steps if isinstance(pretraining_steps, int) and pretraining_steps > 0 else None
                    )
                    auto_steps = _apply_pretraining_step_budget(args, len(ds_pt), explicit_steps)
                    if explicit_steps:
                        print(f" Using explicit pretraining max_steps={explicit_steps}")
                    else:
                        gbatch = _estimate_global_batch(
                            args.get("per_device_train_batch_size", 1), args.get("gradient_accumulation_steps", 1)
                        )
                        print(f" Auto pretraining max_steps={auto_steps} (dataset={len(ds_pt)}, global_batch={gbatch})")
                    if hasattr(run_logger, "run_id"):
                        args["run_id"] = run_logger.run_id
                    pretrain_phase_context = None
                    pretrain_train_metrics = None
                    if model_scaling_enabled and scaling_collector is not None:
                        try:
                            pretrain_phase_context = PhaseContext(
                                run_logger.run_id,
                                "pretrain",
                                {
                                    "model_name": model_basename,
                                    "scaling_enabled": True,
                                    "scaling_phases": "pretrain",
                                },
                                time_start=time.time(),
                            )
                            scaling_collector.start_phase(pretrain_phase_context)
                        except Exception as exc:
                            print(f"⚠️ Pretrain scaling phase start failed: {exc}")
                            pretrain_phase_context = None
                    pretrain_train_metrics = train_distributed(model_path_current, ds_pt, pre_out, args)
                    saved = _directory_has_model_weights(pre_out)
                    if saved:
                        print(f" ✅ Pretraining completed. Switching base model to: {pre_out}")
                        model_path_current = pre_out
                    else:
                        print(f" ❌ Pretraining failed (no model file). Using original base: {model_path_current}")
                    finalize_pretrain_scaling(
                        scaling_collector,
                        pretrain_phase_context,
                        repo_state=repo_state,
                        device_summary=device_summary,
                        world_size=world_size,
                        train_metrics=pretrain_train_metrics,
                        model_name=model_basename,
                        success=bool(saved),
                    )
                except Exception as _e_pt:
                    print(f" ❌ Pretraining error for {model_basename}: {_e_pt}", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    finalize_pretrain_scaling(
                        scaling_collector,
                        pretrain_phase_context,
                        repo_state=repo_state,
                        device_summary=device_summary,
                        world_size=world_size,
                        train_metrics=None,
                        model_name=model_basename,
                        success=False,
                        error_message=str(_e_pt),
                    )
                finally:
                    _safe_gpu_clear()
            else:
                if pretrain_file and USE_FLAX:
                    print(
                        "Info: Pretraining specified but Flax (TPU/GPU) is enabled; skipping as requested."
                    )
    except Exception as _e_prehook:
        print(f"⚠️ Pretraining hook encountered an issue and was skipped: {_e_prehook}")

    if task_group_size and task_group_size > 0 and active_task_keys:
        ks = list(active_task_keys)
        model_task_groups = [ks[i : i + task_group_size] for i in range(0, len(ks), task_group_size)]
        grouping_total = len(ks)
        print(f" Created {len(model_task_groups)} group(s) from {grouping_total} tasks")
    if model_avg and ttt_enabled and num_runs > 1 and not model_basename.startswith("local-dummy"):
        print(f"\n🔄 Model Averaging Mode: {num_runs} TTT iterations then single inference")
        ensemble_paths = get_model_ensemble_paths(RELOAD_PATH, num_runs)
        successful_paths = []
        print(f"\n=== TTT Training Phase ({num_runs} iterations) ===")
        for run_num in range(num_runs):
            if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                print(f"Time limit during TTT run {run_num + 1}. Stopping.", file=sys.stderr)
                break
            cur_run_keys = (
                model_task_groups[run_num]
                if model_task_groups and run_num < len(model_task_groups)
                else active_task_keys
            )
            print(
                f"\n--- TTT Run {run_num + 1}/{num_runs} ({len(cur_run_keys)} tasks) -> {ensemble_paths[run_num]} ---"
            )
            data_for_keys = {k: all_task_data[k] for k in cur_run_keys if k in all_task_data}
            target_ttt = _S("target_total_ttt_items", "training", 0)
            if model_task_groups:
                share = len(cur_run_keys) / max(1, grouping_total)
                target_ttt = max(1, round(target_ttt * share))
            max_in, max_tg = _S("max_input_length", "general", 2048), _S("max_target_length", "general", 512)
            enable_tf = _S("enable_token_filtering", "general", True)
            early_tf = _S("filter_tokens_early", "general", True)
            ttt_items, _, _ = make_datasets(
                data_for_keys,
                list(data_for_keys.keys()),
                target_ttt,
                0,
                max_in,
                max_tg,
                model_path_current,
                airv_enabled_for_model=airv_enabled,
                filter_tokens_early=early_tf,
                enable_token_filtering=enable_tf,
            )
            # Apply refine training transformation if enabled and not TPU
            if not DISABLE_REFINEMENT:
                ttt_items = apply_refine_training(ttt_items, model_path_current)
            success = False
            if ttt_items:
                print(f" Generated {len(ttt_items)} TTT items.")
                train_ds, _ = prep_ttt_dataset(ttt_items, TEST_SIZE)
                if len(train_ds) > 0:
                    error_tracker["total_training_attempts"] += 1
                    args = {
                        k: _S(k, "training")
                        for k in [
                            "learning_rate",
                            "weight_decay",
                            "num_train_epochs",
                            "gradient_accumulation_steps",
                            "logging_steps",
                            "dataloader_num_workers",
                            "trainable_layer_patterns",
                            "label_smoothing",
                            "loss_variant",
                            "focal_gamma",
                            "focal_alpha",
                            "eos_weight",
                            "position_weight_scheme",
                            "position_weight_max",
                        ]
                        if _S(k, "training") is not None
                    }
                    args.update(
                        {
                            k: _S(k, "general")
                            for k in ["max_input_length", "max_target_length"]
                            if _S(k, "general") is not None
                        }
                    )
                    use_bf16 = _S("use_bf16", "training", False)
                    use_fp16 = _S("use_fp16", "training", False)
                    args.update(
                        {
                            "use_mixed_precision": (use_bf16 or use_fp16),
                            "use_bf16": use_bf16,
                            "use_fp16": use_fp16,
                            "use_gradient_checkpointing": _S("gradient_checkpointing", "training", False),
                            "per_device_train_batch_size": _S("train_batch_size", "training", 1),
                            "use_torch_compile": _S("use_torch_compile", "training", False),
                            "seed": int(time.time() * 1000) % 100000 + run_num,
                            "warmup_ratio": _S("warmup_ratio", "training", 0.1),
                            "tokenizer_dropout_enabled": _S("tokenizer_dropout", "general", {})
                            .get("train", {})
                            .get("enabled", False),
                            "tokenizer_dropout_rate": _S("tokenizer_dropout", "general", {})
                            .get("train", {})
                            .get("rate", 0.1),
                            "enable_token_filtering": enable_tf,
                            "filter_tokens_early": early_tf,
                        }
                    )
                    save_default = _S("save_steps", "training", None)
                    save_steps = _determine_save_steps(len(train_ds), args, save_default)
                    args["save_steps"] = save_steps
                    args["save_strategy"] = "steps"
                    print(f"  • Checkpoint interval: every {save_steps} step(s) (SAVE_STEPS={config.SAVE_STEPS})")
                    # Add logging context if available
                    tr_log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
                        os.environ.get("ARC_LOG_DIR") and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
                    )
                    if tr_log_dir:
                        args["log_dir"] = tr_log_dir
                    if hasattr(run_logger, "run_id"):
                        args["run_id"] = run_logger.run_id
                    print(f" Starting TTT training for ensemble {run_num + 1}...")
                    ensemble_metrics = train_distributed(model_path_current, train_ds, ensemble_paths[run_num], args)
                    if ensemble_metrics:
                        ttft_train_metrics = ensemble_metrics
                    saved = _directory_has_model_weights(ensemble_paths[run_num])
                    if saved:
                        print(f" ✅ TTT ensemble {run_num + 1} completed successfully")
                        success = True
                    else:
                        contents = (
                            os.listdir(ensemble_paths[run_num])
                            if os.path.exists(ensemble_paths[run_num])
                            else []
                        )
                        print(
                            f" ❌ TTT ensemble {run_num + 1} failed (no model file). Files: {contents}"
                        )
            final_model_path = ensemble_paths[run_num] if success else model_path_current
            successful_paths.append(final_model_path)
            _safe_gpu_clear()
        averaged_path = None
        if len(successful_paths) >= 2:
            print(f"\n=== Averaging {len(successful_paths)} models ===")
            _safe_gpu_clear()
            averaged_path = f"{RELOAD_PATH}_averaged"
            if validate_models_for_averaging(successful_paths):
                ok = average_model_weights(successful_paths, averaged_path, device="cpu")
                model_for_infer = averaged_path if ok else successful_paths[0]
                if ok:
                    print(f"✅ Averaging successful -> {averaged_path}")
                    cleanup_ensemble_models(successful_paths, keep_averaged=True)
                else:
                    print("❌ Averaging failed. Using first successful model.")
            else:
                print("❌ Model validation failed. Using first successful model.")
                model_for_infer = successful_paths[0]
        elif len(successful_paths) == 1:
            print(f"⚠️ Only one successful TTT model. Using it directly: {successful_paths[0]}")
            model_for_infer = successful_paths[0]
        else:
            print(f"❌ No successful TTT models. Using original: {model_path_current}")
            model_for_infer = model_path_current
        print("\n=== Inference Phase (single run with best/averaged model) ===")
        run_stats = {
            "start_time": time.time(),
            "ttt_items": len(successful_paths),
            "inference_items": 0,
            "active_tasks_before": len(active_task_keys),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
        }
        data_for_keys = {k: all_task_data[k] for k in active_task_keys if k in all_task_data}
        target_inf = _S("target_total_inference_items", "inference", 0)
        max_in, max_tg = _S("max_input_length", "general", 2048), _S("max_target_length", "general", 512)
        enable_tf = _S("enable_token_filtering", "general", True)
        early_tf = _S("filter_tokens_early", "general", True)
        _, inf_data, ds_stats = make_datasets(
            data_for_keys,
            list(data_for_keys.keys()),
            0,
            target_inf,
            max_in,
            max_tg,
            model_path_current,
            airv_enabled_for_model=airv_enabled,
            filter_tokens_early=early_tf,
            enable_token_filtering=enable_tf,
        )
        update_augmentation_stats(global_aug_stats, ds_stats)
        inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get("tasks")}
        if inf_payload:
            run_stats["inference_items"] = sum(len(v.get("tasks", [])) for v in inf_payload.values())
            print(f"Running inference on {len(inf_payload)} tasks with averaged/best model...")
            inf_settings = build_inference_settings(current_model_settings, model_path_current, airv_enabled)
            raw_pred = predict_distributed(model_for_infer, inf_payload, list(inf_payload.keys()), inf_settings)
            _safe_gpu_clear()
            # Build per-model aggregate only; rebuild global aggregation explicitly after
            run_delta, _, _ = postprocess_predictions(
                raw_pred,
                model_basename,
                current_model_settings,
                per_run_predictions,
                per_model_predictions,
                aggregated_predictions,
                model_idx,
                0,
                counters,
                enable_self_ens,
                False,
                averaged_mode=True,
            )
            aggregated_predictions = _rebuild_aggregated_predictions(
                per_model_predictions, model_ensemble_flags, model_idx, all_task_keys_for_submission
            )
            run_stats.update(run_delta)
            del raw_pred
            _safe_gpu_clear()
            print("🔍 Applying confidence-based filtering...")
            active_task_keys, filt = apply_confidence_filter(
                aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH
            )
            print(f"Active tasks remaining: {len(active_task_keys)}")
            if filt:
                global_filter_stats.update(
                    {
                        "total_filtering_calls": global_filter_stats["total_filtering_calls"] + 1,
                        "total_tasks_filtered": filt["filtered_total"],
                        "total_correct_filtered": filt["filtered_correct"],
                        "total_remaining_tasks": filt["remaining_total"],
                        "total_correct_remaining": filt["remaining_correct"],
                    }
                )
                global_filter_stats["filtering_history"].append(
                    {
                        "model": model_basename,
                        "run": 1,
                        "stage": "model_averaging",
                        "filtered_correct": filt["filtered_correct"],
                        "filtered_total": filt["filtered_total"],
                        "remaining_correct": filt["remaining_correct"],
                        "remaining_total": filt["remaining_total"],
                        "current_threshold": filt["current_threshold"],
                        "optimal_threshold": filt["optimal_threshold"],
                    }
                )
            make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
            print(f"✅ Submission updated. Active remaining: {len(active_task_keys)}")
            run_logger.log_model_run(logged_model_idx, 0, run_stats)
        else:
            print("No active tasks for inference.")
        run_logger.log_model_end(logged_model_idx)
    else:
        print(f"\n📝 Standard Mode: {num_runs} combined TTT+Inference run(s)")
        if model_task_groups:
            group_count = len(model_task_groups)
            schedule = (
                list(range(group_count)) + [0] * (num_runs - group_count)
                if num_runs > group_count
                else list(range(group_count))
            )
        else:
            schedule = list(range(num_runs))
        planned_runs = len(schedule)
        for s_idx, selector in enumerate(schedule):
            run_num = s_idx
            if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                print(f"Time limit during run {run_num + 1} for {model_basename}. Stopping.", file=sys.stderr)
                break
            base_airv = _S("airv_enabled", "general", True)
            airv_enabled_run = base_airv
            airv_last_only = ens.get("airv_last_cycle_only", False) if iterative_ens else False
            if airv_last_only:
                airv_enabled_run = (run_num == planned_runs - 1) and base_airv
            run_start = time.time()
            cur_run_keys = model_task_groups[selector] if model_task_groups else active_task_keys
            per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
            if not cur_run_keys:
                print("No active tasks. Skipping.", file=sys.stderr)
                break
            data_for_keys = {k: all_task_data[k] for k in cur_run_keys if k in all_task_data}
            need_ttt = ttt_enabled
            target_ttt = _S("target_total_ttt_items", "training", 0) if need_ttt else 0
            target_inf = _S("target_total_inference_items", "inference", 0)
            if model_task_groups:
                share = len(cur_run_keys) / max(1, grouping_total)
                target_ttt = max(1, round(target_ttt * share)) if target_ttt else 0
                target_inf = max(1, round(target_inf * share)) if target_inf else 0
            max_in, max_tg = _S("max_input_length", "general", 2048), _S("max_target_length", "general", 512)
            enable_tf = _S("enable_token_filtering", "general", True)
            early_tf = _S("filter_tokens_early", "general", True)
            ttt_items, inf_data, ds_stats = make_datasets(
                data_for_keys,
                list(data_for_keys.keys()),
                target_ttt,
                target_inf,
                max_in,
                max_tg,
                model_path_current,
                airv_enabled_for_model=airv_enabled_run,
                filter_tokens_early=early_tf,
                enable_token_filtering=enable_tf,
            )
            # Apply refine training transformation if enabled and not TPU
            if not DISABLE_REFINEMENT:
                ttt_items = apply_refine_training(ttt_items, model_path_current)
            update_augmentation_stats(global_aug_stats, ds_stats)
            run_stats = {
                "start_time": run_start,
                "ttt_items": len(ttt_items or []),
                "inference_items": sum(len(v.get("tasks", [])) for v in inf_data.values()),
                "active_tasks_before": len(cur_run_keys),
                "raw_outputs": 0,
                "parsed_outputs": 0,
                "valid_outputs": 0,
            }
            if iterative_ens:
                if task_group_size and task_group_size > 0:
                    if alt_state["next_use_original"] or not os.path.exists(RELOAD_PATH):
                        start_model = model_path_current
                        alt_state["next_use_original"] = False
                        if os.path.exists(RELOAD_PATH) and not PRESERVE_FINETUNED_MODEL:
                            print(f"🔧 Cleaning stale fine-tuned directory: {RELOAD_PATH}")
                            cleanup_directories([RELOAD_PATH])
                        os.makedirs(RELOAD_PATH, exist_ok=True)
                        with open(os.path.join(RELOAD_PATH, "BASE_MODEL_SOURCE.txt"), "w") as fh:
                            fh.write(
                                f"run={run_num + 1}\n"
                                f"base_model_path={start_model}\n"
                                f"timestamp={datetime.utcnow().isoformat()}Z\n"
                            )
                    else:
                        start_model = RELOAD_PATH
                        alt_state["next_use_original"] = True
                        print(f"🔁 Using FINE-TUNED base for run {run_num + 1}: {start_model}")
                else:
                    start_model = (
                        model_path_current
                        if run_num == 0
                        else (RELOAD_PATH if os.path.exists(RELOAD_PATH) else model_path_current)
                    )
            else:
                start_model = model_path_current
            model_for_run = start_model
            if model_scaling_enabled and scaling_collector is not None:
                if not zero_shot_logged:
                    try:
                        run_scaling_inference_phase(
                            "zero_shot",
                            model_path_current,
                            current_model_settings,
                            all_task_data,
                            all_task_keys_for_submission,
                            active_task_keys,
                            scaling_collector,
                            run_logger,
                            repo_state,
                            device_summary,
                            world_size,
                            airv_enabled=False,
                            data_path=DATA_PATH,
                            get_setting=_S,
                            build_inference_settings_fn=build_inference_settings,
                            postprocess_fn=postprocess_predictions,
                            ood_panel_info=ood_panel_info,
                        )
                        zero_shot_logged = True
                    except Exception as exc:
                        print(f"⚠️ Zero-shot scaling phase failed: {exc}")
                if not airv_only_logged and airv_enabled:
                    try:
                        run_scaling_inference_phase(
                            "airv_only",
                            model_path_current,
                            current_model_settings,
                            all_task_data,
                            all_task_keys_for_submission,
                            active_task_keys,
                            scaling_collector,
                            run_logger,
                            repo_state,
                            device_summary,
                            world_size,
                            airv_enabled=True,
                            data_path=DATA_PATH,
                            get_setting=_S,
                            build_inference_settings_fn=build_inference_settings,
                            postprocess_fn=postprocess_predictions,
                            ood_panel_info=ood_panel_info,
                        )
                        airv_only_logged = True
                    except Exception as exc:
                        print(f"⚠️ AIRV-only scaling phase failed: {exc}")
            if ttt_enabled and ttt_items and not model_basename.startswith("local-dummy"):
                print("Preparing TTT dataset...")
                train_ds, _ = prep_ttt_dataset(ttt_items, TEST_SIZE)
                if len(train_ds) > 0:
                    print(f"Starting TTT with {len(train_ds)} examples...")
                    error_tracker["total_training_attempts"] += 1
                    train_metrics = None
                    args = {
                        k: _S(k, "training")
                        for k in [
                            "learning_rate",
                            "weight_decay",
                            "num_train_epochs",
                            "gradient_accumulation_steps",
                            "logging_steps",
                            "dataloader_num_workers",
                            "trainable_layer_patterns",
                            "label_smoothing",
                            "loss_variant",
                            "focal_gamma",
                            "focal_alpha",
                            "eos_weight",
                            "position_weight_scheme",
                            "position_weight_max",
                        ]
                        if _S(k, "training") is not None
                    }
                    args.update(
                        {
                            k: _S(k, "general")
                            for k in ["max_input_length", "max_target_length"]
                            if _S(k, "general") is not None
                        }
                    )
                    use_bf16 = _S("use_bf16", "training", False)
                    use_fp16 = _S("use_fp16", "training", False)
                    args.update(
                        {
                            "use_mixed_precision": (use_bf16 or use_fp16),
                            "use_bf16": use_bf16,
                            "use_fp16": use_fp16,
                            "use_gradient_checkpointing": _S("gradient_checkpointing", "training", False),
                            "per_device_train_batch_size": _S("train_batch_size", "training", 1),
                            "use_torch_compile": _S("use_torch_compile", "training", False),
                            "seed": int(time.time() * 1000) % 100000,
                            "warmup_ratio": _S("warmup_ratio", "training", 0.1),
                            "tokenizer_dropout_enabled": _S("tokenizer_dropout", "general", {})
                            .get("train", {})
                            .get("enabled", False),
                            "tokenizer_dropout_rate": _S("tokenizer_dropout", "general", {})
                            .get("train", {})
                            .get("rate", 0.1),
                            "enable_token_filtering": enable_tf,
                            "filter_tokens_early": early_tf,
                        }
                    )
                    save_default = _S("save_steps", "training", None)
                    save_steps = _determine_save_steps(len(train_ds), args, save_default)
                    args["save_steps"] = save_steps
                    args["save_strategy"] = "steps"
                    print(f"  • Checkpoint interval: every {save_steps} step(s) (SAVE_STEPS={config.SAVE_STEPS})")
                    try:
                        # Add logging context if available
                        tr_log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
                            os.environ.get("ARC_LOG_DIR")
                            and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
                        )
                        if tr_log_dir:
                            args["log_dir"] = tr_log_dir
                        if hasattr(run_logger, "run_id"):
                            args["run_id"] = run_logger.run_id
                        train_metrics = train_distributed(start_model, train_ds, RELOAD_PATH, args)
                        if train_metrics:
                            ttft_train_metrics = train_metrics
                        model_for_run = RELOAD_PATH
                        print("TTT successful. Using:", RELOAD_PATH)
                        if model_scaling_enabled and scaling_collector is not None and not ttft_only_logged:
                            try:
                                run_scaling_inference_phase(
                                    "ttft_only",
                                    model_for_run,
                                    current_model_settings,
                                    all_task_data,
                                    all_task_keys_for_submission,
                                    active_task_keys,
                                    scaling_collector,
                                    run_logger,
                                    repo_state,
                                    device_summary,
                                    world_size,
                                    airv_enabled=False,
                                    data_path=DATA_PATH,
                                    get_setting=_S,
                                    build_inference_settings_fn=build_inference_settings,
                                    postprocess_fn=postprocess_predictions,
                                    extra_metrics=ttft_train_metrics,
                                    ttft_task_rows=build_ttft_task_rows(ttt_items, ttft_train_metrics),
                                    ood_panel_info=ood_panel_info,
                                )
                                ttft_only_logged = True
                            except Exception as exc:
                                print(f"⚠️ TTFT-only scaling phase failed: {exc}")
                    except Exception as e:
                        msg = f"TTT failed for {model_basename}: {e}"
                        print(msg, file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        error_tracker["training_errors"].append(
                            {"model": model_basename, "run": run_num + 1, "error": msg, "timestamp": time.time()}
                        )
                        error_tracker["current_run_errors"].append(f"Training: {msg}")
                        ttft_train_metrics = None
                        model_for_run = model_path_current
                    _safe_gpu_clear()
                else:
                    print("TTT dataset empty. Skipping fine-tuning.", file=sys.stderr)
            inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get("tasks")}
            if inf_payload:
                if model_basename.startswith("local-dummy"):
                    print("Dummy model: generating mock predictions...")
                    raw_pred = {
                        k: [
                            {
                                "texts": ["5 2 2 01 01 10", "5 2 2 01 10 01"],
                                "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}},
                            },
                            {
                                "texts": ["5 2 2 01 01 10", "5 2 2 01 10 01"],
                                "decoder": {"geom_name": "rot180", "colmap_inv": {0: 0, 1: 1}},
                            },
                        ]
                        for k in inf_payload
                    }
                else:
                    print(f"Running inference on {len(inf_payload)} active tasks...")
                    inf_settings = build_inference_settings(
                        current_model_settings, model_path_current, airv_enabled_run
                    )
                    try:
                        error_tracker["total_inference_attempts"] += 1
                        raw_pred = predict_distributed(
                            model_for_run, inf_payload, list(inf_payload.keys()), inf_settings
                        )
                    except Exception as e:
                        msg = f"Inference failed for {model_basename}: {e}"
                        print(f"🔴 {msg}", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        error_tracker["inference_errors"].append(
                            {"model": model_basename, "run": run_num + 1, "error": msg, "timestamp": time.time()}
                        )
                        error_tracker["current_run_errors"].append(f"Inference: {msg}")
                        raw_pred = {}
                    _safe_gpu_clear()
                print(f"Post-processing {sum(len(v) for v in raw_pred.values())} augmented predictions ...")
                # Build per-model aggregate only; rebuild global aggregation explicitly after
                run_delta, _, _ = postprocess_predictions(
                    raw_pred,
                    model_basename,
                    current_model_settings,
                    per_run_predictions,
                    per_model_predictions,
                    aggregated_predictions,
                    model_idx,
                    run_num,
                    counters,
                    enable_self_ens,
                    False,
                )
                aggregated_predictions = _rebuild_aggregated_predictions(
                    per_model_predictions, model_ensemble_flags, model_idx, all_task_keys_for_submission
                )
                run_stats.update(run_delta)
                del raw_pred
                _safe_gpu_clear()
            else:
                print("No inference data; skipping inference.")
            grouped_alt = iterative_ens and task_group_size and task_group_size > 0
            if not grouped_alt and model_for_run == RELOAD_PATH and os.path.exists(RELOAD_PATH):
                if not PRESERVE_FINETUNED_MODEL:
                    print(f"Cleaning fine-tuned model directory: {RELOAD_PATH}")
                    cleanup_directories([RELOAD_PATH])
                else:
                    print(f"🔒 PRESERVE_FINETUNED_MODEL=True; keeping {RELOAD_PATH}")
            print("Updating submission...")
            make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
            print(f"\n📊 Scoring progress after Run {run_num + 1} ...")
            run_aug_meta = {
                "total_model_outputs": counters["total_raw"],
                "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
                "run_info": f"Model {model_basename}, Run {run_num + 1}/{num_runs}",
            }
            run_log_data = run_logger.run_data
            inter = score_if_solutions_available(
                SUBMISSION_PATH,
                DATA_PATH,
                all_task_keys_loaded,
                run_aug_meta,
                run_log_data,
                aggregated_predictions,
                skip_visuals=model_scaling_enabled,
            )
            if inter:
                overall = inter.get("overall_stats", {})
                overall_score = overall.get("overall_top2_score", 0.0)
                task_results = inter.get("task_results", [])
                solved = sum(1 for t in task_results if t.get("task_score", 0) > 0)
                total_tasks = overall.get("total_tasks", len(all_task_keys_loaded))
                score_delta = overall_score - last_score
                solved_delta = solved - last_solved
                solved_pct = (solved / total_tasks * 100) if total_tasks else 0.0
                print(
                    "🎯 Current Score: "
                    f"{overall_score:.3f} ({score_delta:+.3f}) | "
                    f"Solved: {solved}/{total_tasks} ({solved_delta:+d}) ({solved_pct:.1f}%)"
                )
                run_errors = error_tracker["current_run_errors"].copy()
                error_tracker["current_run_errors"].clear()
                progress_log.append(
                    {
                        "checkpoint": f"Model {model_basename} Run {run_num + 1}",
                        "score": overall_score,
                        "score_delta": score_delta,
                        "solved": solved,
                        "solved_delta": solved_delta,
                        "total": total_tasks,
                        "active_remaining": len(active_task_keys),
                        "time_elapsed": time.time() - start_time,
                        "errors": run_errors,
                        "has_errors": len(run_errors) > 0,
                    }
                )
                last_score, last_solved = overall_score, solved
            else:
                print("📝 No scoring available")
            if active_task_keys:
                active_task_keys, filt = apply_confidence_filter(
                    aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH
                )
                if filt:
                    global_filter_stats["total_filtering_calls"] += 1
                    global_filter_stats["total_tasks_filtered"] = filt["filtered_total"]
                    global_filter_stats["total_correct_filtered"] = filt["filtered_correct"]
                    global_filter_stats["total_remaining_tasks"] = filt["remaining_total"]
                    global_filter_stats["total_correct_remaining"] = filt["remaining_correct"]
                    entry = {
                        "model": model_basename,
                        "run": run_num + 1,
                        "stage": "post_scoring",
                        "filtered_correct": filt["filtered_correct"],
                        "filtered_total": filt["filtered_total"],
                        "remaining_correct": filt["remaining_correct"],
                        "remaining_total": filt["remaining_total"],
                        "current_threshold": filt["current_threshold"],
                        "optimal_threshold": filt["optimal_threshold"],
                    }
                    if "vote_counts" in filt:
                        entry["vote_counts"] = filt["vote_counts"]
                    global_filter_stats["filtering_history"].append(entry)
            run_dur = time.time() - run_start
            run_stats["duration"] = run_dur
            run_stats["active_tasks_after"] = len(active_task_keys)
            if inter:
                run_stats["score"] = overall.get("overall_top2_score", 0)
                run_stats["solved_tasks"] = sum(1 for t in task_results if t.get("task_score", 0) > 0)
                run_stats["total_tasks"] = overall.get("total_tasks", 0)
            run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
            session_logger.log_run_completion(
                run_stats.get("score", 0),
                {
                    "model": model_basename,
                    "run_number": run_num + 1,
                    "duration": run_dur,
                    "solved_tasks": run_stats.get("solved_tasks", 0),
                    "total_tasks": run_stats.get("total_tasks", 0),
                    "active_tasks_remaining": len(active_task_keys),
                },
            )
            elapsed = time.time() - start_time
            print(
                f"Run {run_num + 1} complete in {run_dur:.1f}s | "
                f"elapsed {elapsed:.1f}s | active remaining {len(active_task_keys)}"
            )
        run_logger.log_model_end(logged_model_idx)
    print(f"\n🎯 SCORING SUMMARY AFTER MODEL {model_idx + 1}/{len(MODEL_PATHS)}: {model_basename}\n{'=' * 60}")
    model_aug_meta = {
        "total_model_outputs": counters["total_raw"],
        "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
        "model_info": f"After all runs for {model_basename}",
    }
    run_log_data = run_logger.run_data
    mres = score_if_solutions_available(
        SUBMISSION_PATH,
        DATA_PATH,
        all_task_keys_loaded,
        model_aug_meta,
        run_log_data,
        aggregated_predictions,
        skip_visuals=model_scaling_enabled,
    )
    if mres:
        overall = mres.get("overall_stats", {})
        score = overall.get("overall_top2_score", 0.0)
        top1_score = overall.get("overall_top1_score")
        task_res = mres.get("task_results", [])
        solved = sum(1 for t in task_res if t.get("task_score", 0) > 0)
        total_tasks = overall.get("total_tasks", len(all_task_keys_loaded))
        solved_pct = (solved / total_tasks * 100) if total_tasks else 0.0
        print(
            f"🏆 Final Score: {score:.3f}\n"
            f"✅ Tasks Solved: {solved}/{total_tasks} ({solved_pct:.1f}%)\n"
            f"🔄 Active Remaining: {len(active_task_keys)}\n{'=' * 60}"
        )
    else:
        top1_score = None
        score = None
        solved = None
        total_tasks = None
        print("📝 No scoring available for this model\n{'=' * 60}")
    if model_scaling_enabled and scaling_collector is not None and ttft_phase_context is not None:
        try:
            scaling_collector.start_phase(ttft_phase_context)
        except Exception as exc:
            print(f"⚠️ Scaling TTFT phase start failed: {exc}")
        else:
            phase_end = time.time()
            devices_per_host = device_summary.get("devices_per_host")
            host_count = None
            try:
                if devices_per_host and devices_per_host > 0:
                    host_count = max(1, world_size // devices_per_host)
            except Exception:
                host_count = None
            metrics_row = {
                "time_start": ttft_phase_context.time_start,
                "time_end": phase_end,
                "commit_sha": repo_state.get("commit_sha"),
                "git_branch": repo_state.get("git_branch"),
                "git_dirty": repo_state.get("git_dirty"),
                "host_count": host_count,
                "devices_per_host": devices_per_host,
                "world_size": world_size,
                "device_type": device_summary.get("device_type"),
                "vram_gb": device_summary.get("vram_gb"),
                "driver_version": device_summary.get("driver_version"),
                "cuda_rocm_xla_version": device_summary.get("cuda_rocm_xla_version"),
                "scaling_enabled": True,
                "scaling_phases": "ttft_airv",
                "model_name": model_basename,
                "ttt_enabled": ttt_enabled,
                "airv_enabled": airv_enabled,
                "items_solved": solved,
                "items_scored": total_tasks,
                "items_failed": (total_tasks - solved) if (total_tasks is not None and solved is not None) else None,
                "top1_pass": top1_score,
                "top2_pass": score,
                "beam_size": _S("num_beams", "inference", 1),
                "temperature": _S("temperature", "inference", None),
                "top_p": _S("top_p", "inference", None),
                "dataset_mixture_json": json.dumps({}),
                "delta_vs_prev_phase_json": json.dumps({}),
                "determinism_flags_json": json.dumps({"beam_size": _S("num_beams", "inference", 1)}),
                "shape_metadata_json": json.dumps({"model_type": _S("model_type", "general", "seq2seq")}),
                "precision_metadata_json": json.dumps(
                    {
                        "use_bf16": _S("use_bf16", "training", False),
                        "use_fp16": _S("use_fp16", "training", False),
                    }
                ),
            }
            if ttft_train_metrics:
                for key, value in ttft_train_metrics.items():
                    if key in SCALING_CSV_COLUMNS and value is not None:
                        metrics_row[key] = value
            ood_metrics_final = {}
            if ood_panel_info:
                ood_metrics_final = _evaluate_ood_panel(
                    "ttft_airv",
                    model_path_current,
                    current_model_settings,
                    ood_panel_info,
                    airv_enabled=airv_enabled,
                    baseline_score=score,
                )
                if ood_metrics_final.get("ood_panel_loss") is not None:
                    metrics_row["ood_panel_loss"] = ood_metrics_final["ood_panel_loss"]
                if ood_metrics_final.get("ood_offset_vs_indist") is not None:
                    metrics_row["ood_offset_vs_indist"] = ood_metrics_final["ood_offset_vs_indist"]
            summary_payload = {
                "run_id": run_logger.run_id,
                "phase": "ttft_airv",
                "model": model_basename,
                "items_solved": solved,
                "items_scored": total_tasks,
                "score_top2": score,
                "duration_s": phase_end - ttft_phase_context.time_start,
                "ood_panel_loss": ood_metrics_final.get("ood_panel_loss") if ood_metrics_final else None,
            }
            final_ttft_rows = build_ttft_task_rows(ttt_items, ttft_train_metrics) if ttft_train_metrics else None
            try:
                scaling_collector.finalize_phase(metrics_row, summary=summary_payload, ttft_tasks=final_ttft_rows)
            except Exception as exc:
                print(f"⚠️ Scaling metrics finalize failed: {exc}")

    state.aggregated_predictions = aggregated_predictions
    state.last_score = last_score
    state.last_solved = last_solved
    tasks.active_keys = active_task_keys


def _print_finalization_banner(runtime: RuntimeContext, active_task_count: int) -> float:
    print("\n" + "=" * 70 + "\nALL MODEL PROCESSING COMPLETE\n" + "=" * 70)
    if SCALING_ENABLED and runtime.scaling_collector is not None:
        try:
            runtime.scaling_collector.print_csv_to_logs()
        except Exception as exc:
            print(f"⚠️ Failed to print CSV data to logs: {exc}")
    total_time = time.time() - runtime.start_time
    print(
        f"Total execution time: {total_time:.1f}s\n"
        f"Active tasks remaining: {active_task_count}\n"
        f"Final submission: {SUBMISSION_PATH}"
    )
    return total_time


def _maybe_run_refine_after_vote_stage(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
) -> dict[str, Any] | None:
    if not MODEL_PATHS or DISABLE_REFINEMENT:
        return None

    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    aggregated_predictions = state.aggregated_predictions
    all_task_data = tasks.all_task_data

    try:
        refine_source, rfv = select_refine_after_vote_source(MODEL_PATHS, MODEL_SETTINGS)
        default_model = refine_source or MODEL_PATHS[0]
        if not rfv.get("enabled", False):
            return None

        refine_model_path = resolve_refine_model_path(rfv, default_model)
        train_cfg = (MODEL_SETTINGS.get(refine_model_path, {}) or {}).get("training", {})
        refine_train = train_cfg.get("refine", {}) or {}
        steps = int(rfv.get("iterative_steps") or refine_train.get("iterative_steps", 2))
        top_k = int(rfv.get("top_k", 1))
        print(
            f"\n🔧 Refine-After-Vote enabled: refining top-{top_k} per task using "
            f"{os.path.basename(refine_model_path)} (steps={steps})"
        )
        refine_stage_info: dict[str, Any] = {
            "model_path": refine_model_path,
            "top_k": top_k,
            "steps": steps,
            "start_time": time.time(),
            "run_logger_idx": None,
            "result": None,
            "duration": 0.0,
        }
        if run_logger is not None:
            refine_stage_info["run_logger_idx"] = run_logger.log_model_start(
                "refine_after_vote",
                {
                    "stage": "refine_after_vote",
                    "refine_model": refine_model_path,
                    "top_k": top_k,
                    "steps": steps,
                },
            )
        session_logger.log_custom_event(
            "refine_after_vote_start",
            f"Refining with {os.path.basename(refine_model_path)}",
            {
                "model_path": refine_model_path,
                "top_k": top_k,
                "steps": steps,
            },
        )
        refine_result = refine_after_vote_enhancement(
            aggregated_predictions,
            all_task_data,
            refine_model_path,
            top_k=top_k,
            steps=steps,
            rfv_settings=rfv,
        )
        refine_stage_info["duration"] = time.time() - refine_stage_info["start_time"]
        refine_stage_info["result"] = refine_result or {}
        return refine_stage_info
    except Exception as exc:
        print(f"[Refine-After-Vote] Error: {exc}")
    return None


def _generate_submission_metadata(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    refine_stage_info: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    aggregated_predictions = state.aggregated_predictions
    counters = state.counters
    global_aug_stats = state.global_aug_stats
    global_filter_stats = state.global_filter_stats
    per_run_predictions = state.per_run_predictions
    per_model_predictions = state.per_model_predictions
    model_paths_for_tracking = state.model_paths_for_tracking
    run_logger = runtime.run_logger

    make_submission(aggregated_predictions, tasks.submission_keys, SUBMISSION_PATH)
    print("Submission generation finished.\n--- Final Post-processing Stats (All Runs) ---")
    print(f"Total raw model outputs: {counters['total_raw']}")
    if counters["total_raw"] > 0:
        parse_perc = counters["total_parsed"] / counters["total_raw"] * 100
        dec_total_perc = counters["total_valid"] / counters["total_raw"] * 100
        print(
            f"Parsed by output_to_grid: {counters['total_parsed']} ({parse_perc:.2f}%)\n"
            f"Decoded & validated (of total raw): {counters['total_valid']} ({dec_total_perc:.2f}%)"
        )
    else:
        print(f"Parsed by output_to_grid: {counters['total_parsed']}\nDecoded & validated: {counters['total_valid']}")

    overall_stats = {
        "total_raw_outputs": counters["total_raw"],
        "total_parsed_outputs": counters["total_parsed"],
        "total_valid_outputs": counters["total_valid"],
    }
    task_stats = {
        "total_tasks_loaded": len(tasks.loaded_keys),
        "active_tasks_remaining": len(tasks.active_keys),
        "tasks_processed": len(tasks.loaded_keys) - len(tasks.active_keys),
    }
    run_logger.log_overall_stats(overall_stats)
    run_logger.log_task_stats(task_stats)

    granular_data = {
        "per_run_predictions": per_run_predictions,
        "per_model_predictions": per_model_predictions,
        "model_paths_for_tracking": model_paths_for_tracking,
        "ensemble_settings_per_model": [get_ensemble_settings(mp) for mp in model_paths_for_tracking],
    }
    aug_meta: dict[str, Any] = {
        "total_model_outputs": counters["total_raw"],
        "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
        "total_augmentations_generated": global_aug_stats["total_augmentations_generated"],
        "successful_augmentations": global_aug_stats["successful_augmentations"],
        "failed_augmentations": global_aug_stats["failed_augmentations"],
        "augmentation_type_breakdown": global_aug_stats["augmentation_type_breakdown"],
        "parsing_error_breakdown": {
            "empty_output": counters["total_raw"] - counters["total_parsed"],
            "invalid_format": 0,
            "grid_validation_failed": counters["total_parsed"] - counters["total_valid"],
        },
        "filtering_stats": global_filter_stats,
    }
    if refine_stage_info:
        result_stats = refine_stage_info.get("result") or {}
        aug_meta["refine_after_vote"] = {
            "model_path": refine_stage_info.get("model_path"),
            "model_name": os.path.basename(refine_stage_info.get("model_path", ""))
            if refine_stage_info.get("model_path")
            else None,
            "top_k": refine_stage_info.get("top_k"),
            "steps": refine_stage_info.get("steps"),
            "duration_seconds": refine_stage_info.get("duration", 0.0),
            "refined_predictions": result_stats.get("refined_predictions", 0),
            "affected_tasks": result_stats.get("affected_tasks", 0),
        }

    return aug_meta, granular_data


def _score_submission_and_update_progress(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    refine_stage_info: dict[str, Any] | None,
    aug_meta: dict[str, Any],
    granular_data: dict[str, Any],
) -> dict[str, Any] | None:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    scaling_collector = runtime.scaling_collector
    aggregated_predictions = state.aggregated_predictions
    active_task_keys = tasks.active_keys
    all_task_keys_loaded = tasks.loaded_keys

    last_score = state.last_score
    last_solved = state.last_solved
    progress_log = state.progress_log

    scoring_result = score_if_solutions_available(
        SUBMISSION_PATH,
        DATA_PATH,
        all_task_keys_loaded,
        aug_meta,
        run_logger.run_data,
        aggregated_predictions,
        granular_scoring_data=granular_data,
        skip_visuals=bool(scaling_collector),
    )

    if scoring_result:
        if refine_stage_info:
            overall = scoring_result.get("overall_stats", {})
            task_results = scoring_result.get("task_results", [])
            score = overall.get("overall_top2_score", 0.0)
            solved = sum(1 for t in task_results if t.get("task_score", 0) > 0)
            total_tasks = overall.get("total_tasks", len(all_task_keys_loaded))
            score_delta = score - last_score
            solved_delta = solved - last_solved
            checkpoint_name = (
                f"Refine {os.path.basename(refine_stage_info['model_path'])}"
                if refine_stage_info.get("model_path")
                else "Refine-After-Vote"
            )
            progress_log.append(
                {
                    "checkpoint": checkpoint_name,
                    "score": score,
                    "score_delta": score_delta,
                    "solved": solved,
                    "solved_delta": solved_delta,
                    "total": total_tasks,
                    "active_remaining": len(active_task_keys),
                    "time_elapsed": time.time() - runtime.start_time,
                    "errors": [],
                    "has_errors": False,
                }
            )
            last_score = score
            last_solved = solved
            if refine_stage_info.get("run_logger_idx") is not None:
                refine_run_stats = {
                    "start_time": refine_stage_info.get("start_time"),
                    "duration": refine_stage_info.get("duration", 0.0),
                    "active_tasks_after": len(active_task_keys),
                    "score": score,
                    "solved_tasks": solved,
                    "total_tasks": total_tasks,
                    "final_score": score,
                    "final_solved": solved,
                }
                run_logger.log_model_run(refine_stage_info["run_logger_idx"], "refine", refine_run_stats)
                run_logger.log_model_end(refine_stage_info["run_logger_idx"])
            session_logger.log_custom_event(
                "refine_after_vote_complete",
                "Refine stage completed",
                {
                    "score": score,
                    "solved": solved,
                    "total_tasks": total_tasks,
                    "duration_seconds": refine_stage_info.get("duration", 0.0),
                },
            )
        run_logger.log_scoring_results(scoring_result)
    elif refine_stage_info:
        if refine_stage_info.get("run_logger_idx") is not None:
            refine_run_stats = {
                "start_time": refine_stage_info.get("start_time"),
                "duration": refine_stage_info.get("duration", 0.0),
                "active_tasks_after": len(active_task_keys),
            }
            run_logger.log_model_run(refine_stage_info["run_logger_idx"], "refine", refine_run_stats)
            run_logger.log_model_end(refine_stage_info["run_logger_idx"])
        session_logger.log_custom_event(
            "refine_after_vote_complete",
            "Refine stage completed without scoring",
            {
                "duration_seconds": refine_stage_info.get("duration", 0.0),
                "reason": "scoring_unavailable",
            },
        )

    state.last_score = last_score
    state.last_solved = last_solved
    return scoring_result


def _display_progress_summary(runtime: RuntimeContext, state: PipelineState) -> None:
    progress_log = state.progress_log
    if not progress_log:
        return

    error_tracker = state.error_tracker
    run_logger = runtime.run_logger

    print("\n" + "=" * 90 + "\n📊 PROGRESS SUMMARY TABLE\n" + "=" * 90)
    print(
        
            f"{'Checkpoint':<25} {'Score':<8} {'Delta':<8} "
            f"{'Solved':<8} {'Delta':<6} {'Active':<7} "
            f"{'Time(s)':<8} {'Status':<9}"
        
    )
    print("-" * 90)
    total_errors = 0
    for entry in progress_log:
        checkpoint = entry["checkpoint"][:24]
        score = f"{entry['score']:.3f}"
        sdelta = f"{entry['score_delta']:+.3f}" if entry["score_delta"] != 0 else "+0.000"
        solved = f"{entry['solved']}/{entry['total']}"
        sdd = f"{entry['solved_delta']:+d}" if entry["solved_delta"] != 0 else "+0"
        active = str(entry["active_remaining"])
        elapsed = f"{entry['time_elapsed']:.1f}"
        status = "❌ ERROR" if entry.get("has_errors", False) else "✅ OK"
        if entry.get("has_errors", False):
            total_errors += 1
        print(f"{checkpoint:<25} {score:<8} {sdelta:<8} {solved:<8} {sdd:<6} {active:<7} {elapsed:<8} {status}")
    print("=" * 90)
    if len(progress_log) > 1:
        total_score_gain = progress_log[-1]["score"] - progress_log[0]["score"]
        total_solved_gain = progress_log[-1]["solved"] - progress_log[0]["solved"]
        success_rate = ((len(progress_log) - total_errors) / len(progress_log)) * 100
        print(
            f"🚀 Total Progress: Score +{total_score_gain:.3f} | "
            f"Tasks +{total_solved_gain} | Time {progress_log[-1]['time_elapsed']:.1f}s"
        )
        print(
            f"📈 Success Rate: {success_rate:.1f}% ({len(progress_log) - total_errors}/{len(progress_log)}) | "
            f"Errors: {total_errors}"
        )
        if total_errors > 0:
            print("\n⚠️ ERROR SUMMARY:")
            print(
                " Training Errors: "
                f"{len(error_tracker['training_errors'])}\n Inference Errors: {len(error_tracker['inference_errors'])}"
            )
            recent = [
                f"{entry['checkpoint']}: {msg}"
                for entry in progress_log
                if entry.get("has_errors")
                for msg in entry.get("errors", [])
            ][-3:]
            if recent:
                print(" Recent Errors:")
                for line in recent:
                    print(f" • {line}")
    try:
        csv_dir = Path(getattr(run_logger, "logs_dir", "run_logs"))
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / f"{getattr(run_logger, 'run_id', 'run')}_progress.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "checkpoint",
                    "score",
                    "score_delta",
                    "solved",
                    "solved_delta",
                    "active",
                    "time_seconds",
                    "status",
                ]
            )
            for entry in progress_log:
                writer.writerow(
                    [
                        entry["checkpoint"],
                        f"{entry['score']:.3f}",
                        f"{entry['score_delta']:+.3f}",
                        f"{entry['solved']}/{entry['total']}",
                        f"{entry['solved_delta']:+d}",
                        entry["active_remaining"],
                        f"{entry['time_elapsed']:.1f}",
                        "ERROR" if entry.get("has_errors") else "OK",
                    ]
                )
        print(f"🗂️ Progress summary CSV saved to {csv_path}")
    except Exception as exc:
        print(f"⚠️ Failed to write progress summary CSV: {exc}")
    print("=" * 90)


def _finalize_run_artifacts(runtime: RuntimeContext) -> None:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger

    run_logger.finalize_run("completed")
    try:
        export_scaling_artifacts(run_logger.run_id)
    except Exception as exc:
        print(f"⚠️ Failed to stage scaling artifacts locally: {exc}")
    print(
        "\n"
        + "=" * 70
        + f"\n✅ COMPLETED: {RUN_TITLE}\n🆔 Run ID: {run_logger.run_id}\n📁 Run logs: {run_logger.run_log_file}"
    )
    scoring_vis_dir = "/kaggle/working/scoring_visualizations" if runtime.is_kaggle else "scoring_visualizations"
    if os.path.exists(os.path.join(scoring_vis_dir, "scoring_report.html")):
        port = 8000
        print(
            f"\n🌐 START WEB SERVER FOR SCORING VISUALIZATIONS:\n"
            f" cd {scoring_vis_dir}\n"
            f" python -m http.server {port}\n"
            f" Then open: http://localhost:{port}/scoring_report.html\n"
            f" Or use: make serve PORT={port}"
        )
    session_logger.log_custom_event("session_end", "Finalizing session and creating archive")
    zip_path = finalize_session_logger()
    print(f"\n📦 Session archive created: {zip_path}" if zip_path else "\n⚠️ Failed to create session archive")
    print("=" * 70)


def finalize_pipeline(runtime: RuntimeContext, tasks: TaskLoadResult, state: PipelineState) -> None:
    aggregated_predictions = state.aggregated_predictions
    active_task_keys = tasks.active_keys

    _print_finalization_banner(runtime, len(active_task_keys))
    refine_stage_info = _maybe_run_refine_after_vote_stage(runtime, tasks, state)
    aug_meta, granular_data = _generate_submission_metadata(runtime, tasks, state, refine_stage_info)
    _score_submission_and_update_progress(
        runtime,
        tasks,
        state,
        refine_stage_info,
        aug_meta,
        granular_data,
    )
    _display_progress_summary(runtime, state)
    _finalize_run_artifacts(runtime)

    state.aggregated_predictions = aggregated_predictions
    state.refine_stage_info = refine_stage_info
