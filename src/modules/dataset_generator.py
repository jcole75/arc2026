"""
Dataset generation module for ARC Prize 2025 solution.

This module is responsible for creating two primary types of datasets:
1.  TTT (Test-Time Training) Dataset:
    This dataset is designed for "meta-learning" or learning to transform.
    It works as follows:
    - For each original task, one augmentation (variant) is created.
    - From this augmented task's training examples, a leave-one-out strategy is applied.
    - One example is held out (its input becomes the test input, its output the target).
    - The remaining examples from the augmented task are formatted into a prompt.
    - The final TTT item consists of this prompt and the expected output string for the
      held-out example.
    - The goal is to train the model to infer the transformation rule from a few
      examples and apply it to a new input.

2.  Inference Dataset:
    This dataset consists of multiple augmentations (variations) of the original
    training tasks if AIRV is enabled. If AIRV is disabled (0-shot), it consists
    of the original, un-augmented tasks.
    - For each original task:
        - If AIRV enabled: a specified number of augmentations are generated.
          The distribution aims to meet a target total while ensuring
          each task receives a minimum number of variations.
        - If AIRV disabled: the original task itself is used.
    - Each item (augmented task or original task) becomes an entry in the
      inference dataset, along with its corresponding decoder description
      (identity for 0-shot).

The module also includes functionality to convert the generated TTT items into
HuggingFace `Dataset` objects, suitable for training and evaluation pipelines.
"""

import math
import os
import json
import hashlib
import re
from typing import Any
from random import shuffle  # Added sample

import numpy as np
import tqdm
from transformers import AutoTokenizer

from . import config
from .augmentation_framework import get_n_augs_flexible
from .config import SYMBOL_ENCODING, debug_print, verbose_print
from .difference_map import build_difference_map_metadata
from .grid_features import GRID_FEATURE_COLUMNS, build_grid_feature_metadata
from .hf_compat import configure_tokenizer_context_limits
from .grid_utils import (
    grid_to_nvarc_string,
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    prompt_style_uses_compact_suffix,
)
from .refine_utils import ensure_general_prompt_prefix
from .power_sampling import PowerSampler, PowerSamplingSettings, estimate_task_weight
from .safe_uniform_crop import attach_safe_uniform_crop_to_decoder, crop_task_with_safe_uniform_crop
from .transformations import GEOM_FUNCTIONS


def get_token_count_estimate(text: str, tokenizer=None) -> int:
    """Get rough token count estimate. Use actual tokenizer if provided, else word count * 1.3"""
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Fallback: rough estimate (words * 1.3 to account for subword tokenization)
    return max(1, int(len(text.split()) * 1.3))


def _nonnegative_int_or_none(value: Any) -> int | None:
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed >= 0 else None


def _bool_setting(value: Any, default: bool = False) -> bool:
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


def _left_truncate_text_tokens(
    text: str,
    max_tokens: int,
    tokenizer=None,
) -> tuple[str, int, int]:
    """Keep the rightmost tokenizer tokens from text."""
    try:
        limit = int(max_tokens)
    except Exception:
        return text, get_token_count_estimate(text, tokenizer), 0
    if limit <= 0:
        return "", 0, get_token_count_estimate(text, tokenizer)
    if tokenizer is None or not hasattr(tokenizer, "encode") or not hasattr(tokenizer, "decode"):
        return text, get_token_count_estimate(text, tokenizer), 0
    try:
        token_ids = list(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return text, get_token_count_estimate(text, tokenizer), 0
    original_tokens = len(token_ids)
    if original_tokens <= limit:
        return text, original_tokens, 0
    kept_ids = token_ids[-limit:]
    try:
        truncated = tokenizer.decode(
            kept_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        truncated = tokenizer.decode(kept_ids)
    return truncated, len(kept_ids), original_tokens - len(kept_ids)


def _limit_task_support_examples(task: dict, max_support_pairs: int | None) -> tuple[dict, int]:
    """Return a prompt task with at most max_support_pairs training examples."""
    limit = _nonnegative_int_or_none(max_support_pairs)
    if limit is None or not isinstance(task, dict):
        return task, 0
    train_examples = task.get("train", [])
    if not isinstance(train_examples, list) or len(train_examples) <= limit:
        return task, 0
    limited_task = dict(task)
    limited_task["train"] = list(train_examples[:limit])
    return limited_task, len(train_examples) - limit


def _normalize_support_pair_mode(value: Any) -> str:
    mode = str(value or "original").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "original",
        "none": "original",
        "default": "original",
        "full": "original",
        "all": "original",
        "real": "original",
        "support0": "zero",
        "no_support": "zero",
        "none_support": "zero",
        "color": "color_row",
        "colors": "color_row",
        "color_rows": "color_row",
        "color_scheme": "color_row",
        "real1_color": "real1_color_row",
        "one_real_color_row": "real1_color_row",
        "one_real_plus_color_row": "real1_color_row",
        "first_real_color_row": "real1_color_row",
        "real2_color": "real2_color_row",
        "two_real_color_row": "real2_color_row",
        "two_real_plus_color_row": "real2_color_row",
        "first_two_real_color_row": "real2_color_row",
        "mixed_color": "mixed_color_row",
        "mixed_colors": "mixed_color_row",
        "mix_color_row": "mixed_color_row",
        "color_row_mix": "mixed_color_row",
        "mixed_real1_color_row": "mixed_color_row",
        "mix_real1_color_row": "mixed_color_row",
        "mixed_real_color_row": "mixed_color_row",
        "mix_real_color_row": "mixed_color_row",
        "smart_color": "smart_color_row",
        "smart_colors": "smart_color_row",
        "smart_real1_color_row": "smart_color_row",
        "feature_color_row": "smart_color_row",
        "feature_real1_color_row": "smart_color_row",
        "left_half": "half_left",
        "right_half": "half_right",
        "both_halves": "half_both",
        "vertical_half": "half_both",
        "vertical_halves": "half_both",
        "support1_half_both": "support1_half",
        "half_both_one": "support1_half",
        "half_both_one_support": "support1_half",
        "one_support_half_both": "support1_half",
        "first_support_half_both": "support1_half",
        "support_one_half_both": "support1_half",
        "one_support_half": "support1_half",
        "first_support_half": "support1_half",
        "support_one_half": "support1_half",
        "one_support_left_half": "support1_half_left",
        "first_support_left_half": "support1_half_left",
        "one_support_right_half": "support1_half_right",
        "first_support_right_half": "support1_half_right",
        "random_half": "support1_random_half",
        "rand_half": "support1_random_half",
        "support1_rand_half": "support1_random_half",
        "one_support_random_half": "support1_random_half",
        "first_support_random_half": "support1_random_half",
        "support_one_random_half": "support1_random_half",
        "real1_half": "real1_half_both",
        "one_real_half_both": "real1_half_both",
        "one_real_plus_half_both": "real1_half_both",
        "first_real_half_both": "real1_half_both",
        "real2_half": "real2_half_both",
        "two_real_half_both": "real2_half_both",
        "two_real_plus_half_both": "real2_half_both",
        "first_two_real_half_both": "real2_half_both",
        "fit_full1_colorrow_half5": "full1_color_row_random_half5",
        "full1_colorrow_half5": "full1_color_row_random_half5",
        "full1_color_row_half5": "full1_color_row_random_half5",
        "full1_color_row_random_half": "full1_color_row_random_half5",
        "real1_colorrow_half5": "full1_color_row_random_half5",
        "real1_color_row_half5": "full1_color_row_random_half5",
        "real1_color_row_random_half5": "full1_color_row_random_half5",
    }
    return aliases.get(mode, mode)


def _normalize_support_pack_policy(value: Any) -> str:
    policy = str(value or "none").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "none",
        "off": "none",
        "false": "none",
        "0": "none",
        "default": "none",
        "anchor": "anchor_then_left_trunc",
        "anchor_left_trunc": "anchor_then_left_trunc",
        "anchor_then_trunc": "anchor_then_left_trunc",
        "anchor_then_left_truncate": "anchor_then_left_trunc",
        "anchor_left_truncate": "anchor_then_left_trunc",
        "full_anchor": "anchor_then_left_trunc",
        "one_full_anchor": "anchor_then_left_trunc",
    }
    return aliases.get(policy, policy)


def _mixed_support_selector_text(selector: Any) -> str:
    if selector is None:
        return ""
    try:
        return json.dumps(selector, sort_keys=True, default=str)
    except Exception:
        return repr(selector)


def _select_effective_support_pair_mode(mode: str, selector: Any = None) -> str:
    if mode != "mixed_color_row":
        return mode
    selector_text = _mixed_support_selector_text(selector)
    digest = hashlib.sha1(selector_text.encode("utf-8")).digest()
    return "real1_color_row" if digest[0] & 1 else "color_row"


def _select_single_half_side(selector: Any = None) -> str:
    selector_text = _mixed_support_selector_text(selector)
    if not selector_text:
        return "left"
    digest = hashlib.sha1(selector_text.encode("utf-8")).digest()
    return "right" if digest[0] & 1 else "left"


def _select_random_half_axis_and_fraction(selector: Any = None) -> tuple[str, float]:
    selector_text = _mixed_support_selector_text(selector)
    if not selector_text:
        return "cols", 0.0
    digest = hashlib.sha1(selector_text.encode("utf-8")).digest()
    axis = "cols" if digest[0] & 1 else "rows"
    fraction = int.from_bytes(digest[1:5], byteorder="big", signed=False) / float(2**32 - 1)
    return axis, min(1.0, max(0.0, fraction))


def _selector_digest(selector: Any = None, *, salt: str = "") -> bytes:
    selector_text = _mixed_support_selector_text(selector)
    if salt:
        selector_text = f"{selector_text}|{salt}"
    return hashlib.sha1(selector_text.encode("utf-8")).digest()


def _selector_index(count: int, selector: Any = None, *, salt: str = "") -> int:
    if count <= 0:
        return 0
    digest = _selector_digest(selector, salt=salt)
    return int.from_bytes(digest[:4], byteorder="big", signed=False) % count


def _selector_percent(selector: Any = None, *, salt: str = "") -> int:
    digest = _selector_digest(selector, salt=salt)
    return int.from_bytes(digest[:4], byteorder="big", signed=False) % 100


def _grid_area_or_zero(grid: Any) -> int:
    if not is_grid(grid):
        return 0
    return len(grid) * (len(grid[0]) if grid and grid[0] else 0)


def _select_smart_color_row_mode(source_examples: list[dict[str, Any]]) -> str:
    """Small feature heuristic for choosing compact color-only versus one-real support."""
    if not source_examples:
        return "color_row"
    colors: set[int] = set()
    input_areas: list[int] = []
    for example in source_examples:
        if is_grid(example.get("input")):
            colors.update(_encountered_colors(example["input"]))
            input_areas.append(_grid_area_or_zero(example["input"]))
        if is_grid(example.get("output")):
            colors.update(_encountered_colors(example["output"]))
    avg_input_area = sum(input_areas) / max(len(input_areas), 1)
    if len(colors) >= 10 and avg_input_area <= 250:
        return "color_row"
    return "real1_color_row"


def _copy_grid(grid: Any) -> list[list[int]]:
    return [[int(cell) for cell in row] for row in grid]


def _copy_support_example(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": _copy_grid(example["input"]),
        "output": _copy_grid(example["output"]),
    }


def _support_example_size(example: dict[str, Any]) -> int:
    return _grid_area_or_zero(example.get("input")) + _grid_area_or_zero(example.get("output"))


def _valid_support_examples(task: dict) -> list[dict[str, Any]]:
    train_examples = task.get("train", []) if isinstance(task, dict) else []
    if not isinstance(train_examples, list):
        return []
    return [
        example
        for example in train_examples
        if isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output"))
    ]


def _encountered_colors(grid: Any) -> list[int]:
    colors: list[int] = []
    seen: set[int] = set()
    if not is_grid(grid):
        return colors
    for row in grid:
        for cell in row:
            value = int(cell)
            if value not in seen:
                seen.add(value)
                colors.append(value)
    return colors


def _color_row_support_example(example: dict[str, Any]) -> dict[str, Any] | None:
    inp = _encountered_colors(example.get("input"))
    out = _encountered_colors(example.get("output"))
    if not inp or not out:
        return None
    return {"input": [inp], "output": [out]}


def _vertical_half_grid(grid: Any, side: str) -> list[list[int]] | None:
    if not is_grid(grid):
        return None
    copied = _copy_grid(grid)
    width = len(copied[0]) if copied and copied[0] else 0
    if width <= 0:
        return None
    if side == "left":
        end = max(1, (width + 1) // 2)
        return [row[:end] for row in copied]
    start = min(width - 1, width // 2)
    return [row[start:] for row in copied]


def _horizontal_half_grid(grid: Any, side: str) -> list[list[int]] | None:
    if not is_grid(grid):
        return None
    copied = _copy_grid(grid)
    height = len(copied)
    if height <= 0:
        return None
    if side == "top":
        end = max(1, (height + 1) // 2)
        return copied[:end]
    start = min(height - 1, height // 2)
    return copied[start:]


def _contiguous_half_grid(grid: Any, axis: str, start_fraction: float) -> list[list[int]] | None:
    if not is_grid(grid):
        return None
    copied = _copy_grid(grid)
    if axis == "rows":
        length = len(copied)
        if length <= 0:
            return None
        span = max(1, (length + 1) // 2)
        max_start = max(0, length - span)
        start = min(max_start, max(0, int(round(float(start_fraction) * max_start))))
        return copied[start : start + span]

    width = len(copied[0]) if copied and copied[0] else 0
    if width <= 0:
        return None
    span = max(1, (width + 1) // 2)
    max_start = max(0, width - span)
    start = min(max_start, max(0, int(round(float(start_fraction) * max_start))))
    return [row[start : start + span] for row in copied]


def _vertical_half_support_example(example: dict[str, Any], side: str) -> dict[str, Any] | None:
    inp = _vertical_half_grid(example.get("input"), side)
    out = _vertical_half_grid(example.get("output"), side)
    if inp is None or out is None:
        return None
    return {"input": inp, "output": out}


def _random_half_support_example(example: dict[str, Any], axis: str, start_fraction: float) -> dict[str, Any] | None:
    inp = _contiguous_half_grid(example.get("input"), axis, start_fraction)
    out = _contiguous_half_grid(example.get("output"), axis, start_fraction)
    if inp is None or out is None:
        return None
    return {"input": inp, "output": out}


def _build_support_examples_for_mode(
    source_examples: list[dict[str, Any]],
    mode: str,
    support_selector: Any = None,
) -> list[dict[str, Any]]:
    if mode == "zero":
        return []
    if mode == "original":
        return [_copy_support_example(example) for example in source_examples]
    if mode == "full1_color_row_random_half5":
        if not source_examples:
            return []
        full_idx = _selector_index(len(source_examples), support_selector, salt="sticky_full")
        compact_indices = [idx for idx in range(len(source_examples)) if idx != full_idx]
        random_half_applies = bool(compact_indices) and _selector_percent(
            support_selector,
            salt="random_half5",
        ) < 5
        random_half_idx = (
            compact_indices[_selector_index(len(compact_indices), support_selector, salt="random_half_idx")]
            if random_half_applies
            else None
        )

        transformed: list[dict[str, Any]] = []
        for idx in compact_indices:
            example = source_examples[idx]
            if idx == random_half_idx:
                axis, start_fraction = _select_random_half_axis_and_fraction(
                    {"selector": support_selector, "support_index": idx, "mode": mode}
                )
                half = _random_half_support_example(example, axis, start_fraction)
                if half is not None:
                    transformed.append(half)
                    continue
            summary = _color_row_support_example(example)
            if summary is not None:
                transformed.append(summary)

        # Keep the real support adjacent to the query so left truncation preserves it.
        transformed.append(_copy_support_example(source_examples[full_idx]))
        return transformed

    keep_real_count = 0
    transform_source_count: int | None = None
    base_mode = mode
    real_prefix_match = re.fullmatch(r"real(\d+)_(.+)", mode)
    if real_prefix_match:
        keep_real_count = max(0, int(real_prefix_match.group(1)))
        base_mode = real_prefix_match.group(2)
    support_prefix_match = re.fullmatch(r"support(\d+)_(.+)", mode)
    if support_prefix_match:
        transform_source_count = max(0, int(support_prefix_match.group(1)))
        base_mode = support_prefix_match.group(2)
    transformed: list[dict[str, Any]] = []
    remaining = list(source_examples)
    if keep_real_count > 0 and remaining:
        for example in remaining[:keep_real_count]:
            transformed.append(_copy_support_example(example))
        remaining = remaining[keep_real_count:]
    if transform_source_count is not None:
        remaining = remaining[:transform_source_count]

    for example in remaining:
        if base_mode == "color_row":
            summary = _color_row_support_example(example)
            if summary is not None:
                transformed.append(summary)
        elif base_mode in {"half", "half_left", "half_right"}:
            if base_mode == "half":
                side = _select_single_half_side(support_selector)
            else:
                side = "left" if base_mode == "half_left" else "right"
            half = _vertical_half_support_example(example, side)
            if half is not None:
                transformed.append(half)
        elif base_mode == "random_half":
            axis, start_fraction = _select_random_half_axis_and_fraction(support_selector)
            half = _random_half_support_example(example, axis, start_fraction)
            if half is not None:
                transformed.append(half)
        elif base_mode == "half_both":
            for side in ("left", "right"):
                half = _vertical_half_support_example(example, side)
                if half is not None:
                    transformed.append(half)
        else:
            return [_copy_support_example(example) for example in source_examples]
    return transformed


def _apply_support_pair_policy(
    task: dict,
    max_support_pairs: int | None,
    support_pair_mode: Any,
    support_selector: Any = None,
) -> tuple[dict, int, dict[str, Any]]:
    """Apply support-pair reduction/summarization before prompt rendering."""
    mode = _normalize_support_pair_mode(support_pair_mode)
    effective_mode = _select_effective_support_pair_mode(mode, support_selector)
    source_examples = _valid_support_examples(task)
    if mode == "smart_color_row":
        effective_mode = _select_smart_color_row_mode(source_examples)
    if effective_mode == "original":
        limited_task, dropped = _limit_task_support_examples(task, max_support_pairs)
        return limited_task, dropped, {
            "mode": mode,
            "effective_mode": effective_mode,
            "source_examples": len(source_examples),
            "final_examples": len(limited_task.get("train", []) or []) if isinstance(limited_task, dict) else 0,
            "transformed": False,
        }

    transformed_examples = _build_support_examples_for_mode(source_examples, effective_mode, support_selector)
    limit = _nonnegative_int_or_none(max_support_pairs)
    dropped = 0
    if limit is not None and len(transformed_examples) > limit:
        dropped = len(transformed_examples) - limit
        if effective_mode == "full1_color_row_random_half5" and limit > 0:
            transformed_examples = transformed_examples[: limit - 1] + transformed_examples[-1:]
        else:
            transformed_examples = transformed_examples[:limit]
    reduced_task = dict(task)
    reduced_task["train"] = transformed_examples
    return reduced_task, dropped, {
        "mode": mode,
        "effective_mode": effective_mode,
        "source_examples": len(source_examples),
        "final_examples": len(transformed_examples),
        "transformed": True,
    }


def _apply_support_pack_policy(
    task: dict,
    support_pack_policy: Any,
    support_selector: Any = None,
) -> tuple[dict, dict[str, Any]]:
    """Reorder supports so one complete pair is adjacent to the query suffix."""
    policy = _normalize_support_pack_policy(support_pack_policy)
    train_examples = list(task.get("train", []) or []) if isinstance(task, dict) else []
    if policy in {"none", "original"} or len(train_examples) <= 1:
        return task, {
            "support_pack_policy": policy,
            "support_pack_applied": False,
            "final_examples": len(train_examples),
            "anchor_full_support_index": None,
        }
    if policy != "anchor_then_left_trunc":
        return task, {
            "support_pack_policy": policy,
            "support_pack_applied": False,
            "final_examples": len(train_examples),
            "anchor_full_support_index": None,
            "unsupported_support_pack_policy": True,
        }

    selector_offset = _selector_index(len(train_examples), support_selector, salt="anchor_tie")
    order = list(range(len(train_examples)))
    order = order[selector_offset:] + order[:selector_offset]
    anchor_idx = min(order, key=lambda idx: (_support_example_size(train_examples[idx]), idx))
    packed = [example for idx, example in enumerate(train_examples) if idx != anchor_idx]
    packed.append(train_examples[anchor_idx])
    packed_task = dict(task)
    packed_task["train"] = packed
    return packed_task, {
        "support_pack_policy": policy,
        "support_pack_applied": True,
        "final_examples": len(packed),
        "anchor_full_support_index": anchor_idx,
        "anchor_full_support_moved": anchor_idx != len(train_examples) - 1,
        "overflow_support_pairs": max(0, len(train_examples) - 1),
    }


def _stable_support_group_key(task_key: str, augmentation: dict[str, Any] | None) -> str:
    signature = _augmentation_replay_signature(augmentation or {})
    if signature is not None:
        try:
            sig_text = json.dumps(signature, sort_keys=True, default=str)
        except Exception:
            sig_text = repr(signature)
    else:
        try:
            sig_text = json.dumps(augmentation or {}, sort_keys=True, default=str)
        except Exception:
            sig_text = repr(augmentation)
    return f"{task_key}:{sig_text}"


def _support_limit_label(value: int | None) -> str:
    parsed = _nonnegative_int_or_none(value)
    return str(parsed) if parsed is not None else "none"


def _prepare_prompt_task(
    task: dict,
    *,
    prompt_style: str,
    format_prompt,
    max_input_tokens: int,
    tokenizer=None,
    left_truncation: bool = False,
    left_truncation_stats: dict[str, int] | None = None,
) -> tuple[dict, str, str, int, int]:
    """Build a prompt-ready task, trimming NVARC train examples to fit like the original notebook."""
    train_examples = task.get("train", [])
    test_examples = task.get("test", [])
    working_task = {
        "train": list(train_examples) if isinstance(train_examples, list) else [],
        "test": list(test_examples) if isinstance(test_examples, list) else [],
    }

    raw_prompt = makeprompt(working_task, style=prompt_style)
    formatted_prompt = format_prompt(raw_prompt)
    prompt_tokens = get_token_count_estimate(formatted_prompt, tokenizer)
    trimmed_examples = 0

    if str(prompt_style or "").lower() != "nvarc_chat":
        if left_truncation and prompt_tokens > max_input_tokens:
            original_tokens = int(prompt_tokens)
            formatted_prompt, prompt_tokens, _ = _left_truncate_text_tokens(
                formatted_prompt,
                max_input_tokens,
                tokenizer,
            )
            dropped_tokens = max(0, original_tokens - int(prompt_tokens))
            if dropped_tokens > 0 and left_truncation_stats is not None:
                left_truncation_stats["prompts"] = int(left_truncation_stats.get("prompts", 0)) + 1
                left_truncation_stats["tokens"] = int(left_truncation_stats.get("tokens", 0)) + dropped_tokens
                left_truncation_stats["max_original_tokens"] = max(
                    int(left_truncation_stats.get("max_original_tokens", 0)),
                    original_tokens,
                )
                left_truncation_stats["max_dropped_tokens"] = max(
                    int(left_truncation_stats.get("max_dropped_tokens", 0)),
                    dropped_tokens,
                )
        return working_task, raw_prompt, formatted_prompt, prompt_tokens, trimmed_examples

    # Mirror the NVARC notebook's cut_to_len behavior: drop leading train examples until the prompt fits.
    while prompt_tokens > max_input_tokens and len(working_task["train"]) > 1:
        working_task["train"] = working_task["train"][1:]
        trimmed_examples += 1
        raw_prompt = makeprompt(working_task, style=prompt_style)
        formatted_prompt = format_prompt(raw_prompt)
        prompt_tokens = get_token_count_estimate(formatted_prompt, tokenizer)

    if left_truncation and prompt_tokens > max_input_tokens:
        original_tokens = int(prompt_tokens)
        formatted_prompt, prompt_tokens, _ = _left_truncate_text_tokens(
            formatted_prompt,
            max_input_tokens,
            tokenizer,
        )
        dropped_tokens = max(0, original_tokens - int(prompt_tokens))
        if dropped_tokens > 0 and left_truncation_stats is not None:
            left_truncation_stats["prompts"] = int(left_truncation_stats.get("prompts", 0)) + 1
            left_truncation_stats["tokens"] = int(left_truncation_stats.get("tokens", 0)) + dropped_tokens
            left_truncation_stats["max_original_tokens"] = max(
                int(left_truncation_stats.get("max_original_tokens", 0)),
                original_tokens,
            )
            left_truncation_stats["max_dropped_tokens"] = max(
                int(left_truncation_stats.get("max_dropped_tokens", 0)),
                dropped_tokens,
            )

    return working_task, raw_prompt, formatted_prompt, prompt_tokens, trimmed_examples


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


_FORWARD_GEOM_FROM_DECODER = {
    "identity": "identity",
    "rot270": "rot90",
    "rot180": "rot180",
    "rot90": "rot270",
    "hmirror": "hmirror",
    "vmirror": "vmirror",
    "dmirror": "dmirror",
    "cmirror": "cmirror",
}
_REPLAYABLE_AUG_TYPES = {"geometric", "color", "geometric_color"}


def _coerce_int_map(mapping: Any) -> dict[int, int]:
    if not isinstance(mapping, dict):
        return {}
    out: dict[int, int] = {}
    for key, value in mapping.items():
        try:
            out[int(key)] = int(value)
        except Exception:
            continue
    return out


def _augmentation_replay_signature(desc: dict[str, Any]) -> tuple[Any, ...] | None:
    if not isinstance(desc, dict):
        return None
    aug_type = str(desc.get("type") or "").strip()
    if aug_type not in _REPLAYABLE_AUG_TYPES:
        return None
    geom_name = str(desc.get("geom_name") or "identity")
    colmap_inv = tuple(sorted(_coerce_int_map(desc.get("colmap_inv", {})).items()))
    return aug_type, geom_name, colmap_inv


def _collect_replayable_augmentation_specs(desc: Any) -> list[dict[str, Any]]:
    """Return simple reversible transform specs nested in a TTT decoder descriptor."""
    if not isinstance(desc, dict):
        return []
    aug_type = str(desc.get("type") or "").strip()
    if aug_type in _REPLAYABLE_AUG_TYPES:
        return [desc]
    if aug_type == "chain":
        specs: list[dict[str, Any]] = []
        for item in desc.get("sequence", []) or []:
            specs.extend(_collect_replayable_augmentation_specs(item))
        return specs
    return []


def _append_replayable_ttt_specs(
    by_task: dict[str, list[dict[str, Any]]],
    task_key: str,
    desc: Any,
    seen: dict[str, set[tuple[Any, ...]]],
) -> None:
    for spec in _collect_replayable_augmentation_specs(desc):
        signature = _augmentation_replay_signature(spec)
        if signature is None:
            continue
        task_seen = seen.setdefault(task_key, set())
        if signature in task_seen:
            continue
        task_seen.add(signature)
        by_task.setdefault(task_key, []).append(spec)


def _copy_replayable_ttt_specs(
    source_specs: list[dict[str, Any]],
    *,
    dest_key: str,
    by_key: dict[str, list[dict[str, Any]]],
    seen: dict[str, set[tuple[Any, ...]]],
) -> None:
    for spec in source_specs:
        signature = _augmentation_replay_signature(spec)
        if signature is None:
            continue
        key_seen = seen.setdefault(dest_key, set())
        if signature in key_seen:
            continue
        key_seen.add(signature)
        by_key.setdefault(dest_key, []).append(spec)


def _forward_color_map_from_decoder(desc: dict[str, Any]) -> dict[int, int]:
    inverse = _coerce_int_map(desc.get("colmap_inv", {}))
    return {orig: transformed for transformed, orig in inverse.items()}


def _apply_replayable_augmentation_to_grid(grid: list[list[int]], desc: dict[str, Any]) -> list[list[int]]:
    forward_color = _forward_color_map_from_decoder(desc)
    if forward_color:
        transformed = [[forward_color.get(int(value), int(value)) for value in row] for row in grid]
    else:
        transformed = [list(row) for row in grid]

    decoder_geom = str(desc.get("geom_name") or "identity")
    forward_geom = _FORWARD_GEOM_FROM_DECODER.get(decoder_geom, "identity")
    geom_fn = GEOM_FUNCTIONS.get(forward_geom, GEOM_FUNCTIONS["identity"])
    return geom_fn(transformed)


def _apply_replayable_augmentation_to_task(task: dict[str, Any], desc: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    if _augmentation_replay_signature(desc) is None:
        return None

    transformed_train: list[dict[str, Any]] = []
    for example in list(task.get("train", []) or []):
        if not isinstance(example, dict):
            continue
        transformed_example = dict(example)
        if is_grid(example.get("input")):
            transformed_example["input"] = _apply_replayable_augmentation_to_grid(example["input"], desc)
        if is_grid(example.get("output")):
            transformed_example["output"] = _apply_replayable_augmentation_to_grid(example["output"], desc)
        transformed_train.append(transformed_example)

    transformed_test: list[dict[str, Any]] = []
    for example in list(task.get("test", []) or []):
        if not isinstance(example, dict):
            continue
        transformed_example = dict(example)
        if is_grid(example.get("input")):
            transformed_example["input"] = _apply_replayable_augmentation_to_grid(example["input"], desc)
        if is_grid(example.get("output")):
            transformed_example["output"] = _apply_replayable_augmentation_to_grid(example["output"], desc)
        transformed_test.append(transformed_example)

    if not transformed_test:
        return None
    return {"train": transformed_train, "test": transformed_test}


def _build_matched_ttt_inference_augs(
    task_key: str,
    task: dict[str, Any],
    specs: list[dict[str, Any]],
    target_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    total_target = max(0, int(target_count or 0))
    stats = {
        "total_requested": total_target,
        "successful": 0,
        "failed": 0,
        "by_type": {
            "matched_ttt": {
                "requested": total_target,
                "generated": 0,
                "failed": 0,
            }
        },
    }
    if total_target <= 0:
        return [], [], stats
    replayable = [spec for spec in specs if _augmentation_replay_signature(spec) is not None]
    if not replayable:
        stats["failed"] = total_target
        stats["by_type"]["matched_ttt"]["failed"] = total_target
        return [], [], stats

    tasks: list[dict[str, Any]] = []
    decs: list[dict[str, Any]] = []
    for idx in range(total_target):
        spec = replayable[idx % len(replayable)]
        transformed_task = _apply_replayable_augmentation_to_task(task, spec)
        if transformed_task is None:
            stats["failed"] += 1
            stats["by_type"]["matched_ttt"]["failed"] += 1
            continue
        dec = dict(spec)
        dec["colmap_inv"] = _coerce_int_map(dec.get("colmap_inv", {}))
        dec["matched_ttt_replay"] = True
        dec["matched_ttt_replay_index"] = int(idx % len(replayable))
        dec["subkey"] = f"{task_key}.matched_ttt.{idx % len(replayable)}"
        tasks.append(transformed_task)
        decs.append(dec)

    stats["successful"] = len(tasks)
    stats["by_type"]["matched_ttt"]["generated"] = len(tasks)
    return tasks, decs, stats


def _build_nvarc_notebook_inference_augs(
    task_key: str,
    task: dict[str, Any],
    target_count: int,
    *,
    seed: int = 2,
    variant_count: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if target_count <= 0 and variant_count is None:
        return [], []
    test_examples = list(task.get("test", []) or [])
    if len(test_examples) != 1:
        return [], []

    if variant_count is None:
        variants = max(1, int(math.ceil(float(target_count) / 8.0)))
        total_target = max(1, int(target_count))
    else:
        variants = max(1, int(variant_count))
        total_target = max(1, variants * 8)
    train_count = len(list(task.get("train", []) or []))
    rng = np.random.RandomState(int(seed) % (1024**2))
    # Match the original NVARC notebook ArcDataset.augment() order exactly:
    # orig, transpose, rot90(orig), rot90(transpose), rot180(orig), ...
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

    tasks: list[dict[str, Any]] = []
    decs: list[dict[str, Any]] = []
    for _variant in range(variants):
        for transpose, rot_quarter_turns in orientation_plan:
            permutation = rng.permutation(10).astype(int).tolist()
            transformed_task = _nvarc_transform_task(
                task,
                transpose=transpose,
                rot_quarter_turns=rot_quarter_turns,
                permutation=permutation,
            )
            ops: list[str] = []
            if transpose:
                ops.append("transpose")
            ops.extend(["rot90"] * int(rot_quarter_turns))
            ops.append("permute" + "".join(str(int(v)) for v in permutation))
            subkey = f"{task_key}." + ".".join(ops)
            tasks.append(transformed_task)
            decs.append(
                {
                    "type": "nvarc_notebook_inverse",
                    "transpose": bool(transpose),
                    "rot_quarter_turns": int(rot_quarter_turns),
                    "permutation": [int(v) for v in permutation],
                    "train_perm": [],
                    "subkey": subkey,
                }
            )
            if len(tasks) >= total_target:
                break
        if len(tasks) >= total_target:
            break
    pending_train_perms = [
        (
            rng.permutation(train_count).astype(int).tolist()
            if train_count > 1
            else (list(range(train_count)) if train_count == 1 else [])
        )
        for _ in range(len(tasks))
    ]
    for idx, train_perm in enumerate(pending_train_perms):
        tasks[idx] = _nvarc_transform_task(tasks[idx], train_perm=train_perm)
        decs[idx]["train_perm"] = [int(v) for v in train_perm]
        if train_perm:
            decs[idx]["subkey"] = f"{decs[idx]['subkey']}.ex{''.join(str(int(v)) for v in train_perm)}"
    return tasks[:total_target], decs[:total_target]


def _build_nvarc_notebook_ttt_items(
    task_key: str,
    task: dict[str, Any],
    target_count: int,
    *,
    format_prompt,
    max_total_tokens: int,
    tokenizer=None,
    variant_count: int | None = None,
    left_truncation: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if target_count <= 0 and variant_count is None:
        return [], {
            "generated": 0,
            "filtered_prompt": 0,
            "filtered_answer": 0,
            "trimmed_prompts": 0,
            "trimmed_examples": 0,
        }

    train_examples = list(task.get("train", []) or [])
    valid_train_examples = [
        example
        for example in train_examples
        if isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output"))
    ]
    if len(valid_train_examples) < 2:
        return [], {
            "generated": 0,
            "filtered_prompt": 0,
            "filtered_answer": 0,
            "trimmed_prompts": 0,
            "trimmed_examples": 0,
        }

    base_variants = len(valid_train_examples) * 8
    if variant_count is None:
        variants = max(1, int(math.ceil(float(target_count) / float(base_variants))))
        total_target: int | None = max(1, int(target_count))
    else:
        variants = max(1, int(variant_count))
        total_target = None
    rng = np.random.RandomState(1 % (1024**2))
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

    items: list[dict[str, Any]] = []
    stats = {
        "generated": 0,
        "filtered_prompt": 0,
        "filtered_answer": 0,
        "trimmed_prompts": 0,
        "trimmed_examples": 0,
    }

    for held_out_idx, held_out in enumerate(valid_train_examples):
        support_examples = [
            dict(example)
            for idx, example in enumerate(valid_train_examples)
            if idx != held_out_idx
        ]
        source_task = {"train": support_examples, "test": [{"input": held_out["input"]}]}
        target_grid = held_out["output"]

        for variant_idx in range(variants):
            for transpose, rot_quarter_turns in orientation_plan:
                permutation = rng.permutation(10).astype(int).tolist()
                transformed_task = _nvarc_transform_task(
                    source_task,
                    transpose=transpose,
                    rot_quarter_turns=rot_quarter_turns,
                    permutation=permutation,
                )
                transformed_target = _nvarc_transform_grid(
                    target_grid,
                    transpose=transpose,
                    rot_quarter_turns=rot_quarter_turns,
                    permutation=permutation,
                )
                train_count = len(list(transformed_task.get("train", []) or []))
                if train_count > 1:
                    train_perm = rng.permutation(train_count).astype(int).tolist()
                    transformed_task["train"] = [transformed_task["train"][idx] for idx in train_perm]
                target_str = f"{grid_to_nvarc_string(transformed_target)}<|im_end|>"
                target_tokens = get_token_count_estimate(target_str, tokenizer)

                working_task = {
                    "train": list(transformed_task.get("train", []) or []),
                    "test": list(transformed_task.get("test", []) or []),
                }
                raw_prompt = makeprompt(working_task, style="nvarc_chat")
                formatted_prompt = format_prompt(raw_prompt)
                prompt_tokens = get_token_count_estimate(formatted_prompt, tokenizer)
                trimmed_examples = 0

                while (
                    prompt_tokens + target_tokens > max_total_tokens
                    and len(list(working_task.get("train", []) or [])) > 1
                ):
                    working_task["train"] = working_task["train"][1:]
                    trimmed_examples += 1
                    raw_prompt = makeprompt(working_task, style="nvarc_chat")
                    formatted_prompt = format_prompt(raw_prompt)
                    prompt_tokens = get_token_count_estimate(formatted_prompt, tokenizer)

                if left_truncation and prompt_tokens + target_tokens > max_total_tokens:
                    prompt_budget = max(0, int(max_total_tokens) - int(target_tokens))
                    formatted_prompt, prompt_tokens, _ = _left_truncate_text_tokens(
                        formatted_prompt,
                        prompt_budget,
                        tokenizer,
                    )

                stats["generated"] += 1
                if trimmed_examples > 0:
                    stats["trimmed_prompts"] += 1
                    stats["trimmed_examples"] += trimmed_examples

                if (
                    "[prompt_error]" in raw_prompt
                    or "[missing_input]" in raw_prompt
                    or "[no_valid_train_examples]" in raw_prompt
                    or "[no_test_data]" in raw_prompt
                ):
                    stats["filtered_prompt"] += 1
                    continue

                if prompt_tokens + target_tokens > max_total_tokens:
                    stats["filtered_prompt"] += 1
                    continue

                items.append(
                    {
                        "prompt": formatted_prompt,
                        "target": target_str,
                        "target_grid": transformed_target,
                        "task_key": task_key,
                        "prompt_task": working_task,
                        "augmentation": {
                            "type": "nvarc_notebook_ttt",
                            "variant": int(variant_idx),
                            "transpose": bool(transpose),
                            "rot_quarter_turns": int(rot_quarter_turns),
                            "permutation": [int(x) for x in permutation],
                        },
                    }
                )
                if total_target is not None and len(items) >= total_target:
                    return items[:total_target], stats

    if total_target is None:
        return items, stats
    return items[:total_target], stats


def make_datasets(
    train_data: dict,
    keys: list[str],
    target_ttt: int,
    target_inference: int,
    max_input_tokens: int = 2048,
    max_target_tokens: int = 512,
    model_path: str | None = None,
    airv_enabled_for_model: bool = True,
    enable_token_filtering: bool = True,
    power_sampling_cfg: dict[str, Any] | PowerSamplingSettings | None = None,
) -> tuple[list, dict, dict]:
    """Generates TTT and inference datasets with token length filtering."""
    ttt_items = []
    inference_data_dict = {
        key: {
            "tasks": [],
            "decs": [],
            "base_task": train_data.get(key),
        }
        for key in keys
    }

    # Report symbol encoding status
    try:
        enc_enabled = bool(SYMBOL_ENCODING.get("enabled"))
        enc_scheme = SYMBOL_ENCODING.get("scheme", "letters") if enc_enabled else "disabled"
        if enc_enabled:
            print(f"  Symbol Encoding: ENABLED ({enc_scheme})")
        else:
            print("  Symbol Encoding: DISABLED")
    except Exception:
        pass

    # Initialize tokenizer for accurate token counting (if needed for filtering)
    tokenizer = None

    prompt_general_prefix = ""
    prompt_refine_prefix = ""
    prompt_style = "legacy"
    general_settings: dict[str, Any] = {}
    training_settings: dict[str, Any] = {}
    inference_settings: dict[str, Any] = {}
    nvarc_use_notebook_aug_counts = False
    nvarc_train_augs = 16
    nvarc_eval_augs = 2
    nvarc_ttt_dataset_mode = "leave_one_out"
    max_ttt_support_pairs: int | None = None
    max_inference_support_pairs: int | None = None
    ttt_support_pair_mode = "original"
    inference_support_pair_mode = "original"
    ttt_support_pack_policy = "none"
    inference_support_pack_policy = "none"
    match_ttt_augmentations = False
    match_ttt_augmentations_fallback = "none"
    safe_uniform_crop_enabled = False
    safe_uniform_crop_border_only = False
    nvarc_left_truncation = _bool_setting(
        getattr(config, "NVARC_LEFT_TRUNCATION", os.environ.get("NVARC_LEFT_TRUNCATION")),
        False,
    )
    if model_path:
        try:
            model_settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
            general_settings = model_settings.get("general", {}) or {}
            training_settings = model_settings.get("training", {}) or {}
            inference_settings = model_settings.get("inference", {}) or {}
            nvarc_left_truncation = _bool_setting(
                general_settings.get(
                    "left_truncation",
                    training_settings.get(
                        "left_truncation",
                        inference_settings.get("left_truncation", nvarc_left_truncation),
                    ),
                ),
                nvarc_left_truncation,
            )
            max_ttt_support_pairs = _nonnegative_int_or_none(
                training_settings.get("max_support_pairs", general_settings.get("max_support_pairs"))
            )
            max_inference_support_pairs = _nonnegative_int_or_none(
                inference_settings.get(
                    "max_support_pairs",
                    general_settings.get("max_support_pairs", max_ttt_support_pairs),
                )
            )
            ttt_support_pair_mode = _normalize_support_pair_mode(
                training_settings.get(
                    "support_pair_mode",
                    general_settings.get("support_pair_mode", "original"),
                )
            )
            ttt_support_pack_policy = _normalize_support_pack_policy(
                training_settings.get(
                    "support_pack_policy",
                    general_settings.get("support_pack_policy", "none"),
                )
            )
            inference_support_pair_mode = _normalize_support_pair_mode(
                inference_settings.get(
                    "support_pair_mode",
                    general_settings.get("support_pair_mode", ttt_support_pair_mode),
                )
            )
            inference_support_pack_policy = _normalize_support_pack_policy(
                inference_settings.get(
                    "support_pack_policy",
                    general_settings.get("support_pack_policy", ttt_support_pack_policy),
                )
            )
            match_ttt_augmentations = _bool_setting(
                inference_settings.get(
                    "match_ttt_augmentations",
                    inference_settings.get("airv_match_ttt_augmentations", False),
                ),
                False,
            )
            match_ttt_augmentations_fallback = str(
                inference_settings.get(
                    "match_ttt_augmentations_fallback",
                    inference_settings.get("airv_match_ttt_augmentations_fallback", "none"),
                )
                or "none"
            ).strip().lower()
            prompt_settings = general_settings.get("prompt_settings") or {}
            prompt_general_prefix = str(prompt_settings.get("general_prefix") or "")
            prompt_refine_prefix = str(prompt_settings.get("refine_prefix") or prompt_general_prefix)
            prompt_style = str(general_settings.get("prompt_format") or "legacy").lower()
            if prompt_style == "nvarc_chat":
                nvarc_use_notebook_aug_counts = bool(
                    training_settings.get(
                        "nvarc_use_notebook_aug_counts",
                        inference_settings.get("nvarc_use_notebook_aug_counts", True),
                    )
                )
                try:
                    nvarc_train_augs = max(1, int(training_settings.get("nvarc_notebook_train_augs", 16) or 16))
                except Exception:
                    nvarc_train_augs = 16
                nvarc_ttt_dataset_mode = str(
                    training_settings.get("nvarc_notebook_ttt_dataset_mode") or "leave_one_out"
                ).strip().lower().replace("-", "_")
                try:
                    nvarc_eval_augs = max(1, int(inference_settings.get("nvarc_notebook_eval_augs", 2) or 2))
                except Exception:
                    nvarc_eval_augs = 2
        except Exception:
            prompt_general_prefix = ""
            prompt_refine_prefix = ""
            prompt_style = "legacy"
            max_ttt_support_pairs = None
            max_inference_support_pairs = None
            ttt_support_pair_mode = "original"
            inference_support_pair_mode = "original"
            ttt_support_pack_policy = "none"
            inference_support_pack_policy = "none"
            match_ttt_augmentations = False
            match_ttt_augmentations_fallback = "none"

    def _safe_crop_bool_from_settings(name: str, default: bool) -> bool:
        value = default
        for section in (general_settings, training_settings, inference_settings):
            if not isinstance(section, dict):
                continue
            nested = section.get("safe_uniform_crop")
            if isinstance(nested, dict) and name in nested:
                value = _bool_setting(nested.get(name), value)
            for key in (f"safe_uniform_crop_{name}", f"safe_crop_{name}"):
                if key in section:
                    value = _bool_setting(section.get(key), value)
        return value

    def _first_env(names: tuple[str, ...]) -> Any:
        for name in names:
            raw = os.environ.get(name)
            if raw is not None and str(raw).strip() != "":
                return raw
        return None

    safe_uniform_crop_enabled = _safe_crop_bool_from_settings("enabled", safe_uniform_crop_enabled)
    safe_uniform_crop_border_only = _safe_crop_bool_from_settings("border_only", safe_uniform_crop_border_only)
    safe_uniform_crop_enabled = _bool_setting(
        _first_env(("T5GEMMA2_1B_SAFE_UNIFORM_CROP", "ARC_SAFE_UNIFORM_CROP")),
        safe_uniform_crop_enabled,
    )
    safe_uniform_crop_border_only = _bool_setting(
        _first_env(("T5GEMMA2_1B_SAFE_UNIFORM_CROP_BORDER_ONLY", "ARC_SAFE_UNIFORM_CROP_BORDER_ONLY")),
        safe_uniform_crop_border_only,
    )

    def _count_valid_nvarc_train_examples(task: dict[str, Any] | None) -> int:
        if not isinstance(task, dict):
            return 0
        return sum(
            1
            for example in list(task.get("train", []) or [])
            if isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output"))
        )

    def _estimate_nvarc_notebook_ttt_total(task: dict[str, Any] | None) -> int:
        valid_train_count = _count_valid_nvarc_train_examples(task)
        if nvarc_ttt_dataset_mode in {"direct", "original", "task", "task_prompt", "full_prompt"}:
            if valid_train_count < 1:
                return 0
            return 8 * max(1, nvarc_train_augs)
        if valid_train_count < 2:
            return 0
        return valid_train_count * 8 * max(1, nvarc_train_augs)

    def _estimate_nvarc_notebook_inference_total(task: dict[str, Any] | None) -> int:
        if not isinstance(task, dict):
            return 0
        if len(list(task.get("test", []) or [])) != 1:
            return 0
        return 8 * max(1, nvarc_eval_augs)

    def _task_challenge_id(task_key: str) -> str:
        head, sep, tail = str(task_key).rpartition("_")
        return head if sep and tail.isdigit() else str(task_key)

    def _format_prompt(raw: str) -> str:
        prefixed = ensure_general_prompt_prefix(raw, prompt_general_prefix, prompt_refine_prefix)
        formatted = prefixed.rstrip()
        if prompt_style_uses_compact_suffix(prompt_style):
            return formatted
        return formatted + " "

    if enable_token_filtering and model_path and not model_path.startswith("local-dummy"):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            configure_tokenizer_context_limits(
                tokenizer,
                max_input_length=max_input_tokens,
                max_target_length=max_target_tokens,
            )
            debug_print(f"Loaded tokenizer for token filtering: {model_path}")
        except Exception as e:
            debug_print(f"Could not load tokenizer for {model_path}: {e}. Using word-count estimation.")

    # Track filtering statistics
    ttt_total_generated = 0
    ttt_filtered_prompt = 0
    ttt_filtered_answer = 0
    inference_total_generated = 0
    inference_filtered_prompt = 0
    ttt_trimmed_prompts = 0
    ttt_trimmed_examples = 0
    inference_trimmed_prompts = 0
    inference_trimmed_examples = 0
    ttt_support_limited_prompts = 0
    ttt_support_limited_examples = 0
    inference_support_limited_prompts = 0
    inference_support_limited_examples = 0
    ttt_support_transformed_prompts = 0
    ttt_support_transformed_examples = 0
    inference_support_transformed_prompts = 0
    inference_support_transformed_examples = 0
    ttt_support_effective_modes: dict[str, dict[str, int]] = {}
    inference_support_effective_modes: dict[str, dict[str, int]] = {}
    ttt_support_pack_counts: dict[str, dict[str, int]] = {}
    inference_support_pack_counts: dict[str, dict[str, int]] = {}
    ttt_left_truncation_stats = {
        "prompts": 0,
        "tokens": 0,
        "max_original_tokens": 0,
        "max_dropped_tokens": 0,
    }
    inference_left_truncation_stats = {
        "prompts": 0,
        "tokens": 0,
        "max_original_tokens": 0,
        "max_dropped_tokens": 0,
    }

    def _record_support_policy(target: str, info: dict[str, Any]) -> None:
        effective_mode = str(info.get("effective_mode") or info.get("mode") or "unknown")
        bucket = ttt_support_effective_modes if target == "ttt" else inference_support_effective_modes
        entry = bucket.setdefault(effective_mode, {"prompts": 0, "source_examples": 0, "final_examples": 0})
        entry["prompts"] += 1
        entry["source_examples"] += int(info.get("source_examples", 0) or 0)
        entry["final_examples"] += int(info.get("final_examples", 0) or 0)

    def _format_support_policy_breakdown(counts: dict[str, dict[str, int]]) -> str:
        if not counts:
            return "none"
        parts: list[str] = []
        for mode in sorted(counts):
            entry = counts[mode]
            parts.append(
                f"{mode}: {entry['prompts']} prompt(s), "
                f"{entry['final_examples']} final/{entry['source_examples']} source support example(s)"
            )
        return "; ".join(parts)

    def _record_support_pack_policy(target: str, info: dict[str, Any]) -> None:
        policy = str(info.get("support_pack_policy") or "none")
        bucket = ttt_support_pack_counts if target == "ttt" else inference_support_pack_counts
        entry = bucket.setdefault(policy, {"prompts": 0, "applied": 0, "final_examples": 0})
        entry["prompts"] += 1
        entry["applied"] += 1 if info.get("support_pack_applied") else 0
        entry["final_examples"] += int(info.get("final_examples", 0) or 0)

    def _format_support_pack_breakdown(counts: dict[str, dict[str, int]]) -> str:
        if not counts:
            return "none"
        parts: list[str] = []
        for policy in sorted(counts):
            entry = counts[policy]
            prompts = max(1, int(entry.get("prompts", 0) or 0))
            parts.append(
                f"{policy}: prompts={entry.get('prompts', 0)}, "
                f"applied={entry.get('applied', 0)}, "
                f"avg_support={entry.get('final_examples', 0) / prompts:.2f}"
            )
        return "; ".join(parts)

    deduplicate_ttt_keys = bool(training_settings.get("deduplicate_ttt_keys", True))
    if deduplicate_ttt_keys:
        seen_challenges = set()
        ttt_keys = []
        for k in keys:
            cid = _task_challenge_id(k)
            if cid not in seen_challenges:
                seen_challenges.add(cid)
                ttt_keys.append(k)
    else:
        ttt_keys = list(keys)

    if not enable_token_filtering:
        debug_print("Token filtering completely disabled for this model.")

    safe_crop_tasks_by_key: dict[str, dict[str, Any]] = {}
    safe_crop_specs_by_key: dict[str, dict[str, Any]] = {}
    if safe_uniform_crop_enabled:
        for task_key in keys:
            task = train_data.get(task_key)
            if not isinstance(task, dict):
                continue
            cropped_task, crop_spec = crop_task_with_safe_uniform_crop(
                task,
                require_test_match=True,
                border_only=safe_uniform_crop_border_only,
            )
            if crop_spec:
                safe_crop_tasks_by_key[task_key] = cropped_task
                safe_crop_specs_by_key[task_key] = crop_spec
        removed_rows = sum(len(spec.get("rows") or []) for spec in safe_crop_specs_by_key.values())
        removed_cols = sum(len(spec.get("cols") or []) for spec in safe_crop_specs_by_key.values())
        print(
            "Safe uniform crop: "
            f"enabled, eligible={len(safe_crop_specs_by_key)}/{len(keys)} task key(s), "
            f"rows={removed_rows}, cols={removed_cols}, "
            f"mode={'border' if safe_uniform_crop_border_only else 'all-lines'}"
        )

    def _prompt_task_for_key(task_key: str) -> dict[str, Any] | None:
        return safe_crop_tasks_by_key.get(task_key, train_data.get(task_key))

    def _decoder_for_key(task_key: str, decoder: Any) -> dict[str, Any]:
        return attach_safe_uniform_crop_to_decoder(decoder, safe_crop_specs_by_key.get(task_key))

    def _task_pool_plain() -> list[dict[str, Any]]:
        return [
            safe_crop_tasks_by_key.get(task_key, train_data[task_key])
            for task_key in keys
            if task_key in train_data
        ]

    def _task_pool_structured() -> list[dict[str, Any]]:
        return [
            {
                "task_key": task_key,
                "task": safe_crop_tasks_by_key.get(task_key, train_data[task_key]),
            }
            for task_key in keys
            if task_key in train_data
        ]

    # Track augmentation statistics
    augmentation_stats = {
        "total_augmentations_generated": 0,
        "successful_augmentations": 0,
        "failed_augmentations": 0,
        "augmentation_type_breakdown": {},
    }
    ttt_replay_specs_by_task: dict[str, list[dict[str, Any]]] = {}
    ttt_replay_signatures_by_task: dict[str, set[tuple[Any, ...]]] = {}
    ttt_replay_specs_by_challenge: dict[str, list[dict[str, Any]]] = {}
    ttt_replay_signatures_by_challenge: dict[str, set[tuple[Any, ...]]] = {}

    def _remember_ttt_replay_specs(task_key: str, desc: Any) -> None:
        before = len(ttt_replay_specs_by_task.get(task_key, []))
        _append_replayable_ttt_specs(
            ttt_replay_specs_by_task,
            task_key,
            desc,
            ttt_replay_signatures_by_task,
        )
        new_specs = ttt_replay_specs_by_task.get(task_key, [])[before:]
        if new_specs:
            _copy_replayable_ttt_specs(
                new_specs,
                dest_key=_task_challenge_id(task_key),
                by_key=ttt_replay_specs_by_challenge,
                seen=ttt_replay_signatures_by_challenge,
            )

    def _matched_ttt_replay_specs_for_task(task_key: str) -> tuple[list[dict[str, Any]], str]:
        direct_specs = ttt_replay_specs_by_task.get(task_key, [])
        if direct_specs:
            return direct_specs, "representative_item"
        challenge_specs = ttt_replay_specs_by_challenge.get(_task_challenge_id(task_key), [])
        if challenge_specs:
            return challenge_specs, "parent_challenge"
        return [], "none"

    sampler_settings = PowerSamplingSettings.from_config(power_sampling_cfg)
    power_sampler_ttt: PowerSampler | None = None
    power_sampler_inference: PowerSampler | None = None
    power_sampling_summary: dict[str, Any] | None = None

    if sampler_settings.enabled and keys:
        weights_map: dict[str, float] = {}
        for key in keys:
            task = train_data.get(key)
            if task is None:
                continue
            weights_map[key] = sampler_settings.weight_for(key, task)

        if weights_map:
            settings_ttt = sampler_settings.for_target("ttt", seed_offset=0)
            settings_inf = sampler_settings.for_target("inference", seed_offset=1)
            values = list(weights_map.values())
            power_sampling_summary = {
                "enabled_targets": sorted(sampler_settings.targets),
                "power": sampler_settings.power,
                "burn_in": sampler_settings.burn_in,
                "min_weight": min(values),
                "max_weight": max(values),
                "mean_weight": sum(values) / len(values),
            }
            if settings_ttt.enabled:
                ttt_weights_map = {k: weights_map[k] for k in ttt_keys if k in weights_map}
                power_sampler_ttt = PowerSampler(
                    list(ttt_weights_map.keys()),
                    ttt_weights_map,
                    power=settings_ttt.power,
                    burn_in=settings_ttt.burn_in,
                    seed=settings_ttt.seed,
                    min_weight=settings_ttt.min_weight,
                    jitter=settings_ttt.jitter,
                )
            if settings_inf.enabled:
                power_sampler_inference = PowerSampler(
                    list(weights_map.keys()),
                    weights_map,
                    power=settings_inf.power,
                    burn_in=settings_inf.burn_in,
                    seed=settings_inf.seed,
                    min_weight=settings_inf.min_weight,
                    jitter=settings_inf.jitter,
                )

    def _next_task_batch(target: str, sampler: PowerSampler | None) -> list[str]:
        target_keys = ttt_keys if target == "ttt" else keys
        if not target_keys:
            return []
        if sampler is None:
            shuffled = list(target_keys)
            shuffle(shuffled)
            return shuffled
        return sampler.next_unique(len(target_keys))

    # Generate TTT dataset
    effective_ttt_target = target_ttt
    if prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts:
        total_valid_train_examples = sum(_count_valid_nvarc_train_examples(train_data.get(task_key)) for task_key in ttt_keys)
        effective_ttt_target = sum(_estimate_nvarc_notebook_ttt_total(train_data.get(task_key)) for task_key in ttt_keys)
        print(
            f"Generating TTT dataset (NVARC notebook-style target: {effective_ttt_target} items; "
            f"train_augs={nvarc_train_augs})..."
        )
        print(
            "  Notebook-style TTT count: "
            f"sum(valid_train_examples_per_task)={total_valid_train_examples} × 8 base views × "
            f"train_augs={nvarc_train_augs} => {effective_ttt_target}"
        )
        if target_ttt != effective_ttt_target:
            print(
                "  Note: TEST_MODE_TTT_ITEMS / generic TTT target is ignored in notebook-style mode."
            )
    if effective_ttt_target > 0:
        if not (prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts):
            print(f"Generating TTT dataset (target: {target_ttt} items)...")
        with tqdm.tqdm(total=effective_ttt_target, desc="TTT Generation", unit="item") as pbar:
            if prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts:
                task_order = _next_task_batch("ttt", power_sampler_ttt)
                for task_key in task_order:
                    original_task = _prompt_task_for_key(task_key)
                    if original_task is None:
                        continue
                    nvarc_items, nvarc_stats = _build_nvarc_notebook_ttt_items(
                        task_key,
                        original_task,
                        target_count=0,
                        variant_count=nvarc_train_augs,
                        format_prompt=_format_prompt,
                        max_total_tokens=max_input_tokens + max_target_tokens,
                        tokenizer=tokenizer,
                        left_truncation=nvarc_left_truncation,
                    )
                    ttt_total_generated += int(nvarc_stats.get("generated", 0))
                    ttt_filtered_prompt += int(nvarc_stats.get("filtered_prompt", 0))
                    ttt_filtered_answer += int(nvarc_stats.get("filtered_answer", 0))
                    ttt_trimmed_prompts += int(nvarc_stats.get("trimmed_prompts", 0))
                    ttt_trimmed_examples += int(nvarc_stats.get("trimmed_examples", 0))
                    if nvarc_items:
                        ttt_items.extend(nvarc_items)
                        for item in nvarc_items:
                            _remember_ttt_replay_specs(task_key, item.get("augmentation"))
                        pbar.update(len(nvarc_items))
            else:
                max_passes = max(10, (target_ttt // max(1, len(ttt_keys) if ttt_keys else 1)) + 20)
                passes_done = 0

                while len(ttt_items) < target_ttt and passes_done < max_passes:
                    passes_done += 1
                    items_generated_this_pass = 0

                    task_order = _next_task_batch("ttt", power_sampler_ttt)

                    for _key_idx, task_key in enumerate(task_order):
                        if len(ttt_items) >= target_ttt:
                            break

                        original_task = _prompt_task_for_key(task_key)
                        if original_task is None:
                            continue

                        augmented_tasks_list, aug_decoder_descriptions, ttt_aug_stats = get_n_augs_flexible(
                            original_task, 1, "ttt", _task_pool_plain()
                        )

                        # Update augmentation statistics for TTT
                        augmentation_stats["total_augmentations_generated"] += ttt_aug_stats.get("total_requested", 0)
                        augmentation_stats["successful_augmentations"] += ttt_aug_stats.get("successful", 0)
                        augmentation_stats["failed_augmentations"] += ttt_aug_stats.get("failed", 0)

                        # Update type breakdown
                        for aug_type, type_stats in ttt_aug_stats.get("by_type", {}).items():
                            if aug_type not in augmentation_stats["augmentation_type_breakdown"]:
                                augmentation_stats["augmentation_type_breakdown"][aug_type] = {
                                    "count": 0,
                                    "success_rate": 0,
                                }
                            count = type_stats.get("generated", 0) + type_stats.get("failed", 0)
                            success_rate = (type_stats.get("generated", 0) / count * 100) if count > 0 else 0
                            augmentation_stats["augmentation_type_breakdown"][aug_type]["count"] += count
                            augmentation_stats["augmentation_type_breakdown"][aug_type]["success_rate"] = success_rate
                        if not augmented_tasks_list:
                            continue

                        current_augmented_task = augmented_tasks_list[0]
                        augmented_train_examples = current_augmented_task.get("train", [])
                        if not augmented_train_examples:
                            continue

                        indices_for_loo = list(range(len(augmented_train_examples)))
                        shuffle(indices_for_loo)

                        for loo_idx in indices_for_loo:
                            if len(ttt_items) >= target_ttt:
                                break

                            held_out_example = augmented_train_examples[loo_idx]
                            if not (is_grid(held_out_example.get("input")) and is_grid(held_out_example.get("output"))):
                                continue

                            remaining_examples_for_prompt = [
                                ex for i, ex in enumerate(augmented_train_examples) if i != loo_idx
                            ]

                            prompt_gen_task_dict = {
                                "train": remaining_examples_for_prompt,
                                "test": [{"input": held_out_example["input"]}],
                            }
                            aug_info = aug_decoder_descriptions[0] if aug_decoder_descriptions else {}
                            (
                                prompt_gen_task_dict,
                                dropped_support_examples,
                                support_policy_info,
                            ) = _apply_support_pair_policy(
                                prompt_gen_task_dict,
                                max_ttt_support_pairs,
                                ttt_support_pair_mode,
                                {
                                    "kind": "ttt",
                                    "task_key": task_key,
                                    "loo_index": loo_idx,
                                    "augmentation_signature": _augmentation_replay_signature(aug_info),
                                    "augmentation": aug_info,
                                },
                            )
                            _record_support_policy("ttt", support_policy_info)
                            if dropped_support_examples > 0:
                                ttt_support_limited_prompts += 1
                                ttt_support_limited_examples += dropped_support_examples
                            if support_policy_info.get("transformed"):
                                ttt_support_transformed_prompts += 1
                                ttt_support_transformed_examples += int(
                                    support_policy_info.get("final_examples", 0) or 0
                                )
                            prompt_gen_task_dict, support_pack_info = _apply_support_pack_policy(
                                prompt_gen_task_dict,
                                ttt_support_pack_policy,
                                {
                                    "kind": "ttt",
                                    "task_key": task_key,
                                    "loo_index": loo_idx,
                                    "augmentation_signature": _augmentation_replay_signature(aug_info),
                                    "augmentation": aug_info,
                                },
                            )
                            _record_support_pack_policy("ttt", support_pack_info)

                            (
                                prompt_gen_task_dict,
                                prompt_str,
                                prompt_formatted,
                                prompt_tokens,
                                trimmed_examples,
                            ) = _prepare_prompt_task(
                                prompt_gen_task_dict,
                                prompt_style=prompt_style,
                                format_prompt=_format_prompt,
                                max_input_tokens=max_input_tokens,
                                tokenizer=tokenizer,
                                left_truncation=nvarc_left_truncation,
                                left_truncation_stats=ttt_left_truncation_stats,
                            )
                            if trimmed_examples > 0:
                                ttt_trimmed_prompts += 1
                                ttt_trimmed_examples += trimmed_examples

                            # Skip TTT items with invalid prompts
                            if (
                                "[prompt_error]" in prompt_str
                                or "[missing_input]" in prompt_str
                                or "[no_valid_train_examples]" in prompt_str
                                or "[no_test_data]" in prompt_str
                            ):
                                debug_print(
                                    "TTT generation: Skipping item due to prompt error for task "
                                    f"{task_key} (LOO idx {loo_idx}). Prompt: {prompt_str[:100]}..."
                                )
                                continue

                            if prompt_style == "arc_diffusion":
                                rows = [
                                    row
                                    for row in grid_to_string(held_out_example["output"]).split(" ")
                                    if row
                                ]
                                target_str = "\n".join(rows)
                            elif prompt_style == "nvarc_chat":
                                target_str = f"{grid_to_nvarc_string(held_out_example['output'])}<|im_end|>"
                            elif prompt_style == "digits_holdout":
                                target_str = grid_to_nvarc_string(held_out_example["output"])
                            else:
                                target_str = (
                                    " "
                                    + output_prefix(held_out_example["output"])
                                    + grid_to_string(held_out_example["output"])
                                    + "."
                                )

                            ttt_total_generated += 1

                            # Token length filtering for TTT items when early filtering is enabled
                            if enable_token_filtering:
                                answer_tokens = get_token_count_estimate(target_str, tokenizer)

                                if prompt_tokens > max_input_tokens:
                                    ttt_filtered_prompt += 1
                                    debug_print(
                                        "TTT: Filtering prompt too long "
                                        f"({prompt_tokens} > {max_input_tokens}) for task {task_key}"
                                    )
                                    continue

                                if answer_tokens > max_target_tokens:
                                    ttt_filtered_answer += 1
                                    debug_print(
                                        "TTT: Filtering answer too long "
                                        f"({answer_tokens} > {max_target_tokens}) for task {task_key}"
                                    )
                                    continue

                            # Convert any integer keys to strings for PyArrow compatibility
                            def convert_int_keys_to_strings(obj):
                                if isinstance(obj, dict):
                                    return {str(k): convert_int_keys_to_strings(v) for k, v in obj.items()}
                                elif isinstance(obj, list):
                                    return [convert_int_keys_to_strings(item) for item in obj]
                                else:
                                    return obj

                            aug_info_cleaned = convert_int_keys_to_strings(aug_info)
                            ttt_group_key = _stable_support_group_key(task_key, aug_info_cleaned)
                            _remember_ttt_replay_specs(task_key, aug_info_cleaned)

                            ttt_items.append(
                                {
                                    "prompt": prompt_formatted,
                                    "target": target_str,
                                    "target_grid": held_out_example["output"],
                                    "task_key": task_key,
                                    "prompt_task": prompt_gen_task_dict,
                                    "augmentation": aug_info_cleaned,
                                    "ttt_group_key": ttt_group_key,
                                }
                            )
                            items_generated_this_pass += 1
                            pbar.update(1)

                    if items_generated_this_pass == 0 and len(keys) > 0:
                        print(f"TTT generation: Pass {passes_done} added 0 items. Stopping early.")
                        break

    # Generate inference dataset
    if keys:  # Always try to generate inference data if keys exist
        challenge_count = len({_task_challenge_id(task_key) for task_key in keys})
        print(
            "Generating inference dataset "
            f"(Configured AIRV target: {target_inference}) for {len(keys)} task key(s) "
            f"from {challenge_count} challenge(s)..."
        )
        print(f"  AIRV (Augmentation pipeline) enabled for this model: {airv_enabled_for_model}")

        if not airv_enabled_for_model:  # 0-shot inference path
            print("  Generating 0-shot inference prompts (original tasks only).")
            items_added_0_shot = 0
            if power_sampler_inference is not None:
                inference_order = _next_task_batch("inference", power_sampler_inference)
            else:
                inference_order = list(keys)
            for task_key in tqdm.tqdm(inference_order, desc="0-Shot Inference Prep", unit="task"):
                original_task = _prompt_task_for_key(task_key)
                if original_task is None:
                    continue
                (
                    prompt_task,
                    dropped_support_examples,
                    support_policy_info,
                ) = _apply_support_pair_policy(
                    original_task,
                    max_inference_support_pairs,
                    inference_support_pair_mode,
                    {
                        "kind": "inference",
                        "task_key": task_key,
                        "augmentation_signature": None,
                    },
                )
                _record_support_policy("inference", support_policy_info)
                if dropped_support_examples > 0:
                    inference_support_limited_prompts += 1
                    inference_support_limited_examples += dropped_support_examples
                if support_policy_info.get("transformed"):
                    inference_support_transformed_prompts += 1
                    inference_support_transformed_examples += int(support_policy_info.get("final_examples", 0) or 0)
                prompt_task, support_pack_info = _apply_support_pack_policy(
                    prompt_task,
                    inference_support_pack_policy,
                    {
                        "kind": "inference",
                        "task_key": task_key,
                        "augmentation_signature": None,
                    },
                )
                _record_support_pack_policy("inference", support_pack_info)

                # Create the prompt string for filtering
                (
                    trimmed_task,
                    _raw_prompt,
                    prompt_str_for_filtering,
                    prompt_tokens,
                    trimmed_examples,
                ) = _prepare_prompt_task(
                    prompt_task,
                    prompt_style=prompt_style,
                    format_prompt=_format_prompt,
                    max_input_tokens=max_input_tokens,
                    tokenizer=tokenizer,
                    left_truncation=nvarc_left_truncation,
                    left_truncation_stats=inference_left_truncation_stats,
                )
                inference_total_generated += 1  # Count before filtering
                if trimmed_examples > 0:
                    inference_trimmed_prompts += 1
                    inference_trimmed_examples += trimmed_examples

                # Token length filtering (only if token filtering is enabled and early filtering is True)
                if enable_token_filtering:
                    if prompt_tokens > max_input_tokens:
                        inference_filtered_prompt += 1
                        debug_print(
                            "0-Shot Inference: Filtering prompt too long "
                            f"({prompt_tokens} > {max_input_tokens}) for task {task_key}"
                        )
                        continue  # inference_data_dict[task_key] will remain with empty tasks/decs

                # For 0-shot, the 'task' is the possibly trimmed original task, decoder is identity
                inference_data_dict[task_key]["tasks"].append(trimmed_task)
                inference_data_dict[task_key]["decs"].append(
                    _decoder_for_key(task_key, {"geom_name": "identity", "colmap_inv": {}})
                )
                items_added_0_shot += 1

            print(f"  Generated {items_added_0_shot} 0-shot inference prompts for {len(keys)} tasks (after filtering).")

        elif target_inference > 0 or (prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts):  # AIRV path
            effective_inference_target = target_inference
            if prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts:
                eligible_inference_tasks = sum(
                    1 for task_key in keys if _estimate_nvarc_notebook_inference_total(train_data.get(task_key)) > 0
                )
                effective_inference_target = sum(
                    _estimate_nvarc_notebook_inference_total(train_data.get(task_key)) for task_key in keys
                )
                print(
                    "  AIRV enabled: Generating NVARC notebook-style inference data "
                    f"(target: {effective_inference_target} augmentations; eval_augs={nvarc_eval_augs})..."
                )
                print(
                    "  Notebook-style inference count: "
                    f"eligible_task_keys={eligible_inference_tasks} × 8 base views × "
                    f"eval_augs={nvarc_eval_augs} => {effective_inference_target}"
                )
                if target_inference != effective_inference_target:
                    print(
                        "  Note: TEST_MODE_INFERENCE_ITEMS / generic AIRV target is ignored in notebook-style mode."
                    )
            else:
                print(f"  AIRV enabled: Generating augmented inference data (target: {target_inference} augmentations)...")
            if match_ttt_augmentations:
                representative_item_count = sum(1 for task_key in keys if ttt_replay_specs_by_task.get(task_key))
                parent_inherited_item_count = sum(
                    1
                    for task_key in keys
                    if (
                        not ttt_replay_specs_by_task.get(task_key)
                        and ttt_replay_specs_by_challenge.get(_task_challenge_id(task_key))
                    )
                )
                covered_item_count = representative_item_count + parent_inherited_item_count
                covered_parent_count = len(
                    {
                        _task_challenge_id(task_key)
                        for task_key in keys
                        if (
                            ttt_replay_specs_by_task.get(task_key)
                            or ttt_replay_specs_by_challenge.get(_task_challenge_id(task_key))
                        )
                    }
                )
                replay_spec_count = sum(len(specs) for specs in ttt_replay_specs_by_challenge.values())
                print(
                    "  AIRV matched-TTT mode: "
                    f"{replay_spec_count} parent-task replay spec(s); "
                    f"covered {covered_item_count}/{len(keys)} inference item(s) "
                    f"from {covered_parent_count}/{challenge_count} parent challenge(s) "
                    f"(representative item key(s)={representative_item_count}, "
                    f"parent-inherited item key(s)={parent_inherited_item_count}); "
                    f"fallback={match_ttt_augmentations_fallback}"
                )
            num_tasks = len(keys)
            if num_tasks == 0:
                print("  No tasks available for AIRV augmentation.")
                return ttt_items, inference_data_dict, augmentation_stats

            base_augs_per_task = effective_inference_target // num_tasks if num_tasks else 0
            extra_augs_needed = effective_inference_target % num_tasks if num_tasks else 0

            print(f"  Augmentation distribution: {base_augs_per_task} base augs per task")

            debug_print(
                f"Distribution plan: {base_augs_per_task} base augs per task, {extra_augs_needed} tasks get +1 extra"
            )

            distribution_plan = {}
            if power_sampler_inference is not None:
                keys_shuffled = power_sampler_inference.next_unique(len(keys))
            else:
                keys_shuffled = keys.copy()
                shuffle(keys_shuffled)

            for i, task_key in enumerate(keys_shuffled):
                distribution_plan[task_key] = base_augs_per_task + (1 if i < extra_augs_needed else 0)

            total_augs_generated_airv = 0
            failed_tasks_airv = []

            estimated_total_airv = (
                sum(_estimate_nvarc_notebook_inference_total(train_data.get(task_key)) for task_key in keys_shuffled)
                if prompt_style == "nvarc_chat" and nvarc_use_notebook_aug_counts
                else (sum(distribution_plan.values()) if distribution_plan else 0)
            )
            with tqdm.tqdm(total=estimated_total_airv, desc="AIRV Augmentation Generation", unit="aug") as pbar:
                for task_key in keys_shuffled:
                    if task_key not in distribution_plan:
                        debug_print(f"Skipping task {task_key} - not in distribution plan (this should not happen).")
                        continue

                    augs_for_this_task = distribution_plan[task_key]
                    if augs_for_this_task == 0:  # if still 0, skip
                        continue

                    original_task = _prompt_task_for_key(task_key)
                    if original_task is None:
                        continue
                    # Provide a pool with task keys so mixup_combine can record source IDs
                    task_pool = _task_pool_structured()
                    matched_specs: list[dict[str, Any]] = []
                    matched_specs_source = "none"
                    if match_ttt_augmentations:
                        matched_specs, matched_specs_source = _matched_ttt_replay_specs_for_task(task_key)
                    if matched_specs:
                        augmented_task_dicts_list, decoder_descs_list, inf_aug_stats = _build_matched_ttt_inference_augs(
                            task_key,
                            original_task,
                            matched_specs,
                            augs_for_this_task,
                        )
                        inf_aug_stats["matched_ttt_source"] = matched_specs_source
                    elif match_ttt_augmentations and match_ttt_augmentations_fallback not in {"normal", "fresh"}:
                        augmented_task_dicts_list, decoder_descs_list = [], []
                        inf_aug_stats = {
                            "total_requested": augs_for_this_task,
                            "successful": 0,
                            "failed": augs_for_this_task,
                            "by_type": {
                                "matched_ttt_missing": {
                                    "requested": augs_for_this_task,
                                    "generated": 0,
                                    "failed": augs_for_this_task,
                                }
                            },
                        }
                    elif prompt_style == "nvarc_chat" and len(list(original_task.get("test", []) or [])) == 1:
                        augmented_task_dicts_list, decoder_descs_list = _build_nvarc_notebook_inference_augs(
                            task_key,
                            original_task,
                            augs_for_this_task,
                            seed=2,
                            variant_count=(nvarc_eval_augs if nvarc_use_notebook_aug_counts else None),
                        )
                        inf_aug_stats = {
                            "total_requested": augs_for_this_task,
                            "successful": len(augmented_task_dicts_list),
                            "failed": max(0, int(augs_for_this_task) - len(augmented_task_dicts_list)),
                            "by_type": {},
                        }
                    else:
                        augmented_task_dicts_list, decoder_descs_list, inf_aug_stats = get_n_augs_flexible(
                            original_task, augs_for_this_task, "inference", task_pool=task_pool
                        )

                    # Update augmentation statistics for inference
                    augmentation_stats["total_augmentations_generated"] += inf_aug_stats.get("total_requested", 0)
                    augmentation_stats["successful_augmentations"] += inf_aug_stats.get("successful", 0)
                    augmentation_stats["failed_augmentations"] += inf_aug_stats.get("failed", 0)

                    # Update type breakdown
                    for aug_type, type_stats in inf_aug_stats.get("by_type", {}).items():
                        if aug_type not in augmentation_stats["augmentation_type_breakdown"]:
                            augmentation_stats["augmentation_type_breakdown"][aug_type] = {
                                "count": 0,
                                "success_rate": 0,
                            }
                        count = type_stats.get("generated", 0) + type_stats.get("failed", 0)
                        success_rate = (type_stats.get("generated", 0) / count * 100) if count > 0 else 0
                        prev_count = augmentation_stats["augmentation_type_breakdown"][aug_type]["count"]
                        prev_rate = augmentation_stats["augmentation_type_breakdown"][aug_type]["success_rate"]

                        # Weighted average for success rate
                        total_count = prev_count + count
                        if total_count > 0:
                            augmentation_stats["augmentation_type_breakdown"][aug_type]["success_rate"] = (
                                prev_rate * prev_count + success_rate * count
                            ) / total_count
                        augmentation_stats["augmentation_type_breakdown"][aug_type]["count"] = total_count

                    if augmented_task_dicts_list:
                        valid_aug_tasks, valid_decs = [], []
                        for aug_idx_loop, (aug, dec) in enumerate(
                            zip(augmented_task_dicts_list, decoder_descs_list, strict=False)
                        ):
                            (
                                aug,
                                dropped_support_examples,
                                support_policy_info,
                            ) = _apply_support_pair_policy(
                                aug,
                                max_inference_support_pairs,
                                inference_support_pair_mode,
                                {
                                    "kind": "inference",
                                    "task_key": task_key,
                                    "augmentation_signature": _augmentation_replay_signature(dec),
                                    "augmentation": dec,
                                    "augmentation_index": aug_idx_loop,
                                },
                            )
                            _record_support_policy("inference", support_policy_info)
                            if dropped_support_examples > 0:
                                inference_support_limited_prompts += 1
                                inference_support_limited_examples += dropped_support_examples
                            if support_policy_info.get("transformed"):
                                inference_support_transformed_prompts += 1
                                inference_support_transformed_examples += int(
                                    support_policy_info.get("final_examples", 0) or 0
                                )
                            aug, support_pack_info = _apply_support_pack_policy(
                                aug,
                                inference_support_pack_policy,
                                {
                                    "kind": "inference",
                                    "task_key": task_key,
                                    "augmentation_signature": _augmentation_replay_signature(dec),
                                    "augmentation": dec,
                                    "augmentation_index": aug_idx_loop,
                                },
                            )
                            _record_support_pack_policy("inference", support_pack_info)
                            (
                                trimmed_aug,
                                raw_prompt,
                                pr,
                                prompt_tokens,
                                trimmed_examples,
                            ) = _prepare_prompt_task(
                                aug,
                                prompt_style=prompt_style,
                                format_prompt=_format_prompt,
                                max_input_tokens=max_input_tokens,
                                tokenizer=tokenizer,
                                left_truncation=nvarc_left_truncation,
                                left_truncation_stats=inference_left_truncation_stats,
                            )
                            inference_total_generated += 1
                            if trimmed_examples > 0:
                                inference_trimmed_prompts += 1
                                inference_trimmed_examples += trimmed_examples

                            if (
                                "[prompt_error]" in raw_prompt
                                or "[missing_input]" in raw_prompt
                                or "[no_valid_train_examples]" in raw_prompt
                                or "[no_test_data]" in raw_prompt
                            ):
                                debug_print(
                                "Skipping invalid augmentation for "
                                f"{task_key} (aug {aug_idx_loop}): prompt error. "
                                f"Prompt: {pr[:100]}..."
                            )
                                continue

                            # Token length filtering (only if token filtering is enabled and early filtering is True)
                            if enable_token_filtering:
                                if prompt_tokens > max_input_tokens:
                                    inference_filtered_prompt += 1
                                    debug_print(
                                        "Inference: Filtering prompt too long "
                                        f"({prompt_tokens} > {max_input_tokens}) for task {task_key} "
                                        f"aug {aug_idx_loop}"
                                    )
                                    continue

                            valid_aug_tasks.append(trimmed_aug)
                            valid_decs.append(_decoder_for_key(task_key, dec))

                        if not valid_aug_tasks and augmented_task_dicts_list:
                            message = (
                                f"All {len(augmented_task_dicts_list)} augmentations for task {task_key} "
                                "were filtered out. No inference items for this task from this batch of augmentations."
                            )
                            debug_print(message)

                        inference_data_dict[task_key]["tasks"].extend(valid_aug_tasks)
                        inference_data_dict[task_key]["decs"].extend(valid_decs)

                        num_added = len(valid_aug_tasks)
                        total_augs_generated_airv += num_added
                        pbar.update(num_added)

                        verbose_print(f"Added {num_added}/{augs_for_this_task} planned tasks to {task_key}")

                        if num_added < augs_for_this_task:
                            debug_print(
                                "WARNING: "
                                f"{task_key} only got {num_added}/{augs_for_this_task} planned augmentations "
                                "(likely due to filtering)"
                            )
                    else:
                        debug_print(
                            "CRITICAL: get_n_augs returned empty list for "
                            f"{task_key} when {augs_for_this_task} were requested."
                        )
                        failed_tasks_airv.append(task_key)

            if failed_tasks_airv:
                sample = failed_tasks_airv[:5]
                suffix = "..." if len(failed_tasks_airv) > 5 else ""
                print(
                    "WARNING: "
                    f"{len(failed_tasks_airv)} tasks failed to generate any augmentations: {sample}{suffix}"
                )
            print(f"Generated {total_augs_generated_airv} total AIRV augmentations (target was {target_inference})")
        else:  # AIRV enabled but target_inference is 0 or less
            print(
                "  AIRV enabled but target_inference "
                f"({target_inference}) is not positive. No AIRV inference items generated."
            )
            # inference_data_dict is already initialized with empty lists.

    if ttt_items:
        shuffle(ttt_items)

    num_inference_augs = sum(len(d["tasks"]) for d in inference_data_dict.values())
    print(f"Generated {len(ttt_items)} TTT items and {num_inference_augs} inference items (prompts).")

    if ttt_total_generated > 0:
        ttt_kept_perc = (len(ttt_items) / ttt_total_generated * 100) if ttt_total_generated > 0 else 0
        if enable_token_filtering:
            print(
                "TTT Token Filtering: "
                f"{ttt_total_generated} generated, {ttt_filtered_prompt} filtered (prompt), "
                f"{ttt_filtered_answer} filtered (answer)"
            )
            print(f"TTT Final: {len(ttt_items)}/{ttt_total_generated} items kept ({ttt_kept_perc:.1f}%)")
        else:
            print(f"TTT Generation: {len(ttt_items)} items generated (token filtering disabled)")

    if inference_total_generated > 0:
        inf_kept_perc = (num_inference_augs / inference_total_generated * 100) if inference_total_generated > 0 else 0
        if enable_token_filtering:
            print(
                "Inference Token Filtering: "
                f"{inference_total_generated} generated, {inference_filtered_prompt} filtered (prompt)"
            )
            print(
                f"Inference Final: {num_inference_augs}/{inference_total_generated} items kept ({inf_kept_perc:.1f}%)"
            )
        else:
            print(f"Inference Generation: {num_inference_augs} items generated (token filtering disabled)")

    if nvarc_left_truncation:
        print(
            "Left Truncation: "
            f"TTT {int(ttt_left_truncation_stats.get('prompts', 0))} prompt(s), "
            f"{int(ttt_left_truncation_stats.get('tokens', 0))} token(s) dropped, "
            f"max pre={int(ttt_left_truncation_stats.get('max_original_tokens', 0))}, "
            f"max drop={int(ttt_left_truncation_stats.get('max_dropped_tokens', 0))}; "
            f"Inference {int(inference_left_truncation_stats.get('prompts', 0))} prompt(s), "
            f"{int(inference_left_truncation_stats.get('tokens', 0))} token(s) dropped, "
            f"max pre={int(inference_left_truncation_stats.get('max_original_tokens', 0))}, "
            f"max drop={int(inference_left_truncation_stats.get('max_dropped_tokens', 0))}"
        )

    if ttt_trimmed_prompts > 0 or inference_trimmed_prompts > 0:
        print(
            "NVARC Prompt Trimming: "
            f"TTT {ttt_trimmed_prompts} prompt(s), {ttt_trimmed_examples} train example(s) dropped; "
            f"Inference {inference_trimmed_prompts} prompt(s), {inference_trimmed_examples} train example(s) dropped"
        )

    if (
        max_ttt_support_pairs is not None
        or max_inference_support_pairs is not None
        or ttt_support_pair_mode != "original"
        or inference_support_pair_mode != "original"
        or ttt_support_pack_policy != "none"
        or inference_support_pack_policy != "none"
        or ttt_support_limited_prompts > 0
        or inference_support_limited_prompts > 0
    ):
        print(
            "Support Pair Limiting: "
            f"TTT max={_support_limit_label(max_ttt_support_pairs)}, "
            f"{ttt_support_limited_prompts} prompt(s), {ttt_support_limited_examples} train example(s) dropped; "
            f"Inference max={_support_limit_label(max_inference_support_pairs)}, "
            f"{inference_support_limited_prompts} prompt(s), "
            f"{inference_support_limited_examples} train example(s) dropped"
        )
        if ttt_support_pair_mode != "original" or inference_support_pair_mode != "original":
            print(
                "Support Pair Mode: "
                f"TTT mode={ttt_support_pair_mode}, "
                f"{ttt_support_transformed_prompts} prompt(s), "
                f"{ttt_support_transformed_examples} final support example(s); "
                f"Inference mode={inference_support_pair_mode}, "
                f"{inference_support_transformed_prompts} prompt(s), "
                f"{inference_support_transformed_examples} final support example(s)"
            )
            print(
                "Support Pair Effective Modes: "
                f"TTT [{_format_support_policy_breakdown(ttt_support_effective_modes)}]; "
                f"Inference [{_format_support_policy_breakdown(inference_support_effective_modes)}]"
            )
        if ttt_support_pack_policy != "none" or inference_support_pack_policy != "none":
            print(
                "Support Pack Policy: "
                f"TTT policy={ttt_support_pack_policy} "
                f"[{_format_support_pack_breakdown(ttt_support_pack_counts)}]; "
                f"Inference policy={inference_support_pack_policy} "
                f"[{_format_support_pack_breakdown(inference_support_pack_counts)}]"
            )

    from .config import DEBUG_MODE  # Re-import to ensure it's up-to-date

    if DEBUG_MODE and ttt_items:
        import pandas as pd

        # Handle both old tuple format and new dict format for debug output
        if ttt_items and isinstance(ttt_items[0], dict):
            ttt_data = [
                {"key": f"ttt_item_{i}", "prompt": item["prompt"], "correct_answer": item["target"]}
                for i, item in enumerate(ttt_items)
            ]
        else:
            ttt_data = [
                {"key": f"ttt_item_{i}", "prompt": p, "correct_answer": a} for i, (p, a) in enumerate(ttt_items)
            ]
        ttt_df = pd.DataFrame(ttt_data)
        ttt_csv_path = "/kaggle/working/debug_ttt_dataset.csv" if os.path.exists("/kaggle") else "debug_ttt_dataset.csv"
        ttt_df.to_csv(ttt_csv_path, index=False)
        print(f"[DEBUG] TTT dataset written to {ttt_csv_path} ({len(ttt_data)} items)")

    if DEBUG_MODE and inference_data_dict:
        import pandas as pd

        inference_debug_data = []
        for task_key, data in inference_data_dict.items():
            for i, (aug_task, decoder) in enumerate(zip(data.get("tasks", []), data.get("decs", []), strict=False)):
                try:
                    prompt = _format_prompt(makeprompt(aug_task, style=prompt_style))
                    inference_debug_data.append(
                        {"key": f"{task_key}_aug_{i}", "prompt": prompt, "decoder": str(decoder)}
                    )
                except Exception as e:
                    inference_debug_data.append(
                        {"key": f"{task_key}_aug_{i}", "prompt": f"[ERROR_PROMPT]: {e}", "decoder": str(decoder)}
                    )

        if inference_debug_data:
            inference_df = pd.DataFrame(inference_debug_data)
            inf_csv_path = (
                "/kaggle/working/debug_inference_dataset.csv"
                if os.path.exists("/kaggle")
                else "debug_inference_dataset.csv"
            )
            inference_df.to_csv(inf_csv_path, index=False)
            print(f"[DEBUG] Inference dataset written to {inf_csv_path} ({len(inference_debug_data)} items)")

    debug_print("Final inference_data_dict structure check:")
    for key_check, data_check in list(inference_data_dict.items())[:2]:  # Check first 2 tasks
        task_count = len(data_check.get("tasks", []))
        decoder_count = len(data_check.get("decs", []))
        debug_print(f"  Task {key_check}: {task_count} tasks, {decoder_count} decoders")
        if task_count == 0 and key_check in train_data:  # If it's a valid key but no tasks
            original_task_debug = train_data.get(key_check, {})
            train_ex_count = len(original_task_debug.get("train", []))
            test_ex_count = len(original_task_debug.get("test", []))
            debug_print(
                f"    Original task has {train_ex_count} train examples, {test_ex_count} test examples. Filtered out?"
            )

    if power_sampling_summary:
        augmentation_stats["power_sampling"] = power_sampling_summary

    return ttt_items, inference_data_dict, augmentation_stats


def prep_ttt_dataset(
    ttt_items: list[dict],
    test_size: float,
    *,
    include_grid_features: bool | None = None,
):
    """Converts TTT items to HuggingFace datasets."""
    # Import Dataset locally to avoid JAX initialization at module level
    from datasets import Dataset

    if not ttt_items:
        empty_ds_dict = {"prompt": [], "correct_answer": []}
        empty_dataset = Dataset.from_dict(empty_ds_dict)
        return empty_dataset, empty_dataset

    # Keep the large fixed-shape auxiliary columns opt-in for production
    # training, while allowing direct callers/tests to request the canonical
    # targets without rebuilding them themselves.
    if include_grid_features is None:
        include_grid_features = True

    # Handle both old tuple format and new dict format for backward compatibility
    if ttt_items and isinstance(ttt_items[0], dict):
        dataset_dict = {
            "prompt": [item["prompt"] for item in ttt_items],
            "correct_answer": [item["target"] for item in ttt_items],
        }
        difference_metadata = []
        feature_metadata = []
        for item in ttt_items:
            prompt_task = item.get("prompt_task") if isinstance(item, dict) else None
            tests = prompt_task.get("test", []) if isinstance(prompt_task, dict) else []
            query_input = tests[-1].get("input") if tests and isinstance(tests[-1], dict) else None
            difference_metadata.append(
                build_difference_map_metadata(query_input, item.get("target_grid"))
            )
            if include_grid_features:
                try:
                    feature_metadata.append(build_grid_feature_metadata(query_input, item.get("target_grid")))
                except (TypeError, ValueError):
                    feature_metadata.append(None)
        if any(metadata["difference_map_labels"] for metadata in difference_metadata):
            dataset_dict["difference_map_labels"] = [
                metadata["difference_map_labels"] for metadata in difference_metadata
            ]
            dataset_dict["difference_map_target_values"] = [
                metadata["difference_map_target_values"] for metadata in difference_metadata
            ]
        if include_grid_features and feature_metadata and all(metadata is not None for metadata in feature_metadata):
            for column in sorted(GRID_FEATURE_COLUMNS):
                dataset_dict[column] = [metadata[column] for metadata in feature_metadata]
        if any("task_key" in item for item in ttt_items):
            dataset_dict["task_key"] = [item.get("task_key", "") for item in ttt_items]
        if any("augmentation" in item for item in ttt_items):
            dataset_dict["augmentation"] = [item.get("augmentation") for item in ttt_items]
        if any("ttt_group_key" in item for item in ttt_items):
            dataset_dict["ttt_group_key"] = [str(item.get("ttt_group_key", "")) for item in ttt_items]
    else:
        # Legacy tuple format
        dataset_dict = {"prompt": [item[0] for item in ttt_items], "correct_answer": [item[1] for item in ttt_items]}
    full_dataset = Dataset.from_dict(dataset_dict)

    if len(full_dataset) > 1 and 0 < test_size < 1:
        try:
            split_datasets = full_dataset.train_test_split(test_size=test_size, seed=42)
            return split_datasets["train"], split_datasets["test"]
        except Exception as e:
            print(f"Warning: Dataset split failed: {e}. Using full dataset for training, empty for testing.")
            empty_ds_dict = {"prompt": [], "correct_answer": []}
            return full_dataset, Dataset.from_dict(empty_ds_dict)

    empty_ds_dict = {"prompt": [], "correct_answer": []}
    return full_dataset, Dataset.from_dict(empty_ds_dict)
