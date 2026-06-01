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
from typing import Any
from random import shuffle  # Added sample

import numpy as np
import tqdm
from transformers import AutoTokenizer

from . import config
from .augmentation_framework import get_n_augs_flexible
from .config import SYMBOL_ENCODING, debug_print, verbose_print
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


def get_token_count_estimate(text: str, tokenizer=None) -> int:
    """Get rough token count estimate. Use actual tokenizer if provided, else word count * 1.3"""
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Fallback: rough estimate (words * 1.3 to account for subword tokenization)
    return max(1, int(len(text.split()) * 1.3))


def _positive_int_or_none(value: Any) -> int | None:
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _limit_task_support_examples(task: dict, max_support_pairs: int | None) -> tuple[dict, int]:
    """Return a prompt task with at most max_support_pairs training examples."""
    limit = _positive_int_or_none(max_support_pairs)
    if limit is None or not isinstance(task, dict):
        return task, 0
    train_examples = task.get("train", [])
    if not isinstance(train_examples, list) or len(train_examples) <= limit:
        return task, 0
    limited_task = dict(task)
    limited_task["train"] = list(train_examples[:limit])
    return limited_task, len(train_examples) - limit


def _prepare_prompt_task(
    task: dict,
    *,
    prompt_style: str,
    format_prompt,
    max_input_tokens: int,
    tokenizer=None,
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
        return working_task, raw_prompt, formatted_prompt, prompt_tokens, trimmed_examples

    # Mirror the NVARC notebook's cut_to_len behavior: drop leading train examples until the prompt fits.
    while prompt_tokens > max_input_tokens and len(working_task["train"]) > 1:
        working_task["train"] = working_task["train"][1:]
        trimmed_examples += 1
        raw_prompt = makeprompt(working_task, style=prompt_style)
        formatted_prompt = format_prompt(raw_prompt)
        prompt_tokens = get_token_count_estimate(formatted_prompt, tokenizer)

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
    training_settings: dict[str, Any] = {}
    inference_settings: dict[str, Any] = {}
    nvarc_use_notebook_aug_counts = False
    nvarc_train_augs = 16
    nvarc_eval_augs = 2
    nvarc_ttt_dataset_mode = "leave_one_out"
    max_ttt_support_pairs: int | None = None
    max_inference_support_pairs: int | None = None
    if model_path:
        try:
            model_settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
            general_settings = model_settings.get("general", {}) or {}
            training_settings = model_settings.get("training", {}) or {}
            inference_settings = model_settings.get("inference", {}) or {}
            max_ttt_support_pairs = _positive_int_or_none(
                training_settings.get("max_support_pairs", general_settings.get("max_support_pairs"))
            )
            max_inference_support_pairs = _positive_int_or_none(
                inference_settings.get(
                    "max_support_pairs",
                    general_settings.get("max_support_pairs", max_ttt_support_pairs),
                )
            )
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
            tokenizer = AutoTokenizer.from_pretrained(model_path)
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

    # Track augmentation statistics
    augmentation_stats = {
        "total_augmentations_generated": 0,
        "successful_augmentations": 0,
        "failed_augmentations": 0,
        "augmentation_type_breakdown": {},
    }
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
                    original_task = train_data.get(task_key)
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
                    )
                    ttt_total_generated += int(nvarc_stats.get("generated", 0))
                    ttt_filtered_prompt += int(nvarc_stats.get("filtered_prompt", 0))
                    ttt_filtered_answer += int(nvarc_stats.get("filtered_answer", 0))
                    ttt_trimmed_prompts += int(nvarc_stats.get("trimmed_prompts", 0))
                    ttt_trimmed_examples += int(nvarc_stats.get("trimmed_examples", 0))
                    if nvarc_items:
                        ttt_items.extend(nvarc_items)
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

                        original_task = train_data.get(task_key)
                        if original_task is None:
                            continue

                        augmented_tasks_list, aug_decoder_descriptions, ttt_aug_stats = get_n_augs_flexible(
                            original_task, 1, "ttt", list(train_data.values())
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
                            prompt_gen_task_dict, dropped_support_examples = _limit_task_support_examples(
                                prompt_gen_task_dict,
                                max_ttt_support_pairs,
                            )
                            if dropped_support_examples > 0:
                                ttt_support_limited_prompts += 1
                                ttt_support_limited_examples += dropped_support_examples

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

                            # Get augmentation info for this TTT item
                            aug_info = aug_decoder_descriptions[0] if aug_decoder_descriptions else {}

                            # Convert any integer keys to strings for PyArrow compatibility
                            def convert_int_keys_to_strings(obj):
                                if isinstance(obj, dict):
                                    return {str(k): convert_int_keys_to_strings(v) for k, v in obj.items()}
                                elif isinstance(obj, list):
                                    return [convert_int_keys_to_strings(item) for item in obj]
                                else:
                                    return obj

                            aug_info_cleaned = convert_int_keys_to_strings(aug_info)

                            ttt_items.append(
                                {
                                    "prompt": prompt_formatted,
                                    "target": target_str,
                                    "task_key": task_key,
                                    "prompt_task": prompt_gen_task_dict,
                                    "augmentation": aug_info_cleaned,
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
                original_task = train_data.get(task_key)
                if original_task is None:
                    continue
                prompt_task, dropped_support_examples = _limit_task_support_examples(
                    original_task,
                    max_inference_support_pairs,
                )
                if dropped_support_examples > 0:
                    inference_support_limited_prompts += 1
                    inference_support_limited_examples += dropped_support_examples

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
                inference_data_dict[task_key]["decs"].append({"geom_name": "identity", "colmap_inv": {}})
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

                    original_task = train_data.get(task_key)
                    if original_task is None:
                        continue
                    # Provide a pool with task keys so mixup_combine can record source IDs
                    task_pool = [
                        {"task_key": k, "task": train_data[k]}
                        for k in keys
                        if k in train_data
                    ]
                    if prompt_style == "nvarc_chat" and len(list(original_task.get("test", []) or [])) == 1:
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
                            aug, dropped_support_examples = _limit_task_support_examples(
                                aug,
                                max_inference_support_pairs,
                            )
                            if dropped_support_examples > 0:
                                inference_support_limited_prompts += 1
                                inference_support_limited_examples += dropped_support_examples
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
                            valid_decs.append(dec)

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

    if ttt_trimmed_prompts > 0 or inference_trimmed_prompts > 0:
        print(
            "NVARC Prompt Trimming: "
            f"TTT {ttt_trimmed_prompts} prompt(s), {ttt_trimmed_examples} train example(s) dropped; "
            f"Inference {inference_trimmed_prompts} prompt(s), {inference_trimmed_examples} train example(s) dropped"
        )

    if (
        max_ttt_support_pairs is not None
        or max_inference_support_pairs is not None
        or ttt_support_limited_prompts > 0
        or inference_support_limited_prompts > 0
    ):
        print(
            "Support Pair Limiting: "
            f"TTT max={max_ttt_support_pairs or 'none'}, "
            f"{ttt_support_limited_prompts} prompt(s), {ttt_support_limited_examples} train example(s) dropped; "
            f"Inference max={max_inference_support_pairs or 'none'}, "
            f"{inference_support_limited_prompts} prompt(s), "
            f"{inference_support_limited_examples} train example(s) dropped"
        )

    from .config import DEBUG_MODE  # Re-import to ensure it's up-to-date

    if DEBUG_MODE and ttt_items:
        import os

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
        import os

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


def prep_ttt_dataset(ttt_items: list[dict], test_size: float):
    """Converts TTT items to HuggingFace datasets."""
    # Import Dataset locally to avoid JAX initialization at module level
    from datasets import Dataset

    if not ttt_items:
        empty_ds_dict = {"prompt": [], "correct_answer": []}
        empty_dataset = Dataset.from_dict(empty_ds_dict)
        return empty_dataset, empty_dataset

    # Handle both old tuple format and new dict format for backward compatibility
    if ttt_items and isinstance(ttt_items[0], dict):
        dataset_dict = {
            "prompt": [item["prompt"] for item in ttt_items],
            "correct_answer": [item["target"] for item in ttt_items],
        }
        if any("task_key" in item for item in ttt_items):
            dataset_dict["task_key"] = [item.get("task_key", "") for item in ttt_items]
        if any("augmentation" in item for item in ttt_items):
            dataset_dict["augmentation"] = [item.get("augmentation") for item in ttt_items]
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
