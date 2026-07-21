from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from typing import Any, Iterable, Iterator

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover - handled by caller
    load_dataset = None  # type: ignore

from .grid_utils import (
    grid_to_nvarc_string,
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    prompt_style_uses_compact_suffix,
)
from .augmentation_framework import get_n_augs_flexible
from .transformations import (
    GEOM_FUNCTIONS,
    get_colormaps,
    get_symbols,
)


SUPPORTED_GEOMS = [
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "hmirror",
    "vmirror",
    "dmirror",
    "cmirror",
]


class HuggingFacePretrainError(RuntimeError):
    """Raised when HuggingFace-backed pretraining data cannot be produced."""


def load_hf_pretraining_records(
    hf_cfg: dict[str, Any],
    *,
    record_limit: int,
    rng: random.Random | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Build prompt/answer records from a HuggingFace dataset.

    Parameters
    ----------
    hf_cfg:
        Configuration dictionary describing dataset settings. Expected keys:
            - dataset_name (str)
            - split (str, default 'train')
            - arc_source ('arc_mindsai' | 'arc_json')
            - non_arc_fraction (float or percentage)
            - arc_mindsai / non_arc_mindsai / arc_json (dict overrides)
            - streaming / shuffle_buffer_size / seed / data_root convenience keys
    record_limit:
        Number of prompt/answer pairs to emit.
    rng:
        Random generator for deterministic shuffling/augmentation.
    verbose:
        Emit debug prints.
    """
    if isinstance(hf_cfg, dict):
        raw_sources = hf_cfg.get("sources")
        if raw_sources is None:
            raw_sources = hf_cfg.get("mixture")
        if raw_sources:
            return _load_hf_pretraining_mixture(
                hf_cfg,
                raw_sources,
                record_limit=record_limit,
                rng=rng,
                verbose=verbose,
            )

    return _load_single_hf_pretraining_records(
        hf_cfg,
        record_limit=record_limit,
        rng=rng,
        verbose=verbose,
    )


def _load_hf_pretraining_mixture(
    hf_cfg: dict[str, Any],
    raw_sources: Any,
    *,
    record_limit: int,
    rng: random.Random | None,
    verbose: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a weighted mixture of HuggingFace-backed pretraining sources."""
    if record_limit <= 0:
        raise HuggingFacePretrainError("record_limit must be > 0 for HuggingFace pretraining.")
    rng = rng or random.Random()
    sources = _normalise_mixture_sources(raw_sources)
    if not sources:
        raise HuggingFacePretrainError("hf_pretraining.sources/mixture did not contain any enabled sources.")

    weights = [_source_weight(src) for src in sources]
    if not any(weight > 0 for weight in weights):
        raise HuggingFacePretrainError("hf_pretraining mixture source weights must sum to > 0.")
    counts = _allocate_weighted_counts(record_limit, weights)

    base_cfg = {
        key: copy.deepcopy(value)
        for key, value in hf_cfg.items()
        if key not in {
            "sources",
            "mixture",
            "snake_fraction",
            "digits_snake_fraction",
            "snake_traversal_fraction",
        }
    }
    combined: list[dict[str, Any]] = []
    source_meta: list[dict[str, Any]] = []

    for idx, (source, requested) in enumerate(zip(sources, counts)):
        if requested <= 0:
            continue
        source_cfg = _deep_update(copy.deepcopy(base_cfg), source)
        source_cfg.pop("weight", None)
        source_cfg.pop("fraction", None)
        source_cfg.pop("percentage", None)
        source_cfg.pop("enabled", None)
        if "dataset" in source_cfg and "dataset_name" not in source_cfg:
            source_cfg["dataset_name"] = source_cfg["dataset"]
        if "name" not in source_cfg:
            source_cfg["name"] = f"source_{idx}"
        seed = _coerce_int(source_cfg.get("seed"), allow_zero=True)
        if seed is None:
            base_seed = _coerce_int(base_cfg.get("seed"), allow_zero=True)
            if base_seed is not None:
                source_cfg["seed"] = base_seed + idx * 997

        source_name = str(source_cfg.get("name") or f"source_{idx}")
        source_records, meta = _load_single_hf_pretraining_records(
            source_cfg,
            record_limit=requested,
            rng=rng,
            verbose=verbose,
        )
        tagged_records: list[dict[str, Any]] = []
        for record in source_records:
            tagged = dict(record)
            metadata = dict(tagged.get("metadata") or {})
            metadata.setdefault("hf_mixture_source", source_name)
            metadata.setdefault("hf_mixture_dataset", source_cfg.get("dataset_name"))
            tagged["metadata"] = metadata
            tagged_records.append(tagged)
        combined.extend(tagged_records)
        source_meta.append(
            {
                "name": source_name,
                "dataset_name": source_cfg.get("dataset_name"),
                "arc_source": source_cfg.get("arc_source"),
                "weight": _source_weight(source),
                "records_requested": requested,
                "records_loaded": len(source_records),
                "meta": meta,
            }
        )

    if len(combined) < record_limit:
        raise HuggingFacePretrainError(
            f"Requested {record_limit} mixture records but only produced {len(combined)}."
        )

    if not _coerce_bool(hf_cfg.get("preserve_record_order"), default=False):
        rng.shuffle(combined)
    final_records = combined[:record_limit]
    final_records, snake_meta = _apply_digits_snake_mix(final_records, hf_cfg, rng)
    return (
        final_records,
        {
            "source": "hf_pretraining_mixture",
            "records_requested": record_limit,
            "records_loaded": len(combined),
            "source_counts": source_meta,
            **snake_meta,
        },
    )


def _load_single_hf_pretraining_records(
    hf_cfg: dict[str, Any],
    *,
    record_limit: int,
    rng: random.Random | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build prompt/answer records from one HuggingFace dataset configuration."""

    if load_dataset is None:  # pragma: no cover - import guarded earlier
        raise HuggingFacePretrainError("datasets package is not available. Install 'datasets' to enable HF loading.")

    if record_limit <= 0:
        raise HuggingFacePretrainError("record_limit must be > 0 for HuggingFace pretraining.")

    if not isinstance(hf_cfg, dict):
        raise HuggingFacePretrainError("hf_pretraining configuration must be a dictionary.")

    rng = rng or random.Random()
    dataset_name = str(hf_cfg.get("dataset_name") or "").strip()
    if not dataset_name:
        raise HuggingFacePretrainError("hf_pretraining.dataset_name is required.")

    split = str(hf_cfg.get("split") or "train")
    streaming = bool(_coerce_bool(hf_cfg.get("streaming"), default=True))
    shuffle_buffer = _coerce_int(hf_cfg.get("shuffle_buffer_size"))
    base_seed = _coerce_int(hf_cfg.get("seed"), allow_zero=True)
    data_root = hf_cfg.get("data_root")

    arc_source = str(hf_cfg.get("arc_source") or "arc_mindsai").strip().lower()
    if arc_source not in {"arc_mindsai", "arc_json", "nvarc_messages"}:
        raise HuggingFacePretrainError(f"Unsupported arc_source: {arc_source}")

    non_arc_fraction = _coerce_percentage(hf_cfg.get("non_arc_fraction"), default=0.25)
    non_arc_count = int(math.floor(record_limit * non_arc_fraction))
    arc_count = max(0, record_limit - non_arc_count)

    # Partition-specific overrides
    arc_mindsai_cfg = _merge_partition_cfg(
        hf_cfg, "arc_mindsai", split, data_root, default_subdir="arc_mindsai"
    )
    arc_json_cfg = _merge_partition_cfg(hf_cfg, "arc_json", split, data_root, default_subdir="arc_json")
    non_arc_cfg = _merge_partition_cfg(
        hf_cfg, "non_arc_mindsai", split, data_root, default_subdir="non_arc_mindsai"
    )

    records: list[dict[str, Any]] = []
    partition_counts: dict[str, int] = {}

    if arc_count > 0:
        if arc_source == "arc_mindsai":
            arc_records = _sample_text_partition(
                {**arc_mindsai_cfg, "dataset_name": arc_mindsai_cfg.get("dataset_name") or dataset_name},
                arc_count,
                rng,
                streaming,
                shuffle_buffer,
                base_seed,
                verbose=verbose,
                partition_name="arc_mindsai",
            )
        elif arc_source == "nvarc_messages":
            arc_records = _sample_nvarc_messages_partition(
                {**hf_cfg, "dataset_name": dataset_name},
                arc_count,
                rng,
                streaming,
                shuffle_buffer,
                base_seed,
                verbose=verbose,
            )
        else:
            arc_records = _sample_arc_json_partition(
                {**hf_cfg, **arc_json_cfg, "dataset_name": arc_json_cfg.get("dataset_name") or dataset_name},
                arc_count,
                rng,
                streaming,
                shuffle_buffer,
                base_seed,
                verbose=verbose,
            )
        records.extend(arc_records)
        partition_counts[arc_source] = len(arc_records)

    if non_arc_count > 0:
        non_arc_records = _sample_text_partition(
            {**non_arc_cfg, "dataset_name": non_arc_cfg.get("dataset_name") or dataset_name},
            non_arc_count,
            rng,
            streaming,
            shuffle_buffer,
            None if base_seed is None else base_seed + 17,
            verbose=verbose,
            partition_name="non_arc_mindsai",
        )
        records.extend(non_arc_records)
        partition_counts["non_arc_mindsai"] = len(non_arc_records)

    if len(records) < record_limit:
        raise HuggingFacePretrainError(
            f"Requested {record_limit} records but only produced {len(records)} from HuggingFace dataset."
        )

    if not _coerce_bool(hf_cfg.get("preserve_record_order"), default=False):
        rng.shuffle(records)
    final_records = records[:record_limit]
    final_records, snake_meta = _apply_digits_snake_mix(final_records, hf_cfg, rng)
    return (
        final_records,
        {
            "source": "hf_pretraining",
            "dataset_name": dataset_name,
            "split": split,
            "arc_source": arc_source,
            "non_arc_fraction": non_arc_fraction,
            "records_requested": record_limit,
            "records_loaded": len(records),
            "partition_counts": partition_counts,
            **snake_meta,
        },
    )


def _snake_fraction_from_cfg(cfg: dict[str, Any]) -> float:
    for key in ("snake_fraction", "digits_snake_fraction", "snake_traversal_fraction"):
        if key not in cfg:
            continue
        return _coerce_percentage(cfg.get(key), default=0.0)
    return 0.0


def _apply_digits_snake_mix(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fraction = _snake_fraction_from_cfg(cfg)
    if fraction <= 0.0 or not records:
        return records, {
            "digits_snake_fraction": fraction,
            "digits_snake_requested": 0,
            "digits_snake_applied": 0,
        }

    from .t5gemma_numeric_encoding import apply_digits_holdout_traversal_to_record

    target = int(round(len(records) * fraction))
    if target <= 0:
        target = 1
    target = min(target, len(records))

    order = list(range(len(records)))
    rng.shuffle(order)
    output = list(records)
    applied = 0
    for idx in order:
        transformed = apply_digits_holdout_traversal_to_record(records[idx], traversal="snake")
        if transformed is None:
            continue
        metadata = dict(transformed.get("metadata") or {})
        metadata["digits_snake_mix_fraction"] = fraction
        metadata["digits_snake_mix_selected"] = True
        transformed["metadata"] = metadata
        output[idx] = transformed
        applied += 1
        if applied >= target:
            break

    return output, {
        "digits_snake_fraction": fraction,
        "digits_snake_requested": target,
        "digits_snake_applied": applied,
    }


def _normalise_mixture_sources(raw_sources: Any) -> list[dict[str, Any]]:
    if isinstance(raw_sources, dict):
        items = []
        for key, value in raw_sources.items():
            if not isinstance(value, dict):
                continue
            source = copy.deepcopy(value)
            source.setdefault("name", str(key))
            items.append(source)
    elif isinstance(raw_sources, (list, tuple)):
        items = [copy.deepcopy(item) for item in raw_sources if isinstance(item, dict)]
    else:
        items = []
    return [
        item
        for item in items
        if _coerce_bool(item.get("enabled"), default=True)
    ]


def _source_weight(source: dict[str, Any]) -> float:
    for key in ("weight", "fraction", "percentage"):
        if key not in source:
            continue
        try:
            value = float(source.get(key))
        except Exception:
            continue
        if key == "percentage" and value > 1.0:
            value = value / 100.0
        return max(0.0, value)
    return 1.0


def _allocate_weighted_counts(total: int, weights: list[float]) -> list[int]:
    if total <= 0:
        return [0 for _ in weights]
    weight_sum = sum(max(0.0, weight) for weight in weights)
    if weight_sum <= 0:
        raise HuggingFacePretrainError("Mixture source weights must sum to > 0.")
    exact = [(max(0.0, weight) / weight_sum) * total for weight in weights]
    counts = [int(math.floor(value)) for value in exact]
    remaining = total - sum(counts)
    order = sorted(
        range(len(weights)),
        key=lambda idx: (exact[idx] - counts[idx], weights[idx]),
        reverse=True,
    )
    for idx in order[:remaining]:
        counts[idx] += 1
    return counts


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            nested = copy.deepcopy(base[key])
            base[key] = _deep_update(nested, value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _merge_partition_cfg(
    hf_cfg: dict[str, Any],
    key: str,
    split: str,
    data_root: str | None,
    *,
    default_subdir: str,
) -> dict[str, Any]:
    cfg = dict(hf_cfg.get(key) or {})
    cfg.setdefault("split", cfg.get("split") or split)
    cfg.setdefault("dataset_name", cfg.get("dataset_name") or hf_cfg.get("dataset_name"))
    if not cfg.get("data_dir"):
        root = data_root or f"data/{cfg['split']}"
        cfg["data_dir"] = os.path.join(root, default_subdir)
    cfg.setdefault("data_files", None)
    return cfg


def _sample_nvarc_messages_partition(
    part_cfg: dict[str, Any],
    count: int,
    rng: random.Random,
    streaming: bool,
    shuffle_buffer: int | None,
    seed: int | None,
    *,
    verbose: bool,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []

    from .t5gemma_numeric_encoding import messages_to_holdout_records

    iterator = _build_dataset_iterator(part_cfg, streaming, shuffle_buffer, seed)
    support_pair_mode = part_cfg.get("support_pair_mode", "original")
    support_pack_policy = part_cfg.get("support_pack_policy", "none")
    max_support_pairs = part_cfg.get("max_support_pairs")
    holdouts_per_row = part_cfg.get("holdouts_per_row", 1)
    holdout_strategy = part_cfg.get("holdout_strategy", "last")
    support_reorders_per_holdout = part_cfg.get("support_reorders_per_holdout", 1)
    output: list[dict[str, Any]] = []
    rows_used = 0
    emitted_by_row: list[int] = []
    for row_idx, raw in enumerate(iterator):
        if not isinstance(raw, dict):
            continue
        row_key = raw.get("id") or raw.get("task_id") or raw.get("challenge_id") or row_idx
        group_key = f"nvarc_messages:{row_key}"
        records = messages_to_holdout_records(
            raw.get("messages"),
            support_pair_mode=support_pair_mode,
            support_pack_policy=support_pack_policy,
            max_support_pairs=max_support_pairs,
            holdouts_per_row=holdouts_per_row,
            holdout_strategy=holdout_strategy,
            support_reorders_per_holdout=support_reorders_per_holdout,
            group_key=group_key,
        )
        if not records:
            continue
        rows_used += 1
        emitted_by_row.append(len(records))
        output.extend(records)
        if len(output) >= count:
            break

    if len(output) < count:
        raise HuggingFacePretrainError(
            f"nvarc_messages partition produced {len(output)} records (requested {count}). "
            "Ensure the dataset split contains enough rows."
        )

    if verbose:
        avg = (sum(emitted_by_row) / len(emitted_by_row)) if emitted_by_row else 0.0
        print(
            f"Loaded {len(output)} records from HuggingFace partition 'nvarc_messages' "
            f"using {rows_used} source row(s), avg_records_per_row={avg:.2f}.",
            flush=True,
        )
    if not _coerce_bool(part_cfg.get("preserve_record_order"), default=False):
        rng.shuffle(output)
    return output[:count]


def _sample_text_partition(
    part_cfg: dict[str, Any],
    count: int,
    rng: random.Random,
    streaming: bool,
    shuffle_buffer: int | None,
    seed: int | None,
    *,
    verbose: bool,
    partition_name: str,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    rows: list[dict[str, Any]] = []
    iterator = _build_dataset_iterator(part_cfg, streaming, shuffle_buffer, seed)
    for row in iterator:
        prompt = row.get("prompt")
        answer = row.get("correct_answer")
        if prompt is None or answer is None:
            continue
        record = {"prompt": str(prompt), "correct_answer": str(answer)}
        for grid_key in ("input_grid", "output_grid", "target_grid"):
            if row.get(grid_key) is not None:
                record[grid_key] = row[grid_key]
        if isinstance(row.get("metadata"), dict):
            record["metadata"] = row["metadata"]
        rows.append(record)
        if len(rows) >= count:
            break
    if len(rows) < count:
        raise HuggingFacePretrainError(
            f"{partition_name} partition produced {len(rows)} records (requested {count}). "
            "Provide additional data_files or lower PRETRAINING_EXAMPLES."
        )
    if verbose:
        print(f"Loaded {len(rows)} records from HuggingFace partition '{partition_name}'.")
    rng.shuffle(rows)
    return rows[:count]


def _sample_arc_json_partition(
    part_cfg: dict[str, Any],
    count: int,
    rng: random.Random,
    streaming: bool,
    shuffle_buffer: int | None,
    seed: int | None,
    *,
    verbose: bool,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    arc_json_cfg = dict(part_cfg.get("arc_json_settings") or {})
    for key in (
        "apply_augs",
        "variants_per_task",
        "enable_color_shift",
        "prompt_format",
        "use_augmentation_framework",
        "augmentation_use_case",
        "task_pool_size",
        "train_pairs_as_tests",
        "pair_holdout",
        "support_pair_mode",
        "support_pack_policy",
        "max_support_pairs",
        "holdouts_per_row",
        "holdout_strategy",
        "support_reorders_per_holdout",
    ):
        if key in part_cfg and key not in arc_json_cfg:
            arc_json_cfg[key] = part_cfg[key]
    arc_json_cfg["apply_augs"] = bool(
        _coerce_bool(arc_json_cfg.get("apply_augs") or part_cfg.get("apply_augs"), default=False)
    )
    arc_json_cfg["variants_per_task"] = max(1, _coerce_int(arc_json_cfg.get("variants_per_task")) or 1)
    arc_json_cfg["enable_color_shift"] = bool(
        _coerce_bool(arc_json_cfg.get("enable_color_shift") or True, default=True)
    )
    arc_json_cfg["prompt_format"] = str(arc_json_cfg.get("prompt_format") or "legacy")

    iterator = _build_dataset_iterator(part_cfg, streaming, shuffle_buffer, seed)
    output: list[dict[str, Any]] = []
    formatter = ArcJsonFormatter(arc_json_cfg, rng)

    for raw in iterator:
        task = _normalize_arc_task(raw)
        if not task:
            continue
        records = formatter.task_to_records(task)
        if not records:
            continue
        output.extend(records)
        if len(output) >= count:
            break

    if len(output) < count:
        raise HuggingFacePretrainError(
            f"arc_json partition produced {len(output)} records (requested {count}). "
            "Ensure the dataset split contains enough tasks."
        )

    if verbose:
        print(f"Loaded {len(output)} records from HuggingFace partition 'arc_json'.")
    rng.shuffle(output)
    return output[:count]


def _build_dataset_iterator(
    cfg: dict[str, Any],
    streaming: bool,
    shuffle_buffer: int | None,
    seed: int | None,
) -> Iterator[dict[str, Any]]:
    builder = cfg.get("dataset_name")
    if not builder:
        raise HuggingFacePretrainError("dataset_name is required for each partition.")
    data_dir = cfg.get("data_dir")
    data_files = cfg.get("data_files")
    split = cfg.get("split") or "train"

    try:
        dataset = load_dataset(
            builder,
            split=split,
            data_dir=data_dir,
            data_files=data_files,
            streaming=streaming,
        )
    except Exception as exc:  # pragma: no cover - exercised in integration
        raise HuggingFacePretrainError(
            f"Failed to load HuggingFace dataset '{builder}' (split={split}, data_dir={data_dir}): {exc}"
        ) from exc

    if streaming and shuffle_buffer:
        dataset = dataset.shuffle(buffer_size=shuffle_buffer, seed=seed)
    elif not streaming and shuffle_buffer:
        dataset = dataset.shuffle(seed=seed)

    return iter(dataset)


def _normalize_arc_task(raw: dict[str, Any]) -> dict[str, Any] | None:
    train = raw.get("train")
    test = raw.get("test")
    if not isinstance(train, Iterable) or not isinstance(test, Iterable):
        return None
    normalized = {
        "train": [ex for ex in train if _valid_example(ex)],
        "test": [ex for ex in test if _valid_example(ex)],
    }
    if not normalized["train"] or not normalized["test"]:
        return None
    for key in ("task_id", "metadata"):
        if key in raw:
            normalized[key] = copy.deepcopy(raw[key])
    for key in ("id", "challenge_id"):
        if key in raw and "task_id" not in normalized:
            normalized["task_id"] = copy.deepcopy(raw[key])
    return normalized


class ArcJsonFormatter:
    """Converts ARC JSON puzzles into prompt/answer records with optional augmentations."""

    def __init__(self, cfg: dict[str, Any], rng: random.Random):
        self.apply_augs = bool(cfg.get("apply_augs"))
        self.use_augmentation_framework = bool(cfg.get("use_augmentation_framework", True))
        self.prompt_format = str(cfg.get("prompt_format") or "legacy")
        self.variants_per_task = max(1, int(cfg.get("variants_per_task") or 1))
        self.enable_color_shift = bool(cfg.get("enable_color_shift", True))
        self.augmentation_use_case = str(cfg.get("augmentation_use_case") or "ttt")
        self.task_pool_size = max(0, int(cfg.get("task_pool_size") or 64))
        self.task_pool: list[dict[str, Any]] = []
        self.train_pairs_as_tests = bool(
            _coerce_bool(cfg.get("train_pairs_as_tests"), default=False)
            or _coerce_bool(cfg.get("pair_holdout"), default=False)
        )
        self.support_pair_mode = cfg.get("support_pair_mode", "original")
        self.support_pack_policy = cfg.get("support_pack_policy", "none")
        self.max_support_pairs = cfg.get("max_support_pairs")
        self.holdouts_per_row = cfg.get("holdouts_per_row", 1)
        self.holdout_strategy = cfg.get("holdout_strategy", "last")
        self.support_reorders_per_holdout = cfg.get("support_reorders_per_holdout", 1)
        self.rng = rng

    def task_to_records(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        variants = self._generate_variants(task)
        records: list[dict[str, Any]] = []
        for variant in variants:
            records.extend(self._variant_to_records(task, variant))
        if not records and self.apply_augs:
            records.extend(self._variant_to_records(task, task))
        self._update_task_pool(task)
        return records

    def _variant_to_records(self, task: dict[str, Any], variant: dict[str, Any]) -> list[dict[str, Any]]:
        if self.train_pairs_as_tests:
            return self._variant_to_pair_holdout_records(task, variant)

        train_examples = [ex for ex in variant.get("train", []) if _valid_example(ex)]
        if not train_examples:
            return []
        records: list[dict[str, Any]] = []
        for idx, test_example in enumerate(variant.get("test", [])):
            if not _valid_example(test_example):
                continue
            prompt_task = {"train": train_examples, "test": [{"input": test_example["input"]}]}
            prompt_base = makeprompt(prompt_task, style=self.prompt_format).rstrip()
            prompt = (
                prompt_base
                if prompt_style_uses_compact_suffix(self.prompt_format)
                else f"{prompt_base} "
            )
            target_grid = test_example.get("output")
            if not is_grid(target_grid):
                continue
            prompt_style = self.prompt_format.strip().lower()
            if prompt_style == "nvarc_chat":
                target = f"{grid_to_nvarc_string(target_grid)}<|im_end|>"
            elif prompt_style == "digits_holdout":
                target = grid_to_nvarc_string(target_grid)
            else:
                target = " " + output_prefix(target_grid) + grid_to_string(target_grid) + "."
            record = {
                "prompt": prompt,
                "correct_answer": target,
                "input_grid": test_example["input"],
                "output_grid": target_grid,
                "ttt_group_key": self._group_key(task, variant),
                "metadata": {
                    "source": "arc_json",
                    "variant_index": idx,
                    "apply_augs": self.apply_augs,
                    "ttt_group_key": self._group_key(task, variant),
                },
            }
            if task.get("task_id"):
                record["metadata"]["task_id"] = task["task_id"]
            records.append(record)
        return records

    def _group_key(self, task: dict[str, Any], variant: dict[str, Any]) -> str:
        task_id = task.get("task_id") or variant.get("task_id")
        if task_id:
            return f"arc_json:{task_id}"
        pairs = []
        for section in ("train", "test"):
            for ex in variant.get(section, []) or []:
                if _valid_example(ex):
                    pairs.append((ex.get("input"), ex.get("output")))
        try:
            text = json.dumps(pairs, sort_keys=True, default=str)
        except Exception:
            text = repr(pairs)
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        return f"arc_json:{digest}"

    def _variant_to_pair_holdout_records(self, task: dict[str, Any], variant: dict[str, Any]) -> list[dict[str, Any]]:
        from .t5gemma_numeric_encoding import grid_to_digits_string, pairs_to_holdout_records

        pairs: list[tuple[str, str]] = []
        for section in ("train", "test"):
            for ex in variant.get(section, []) or []:
                if not _valid_example(ex):
                    continue
                pairs.append((grid_to_digits_string(ex["input"]), grid_to_digits_string(ex["output"])))
        if len(pairs) < 2:
            return []
        group_key = self._group_key(task, variant)
        records = pairs_to_holdout_records(
            pairs,
            support_pair_mode=self.support_pair_mode,
            support_pack_policy=self.support_pack_policy,
            max_support_pairs=self.max_support_pairs,
            holdouts_per_row=self.holdouts_per_row,
            holdout_strategy=self.holdout_strategy,
            support_reorders_per_holdout=self.support_reorders_per_holdout,
            group_key=group_key,
        )
        for idx, record in enumerate(records):
            metadata = dict(record.get("metadata") or {})
            metadata.update(
                {
                    "source": "arc_json",
                    "variant_index": idx,
                    "apply_augs": self.apply_augs,
                    "train_pairs_as_tests": True,
                    "ttt_group_key": group_key,
                }
            )
            record["metadata"] = metadata
            record["ttt_group_key"] = group_key
        return records

    def _generate_variants(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        if not self.apply_augs:
            return [task]
        variants: list[dict[str, Any]] = []
        if self.use_augmentation_framework:
            variants = self._augment_with_framework(task)
        if not variants:
            variants = self._generate_simple_variants(task)
        return variants or [task]

    def _augment_with_framework(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            augmented_tasks, _, _ = get_n_augs_flexible(
                task,
                max(1, self.variants_per_task),
                self.augmentation_use_case,
                task_pool=self.task_pool if self.task_pool else None,
            )
        except Exception:
            return []
        if not augmented_tasks:
            return []
        return list(augmented_tasks[: self.variants_per_task])

    def _generate_simple_variants(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        variants: list[dict[str, Any]] = []
        for _ in range(self.variants_per_task):
            geom_name = self.rng.choice(SUPPORTED_GEOMS)
            geom_fn = GEOM_FUNCTIONS.get(geom_name)
            if geom_fn is None:
                continue
            color_map = None
            if self.enable_color_shift:
                symbols = get_symbols(task)
                cmap = get_colormaps(len(symbols), 1)[0]
                color_map = {idx: cmap[idx] for idx in range(len(cmap))}
            variants.append(_apply_transform(task, geom_fn, color_map))
        return variants

    def _update_task_pool(self, task: dict[str, Any]) -> None:
        if self.task_pool_size <= 0:
            return
        self.task_pool.append(copy.deepcopy(task))
        if len(self.task_pool) > self.task_pool_size:
            self.task_pool = self.task_pool[-self.task_pool_size:]


def _apply_transform(task: dict[str, Any], geom_fn, color_map: dict[int, int] | None) -> dict[str, Any]:
    transformed = {"train": [], "test": []}

    def _transform_grid(grid: list[list[int]]) -> list[list[int]]:
        out = grid
        if color_map:
            out = [[color_map.get(v, v) for v in row] for row in out]
        return geom_fn(out)

    for ex in task.get("train", []):
        if not _valid_example(ex):
            continue
        transformed["train"].append(
            {
                "input": _transform_grid(ex["input"]),
                "output": _transform_grid(ex["output"]),
            }
        )
    for ex in task.get("test", []):
        if not _valid_example(ex):
            continue
        transformed["test"].append(
            {
                "input": _transform_grid(ex["input"]),
                "output": _transform_grid(ex["output"]),
            }
        )
    for key in ("metadata", "task_id"):
        if key in task:
            transformed[key] = copy.deepcopy(task[key])
    return transformed


def _valid_example(ex: Any) -> bool:
    if not isinstance(ex, dict):
        return False
    inp = ex.get("input")
    out = ex.get("output")
    return is_grid(inp) and is_grid(out)


def _coerce_percentage(value: Any, *, default: float) -> float:
    if value in (None, ""):
        return default
    try:
        val = float(value)
    except Exception:
        return default
    if val > 1.0:
        val = val / 100.0
    if val < 0:
        val = 0.0
    if val > 1:
        val = 1.0
    return val


def _coerce_int(value: Any, allow_zero: bool = False) -> int | None:
    if value in (None, ""):
        return None
    try:
        val = int(value)
    except Exception:
        return None
    if val < 0 or (val == 0 and not allow_zero):
        return None
    return val


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default
