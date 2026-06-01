from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
import random
import time
from typing import Any


try:
    import torch
except Exception:  # pragma: no cover - torch is optional for import-time tests
    torch = None  # type: ignore[assignment]

try:
    from .grid_utils import grid_to_string, is_grid, makeprompt, output_prefix, output_to_grid
    from .transformations import GEOM_FUNCTIONS
except Exception:  # pragma: no cover - script fallback
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import grid_to_string, is_grid, makeprompt, output_prefix, output_to_grid  # type: ignore
    from transformations import GEOM_FUNCTIONS  # type: ignore


START_EXAMPLE = "<|start_example|>"
END_EXAMPLE = "<|end_example|>"
START_INPUT = "<|start_input|>"
END_INPUT = "<|end_input|>"
START_OUTPUT = "<|start_output|>"
END_OUTPUT = "<|end_output|>"
START_ROW = "<|start_row|>"
END_ROW = "<|end_row|>"
TRAVERSAL_TOKENS = {
    "row_by_row": "<|row_by_row|>",
    "snake": "<|snake|>",
}
SPECIAL_STOP_TOKENS = {END_OUTPUT, END_EXAMPLE, "</s>", "<pad>"}
TOKENIZER_EMPTY_TARGET_SUFFIX = "</s>"
SERIALIZATION_GIOTTO_TOKENS = "giotto_tokens"
SERIALIZATION_LEGACY = "legacy"
COLOR_TOKENS = {idx: f"<|color_{idx}|>" for idx in range(10)}
TOKEN_TO_COLOR = {token: idx for idx, token in COLOR_TOKENS.items()}

_TRANSFORM_SPECS: tuple[tuple[str, str], ...] = (
    ("identity", "identity"),
    ("rot90", "rot270"),
    ("rot180", "rot180"),
    ("rot270", "rot90"),
    ("hmirror", "hmirror"),
    ("vmirror", "vmirror"),
    ("dmirror", "dmirror"),
    ("cmirror", "cmirror"),
)


def is_giotto_enabled(model_settings: dict[str, Any] | None) -> bool:
    if not isinstance(model_settings, dict):
        return False
    inf = model_settings.get("inference") or {}
    giotto_cfg = (inf.get("giotto") or inf.get("giotti")) if isinstance(inf, dict) else None
    return isinstance(giotto_cfg, dict) and bool(giotto_cfg.get("enabled"))


@dataclass(frozen=True)
class GiottoSettings:
    enabled: bool = False
    return_top_k: int = 2
    max_input_length: int = 4096
    max_target_length: int = 1024
    max_generation_length: int = 1024
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS
    force_single_worker: bool = True
    disable_task_sharding: bool = True
    worker_processes: int = 0
    group_all_tasks: bool = False
    generation_num_views: int = 18
    generation_beam_size: int = 10
    generation_traversal: str = "row_by_row"
    ttt_train_epochs: int = 1
    scoring_traversals: tuple[str, ...] = ("row_by_row",)
    ttt_use_all_d4: bool = True
    ttt_color_permutations: int = 1
    ttt_demo_reorders: int = 1
    ttt_traversals: tuple[str, ...] = ("row_by_row",)
    ttt_max_items: int = 0
    ttt_max_support_pairs: int = 0
    skip_task_ttt: bool = False
    inference_max_support_pairs: int = 0
    filtering_enabled: bool = True
    filtering_fallback_enabled: bool = True
    scoring_enabled: bool = True
    scoring_use_d4: bool = True
    scoring_candidate_limit: int = 0
    candidate_pool_top_k: int = 0
    diagnostics_enabled: bool | None = None
    diagnostics_dir: str = ""
    diagnostics_include_raw: bool = True
    diagnostics_raw_limit: int = 0
    diagnostics_ranked_limit: int = 0
    oom_retries: int = 2

    @classmethod
    def from_model_settings(cls, model_settings: dict[str, Any] | None) -> "GiottoSettings":
        model_settings = model_settings or {}
        general = model_settings.get("general") if isinstance(model_settings, dict) else {}
        training = model_settings.get("training") if isinstance(model_settings, dict) else {}
        inference = model_settings.get("inference") if isinstance(model_settings, dict) else {}
        if not isinstance(general, dict):
            general = {}
        if not isinstance(training, dict):
            training = {}
        if not isinstance(inference, dict):
            inference = {}
        raw = inference.get("giotto") or inference.get("giotti") or {}
        if not isinstance(raw, dict):
            raw = {}
        generation = raw.get("generation") if isinstance(raw.get("generation"), dict) else {}
        scoring = raw.get("scoring") if isinstance(raw.get("scoring"), dict) else {}
        ttt = raw.get("ttt") if isinstance(raw.get("ttt"), dict) else {}
        diagnostics = raw.get("diagnostics") if isinstance(raw.get("diagnostics"), dict) else {}
        diagnostics_enabled: bool | None
        if "enabled" in diagnostics:
            diagnostics_enabled = bool(diagnostics.get("enabled"))
        elif "diagnostics_enabled" in raw:
            diagnostics_enabled = bool(raw.get("diagnostics_enabled"))
        else:
            diagnostics_enabled = None
        return cls(
            enabled=bool(raw.get("enabled")),
            return_top_k=max(1, int(raw.get("return_top_k", 2) or 2)),
            max_input_length=int(general.get("max_input_length", 4096) or 4096),
            max_target_length=int(general.get("max_target_length", 1024) or 1024),
            max_generation_length=int(
                inference.get("max_generation_length", general.get("max_generation_length", 1024)) or 1024
            ),
            serialization_format=_normalize_serialization_format(
                raw.get("serialization_format", raw.get("format", SERIALIZATION_GIOTTO_TOKENS))
            ),
            force_single_worker=bool(raw.get("force_single_worker", True)),
            disable_task_sharding=bool(raw.get("disable_task_sharding", True)),
            worker_processes=max(
                0,
                int(
                    raw.get(
                        "worker_processes",
                        raw.get("num_processes", raw.get("num_workers", 0)),
                    )
                    or 0
                ),
            ),
            group_all_tasks=bool(raw.get("group_all_tasks", raw.get("global_group_ttt", False))),
            generation_num_views=max(1, int(generation.get("num_views", 18) or 18)),
            generation_beam_size=max(1, int(generation.get("beam_size", inference.get("num_beams", 10)) or 10)),
            generation_traversal=_normalize_traversal(generation.get("traversal", "row_by_row")),
            ttt_train_epochs=max(1, int(raw.get("ttt_train_epochs", training.get("num_train_epochs", 1)) or 1)),
            scoring_traversals=_normalize_traversals(scoring.get("traversals", ("row_by_row",))),
            ttt_use_all_d4=bool(ttt.get("use_all_d4", True)),
            ttt_color_permutations=max(1, int(ttt.get("color_permutations", 1) or 1)),
            ttt_demo_reorders=max(1, int(ttt.get("demo_reorders", 1) or 1)),
            ttt_traversals=_normalize_traversals(ttt.get("traversals", ("row_by_row",))),
            ttt_max_items=max(0, int(ttt.get("max_items", raw.get("ttt_max_items", 0)) or 0)),
            ttt_max_support_pairs=max(0, int(ttt.get("max_support_pairs", raw.get("ttt_max_support_pairs", 0)) or 0)),
            skip_task_ttt=bool(ttt.get("skip_task_ttt", raw.get("skip_task_ttt", raw.get("decode_only", False)))),
            inference_max_support_pairs=max(
                0,
                int(
                    generation.get(
                        "max_support_pairs",
                        raw.get("inference_max_support_pairs", raw.get("max_support_pairs", 0)),
                    )
                    or 0
                ),
            ),
            filtering_enabled=bool(raw.get("filtering_enabled", True)),
            filtering_fallback_enabled=bool(raw.get("filtering_fallback_enabled", True)),
            scoring_enabled=bool(raw.get("scoring_enabled", True)),
            scoring_use_d4=bool(scoring.get("use_d4", True)),
            scoring_candidate_limit=max(0, int(scoring.get("candidate_limit", 0) or 0)),
            candidate_pool_top_k=max(
                0,
                int(
                    raw.get(
                        "candidate_pool_top_k",
                        scoring.get("candidate_pool_top_k", scoring.get("emit_candidates", 0)),
                    )
                    or 0
                ),
            ),
            diagnostics_enabled=diagnostics_enabled,
            diagnostics_dir=str(diagnostics.get("dir", raw.get("diagnostics_dir", "")) or ""),
            diagnostics_include_raw=bool(diagnostics.get("include_raw", True)),
            diagnostics_raw_limit=max(0, int(diagnostics.get("raw_limit", diagnostics.get("raw_candidate_limit", 0)) or 0)),
            diagnostics_ranked_limit=max(
                0,
                int(diagnostics.get("ranked_limit", diagnostics.get("ranked_candidate_limit", 0)) or 0),
            ),
            oom_retries=max(0, int(raw.get("oom_retries", 2) or 0)),
        )


def _normalize_traversal(value: Any) -> str:
    candidate = str(value or "row_by_row").strip().lower()
    if candidate in {"snake", "snk"}:
        return "snake"
    return "row_by_row"


def _normalize_serialization_format(value: Any) -> str:
    candidate = str(value or SERIALIZATION_GIOTTO_TOKENS).strip().lower().replace("-", "_")
    if candidate in {"legacy", "codet5", "codet5_legacy", "nvarc_legacy"}:
        return SERIALIZATION_LEGACY
    return SERIALIZATION_GIOTTO_TOKENS


def _normalize_traversals(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value if str(part).strip()]
    else:
        items = [str(value).strip()] if value not in (None, "") else []
    normalized = [_normalize_traversal(item) for item in items] or ["row_by_row"]
    deduped: list[str] = []
    for item in normalized:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _tokenizer_missing_giotto_tokens(tokenizer) -> list[str]:
    required = [START_OUTPUT, END_OUTPUT, START_ROW, END_ROW, *COLOR_TOKENS.values()]
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return required
    return [token for token in required if token not in vocab]


def validate_giotto_tokenizer_compatibility(tokenizer, serialization_format: str) -> None:
    if _normalize_serialization_format(serialization_format) != SERIALIZATION_GIOTTO_TOKENS:
        return
    missing = _tokenizer_missing_giotto_tokens(tokenizer)
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(
            "Giotto token serialization requires a tokenizer with ARC special tokens; "
            f"missing {len(missing)} token(s): {preview}{suffix}. "
            "Use serialization_format='legacy' for CodeT5/base LongT5 tokenizers or load the Giotto tokenizer."
        )


def _deep_copy_grid(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in grid]


def _deep_copy_task(task: dict[str, Any]) -> dict[str, Any]:
    result = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example:
                copied["input"] = _deep_copy_grid(example["input"]) if is_grid(example["input"]) else example["input"]
            if "output" in example:
                copied["output"] = _deep_copy_grid(example["output"]) if is_grid(example["output"]) else example["output"]
            result[split].append(copied)
    return result


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _seed_from_text(text: str) -> int:
    acc = 0
    for idx, char in enumerate(text):
        acc = (acc + (idx + 1) * ord(char)) % (2**32)
    return acc


def serialize_grid_tokens(grid: list[list[int]], traversal: str = "row_by_row") -> list[str]:
    if not is_grid(grid):
        return []
    traversal = _normalize_traversal(traversal)
    tokens: list[str] = []
    for row_idx, row in enumerate(grid):
        cells = list(row)
        if traversal == "snake" and row_idx % 2 == 1:
            cells = list(reversed(cells))
        tokens.append(START_ROW)
        tokens.extend(COLOR_TOKENS[int(cell)] for cell in cells)
        tokens.append(END_ROW)
    return tokens


def serialize_task_prompt(task: dict[str, Any], traversal: str = "row_by_row") -> str:
    traversal = _normalize_traversal(traversal)
    tokens: list[str] = [TRAVERSAL_TOKENS[traversal]]
    for example in task.get("train", []) or []:
        if not (is_grid(example.get("input")) and is_grid(example.get("output"))):
            continue
        tokens.extend(
            [
                START_EXAMPLE,
                START_INPUT,
                *serialize_grid_tokens(example["input"], traversal),
                END_INPUT,
                START_OUTPUT,
                *serialize_grid_tokens(example["output"], traversal),
                END_OUTPUT,
                END_EXAMPLE,
            ]
        )
    test_examples = task.get("test", []) or []
    if test_examples and is_grid(test_examples[0].get("input")):
        tokens.extend(
            [
                START_EXAMPLE,
                START_INPUT,
                *serialize_grid_tokens(test_examples[0]["input"], traversal),
                END_INPUT,
            ]
        )
    return "".join(tokens)


def serialize_output_target(grid: list[list[int]], traversal: str = "row_by_row") -> str:
    traversal = _normalize_traversal(traversal)
    return "".join([START_OUTPUT, *serialize_grid_tokens(grid, traversal), END_OUTPUT, END_EXAMPLE])


def format_task_prompt(
    task: dict[str, Any],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_LEGACY:
        prompt = makeprompt(task, style="legacy").rstrip()
        return f"{prompt} " if prompt else prompt
    return serialize_task_prompt(task, traversal)


def format_output_target(
    grid: list[list[int]],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_LEGACY:
        return f" {output_prefix(grid)}{grid_to_string(grid)}."
    return serialize_output_target(grid, traversal)


def format_ttt_prompt(
    task: dict[str, Any],
    traversal: str,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    prompt = format_task_prompt(task, traversal, serialization_format)
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_GIOTTO_TOKENS:
        return append_empty_target_suffix(prompt)
    return prompt


def append_empty_target_suffix(prompt_text: str) -> str:
    """Mirror Giotto TaskProcessor tokenizing encoder input as (prompt, '')."""
    if not prompt_text:
        return prompt_text
    return prompt_text if prompt_text.endswith(TOKENIZER_EMPTY_TARGET_SUFFIX) else prompt_text + TOKENIZER_EMPTY_TARGET_SUFFIX


def parse_output_token_ids(tokenizer, token_ids: list[int], traversal: str = "row_by_row") -> list[list[int]] | None:
    traversal = _normalize_traversal(traversal)
    if not token_ids:
        return None
    try:
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
    except Exception:
        return None
    rows: list[list[int]] = []
    current_row: list[int] = []
    started = False
    for token in tokens:
        if token in {"<pad>", "</s>"}:
            continue
        if token in TRAVERSAL_TOKENS.values():
            continue
        if token == START_OUTPUT:
            started = True
            current_row = []
            continue
        if token == START_ROW:
            started = True
            current_row = []
            continue
        if not started:
            continue
        if token == END_ROW:
            if not current_row:
                return None
            if traversal == "snake" and len(rows) % 2 == 1:
                current_row = list(reversed(current_row))
            rows.append(current_row)
            current_row = []
            continue
        if token in SPECIAL_STOP_TOKENS:
            break
        color = TOKEN_TO_COLOR.get(token)
        if color is None:
            continue
        current_row.append(color)
    if current_row:
        if traversal == "snake" and len(rows) % 2 == 1:
            current_row = list(reversed(current_row))
        rows.append(current_row)
    return rows if is_grid(rows) else None


def parse_candidate_token_ids(
    tokenizer,
    token_ids: list[int],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> list[list[int]] | None:
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_GIOTTO_TOKENS:
        return parse_output_token_ids(tokenizer, token_ids, traversal)
    try:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
    except Exception:
        try:
            text = tokenizer.batch_decode([token_ids], skip_special_tokens=True)[0]
        except Exception:
            return None
    return output_to_grid(text)


def _apply_transform(grid: list[list[int]], geom_name: str) -> list[list[int]]:
    fn = GEOM_FUNCTIONS.get(geom_name)
    if fn is None:
        return _deep_copy_grid(grid)
    return fn(_deep_copy_grid(grid))


def _apply_task_transform(task: dict[str, Any], geom_name: str) -> dict[str, Any]:
    transformed = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example and is_grid(example["input"]):
                copied["input"] = _apply_transform(example["input"], geom_name)
            if "output" in example and is_grid(example["output"]):
                copied["output"] = _apply_transform(example["output"], geom_name)
            transformed[split].append(copied)
    return transformed


def _make_color_map(rng: random.Random) -> dict[int, int]:
    values = list(range(10))
    rng.shuffle(values)
    return {src: dst for src, dst in enumerate(values)}


def _invert_color_map(color_map: dict[int, int]) -> dict[int, int]:
    return {dst: src for src, dst in color_map.items()}


def _apply_color_map_to_grid(grid: list[list[int]], color_map: dict[int, int]) -> list[list[int]]:
    return [[color_map.get(int(cell), int(cell)) for cell in row] for row in grid]


def _apply_color_map_to_task(task: dict[str, Any], color_map: dict[int, int]) -> dict[str, Any]:
    transformed = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example and is_grid(example["input"]):
                copied["input"] = _apply_color_map_to_grid(example["input"], color_map)
            if "output" in example and is_grid(example["output"]):
                copied["output"] = _apply_color_map_to_grid(example["output"], color_map)
            transformed[split].append(copied)
    return transformed


def _reorder_train_examples(task: dict[str, Any], permutation: list[int]) -> dict[str, Any]:
    reordered = _deep_copy_task(task)
    train_examples = reordered.get("train", [])
    reordered["train"] = [train_examples[idx] for idx in permutation if 0 <= idx < len(train_examples)]
    return reordered


def _limit_support_examples(examples: list[Any], max_support_pairs: int) -> list[Any]:
    limit = max(0, int(max_support_pairs or 0))
    if limit <= 0 or len(examples) <= limit:
        return list(examples)
    return list(examples[:limit])


def _limit_task_support(task: dict[str, Any], max_support_pairs: int) -> dict[str, Any]:
    if max_support_pairs <= 0:
        return _deep_copy_task(task)
    limited = _deep_copy_task(task)
    limited["train"] = _limit_support_examples(limited.get("train", []) or [], max_support_pairs)
    return limited


def _sample_reorders(num_examples: int, count: int, rng: random.Random) -> list[list[int]]:
    base = list(range(num_examples))
    if num_examples <= 1:
        return [base]
    seen: set[tuple[int, ...]] = set()
    orders: list[list[int]] = []
    max_attempts = max(16, count * 8)
    attempts = 0
    while len(orders) < max(1, count) and attempts < max_attempts:
        attempts += 1
        candidate = base[:]
        rng.shuffle(candidate)
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        orders.append(candidate)
    if not orders:
        orders.append(base)
    return orders


def _sample_support_orders(
    num_examples: int,
    max_support_pairs: int,
    count: int,
    rng: random.Random,
) -> list[list[int]]:
    limit = max(0, int(max_support_pairs or 0))
    if limit <= 0 or limit >= num_examples:
        return _sample_reorders(num_examples, count, rng)
    if num_examples <= 0:
        return [[]]

    base = list(range(num_examples))
    target_count = max(1, int(count or 1))
    seen: set[tuple[int, ...]] = set()
    orders: list[list[int]] = []

    max_attempts = max(32, target_count * 16)
    attempts = 0
    while len(orders) < target_count and attempts < max_attempts:
        attempts += 1
        candidate = rng.sample(base, limit)
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        orders.append(candidate)

    # Deterministic fill keeps small support caps from collapsing to one prompt.
    start = 0
    while len(orders) < target_count and start < num_examples:
        candidate = [base[(start + offset) % num_examples] for offset in range(limit)]
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            orders.append(candidate)
        start += 1

    if not orders:
        orders.append(base[:limit])
    return orders


def build_giotto_inference_payload(task: dict[str, Any], settings: GiottoSettings, *, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    transforms = list(_TRANSFORM_SPECS)
    rng.shuffle(transforms)
    support_orders = _sample_support_orders(
        len(task.get("train", []) or []),
        settings.inference_max_support_pairs,
        settings.generation_num_views,
        rng,
    )
    for idx in range(settings.generation_num_views):
        geom_name, inverse_geom = transforms[idx % len(transforms)]
        color_map = _make_color_map(rng)
        inverse_color_map = _invert_color_map(color_map)
        permutation = support_orders[idx % len(support_orders)]
        transformed = _apply_task_transform(task, geom_name)
        transformed = _apply_color_map_to_task(transformed, color_map)
        transformed = _reorder_train_examples(transformed, permutation)
        tasks.append(transformed)
        views.append(
            {
                "transform_name": geom_name,
                "inverse_transform_name": inverse_geom,
                "color_inverse": inverse_color_map,
                "traversal": settings.generation_traversal,
                "demo_permutation": permutation,
            }
        )
    return {
        "original_task": _reorder_train_examples(_deep_copy_task(task), support_orders[0]),
        "scoring_task": _deep_copy_task(task),
        "tasks": tasks,
        "decs": [{} for _ in tasks],
        "views": views,
    }


def build_giotto_ttt_items(
    task: dict[str, Any],
    settings: GiottoSettings,
    *,
    task_key: str = "",
    seed: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed or _seed_from_text(task_key or "giotto"))
    train_examples = task.get("train", []) or []
    if len(train_examples) < 2:
        return []
    transforms = list(_TRANSFORM_SPECS) if settings.ttt_use_all_d4 else [("identity", "identity")]
    color_maps = [_make_color_map(rng) for _ in range(settings.ttt_color_permutations)]
    items: list[dict[str, Any]] = []
    for held_out_idx, held_out in enumerate(train_examples):
        if not (is_grid(held_out.get("input")) and is_grid(held_out.get("output"))):
            continue
        context_pairs = [ex for idx, ex in enumerate(train_examples) if idx != held_out_idx]
        support_orders = _sample_support_orders(
            len(context_pairs),
            settings.ttt_max_support_pairs,
            settings.ttt_demo_reorders,
            rng,
        )
        base_task = {"train": context_pairs, "test": [{"input": held_out["input"]}]}
        for geom_name, _inverse_name in transforms:
            transformed = _apply_task_transform(base_task, geom_name)
            target_grid = _apply_transform(held_out["output"], geom_name)
            for color_map in color_maps:
                transformed_color = _apply_color_map_to_task(transformed, color_map)
                target_color = _apply_color_map_to_grid(target_grid, color_map)
                for permutation in support_orders:
                    reordered = _reorder_train_examples(transformed_color, permutation)
                    for traversal in settings.ttt_traversals:
                        items.append(
                            {
                                "task_key": task_key,
                                "augmentation": f"{geom_name}:{traversal}",
                                "prompt": format_ttt_prompt(reordered, traversal, settings.serialization_format),
                                "target": format_output_target(target_color, traversal, settings.serialization_format),
                            }
                        )
    return items


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _grid_colors(grid: list[list[int]]) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _allowed_colors(task: dict[str, Any]) -> set[int]:
    colors: set[int] = set()
    for example in task.get("train", []) or []:
        if is_grid(example.get("input")):
            colors.update(_grid_colors(example["input"]))
        if is_grid(example.get("output")):
            colors.update(_grid_colors(example["output"]))
    for example in task.get("test", []) or []:
        if is_grid(example.get("input")):
            colors.update(_grid_colors(example["input"]))
    return colors


def _fixed_output_shape(task: dict[str, Any]) -> tuple[int, int] | None:
    shapes = {_grid_shape(example["output"]) for example in task.get("train", []) or [] if is_grid(example.get("output"))}
    return next(iter(shapes)) if len(shapes) == 1 else None


def _fixed_shape_ratio(task: dict[str, Any]) -> tuple[Fraction, Fraction] | None:
    ratios: set[tuple[Fraction, Fraction]] = set()
    for example in task.get("train", []) or []:
        if not (is_grid(example.get("input")) and is_grid(example.get("output"))):
            continue
        in_h, in_w = _grid_shape(example["input"])
        out_h, out_w = _grid_shape(example["output"])
        if in_h <= 0 or in_w <= 0:
            return None
        ratios.add((Fraction(out_h, in_h), Fraction(out_w, in_w)))
    return next(iter(ratios)) if len(ratios) == 1 else None


def _contains_subgrid(container: list[list[int]], target: list[list[int]]) -> bool:
    if not (is_grid(container) and is_grid(target)):
        return False
    ch, cw = _grid_shape(container)
    th, tw = _grid_shape(target)
    if th > ch or tw > cw:
        return False
    for row in range(ch - th + 1):
        for col in range(cw - tw + 1):
            match = True
            for rr in range(th):
                if container[row + rr][col : col + tw] != target[rr]:
                    match = False
                    break
            if match:
                return True
    return False


def _contains_up_to_d4(container: list[list[int]], target: list[list[int]]) -> bool:
    for geom_name, _inverse_name in _TRANSFORM_SPECS:
        transformed_target = _apply_transform(target, geom_name)
        if _contains_subgrid(container, transformed_target):
            return True
    for geom_name, _inverse_name in _TRANSFORM_SPECS:
        transformed_container = _apply_transform(container, geom_name)
        if _contains_subgrid(transformed_container, target):
            return True
    return False


def passes_color_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    return _grid_colors(candidate).issubset(_allowed_colors(task))


def passes_size_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    target_shape = _fixed_output_shape(task)
    if target_shape and _grid_shape(candidate) != target_shape:
        return False
    ratio = _fixed_shape_ratio(task)
    if ratio is None:
        return True
    test_examples = task.get("test", []) or []
    if not test_examples or not is_grid(test_examples[0].get("input")):
        return True
    test_h, test_w = _grid_shape(test_examples[0]["input"])
    expected_h = ratio[0] * test_h
    expected_w = ratio[1] * test_w
    if expected_h.denominator != 1 or expected_w.denominator != 1:
        return True
    return _grid_shape(candidate) == (int(expected_h), int(expected_w))


def passes_inclusion_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    train_examples = task.get("train", []) or []
    if not train_examples:
        return True
    output_in_input = all(
        is_grid(example.get("input"))
        and is_grid(example.get("output"))
        and _contains_up_to_d4(example["input"], example["output"])
        for example in train_examples
    )
    input_in_output = all(
        is_grid(example.get("input"))
        and is_grid(example.get("output"))
        and _contains_up_to_d4(example["output"], example["input"])
        for example in train_examples
    )
    test_examples = task.get("test", []) or []
    if not test_examples or not is_grid(test_examples[0].get("input")):
        return True
    test_input = test_examples[0]["input"]
    if output_in_input and not _contains_up_to_d4(test_input, candidate):
        return False
    return not (input_in_output and not _contains_up_to_d4(candidate, test_input))


def filter_candidates(task: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        if not passes_color_filter(task, grid):
            continue
        if not passes_size_filter(task, grid):
            continue
        if not passes_inclusion_filter(task, grid):
            continue
        filtered.append(candidate)
    return filtered


def deduplicate_candidates(raw_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[tuple[int, ...], ...], dict[str, Any]] = {}
    for candidate in raw_candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = {
                "grid": _deep_copy_grid(grid),
                "occurrence_count": int(candidate.get("occurrence_count", 1) or 1),
                "beam_logprob": float(candidate.get("beam_logprob", 0.0) or 0.0),
                "source_views": list(candidate.get("source_views") or []),
            }
            continue
        existing["occurrence_count"] += int(candidate.get("occurrence_count", 1) or 1)
        existing["beam_logprob"] = max(existing["beam_logprob"], float(candidate.get("beam_logprob", 0.0) or 0.0))
        existing["source_views"].extend(candidate.get("source_views") or [])
    return list(deduped.values())


def invert_view_on_output(grid: list[list[int]], view: dict[str, Any]) -> list[list[int]]:
    color_inverse = view.get("color_inverse") if isinstance(view, dict) else {}
    inverse_transform = view.get("inverse_transform_name") if isinstance(view, dict) else "identity"
    transformed = _apply_color_map_to_grid(grid, color_inverse if isinstance(color_inverse, dict) else {})
    return _apply_transform(transformed, str(inverse_transform or "identity"))


def _encode_text(
    tokenizer,
    text: str,
    max_length: int,
    device,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> dict[str, Any]:
    payload: Any
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_LEGACY:
        payload = text
    else:
        payload = [(text, "")]
    encoded = tokenizer(payload, return_tensors="pt", truncation=True, max_length=max_length)
    encoded.pop("token_type_ids", None)
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def _encode_texts(
    tokenizer,
    texts: list[str],
    max_length: int,
    device,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> dict[str, Any]:
    payload: Any
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_LEGACY:
        payload = texts
    else:
        payload = [(text, "") for text in texts]
    encoded = tokenizer(
        payload,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    encoded.pop("token_type_ids", None)
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def _giotto_eos_token_ids(tokenizer) -> list[int] | None:
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        ids.append(int(eos))
    try:
        vocab = tokenizer.get_vocab()
        end_output_id = vocab.get(END_OUTPUT)
        if end_output_id is not None:
            ids.append(int(end_output_id))
    except Exception:
        pass
    deduped: list[int] = []
    for token_id in ids:
        if token_id not in deduped:
            deduped.append(token_id)
    return deduped or None


def teacher_forced_loglikelihood(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    device,
    *,
    max_input_length: int,
    max_target_length: int,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> float:
    if torch is None:
        return 0.0
    model_inputs = _encode_text(tokenizer, prompt_text, max_input_length, device, serialization_format)
    label_inputs = tokenizer(target_text, return_tensors="pt", truncation=True, max_length=max_target_length)
    labels = label_inputs["input_ids"].to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    labels = labels.clone()
    labels[labels == pad_id] = -100
    with torch.inference_mode():
        outputs = model(**model_inputs, labels=labels)
        logits = outputs.logits
        safe_labels = labels.clone()
        safe_labels[safe_labels < 0] = 0
        log_probs = torch.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        return float((gathered * mask).sum().item())


def score_candidates(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
    model,
    tokenizer,
    device,
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    scored: list[dict[str, Any]] = []
    transform_specs = list(_TRANSFORM_SPECS) if settings.scoring_use_d4 else [("identity", "identity")]
    ordered_candidates = sorted(
        candidates,
        key=lambda item: (
            int(item.get("occurrence_count", 0)),
            float(item.get("beam_logprob", 0.0)),
        ),
        reverse=True,
    )
    candidate_limit = max(0, int(settings.scoring_candidate_limit or 0))
    if candidate_limit > 0:
        candidate_limit = max(candidate_limit, int(settings.return_top_k or 1))
        candidates_to_score = ordered_candidates[:candidate_limit]
    else:
        candidates_to_score = ordered_candidates
    for candidate in candidates_to_score:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        total_score = 0.0
        for geom_name, _inverse_name in transform_specs:
            task_view = _apply_task_transform(task, geom_name)
            grid_view = _apply_transform(grid, geom_name)
            for traversal in settings.scoring_traversals:
                prompt_text = format_task_prompt(task_view, traversal, settings.serialization_format)
                target_text = format_output_target(grid_view, traversal, settings.serialization_format)
                total_score += teacher_forced_loglikelihood(
                    model,
                    tokenizer,
                    prompt_text,
                    target_text,
                    device,
                    max_input_length=settings.max_input_length,
                    max_target_length=settings.max_target_length,
                    serialization_format=settings.serialization_format,
                )
        enriched = dict(candidate)
        enriched["score"] = total_score
        scored.append(enriched)
    if candidate_limit > 0 and len(ordered_candidates) > len(candidates_to_score):
        for candidate in ordered_candidates[len(candidates_to_score) :]:
            enriched = dict(candidate)
            enriched["score"] = float("-inf")
            enriched["unscored"] = True
            scored.append(enriched)
    scored.sort(
        key=lambda item: (
            int(item.get("occurrence_count", 0)),
            float(item.get("score", 0.0)),
            float(item.get("beam_logprob", 0.0)),
        ),
        reverse=True,
    )
    return scored


def select_top_candidates(scored_candidates: list[dict[str, Any]], top_k: int = 2) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for candidate in scored_candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        selected.append(candidate)
        if len(selected) >= max(1, top_k):
            break
    return selected


def grid_to_legacy_output_text(grid: list[list[int]]) -> str:
    return f"{output_prefix(grid)}{grid_to_string(grid)}."


def _giotto_candidate_metadata(candidate: dict[str, Any], *, rank: int, algorithm: str) -> dict[str, Any]:
    score = candidate.get("selection_score", candidate.get("score"))
    if score is None:
        score = candidate.get("beam_logprob", 0.0)
    try:
        selection_score = float(score)
    except Exception:
        selection_score = 0.0
    return {
        "selection_rank": int(rank),
        "selection_score": selection_score,
        "selection_algorithm": algorithm,
        "effective_votes": max(1, int(candidate.get("occurrence_count", 1) or 1)),
        "giotto_occurrence_count": int(candidate.get("occurrence_count", 0) or 0),
        "giotto_beam_logprob": float(candidate.get("beam_logprob", 0.0) or 0.0),
        "giotto_scored": not bool(candidate.get("unscored", False)),
        "giotto_source_view_count": len(candidate.get("source_views") or []),
    }


def _giotto_candidate_pool_limit(settings: GiottoSettings) -> int:
    configured = int(settings.candidate_pool_top_k or 0)
    if configured <= 0:
        configured = int(settings.scoring_candidate_limit or 0)
    if configured <= 0:
        configured = int(settings.return_top_k or 2)
    return max(int(settings.return_top_k or 2), configured)


def _resolve_giotto_eval_batch_size(worker_settings: dict[str, Any]) -> int:
    for key in ("giotto_eval_batch_size", "eval_batch_size", "batch_size"):
        try:
            value = int(worker_settings.get(key) or 0)
        except Exception:
            value = 0
        if value > 0:
            return value
    return 1


def _env_bool(name: str, default: bool | None = None) -> bool | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _safe_diagnostics_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value or ""))
    return cleaned.strip("._") or "unknown"


def _latest_run_log_id() -> str | None:
    logs_dir = "run_logs"
    try:
        names = [name for name in os.listdir(logs_dir) if name.endswith(".json")]
    except Exception:
        return None
    candidates: list[tuple[float, str]] = []
    for name in names:
        path = os.path.join(logs_dir, name)
        try:
            candidates.append((os.path.getmtime(path), os.path.splitext(name)[0]))
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _resolve_giotto_diagnostics_dir(settings: GiottoSettings, worker_settings: dict[str, Any]) -> str | None:
    explicit_dir = (
        os.getenv("CODET5_GIOTTO_DIAGNOSTICS_DIR")
        or os.getenv("GIOTTO_DIAGNOSTICS_DIR")
        or str(worker_settings.get("giotto_diagnostics_dir") or "")
        or settings.diagnostics_dir
    )
    explicit_enabled = _env_bool("CODET5_GIOTTO_DIAGNOSTICS_ENABLED", None)
    if explicit_enabled is None:
        explicit_enabled = _env_bool("GIOTTO_DIAGNOSTICS_ENABLED", None)
    enabled = settings.diagnostics_enabled
    if explicit_enabled is not None:
        enabled = explicit_enabled
    if enabled is None:
        enabled = bool(explicit_dir or worker_settings.get("solutions_path"))
    if not enabled:
        return None
    if explicit_dir:
        return explicit_dir
    run_id = (
        str(worker_settings.get("giotto_run_id") or "")
        or os.getenv("ARC_RUN_ID")
        or os.getenv("RUN_ID")
        or _latest_run_log_id()
        or "live"
    )
    return os.path.join("artifacts", "giotto_diagnostics", _safe_diagnostics_name(run_id))


def _jsonable_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if math.isfinite(numeric) else None


def _limit_list(items: list[Any], limit: int) -> list[Any]:
    if limit and limit > 0:
        return items[:limit]
    return items


def _candidate_trace(candidate: dict[str, Any], *, rank: int | None = None) -> dict[str, Any]:
    trace = {
        "grid": _deep_copy_grid(candidate["grid"]) if is_grid(candidate.get("grid")) else candidate.get("grid"),
        "occurrence_count": int(candidate.get("occurrence_count", 0) or 0),
        "beam_logprob": _jsonable_float(candidate.get("beam_logprob", 0.0)),
        "score": _jsonable_float(candidate.get("score")),
        "selection_score": _jsonable_float(candidate.get("selection_score", candidate.get("score"))),
        "unscored": bool(candidate.get("unscored", False)),
        "source_view_count": len(candidate.get("source_views") or []),
        "source_views": candidate.get("source_views") or [],
    }
    if rank is not None:
        trace["rank"] = int(rank)
    return trace


def _persist_giotto_diagnostics(
    task_key: str,
    state: dict[str, Any],
    settings: GiottoSettings,
    worker_settings: dict[str, Any],
    *,
    raw_candidates: list[dict[str, Any]],
    unique_candidates: list[dict[str, Any]],
    filtered_candidates: list[dict[str, Any]],
    ranked_candidates: list[dict[str, Any]],
    selected_candidates: list[dict[str, Any]],
    candidate_pool: list[dict[str, Any]],
    pool_limit: int,
) -> str | None:
    diagnostics_dir = _resolve_giotto_diagnostics_dir(settings, worker_settings)
    if not diagnostics_dir:
        return None
    os.makedirs(diagnostics_dir, exist_ok=True)
    ranked_rank_by_grid = {
        _grid_key(candidate["grid"]): rank
        for rank, candidate in enumerate(ranked_candidates, start=1)
        if is_grid(candidate.get("grid"))
    }

    raw_limit = settings.diagnostics_raw_limit
    ranked_limit = settings.diagnostics_ranked_limit
    payload = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_key": task_key,
        "serialization_format": settings.serialization_format,
        "generation": {
            "num_views": settings.generation_num_views,
            "beam_size": settings.generation_beam_size,
            "traversal": settings.generation_traversal,
        },
        "scoring": {
            "enabled": settings.scoring_enabled,
            "use_d4": settings.scoring_use_d4,
            "traversals": list(settings.scoring_traversals),
            "candidate_limit": settings.scoring_candidate_limit,
            "rank_order": ["occurrence_count", "score", "beam_logprob"],
        },
        "counts": {
            "raw": len(raw_candidates),
            "unique": len(unique_candidates),
            "filtered": len(filtered_candidates),
            "ranked": len(ranked_candidates),
            "selected": len(selected_candidates),
            "candidate_pool": len(candidate_pool),
            "candidate_pool_limit": pool_limit,
        },
        "original_task": state.get("original_task") or {},
        "scoring_task": state.get("scoring_task") or state.get("original_task") or {},
        "prompt_preview": state.get("prompt_preview") or "",
        "selected_candidates": [
            _candidate_trace(candidate, rank=ranked_rank_by_grid.get(_grid_key(candidate["grid"])))
            for candidate in selected_candidates
            if is_grid(candidate.get("grid"))
        ],
        "candidate_pool": [
            _candidate_trace(candidate, rank=ranked_rank_by_grid.get(_grid_key(candidate["grid"])))
            for candidate in candidate_pool
            if is_grid(candidate.get("grid"))
        ],
        "ranked_candidates": [
            _candidate_trace(candidate, rank=rank)
            for rank, candidate in enumerate(_limit_list(ranked_candidates, ranked_limit), start=1)
            if is_grid(candidate.get("grid"))
        ],
    }
    if settings.diagnostics_include_raw:
        payload["raw_candidates"] = [
            _candidate_trace(candidate)
            for candidate in _limit_list(raw_candidates, raw_limit)
            if is_grid(candidate.get("grid"))
        ]
    safe_task_key = _safe_diagnostics_name(task_key)
    path = os.path.join(diagnostics_dir, f"{safe_task_key}.json")
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    os.replace(tmp_path, path)
    return path


def _is_giotto_oom_error(exc: BaseException) -> bool:
    if torch is not None:
        oom_error = getattr(torch, "OutOfMemoryError", None)
        if oom_error is not None and isinstance(exc, oom_error):
            return True
    message = str(exc).lower()
    return "out of memory" in message or "cuda oom" in message or "torch.outofmemoryerror" in message


def _clear_giotto_cuda_cache() -> None:
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_giotto_payloads_inference(
    model,
    tokenizer,
    device,
    payloads_by_key: dict[str, dict[str, Any]],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    log_prefix = str(worker_settings.get("giotto_log_prefix") or "")

    def _log(message: str) -> None:
        print(f"{log_prefix}{message}", flush=True)

    settings = GiottoSettings.from_model_settings(
        {
            "general": {
                "max_input_length": worker_settings.get("max_input_length"),
                "max_target_length": worker_settings.get("max_target_length"),
                "max_generation_length": worker_settings.get("max_generation_length"),
            },
            "inference": {
                "max_generation_length": worker_settings.get("max_generation_length"),
                "num_beams": worker_settings.get("num_beams"),
                "giotto": worker_settings.get("giotto") or worker_settings.get("giotti"),
            },
        }
    )
    eval_batch_size = _resolve_giotto_eval_batch_size(worker_settings)
    validate_giotto_tokenizer_compatibility(tokenizer, settings.serialization_format)
    eos_token_ids = _giotto_eos_token_ids(tokenizer)

    task_state: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for task_key, payload in payloads_by_key.items():
        if not isinstance(payload, dict):
            continue
        original_task = payload.get("original_task") or {}
        scoring_task = payload.get("scoring_task") or payload.get("full_task") or original_task
        views = payload.get("views") or []
        tasks = payload.get("tasks") or []
        prompt_preview = (
            format_task_prompt(original_task, settings.generation_traversal, settings.serialization_format)
            if original_task
            else ""
        )
        task_state[task_key] = {
            "original_task": original_task,
            "scoring_task": scoring_task,
            "prompt_preview": prompt_preview,
            "raw_candidates": [],
        }
        for task_view, view_meta in zip(tasks, views, strict=False):
            traversal = view_meta.get("traversal", settings.generation_traversal)
            prompt_text = format_task_prompt(task_view, traversal, settings.serialization_format)
            task_state[task_key]["prompt_preview"] = prompt_text
            records.append(
                {
                    "task_key": task_key,
                    "task_view": task_view,
                    "view_meta": view_meta,
                    "prompt_text": prompt_text,
                }
            )

    _log(
        f"[Giotto] Batched generation: {len(records)} view prompt(s) across "
        f"{len(task_state)} task item(s), eval_batch_size={eval_batch_size}",
    )

    start = 0
    completed_batches = 0
    while start < len(records):
        batch_records = records[start : start + eval_batch_size]
        remaining_batches = max(1, (len(records) - start + eval_batch_size - 1) // eval_batch_size)
        total_batches = completed_batches + remaining_batches
        batch_task_keys = sorted({str(record.get("task_key")) for record in batch_records})
        _log(
            f"[Giotto] Inference batch {completed_batches + 1}/{total_batches}: "
            f"prompts {start + 1}-{start + len(batch_records)}/{len(records)} "
            f"tasks={','.join(batch_task_keys)}",
        )
        prompt_texts = [str(record["prompt_text"]) for record in batch_records]
        model_inputs = None
        generated = None
        try:
            model_inputs = _encode_texts(
                tokenizer,
                prompt_texts,
                settings.max_input_length,
                device,
                settings.serialization_format,
            )
            with torch.no_grad():
                generated = model.generate(
                    **model_inputs,
                    max_new_tokens=settings.max_generation_length,
                    num_beams=settings.generation_beam_size,
                    num_return_sequences=settings.generation_beam_size,
                    early_stopping=True,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    eos_token_id=eos_token_ids,
                )
        except Exception as exc:
            if eval_batch_size > 1 and _is_giotto_oom_error(exc):
                next_batch_size = max(1, eval_batch_size // 2)
                model_inputs = None
                generated = None
                _clear_giotto_cuda_cache()
                _log(
                    f"[Giotto] CUDA OOM during inference batch {completed_batches + 1}; "
                    f"retrying same prompts with eval_batch_size={next_batch_size}",
                )
                eval_batch_size = next_batch_size
                continue
            raise
        sequences = getattr(generated, "sequences", None)
        if sequences is None:
            model_inputs = None
            generated = None
            _clear_giotto_cuda_cache()
            start += len(batch_records)
            completed_batches += 1
            continue
        sequence_scores = getattr(generated, "sequences_scores", None)
        returns_per_prompt = max(1, len(sequences) // max(1, len(batch_records)))
        for idx, sequence in enumerate(sequences):
            record_idx = min(len(batch_records) - 1, idx // returns_per_prompt)
            record = batch_records[record_idx]
            task_key = str(record["task_key"])
            view_meta = record.get("view_meta") or {}
            tokens = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
            parsed = parse_candidate_token_ids(
                tokenizer,
                tokens,
                view_meta.get("traversal", settings.generation_traversal),
                settings.serialization_format,
            )
            if not is_grid(parsed):
                continue
            original_grid = invert_view_on_output(parsed, view_meta)
            task_state.setdefault(task_key, {}).setdefault("raw_candidates", []).append(
                {
                    "grid": original_grid,
                    "occurrence_count": 1,
                    "beam_logprob": float(sequence_scores[idx].item()) if sequence_scores is not None else 0.0,
                    "source_views": [dict(view_meta)],
                }
            )
        sequence_scores = None
        sequences = None
        model_inputs = None
        generated = None
        _clear_giotto_cuda_cache()
        start += len(batch_records)
        completed_batches += 1

    results: dict[str, Any] = {}
    for task_key, state in task_state.items():
        original_task = state.get("original_task") or {}
        scoring_task = state.get("scoring_task") or original_task
        raw_candidates = state.get("raw_candidates") or []
        candidates = deduplicate_candidates(raw_candidates)
        filtered = filter_candidates(scoring_task, candidates) if settings.filtering_enabled else list(candidates)
        ranked_pool = filtered if (filtered or not settings.filtering_fallback_enabled) else candidates
        if settings.scoring_enabled and ranked_pool:
            ranked = score_candidates(scoring_task, ranked_pool, model, tokenizer, device, settings)
        else:
            ranked = sorted(
                ranked_pool,
                key=lambda item: (
                    int(item.get("occurrence_count", 0)),
                    float(item.get("beam_logprob", 0.0)),
                ),
                reverse=True,
            )
        pool_limit = _giotto_candidate_pool_limit(settings)
        candidate_pool = select_top_candidates(ranked, pool_limit)
        selected = select_top_candidates(ranked, settings.return_top_k)
        selected_grids = [_deep_copy_grid(candidate["grid"]) for candidate in selected if is_grid(candidate.get("grid"))]
        pool_grids = [_deep_copy_grid(candidate["grid"]) for candidate in candidate_pool if is_grid(candidate.get("grid"))]
        diagnostics_path = None
        try:
            diagnostics_path = _persist_giotto_diagnostics(
                task_key,
                state,
                settings,
                worker_settings,
                raw_candidates=raw_candidates,
                unique_candidates=candidates,
                filtered_candidates=filtered,
                ranked_candidates=ranked,
                selected_candidates=selected,
                candidate_pool=candidate_pool,
                pool_limit=pool_limit,
            )
        except Exception as exc:
            _log(f"[Giotto] Warning: failed to write diagnostics for {task_key}: {exc}")
        if diagnostics_path:
            _log(f"[Giotto] Diagnostics {task_key}: {diagnostics_path}")
        texts = [grid_to_legacy_output_text(grid) for grid in selected_grids]
        if not texts:
            texts = [""]
        candidate_metadata: list[dict[str, Any]] = []
        for rank, candidate in enumerate(selected, start=1):
            metadata = _giotto_candidate_metadata(
                candidate,
                rank=rank,
                algorithm="giotto_teacher_forced_rerank" if settings.scoring_enabled else "giotto_generation_rank",
            )
            metadata["candidate_pool_grids"] = [_deep_copy_grid(grid) for grid in pool_grids]
            metadata["candidate_pool_size"] = len(pool_grids)
            metadata["candidate_pool_limit"] = pool_limit
            if diagnostics_path:
                metadata["giotto_diagnostics_path"] = diagnostics_path
            candidate_metadata.append(metadata)
        _log(
            f"[Giotto] Candidates {task_key}: raw={len(raw_candidates)} unique={len(candidates)} "
            f"filtered={len(filtered)} ranked={len(ranked)} selected={len(selected_grids)} "
            f"pool={len(pool_grids)}",
        )
        results[task_key] = {
            "prompt": state.get("prompt_preview") or "",
            "texts": texts,
            "predecoded_grids": selected_grids,
            "predecoded_candidate_metadata": candidate_metadata,
            "decoder": {"geom_name": "identity", "colmap_inv": {}},
            "giotto_ranked_candidates": ranked[:pool_limit],
        }
    return results


def run_giotto_batch_inference(
    model,
    tokenizer,
    device,
    payloads_by_key: dict[str, dict[str, Any]],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    return _run_giotto_payloads_inference(model, tokenizer, device, payloads_by_key, worker_settings)


def run_giotto_task_inference(
    model,
    tokenizer,
    device,
    task_key: str,
    payload: dict[str, Any],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    return _run_giotto_payloads_inference(
        model,
        tokenizer,
        device,
        {task_key: payload if isinstance(payload, dict) else {}},
        worker_settings,
    ).get(task_key, {"prompt": "", "texts": [""], "decoder": {"geom_name": "identity", "colmap_inv": {}}})


# Backward-compatible aliases for the earlier misspelling.
GiottiSettings = GiottoSettings
is_giotti_enabled = is_giotto_enabled
build_giotti_inference_payload = build_giotto_inference_payload
build_giotti_ttt_items = build_giotto_ttt_items
run_giotti_task_inference = run_giotto_task_inference
run_giotti_batch_inference = run_giotto_batch_inference
