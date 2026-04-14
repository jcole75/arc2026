from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from typing import Any


try:
    import torch
except Exception:  # pragma: no cover - torch is optional for import-time tests
    torch = None  # type: ignore[assignment]

try:
    from .grid_utils import grid_to_string, is_grid, output_prefix
    from .transformations import GEOM_FUNCTIONS
except Exception:  # pragma: no cover - script fallback
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import grid_to_string, is_grid, output_prefix  # type: ignore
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
    force_single_worker: bool = True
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
    filtering_enabled: bool = True
    filtering_fallback_enabled: bool = True
    scoring_enabled: bool = True
    scoring_use_d4: bool = True
    scoring_candidate_limit: int = 0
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
        return cls(
            enabled=bool(raw.get("enabled")),
            return_top_k=max(1, int(raw.get("return_top_k", 2) or 2)),
            max_input_length=int(general.get("max_input_length", 4096) or 4096),
            max_target_length=int(general.get("max_target_length", 1024) or 1024),
            max_generation_length=int(
                inference.get("max_generation_length", general.get("max_generation_length", 1024)) or 1024
            ),
            force_single_worker=bool(raw.get("force_single_worker", True)),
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
            filtering_enabled=bool(raw.get("filtering_enabled", True)),
            filtering_fallback_enabled=bool(raw.get("filtering_fallback_enabled", True)),
            scoring_enabled=bool(raw.get("scoring_enabled", True)),
            scoring_use_d4=bool(scoring.get("use_d4", True)),
            scoring_candidate_limit=max(0, int(scoring.get("candidate_limit", 0) or 0)),
            oom_retries=max(0, int(raw.get("oom_retries", 2) or 0)),
        )


def _normalize_traversal(value: Any) -> str:
    candidate = str(value or "row_by_row").strip().lower()
    if candidate in {"snake", "snk"}:
        return "snake"
    return "row_by_row"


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


def build_giotto_inference_payload(task: dict[str, Any], settings: GiottoSettings, *, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    transforms = list(_TRANSFORM_SPECS)
    rng.shuffle(transforms)
    for idx in range(settings.generation_num_views):
        geom_name, inverse_geom = transforms[idx % len(transforms)]
        color_map = _make_color_map(rng)
        inverse_color_map = _invert_color_map(color_map)
        permutation = _sample_reorders(len(task.get("train", []) or []), 1, rng)[0]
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
        "original_task": _deep_copy_task(task),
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
    reorders = _sample_reorders(max(1, len(train_examples) - 1), settings.ttt_demo_reorders, rng)
    items: list[dict[str, Any]] = []
    for held_out_idx, held_out in enumerate(train_examples):
        if not (is_grid(held_out.get("input")) and is_grid(held_out.get("output"))):
            continue
        context_pairs = [ex for idx, ex in enumerate(train_examples) if idx != held_out_idx]
        base_task = {"train": context_pairs, "test": [{"input": held_out["input"]}]}
        for geom_name, _inverse_name in transforms:
            transformed = _apply_task_transform(base_task, geom_name)
            target_grid = _apply_transform(held_out["output"], geom_name)
            for color_map in color_maps:
                transformed_color = _apply_color_map_to_task(transformed, color_map)
                target_color = _apply_color_map_to_grid(target_grid, color_map)
                for permutation in reorders:
                    reordered = _reorder_train_examples(transformed_color, permutation)
                    for traversal in settings.ttt_traversals:
                        items.append(
                            {
                                "task_key": task_key,
                                "augmentation": f"{geom_name}:{traversal}",
                                "prompt": serialize_task_prompt(reordered, traversal),
                                "target": serialize_output_target(target_color, traversal),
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


def _encode_text(tokenizer, text: str, max_length: int, device) -> dict[str, Any]:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def teacher_forced_loglikelihood(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    device,
    *,
    max_input_length: int,
    max_target_length: int,
) -> float:
    if torch is None:
        return 0.0
    model_inputs = _encode_text(tokenizer, prompt_text, max_input_length, device)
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
                prompt_text = serialize_task_prompt(task_view, traversal)
                target_text = serialize_output_target(grid_view, traversal)
                total_score += teacher_forced_loglikelihood(
                    model,
                    tokenizer,
                    prompt_text,
                    target_text,
                    device,
                    max_input_length=settings.max_input_length,
                    max_target_length=settings.max_target_length,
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
            float(item.get("score", 0.0)),
            int(item.get("occurrence_count", 0)),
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


def run_giotto_task_inference(
    model,
    tokenizer,
    device,
    task_key: str,
    payload: dict[str, Any],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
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
    original_task = payload.get("original_task") or {}
    views = payload.get("views") or []
    tasks = payload.get("tasks") or []
    raw_candidates: list[dict[str, Any]] = []
    prompt_preview = serialize_task_prompt(original_task, settings.generation_traversal) if original_task else ""
    for task_view, view_meta in zip(tasks, views, strict=False):
        prompt_text = serialize_task_prompt(task_view, view_meta.get("traversal", settings.generation_traversal))
        prompt_preview = prompt_text
        model_inputs = _encode_text(tokenizer, prompt_text, settings.max_input_length, device)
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
            )
        sequences = getattr(generated, "sequences", None)
        if sequences is None:
            continue
        sequence_scores = getattr(generated, "sequences_scores", None)
        for idx, sequence in enumerate(sequences):
            tokens = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
            parsed = parse_output_token_ids(tokenizer, tokens, view_meta.get("traversal", settings.generation_traversal))
            if not is_grid(parsed):
                continue
            original_grid = invert_view_on_output(parsed, view_meta)
            raw_candidates.append(
                {
                    "grid": original_grid,
                    "occurrence_count": 1,
                    "beam_logprob": float(sequence_scores[idx].item()) if sequence_scores is not None else 0.0,
                    "source_views": [dict(view_meta)],
                }
            )
    candidates = deduplicate_candidates(raw_candidates)
    filtered = filter_candidates(original_task, candidates) if settings.filtering_enabled else list(candidates)
    ranked_pool = filtered if (filtered or not settings.filtering_fallback_enabled) else candidates
    if settings.scoring_enabled and ranked_pool:
        ranked = score_candidates(original_task, ranked_pool, model, tokenizer, device, settings)
    else:
        ranked = sorted(
            ranked_pool,
            key=lambda item: (
                int(item.get("occurrence_count", 0)),
                float(item.get("beam_logprob", 0.0)),
            ),
            reverse=True,
        )
    selected = select_top_candidates(ranked, settings.return_top_k)
    texts = [grid_to_legacy_output_text(candidate["grid"]) for candidate in selected if is_grid(candidate.get("grid"))]
    if not texts:
        texts = [""]
    return {
        "prompt": prompt_preview,
        "texts": texts,
        "decoder": {"geom_name": "identity", "colmap_inv": {}},
        "giotto_ranked_candidates": ranked[: settings.return_top_k],
    }


# Backward-compatible aliases for the earlier misspelling.
GiottiSettings = GiottoSettings
is_giotti_enabled = is_giotto_enabled
build_giotti_inference_payload = build_giotto_inference_payload
build_giotti_ttt_items = build_giotto_ttt_items
run_giotti_task_inference = run_giotto_task_inference
