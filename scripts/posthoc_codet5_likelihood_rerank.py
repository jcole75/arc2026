#!/usr/bin/env python3
"""Post-hoc CodeT5 likelihood reranking for an existing ARC candidate pool."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoModelForSeq2SeqLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.grid_utils import grid_to_string, is_grid, makeprompt, output_prefix
from src.modules.hf_compat import load_auto_tokenizer_with_local_fallback
from src.modules.scoring import rowwise_pixel_accuracy
from src.modules.symbolic_filters import symbolic_filter_rejections


@dataclass
class Candidate:
    grid: list[list[int]]
    votes: int
    original_rank: int
    rejected_by: list[str]
    samples: list[dict[str, Any]] = field(default_factory=list)
    strict_rejected_by: list[str] = field(default_factory=list)
    soft_flags: list[str] = field(default_factory=list)
    soft_penalty: float = 0.0
    nll_sum: float | None = None
    nll_avg: float | None = None
    target_tokens: int | None = None
    static_features: dict[str, float] = field(default_factory=dict)

    @property
    def kgmon(self) -> float:
        if not self.samples:
            return float(_effective_votes(self))
        aug_values: list[float] = []
        for sample in self.samples:
            scores = sample.get("score_aug") or []
            if scores:
                aug_values.append(sum(float(score) for score in scores) / max(1, len(scores)))
            elif sample.get("beam_score") is not None:
                aug_values.append(float(sample.get("beam_score") or 0.0))
            else:
                aug_values.append(0.0)
        aug_score = sum(aug_values) / max(1, len(aug_values))
        return float(len(self.samples) - aug_score)

    @property
    def full_probmul_3(self) -> float:
        if not self.samples:
            return float(_effective_votes(self))
        baseline = 3.0
        inf_score = sum(baseline - float(sample.get("beam_score", baseline)) for sample in self.samples)
        aug_terms: list[float] = []
        for sample in self.samples:
            scores = sample.get("score_aug") or []
            if scores:
                aug_terms.append(sum(baseline - float(score) for score in scores))
            else:
                aug_terms.append(baseline - float(sample.get("beam_score", baseline)))
        return float(inf_score + (sum(aug_terms) / max(1, len(aug_terms))))


SOFT_SYMBOLIC_WEIGHTS: dict[str, float] = {
    "color_count_nonincreasing": 2.0,
    "outputs_subset_inputs": 2.0,
    "constant_introduced_colors": 2.0,
    "fixed_height_ratio": 1.25,
    "fixed_shape_ratio": 1.5,
    "fixed_area_ratio": 1.25,
    "area_nonincreasing": 1.0,
    "fixed_color_count_ratio": 1.0,
    "fixed_width_ratio": 1.0,
}


def _load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def _split_task_key(task_key: str) -> tuple[str, int]:
    base, sep, suffix = task_key.rpartition("_")
    if sep and suffix.isdigit() and base:
        return base, int(suffix)
    return task_key, 0


def _solution_items(raw_solution: Any) -> list[list[list[int]]]:
    if isinstance(raw_solution, dict) and isinstance(raw_solution.get("test"), list):
        return raw_solution["test"]
    if isinstance(raw_solution, list):
        return raw_solution
    return []


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _area(grid: list[list[int]]) -> int:
    h, w = _shape(grid)
    return h * w


def _colors(grid: list[list[int]]) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _safe_log_ratio(num: float, den: float) -> float:
    if num <= 0 or den <= 0:
        return 0.0
    return abs(math.log(num / den))


def _fraction_abs_log_delta(actual: Fraction | None, expected: Fraction | None) -> float:
    if actual is None or expected is None or actual <= 0 or expected <= 0:
        return 0.0
    return abs(math.log(float(actual / expected)))


def _ratio(num: int, den: int) -> Fraction | None:
    return Fraction(num, den) if den else None


def _train_pairs(task: dict[str, Any] | None) -> list[tuple[list[list[int]], list[list[int]]]]:
    if not isinstance(task, dict):
        return []
    pairs: list[tuple[list[list[int]], list[list[int]]]] = []
    for example in task.get("train") or []:
        if isinstance(example, dict) and is_grid(example.get("input")) and is_grid(example.get("output")):
            pairs.append((example["input"], example["output"]))
    return pairs


def _test_input(task: dict[str, Any] | None) -> list[list[int]] | None:
    if not isinstance(task, dict):
        return None
    tests = task.get("test")
    if isinstance(tests, list) and tests and isinstance(tests[0], dict) and is_grid(tests[0].get("input")):
        return tests[0]["input"]
    return None


def _strict_symbolic_rejections(task: dict[str, Any] | None, candidate: list[list[int]], base_rejections: list[str]) -> list[str]:
    rejections = list(base_rejections)
    pairs = _train_pairs(task)
    test_input = _test_input(task)
    if not pairs or test_input is None:
        return rejections

    train_output_colors: set[int] = set()
    for _inp, out in pairs:
        train_output_colors.update(_colors(out))
    allowed_colors = train_output_colors | _colors(test_input)
    if not _colors(candidate).issubset(allowed_colors):
        rejections.append("output_colors_subset_train_outputs_plus_test_input")

    test_h, _test_w = _shape(test_input)
    cand_h, _cand_w = _shape(candidate)
    if all(_shape(out)[0] >= _shape(inp)[0] for inp, out in pairs) and cand_h < test_h:
        rejections.append("height_nondecreasing")

    if all(_area(out) >= _area(inp) for inp, out in pairs) and _area(candidate) < _area(test_input):
        rejections.append("area_nondecreasing")

    return rejections


def _constant_ratios(values: list[Fraction | None]) -> Fraction | None:
    clean = [value for value in values if value is not None]
    if len(clean) != len(values) or not clean:
        return None
    first = clean[0]
    return first if all(value == first for value in clean) else None


def _soft_symbolic_flags(task: dict[str, Any] | None, candidate: list[list[int]]) -> list[str]:
    pairs = _train_pairs(task)
    test_input = _test_input(task)
    if not pairs or test_input is None:
        return []

    flags: list[str] = []
    cand_h, cand_w = _shape(candidate)
    test_h, test_w = _shape(test_input)
    cand_area = _area(candidate)
    test_area = _area(test_input)
    cand_colors = _colors(candidate)
    test_colors = _colors(test_input)
    cand_color_count = len(cand_colors)
    test_color_count = len(test_colors)

    if all(len(_colors(out)) <= len(_colors(inp)) for inp, out in pairs) and cand_color_count > test_color_count:
        flags.append("color_count_nonincreasing")

    if all(_colors(out).issubset(_colors(inp)) for inp, out in pairs) and not cand_colors.issubset(test_colors):
        flags.append("outputs_subset_inputs")

    introduced_sets = [_colors(out) - _colors(inp) for inp, out in pairs]
    if introduced_sets and all(item == introduced_sets[0] for item in introduced_sets):
        if cand_colors - test_colors != introduced_sets[0]:
            flags.append("constant_introduced_colors")

    height_ratio = _constant_ratios([_ratio(_shape(out)[0], _shape(inp)[0]) for inp, out in pairs])
    if height_ratio is not None and _ratio(cand_h, test_h) != height_ratio:
        flags.append("fixed_height_ratio")

    width_ratio = _constant_ratios([_ratio(_shape(out)[1], _shape(inp)[1]) for inp, out in pairs])
    if width_ratio is not None and _ratio(cand_w, test_w) != width_ratio:
        flags.append("fixed_width_ratio")

    if height_ratio is not None and width_ratio is not None:
        if _ratio(cand_h, test_h) != height_ratio or _ratio(cand_w, test_w) != width_ratio:
            flags.append("fixed_shape_ratio")

    area_ratio = _constant_ratios([_ratio(_area(out), _area(inp)) for inp, out in pairs])
    if area_ratio is not None and _ratio(cand_area, test_area) != area_ratio:
        flags.append("fixed_area_ratio")

    if all(_area(out) <= _area(inp) for inp, out in pairs) and cand_area > test_area:
        flags.append("area_nonincreasing")

    color_count_ratio = _constant_ratios([_ratio(len(_colors(out)), len(_colors(inp))) for inp, out in pairs])
    if color_count_ratio is not None and _ratio(cand_color_count, test_color_count) != color_count_ratio:
        flags.append("fixed_color_count_ratio")

    return flags


def _candidate_static_features(task: dict[str, Any] | None, candidate: list[list[int]]) -> dict[str, float]:
    cand_h, cand_w = _shape(candidate)
    cand_area = _area(candidate)
    cand_colors = _colors(candidate)
    cand_color_count = len(cand_colors)
    features: dict[str, float] = {
        "shape_mismatch": 0.0,
        "not_train_output_shape": 0.0,
        "not_train_output_area": 0.0,
        "area_ratio_abs_log": 0.0,
        "color_count_delta_abs": 0.0,
        "new_color_count": 0.0,
        "height_prior_abs_log": 0.0,
        "width_prior_abs_log": 0.0,
        "area_prior_abs_log": 0.0,
        "color_count_prior_abs_log": 0.0,
        "shape_prior": 0.0,
        "color_prior": 0.0,
        "size_prior": 0.0,
    }
    pairs = _train_pairs(task)
    test_input = _test_input(task)
    if test_input is None:
        return features

    test_h, test_w = _shape(test_input)
    test_area = _area(test_input)
    test_colors = _colors(test_input)
    test_color_count = len(test_colors)
    features["shape_mismatch"] = float((cand_h, cand_w) != (test_h, test_w))
    features["area_ratio_abs_log"] = _safe_log_ratio(cand_area, test_area)
    features["color_count_delta_abs"] = float(abs(cand_color_count - test_color_count))
    features["new_color_count"] = float(len(cand_colors - test_colors))

    if pairs:
        output_shapes = {_shape(out) for _inp, out in pairs}
        output_areas = {_area(out) for _inp, out in pairs}
        features["not_train_output_shape"] = float((cand_h, cand_w) not in output_shapes)
        features["not_train_output_area"] = float(cand_area not in output_areas)

        height_ratio = _constant_ratios([_ratio(_shape(out)[0], _shape(inp)[0]) for inp, out in pairs])
        width_ratio = _constant_ratios([_ratio(_shape(out)[1], _shape(inp)[1]) for inp, out in pairs])
        area_ratio = _constant_ratios([_ratio(_area(out), _area(inp)) for inp, out in pairs])
        color_count_ratio = _constant_ratios([_ratio(len(_colors(out)), len(_colors(inp))) for inp, out in pairs])
        features["height_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_h, test_h), height_ratio)
        features["width_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_w, test_w), width_ratio)
        features["area_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_area, test_area), area_ratio)
        features["color_count_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_color_count, test_color_count), color_count_ratio)

    features["shape_prior"] = (
        features["height_prior_abs_log"]
        + features["width_prior_abs_log"]
        + features["area_prior_abs_log"]
        + 0.25 * features["not_train_output_shape"]
    )
    features["color_prior"] = features["color_count_prior_abs_log"] + 0.10 * features["new_color_count"]
    features["size_prior"] = features["area_prior_abs_log"] if features["area_prior_abs_log"] else features["area_ratio_abs_log"]
    return features


def _single_item_task(challenges: dict[str, Any], task_id: str, item_index: int) -> dict[str, Any] | None:
    task = challenges.get(task_id)
    if not isinstance(task, dict):
        return None
    test_items = task.get("test")
    if not isinstance(test_items, list) or item_index >= len(test_items):
        return None
    return {
        "train": task.get("train", []),
        "test": [test_items[item_index]],
    }


def _grid_from_vote_key(raw: str) -> list[list[int]] | None:
    try:
        value = ast.literal_eval(raw)
    except Exception:
        return None
    return value if is_grid(value) else None


def _vote_count(vote_counts: dict[str, Any], grid: list[list[int]]) -> int:
    direct = vote_counts.get(str(grid))
    if direct is not None:
        try:
            return int(direct)
        except Exception:
            return 0
    for raw, count in vote_counts.items():
        parsed = _grid_from_vote_key(raw)
        if parsed == grid:
            try:
                return int(count)
            except Exception:
                return 0
    return 0


def _samples_for_grid(metadata: dict[str, Any], grid: list[list[int]]) -> list[dict[str, Any]]:
    sample_metadata = metadata.get("sample_metadata") or {}
    if not isinstance(sample_metadata, dict):
        return []
    raw = sample_metadata.get(str(grid))
    if raw is None:
        raw = sample_metadata.get(json.dumps(grid, sort_keys=True, separators=(",", ":")))
    if not isinstance(raw, dict):
        return []
    samples = raw.get("samples")
    return [sample for sample in samples if isinstance(sample, dict)] if isinstance(samples, list) else []


def _candidate_pool(task: dict[str, Any] | None, metadata: dict[str, Any], rules: str) -> list[Candidate]:
    vote_counts = metadata.get("vote_counts") or {}
    raw_grids = metadata.get("all_unique_grids") or []
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for rank, grid in enumerate(raw_grids, start=1):
        if not is_grid(grid):
            continue
        key = str(grid)
        if key in seen:
            continue
        seen.add(key)
        rejected_by = symbolic_filter_rejections(task, grid, rules=rules) if task is not None else ["missing_task"]
        strict_rejected_by = _strict_symbolic_rejections(task, grid, rejected_by)
        soft_flags = _soft_symbolic_flags(task, grid)
        candidates.append(
            Candidate(
                grid=grid,
                votes=_vote_count(vote_counts, grid),
                original_rank=rank,
                rejected_by=rejected_by,
                samples=_samples_for_grid(metadata, grid),
                strict_rejected_by=strict_rejected_by,
                soft_flags=soft_flags,
                soft_penalty=sum(SOFT_SYMBOLIC_WEIGHTS.get(flag, 1.0) for flag in soft_flags),
                static_features=_candidate_static_features(task, grid),
            )
        )
    return candidates


def _target_text(grid: list[list[int]]) -> str:
    return f" {output_prefix(grid)}{grid_to_string(grid)}."


def _score_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    targets: list[str],
    device: torch.device,
    *,
    max_input_length: int,
    max_target_length: int,
) -> list[tuple[float, float, int]]:
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    )
    label_inputs = tokenizer(
        targets,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_target_length,
    )
    model_inputs = {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}
    model_inputs.pop("token_type_ids", None)
    labels = label_inputs["input_ids"].to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    labels = labels.clone()
    labels[labels == pad_id] = -100

    with torch.inference_mode():
        autocast_enabled = device.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            outputs = model(**model_inputs, labels=labels)
        logits = outputs.logits.float()
        safe_labels = labels.clone()
        safe_labels[safe_labels < 0] = 0
        log_probs = torch.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        nll_sum = -(gathered * mask).sum(dim=1)
        token_counts = mask.sum(dim=1).clamp_min(1)
        nll_avg = nll_sum / token_counts
    return [
        (float(total), float(avg), int(tokens))
        for total, avg, tokens in zip(nll_sum.cpu(), nll_avg.cpu(), token_counts.cpu(), strict=False)
    ]


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc)


def _clear_cuda_memory(device: torch.device) -> None:
    gc.collect()
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    try:
        torch.cuda.ipc_collect()
    except RuntimeError:
        pass


def _score_batch_adaptive(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    targets: list[str],
    device: torch.device,
    *,
    max_input_length: int,
    max_target_length: int,
    oom_callback: Callable[[int, int], None] | None = None,
) -> list[tuple[float, float, int]]:
    try:
        return _score_batch(
            model,
            tokenizer,
            prompts,
            targets,
            device,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        if len(prompts) <= 1:
            exc.__traceback__ = None
            _clear_cuda_memory(device)
            raise RuntimeError(
                "CUDA OOM while scoring a single posthoc candidate; lower "
                "--max-input-length/--max-target-length or rerun posthoc on CPU."
            ) from exc
        failed_size = len(prompts)
        retry_size = max(1, failed_size // 2)
        exc.__traceback__ = None

    _clear_cuda_memory(device)
    if oom_callback is not None:
        oom_callback(failed_size, retry_size)
    print(
        f"[posthoc] CUDA OOM at batch_size={failed_size}; "
        f"retrying as {retry_size}+{failed_size - retry_size}",
        flush=True,
    )
    first = _score_batch_adaptive(
        model,
        tokenizer,
        prompts[:retry_size],
        targets[:retry_size],
        device,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
        oom_callback=oom_callback,
    )
    second = _score_batch_adaptive(
        model,
        tokenizer,
        prompts[retry_size:],
        targets[retry_size:],
        device,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
        oom_callback=oom_callback,
    )
    return first + second


def _load_model(model_path: Path) -> tuple[Any, Any, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_auto_tokenizer_with_local_fallback(str(model_path))
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if device.type == "cuda":
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path), **kwargs)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def _effective_votes(cand: Candidate) -> int:
    return cand.votes if cand.votes > 0 else 1


def _vote_key(cand: Candidate) -> tuple[int, int]:
    return (-_effective_votes(cand), cand.original_rank)


def _vote_rank_map(candidates: list[Candidate]) -> dict[int, int]:
    return {id(cand): rank for rank, cand in enumerate(sorted(candidates, key=_vote_key), start=1)}


def _ranked(
    candidates: list[Candidate],
    method: str,
    *,
    symbolic: bool,
    strict: bool = False,
    weight: float = 0.0,
    soft_scale: float = 0.0,
    linear_weights: dict[str, float] | None = None,
    feature_rows: dict[int, dict[str, float]] | None = None,
) -> list[Candidate]:
    if strict:
        pool = [cand for cand in candidates if not cand.strict_rejected_by]
    elif symbolic:
        pool = [cand for cand in candidates if not cand.rejected_by]
    else:
        pool = list(candidates)
    if method == "vote":
        return sorted(pool, key=_vote_key)
    if method == "kgmon":
        return sorted(pool, key=lambda cand: (-cand.kgmon, cand.original_rank))
    if method == "full_probmul_3":
        return sorted(pool, key=lambda cand: (-cand.full_probmul_3, cand.original_rank))
    if method == "nll_avg":
        return sorted(
            pool,
            key=lambda cand: (
                (math.inf if cand.nll_avg is None else cand.nll_avg) + soft_scale * cand.soft_penalty,
                cand.original_rank,
            ),
        )
    if method == "nll_vote":
        return sorted(
            pool,
            key=lambda cand: (
                (math.inf if cand.nll_avg is None else cand.nll_avg)
                + soft_scale * cand.soft_penalty
                - weight * math.log1p(max(0, cand.votes)),
                cand.original_rank,
            ),
        )
    if method == "rank_fusion":
        vote_rank = _vote_rank_map(pool)
        nll_rank = {
            id(cand): rank
            for rank, cand in enumerate(
                sorted(
                    pool,
                    key=lambda cand: (
                        (math.inf if cand.nll_avg is None else cand.nll_avg) + soft_scale * cand.soft_penalty,
                        cand.original_rank,
                    ),
                ),
                start=1,
            )
        }
        return sorted(
            pool,
            key=lambda cand: (vote_rank.get(id(cand), 10**9) + weight * nll_rank.get(id(cand), 10**9), vote_rank.get(id(cand), 10**9)),
        )
    if method == "linear":
        weights = linear_weights or {}
        rows = feature_rows or {}

        def score(cand: Candidate) -> float:
            row = rows.get(id(cand), {})
            return sum(float(value) * row.get(feature, 0.0) for feature, value in weights.items())

        return sorted(pool, key=lambda cand: (score(cand), cand.original_rank))
    raise ValueError(f"Unknown ranking method: {method}")


LINEAR_FEATURE_NAMES = (
    "vote_rank",
    "kgmon_rank",
    "full_probmul_3_rank",
    "neg_log_votes",
    "neg_kgmon",
    "neg_full_probmul_3",
    "nll_avg",
    "nll_sum",
    "target_tokens",
    "soft_penalty",
    "symbolic_rejected",
    "strict_rejected",
    "shape_mismatch",
    "not_train_output_shape",
    "not_train_output_area",
    "area_ratio_abs_log",
    "color_count_delta_abs",
    "new_color_count",
    "height_prior_abs_log",
    "width_prior_abs_log",
    "area_prior_abs_log",
    "color_count_prior_abs_log",
    "shape_prior",
    "color_prior",
    "size_prior",
)


def _raw_linear_feature(cand: Candidate, feature: str) -> float:
    if feature == "vote_rank":
        return float(cand.original_rank)
    if feature == "kgmon_rank":
        return float(cand.original_rank)
    if feature == "full_probmul_3_rank":
        return float(cand.original_rank)
    if feature == "neg_log_votes":
        return -math.log1p(max(0, cand.votes))
    if feature == "neg_kgmon":
        return -float(cand.kgmon)
    if feature == "neg_full_probmul_3":
        return -float(cand.full_probmul_3)
    if feature == "nll_avg":
        return float(cand.nll_avg) if cand.nll_avg is not None else math.inf
    if feature == "nll_sum":
        return float(cand.nll_sum) if cand.nll_sum is not None else math.inf
    if feature == "target_tokens":
        return float(cand.target_tokens) if cand.target_tokens is not None else math.inf
    if feature == "soft_penalty":
        return float(cand.soft_penalty)
    if feature == "symbolic_rejected":
        return float(bool(cand.rejected_by))
    if feature == "strict_rejected":
        return float(bool(cand.strict_rejected_by))
    return float(cand.static_features.get(feature, 0.0))


def _rank_percentiles(values: list[tuple[float, Candidate]]) -> dict[int, float]:
    if not values:
        return {}
    finite_max = max((value for value, _cand in values if math.isfinite(value)), default=0.0)
    cleaned = [((finite_max + 1.0) if not math.isfinite(value) else value, cand) for value, cand in values]
    ordered = sorted(cleaned, key=lambda item: (item[0], item[1].original_rank))
    if len(ordered) == 1:
        return {id(ordered[0][1]): 0.0}
    out: dict[int, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        avg_rank = (i + j - 2) / 2.0
        pct = avg_rank / (len(ordered) - 1)
        for _value, cand in ordered[i:j]:
            out[id(cand)] = pct
        i = j
    return out


def _feature_rows_for_pool(candidates: list[Candidate]) -> dict[int, dict[str, float]]:
    rows = {id(cand): {} for cand in candidates}
    for feature in LINEAR_FEATURE_NAMES:
        if feature in {"vote_rank", "kgmon_rank", "full_probmul_3_rank"}:
            if feature == "kgmon_rank":
                ranked = sorted(candidates, key=lambda cand: (-cand.kgmon, cand.original_rank))
                rank_map = {id(cand): rank for rank, cand in enumerate(ranked, start=1)}
            elif feature == "full_probmul_3_rank":
                ranked = sorted(candidates, key=lambda cand: (-cand.full_probmul_3, cand.original_rank))
                rank_map = {id(cand): rank for rank, cand in enumerate(ranked, start=1)}
            else:
                rank_map = _vote_rank_map(candidates)
            for cand in candidates:
                rows[id(cand)][feature] = ((rank_map[id(cand)] - 1) / (len(candidates) - 1)) if len(candidates) > 1 else 0.0
            continue
        raw_values = [(_raw_linear_feature(cand, feature), cand) for cand in candidates]
        if feature in {"symbolic_rejected", "strict_rejected"}:
            for raw_value, cand in raw_values:
                rows[id(cand)][feature] = 1.0 if raw_value else 0.0
        else:
            for cand_id, pct in _rank_percentiles(raw_values).items():
                rows[cand_id][feature] = pct
    return rows


def _feature_rows_by_key(per_key_candidates: dict[str, list[Candidate]]) -> dict[str, dict[int, dict[str, float]]]:
    return {task_key: _feature_rows_for_pool(candidates) for task_key, candidates in per_key_candidates.items()}


def _unpack_method_spec(spec: tuple[Any, ...]) -> tuple[str, bool, bool, float, float, dict[str, float] | None]:
    method, symbolic, strict, weight, soft_scale = spec[:5]
    linear_weights = spec[5] if len(spec) > 5 else None
    return str(method), bool(symbolic), bool(strict), float(weight), float(soft_scale), linear_weights


def _evaluate(
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    methods: dict[str, tuple[Any, ...]],
    feature_rows: dict[str, dict[int, dict[str, float]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    totals = {
        name: {
            "top1": 0,
            "top2": 0,
            "top_max": 0,
            "pixel_top1": 0.0,
            "pixel_top2": 0.0,
            "items": 0,
            "top2_solved_keys": [],
            "topmax_solved_keys": [],
        }
        for name in methods
    }
    per_item: dict[str, Any] = {}

    for task_key, candidates in per_key_candidates.items():
        task_id, item_index = _split_task_key(task_key)
        solution_items = _solution_items(solutions.get(task_id))
        if item_index >= len(solution_items):
            continue
        correct = solution_items[item_index]
        if not is_grid(correct):
            continue
        per_item[task_key] = {"correct_in_pool": any(cand.grid == correct for cand in candidates), "methods": {}}
        for name, spec in methods.items():
            method, symbolic, strict, weight, soft_scale, linear_weights = _unpack_method_spec(spec)
            ranked = _ranked(
                candidates,
                method,
                symbolic=symbolic,
                strict=strict,
                weight=weight,
                soft_scale=soft_scale,
                linear_weights=linear_weights,
                feature_rows=(feature_rows or {}).get(task_key),
            )
            attempt_1 = ranked[0].grid if ranked else []
            attempt_2 = ranked[1].grid if len(ranked) > 1 else []
            if strict:
                pool = [cand for cand in candidates if not cand.strict_rejected_by]
            elif symbolic:
                pool = [cand for cand in candidates if not cand.rejected_by]
            else:
                pool = candidates
            top1 = attempt_1 == correct
            top2 = top1 or attempt_2 == correct
            topmax = any(cand.grid == correct for cand in pool)
            pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
            pix2 = max(pix1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
            totals[name]["items"] += 1
            totals[name]["top1"] += int(top1)
            totals[name]["top2"] += int(top2)
            totals[name]["top_max"] += int(topmax)
            totals[name]["pixel_top1"] += pix1
            totals[name]["pixel_top2"] += pix2
            if top2:
                totals[name]["top2_solved_keys"].append(task_key)
            if topmax:
                totals[name]["topmax_solved_keys"].append(task_key)
            per_item[task_key]["methods"][name] = {
                "top1": top1,
                "top2": top2,
                "top_max": topmax,
                "pixel_top1": pix1,
                "pixel_top2": pix2,
                "attempt1_original_rank": ranked[0].original_rank if ranked else None,
                "attempt2_original_rank": ranked[1].original_rank if len(ranked) > 1 else None,
                "attempt1_votes": ranked[0].votes if ranked else None,
                "attempt2_votes": ranked[1].votes if len(ranked) > 1 else None,
                "attempt1_soft_penalty": ranked[0].soft_penalty if ranked else None,
                "attempt2_soft_penalty": ranked[1].soft_penalty if len(ranked) > 1 else None,
                "kept_candidates": len(pool),
            }

    summary: dict[str, Any] = {}
    for name, row in totals.items():
        items = int(row["items"])
        summary[name] = {
            "items": items,
            "top1_count": row["top1"],
            "top2_count": row["top2"],
            "top_max_count": row["top_max"],
            "top1": (row["top1"] / items) if items else 0.0,
            "top2": (row["top2"] / items) if items else 0.0,
            "top_max": (row["top_max"] / items) if items else 0.0,
            "pixel_top1": (row["pixel_top1"] / items) if items else 0.0,
            "pixel_top2": (row["pixel_top2"] / items) if items else 0.0,
            "top2_solved_keys": row["top2_solved_keys"],
            "topmax_solved_keys": row["topmax_solved_keys"],
        }
    return summary, per_item


def _solution_for_task_key(solutions: dict[str, Any], task_key: str) -> list[list[int]] | None:
    task_id, item_index = _split_task_key(task_key)
    solution_items = _solution_items(solutions.get(task_id))
    if item_index >= len(solution_items):
        return None
    correct = solution_items[item_index]
    return correct if is_grid(correct) else None


def _linear_score(cand: Candidate, rows: dict[int, dict[str, float]], weights: dict[str, float]) -> float:
    row = rows.get(id(cand), {})
    return sum(float(weight) * row.get(feature, 0.0) for feature, weight in weights.items())


def _top_two_linear(
    candidates: list[Candidate],
    rows: dict[int, dict[str, float]],
    weights: dict[str, float],
) -> tuple[Candidate | None, Candidate | None]:
    best_1: tuple[float, int, Candidate] | None = None
    best_2: tuple[float, int, Candidate] | None = None
    for cand in candidates:
        item = (_linear_score(cand, rows, weights), cand.original_rank, cand)
        if best_1 is None or item[:2] < best_1[:2]:
            best_2 = best_1
            best_1 = item
        elif best_2 is None or item[:2] < best_2[:2]:
            best_2 = item
    return (best_1[2] if best_1 else None, best_2[2] if best_2 else None)


def _linear_metrics(
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    feature_rows: dict[str, dict[int, dict[str, float]]],
    weights: dict[str, float],
    item_order: list[str],
) -> dict[str, Any]:
    top1_flags: list[int] = []
    top2_flags: list[int] = []
    topmax_flags: list[int] = []
    pix1_values: list[float] = []
    pix2_values: list[float] = []
    for task_key in item_order:
        candidates = per_key_candidates[task_key]
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        attempt_1, attempt_2 = _top_two_linear(candidates, feature_rows.get(task_key, {}), weights)
        grid_1 = attempt_1.grid if attempt_1 is not None else []
        grid_2 = attempt_2.grid if attempt_2 is not None else []
        top1 = int(grid_1 == correct)
        top2 = int(bool(top1) or grid_2 == correct)
        pix1 = rowwise_pixel_accuracy(grid_1, correct) if is_grid(grid_1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(grid_2, correct) if is_grid(grid_2) else 0.0)
        top1_flags.append(top1)
        top2_flags.append(top2)
        topmax_flags.append(int(any(cand.grid == correct for cand in candidates)))
        pix1_values.append(pix1)
        pix2_values.append(pix2)
    items = len(top2_flags)
    return {
        "items": items,
        "top1_count": sum(top1_flags),
        "top2_count": sum(top2_flags),
        "top_max_count": sum(topmax_flags),
        "pixel_top1": (sum(pix1_values) / items) if items else 0.0,
        "pixel_top2": (sum(pix2_values) / items) if items else 0.0,
        "top1_flags": top1_flags,
        "top2_flags": top2_flags,
        "pixel_top1_values": pix1_values,
        "pixel_top2_values": pix2_values,
    }


def _weights_key(weights: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple(sorted((feature, round(float(weight), 6)) for feature, weight in weights.items() if abs(weight) > 1e-12))


def _linear_weight_grid() -> list[dict[str, float]]:
    seen: set[tuple[tuple[str, float], ...]] = set()
    out: list[dict[str, float]] = []
    nll_choices = [
        (None, 0.0),
        ("nll_avg", -0.5),
        ("nll_avg", 0.25),
        ("nll_avg", 0.5),
        ("nll_avg", 1.0),
        ("nll_sum", -0.5),
        ("nll_sum", 0.5),
    ]
    for nll_feature, nll_weight in nll_choices:
        for vote_count_w, target_w, soft_w, reject_w, shape_w, color_w in product(
            (0.0, 0.5),
            (-0.25, 0.0, 0.25),
            (0.0, 0.5, 1.0),
            (0.0, 1.0, 3.0),
            (0.0, 0.5),
            (0.0, 0.5),
        ):
            weights: dict[str, float] = {"vote_rank": 1.0}
            if nll_feature is not None and nll_weight:
                weights[nll_feature] = nll_weight
            if vote_count_w:
                weights["neg_log_votes"] = vote_count_w
            if target_w:
                weights["target_tokens"] = target_w
            if soft_w:
                weights["soft_penalty"] = soft_w
            if reject_w:
                weights["symbolic_rejected"] = reject_w
                weights["strict_rejected"] = reject_w
            if shape_w:
                weights["shape_prior"] = shape_w
                weights["size_prior"] = shape_w
            if color_w:
                weights["color_prior"] = color_w
            key = _weights_key(weights)
            if key not in seen:
                seen.add(key)
                out.append(weights)
    return out


def _weight_label(weights: dict[str, float], *, limit: int = 6) -> str:
    parts = []
    for feature, weight in _weights_key(weights):
        if feature == "vote_rank" and weight == 1.0:
            continue
        short = {
            "neg_log_votes": "logv",
            "target_tokens": "len",
            "soft_penalty": "soft",
            "symbolic_rejected": "rej",
            "strict_rejected": "srej",
            "shape_prior": "shape",
            "size_prior": "size",
            "color_prior": "color",
        }.get(feature, feature)
        parts.append(f"{short}{weight:g}".replace("-", "m").replace(".", "p"))
    if not parts:
        return "vote"
    return "_".join(parts[:limit])


def _run_feature_sweep(
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    feature_rows: dict[str, dict[int, dict[str, float]]],
) -> tuple[dict[str, tuple[Any, ...]], dict[str, Any]]:
    item_order = [task_key for task_key in per_key_candidates if _solution_for_task_key(solutions, task_key) is not None]
    rows: list[dict[str, Any]] = []
    for weights in _linear_weight_grid():
        metrics = _linear_metrics(per_key_candidates, solutions, feature_rows, weights, item_order)
        rows.append({"weights": weights, "label": _weight_label(weights), **metrics})

    ordered = sorted(rows, key=lambda row: (row["top2_count"], row["pixel_top2"], row["top1_count"]), reverse=True)
    selected_rows: list[dict[str, Any]] = []
    for row in ordered:
        if not any(_weights_key(row["weights"]) == _weights_key(existing["weights"]) for existing in selected_rows):
            selected_rows.append(row)
        if len(selected_rows) >= 5:
            break

    loo_top1 = 0
    loo_top2 = 0
    loo_pix1 = 0.0
    loo_pix2 = 0.0
    selected_counter: Counter[str] = Counter()
    if item_order and rows:
        for idx, _task_key in enumerate(item_order):
            best = max(
                rows,
                key=lambda row: (
                    row["top2_count"] - row["top2_flags"][idx],
                    row["pixel_top2"] * row["items"] - row["pixel_top2_values"][idx],
                    row["top1_count"] - row["top1_flags"][idx],
                ),
            )
            selected_counter[best["label"]] += 1
            loo_top1 += int(best["top1_flags"][idx])
            loo_top2 += int(best["top2_flags"][idx])
            loo_pix1 += float(best["pixel_top1_values"][idx])
            loo_pix2 += float(best["pixel_top2_values"][idx])

    selected_methods: dict[str, tuple[Any, ...]] = {}
    for idx, row in enumerate(selected_rows, start=1):
        selected_methods[f"sweep_global_{idx}_{row['label']}"] = ("linear", False, False, 0.0, 0.0, row["weights"])

    compact_rows = [
        {
            "label": row["label"],
            "weights": row["weights"],
            "items": row["items"],
            "top1_count": row["top1_count"],
            "top2_count": row["top2_count"],
            "top_max_count": row["top_max_count"],
            "pixel_top1": row["pixel_top1"],
            "pixel_top2": row["pixel_top2"],
        }
        for row in ordered[:10]
    ]
    loo_items = len(item_order)
    sweep = {
        "weight_grid_size": len(rows),
        "top_global": compact_rows,
        "loo": {
            "items": loo_items,
            "top1_count": loo_top1,
            "top2_count": loo_top2,
            "pixel_top1": (loo_pix1 / loo_items) if loo_items else 0.0,
            "pixel_top2": (loo_pix2 / loo_items) if loo_items else 0.0,
            "selected_weight_labels": dict(selected_counter.most_common(10)),
        },
    }
    return selected_methods, sweep


def _rank_of_candidate(candidates: list[Candidate], target: Candidate, key_name: str) -> int:
    if key_name == "vote":
        ranked = sorted(candidates, key=_vote_key)
    elif key_name == "nll_avg":
        ranked = sorted(candidates, key=lambda cand: (math.inf if cand.nll_avg is None else cand.nll_avg, cand.original_rank))
    elif key_name == "nll_sum":
        ranked = sorted(candidates, key=lambda cand: (math.inf if cand.nll_sum is None else cand.nll_sum, cand.original_rank))
    elif key_name == "soft_penalty":
        ranked = sorted(candidates, key=lambda cand: (cand.soft_penalty, cand.original_rank))
    else:
        ranked = sorted(candidates, key=lambda cand: cand.original_rank)
    for rank, cand in enumerate(ranked, start=1):
        if cand is target:
            return rank
    return 0


def _correct_candidate_diagnostics(
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    per_item: dict[str, Any],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for task_key, candidates in per_key_candidates.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        vote_row = (per_item.get(task_key) or {}).get("methods", {}).get("vote")
        if not vote_row or not vote_row.get("top_max") or vote_row.get("top2"):
            continue
        correct_cand = next((cand for cand in candidates if cand.grid == correct), None)
        if correct_cand is None:
            continue
        selected_by = [
            name
            for name, row in (per_item.get(task_key) or {}).get("methods", {}).items()
            if row.get("top2")
        ]
        diagnostics.append(
            {
                "task_key": task_key,
                "candidate_count": len(candidates),
                "correct_vote_rank": _rank_of_candidate(candidates, correct_cand, "vote"),
                "correct_first_seen_rank": correct_cand.original_rank,
                "correct_votes": correct_cand.votes,
                "correct_nll_avg": correct_cand.nll_avg,
                "correct_nll_sum": correct_cand.nll_sum,
                "correct_target_tokens": correct_cand.target_tokens,
                "correct_nll_avg_rank": _rank_of_candidate(candidates, correct_cand, "nll_avg"),
                "correct_nll_sum_rank": _rank_of_candidate(candidates, correct_cand, "nll_sum"),
                "correct_soft_penalty": correct_cand.soft_penalty,
                "correct_soft_penalty_rank": _rank_of_candidate(candidates, correct_cand, "soft_penalty"),
                "symbolic_rejected": bool(correct_cand.rejected_by),
                "strict_symbolic_rejected": bool(correct_cand.strict_rejected_by),
                "rejected_by": correct_cand.rejected_by,
                "strict_rejected_by": correct_cand.strict_rejected_by,
                "soft_flags": correct_cand.soft_flags,
                "static_features": correct_cand.static_features,
                "selected_by_top2_methods": selected_by,
                "selected_by_top2_method_count": len(selected_by),
            }
        )
    return sorted(diagnostics, key=lambda row: row["correct_vote_rank"])


def _write_markdown(path: Path, output: dict[str, Any]) -> None:
    summary = output["summary"]
    ordered = sorted(
        summary.items(),
        key=lambda item: (item[1]["top2_count"], item[1]["pixel_top2"], item[1]["top1_count"]),
        reverse=True,
    )
    lines = [
        "# CodeT5 Post-Hoc Likelihood Rerank",
        "",
        f"- Run log: `{output['run_log']}`",
        f"- Model: `{output['model_path']}`",
        f"- Candidate items: {output['candidate_stats']['items']}",
        f"- Unique candidates: {output['candidate_stats']['unique_candidates']}",
        f"- Symbolic rejects: {output['candidate_stats']['symbolic_rejected_candidates']}",
        f"- Strict symbolic rejects: {output['candidate_stats'].get('strict_symbolic_rejected_candidates', 0)}",
        f"- Soft symbolic flagged: {output['candidate_stats'].get('soft_symbolic_flagged_candidates', 0)}",
        "",
        "| method | top1 | top2 | top-max | pix top1 | pix top2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in ordered:
        n = row["items"]
        lines.append(
            f"| {name} | {row['top1_count']}/{n} | {row['top2_count']}/{n} | "
            f"{row['top_max_count']}/{n} | {row['pixel_top1']:.3f} | {row['pixel_top2']:.3f} |"
        )
    feature_sweep = output.get("feature_sweep") or {}
    if feature_sweep:
        lines.extend(
            [
                "",
                "## Feature Sweep",
                "",
                f"- Weight grid: {feature_sweep.get('weight_grid_size', 0)} rank-normalized linear combinations",
            ]
        )
        loo = feature_sweep.get("loo") or {}
        if loo:
            n = loo.get("items", 0)
            lines.append(
                f"- Leave-one-item-out selected weights: top1 {loo.get('top1_count', 0)}/{n}, "
                f"top2 {loo.get('top2_count', 0)}/{n}, pix top2 {loo.get('pixel_top2', 0.0):.3f}"
            )
        top_global = feature_sweep.get("top_global") or []
        if top_global:
            lines.extend(
                [
                    "",
                    "| sweep label | top1 | top2 | top-max | pix top1 | pix top2 | weights |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for row in top_global[:5]:
                n = row["items"]
                weights = ", ".join(f"{feature}={weight:g}" for feature, weight in _weights_key(row["weights"]))
                lines.append(
                    f"| {row['label']} | {row['top1_count']}/{n} | {row['top2_count']}/{n} | "
                    f"{row['top_max_count']}/{n} | {row['pixel_top1']:.3f} | {row['pixel_top2']:.3f} | {weights} |"
                )
    diagnostics = output.get("correct_candidate_diagnostics") or []
    if diagnostics:
        lines.extend(
            [
                "",
                "## Top-Max Not Vote-Top2 Diagnostics",
                "",
                "| task | vote rank | votes | NLL avg rank | NLL sum rank | soft penalty | rejected | strict rejected | selected by top2 methods |",
                "|---|---:|---:|---:|---:|---:|---|---|---:|",
            ]
        )
        for row in diagnostics:
            lines.append(
                f"| {row['task_key']} | {row['correct_vote_rank']} | {row['correct_votes']} | "
                f"{row['correct_nll_avg_rank']} | {row['correct_nll_sum_rank']} | "
                f"{row['correct_soft_penalty']:.2f} | {row['symbolic_rejected']} | "
                f"{row['strict_symbolic_rejected']} | {row['selected_by_top2_method_count']} |"
            )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-log", required=True, type=Path)
    parser.add_argument("--challenges", required=True, type=Path)
    parser.add_argument("--solutions", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--summary-md", required=True, type=Path)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-input-length", type=int, default=4096)
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--progress-interval", type=int, default=5000)
    args = parser.parse_args()

    run_log = _load_json(args.run_log)
    challenges = _load_json(args.challenges)
    solutions = _load_json(args.solutions)
    vote_metadata = (((run_log.get("scoring_results") or {}).get("vote_metadata")) or {})
    if not vote_metadata:
        raise SystemExit(f"No vote_metadata found in {args.run_log}")
    if not args.model_path.exists():
        raise SystemExit(f"Model path does not exist: {args.model_path}")

    per_key_candidates: dict[str, list[Candidate]] = {}
    task_prompts: dict[str, str] = {}
    candidate_stats = defaultdict(int)
    for task_key, metadata in vote_metadata.items():
        task_id, item_index = _split_task_key(task_key)
        task = _single_item_task(challenges, task_id, item_index)
        candidates = _candidate_pool(task, metadata, args.symbolic_rules)
        if not candidates:
            continue
        per_key_candidates[task_key] = candidates
        prompt = makeprompt(task, style="legacy") if task is not None else ""
        task_prompts[task_key] = prompt
        candidate_stats["items"] += 1
        candidate_stats["unique_candidates"] += len(candidates)
        candidate_stats["symbolic_rejected_candidates"] += sum(1 for cand in candidates if cand.rejected_by)
        candidate_stats["strict_symbolic_rejected_candidates"] += sum(1 for cand in candidates if cand.strict_rejected_by)
        candidate_stats["soft_symbolic_flagged_candidates"] += sum(1 for cand in candidates if cand.soft_flags)

    model, tokenizer, device = _load_model(args.model_path)
    print(
        f"Scoring {candidate_stats['unique_candidates']} candidates across "
        f"{candidate_stats['items']} items on {device} with batch_size={args.batch_size}"
    )

    batch_prompts: list[str] = []
    batch_targets: list[str] = []
    batch_refs: list[Candidate] = []
    adaptive_batch_size = max(1, args.batch_size)
    scored_candidates = 0
    progress_interval = max(1, args.progress_interval)

    def flush() -> None:
        nonlocal adaptive_batch_size, scored_candidates
        if not batch_refs:
            return
        current_size = len(batch_refs)

        def record_oom(failed_size: int, retry_size: int) -> None:
            nonlocal adaptive_batch_size
            if failed_size >= adaptive_batch_size:
                adaptive_batch_size = max(1, min(adaptive_batch_size, retry_size))
                print(f"[posthoc] Lowered future batch_size to {adaptive_batch_size}", flush=True)

        scores = _score_batch_adaptive(
            model,
            tokenizer,
            batch_prompts,
            batch_targets,
            device,
            max_input_length=args.max_input_length,
            max_target_length=args.max_target_length,
            oom_callback=record_oom,
        )
        for cand, (nll_sum, nll_avg, tokens) in zip(batch_refs, scores, strict=False):
            cand.nll_sum = nll_sum
            cand.nll_avg = nll_avg
            cand.target_tokens = tokens
        scored_candidates += current_size
        if scored_candidates == candidate_stats["unique_candidates"] or scored_candidates % progress_interval < current_size:
            print(
                f"[posthoc] Scored {scored_candidates}/{candidate_stats['unique_candidates']} candidates",
                flush=True,
            )
        batch_prompts.clear()
        batch_targets.clear()
        batch_refs.clear()

    for task_key, candidates in per_key_candidates.items():
        prompt = task_prompts[task_key]
        for candidate in candidates:
            batch_prompts.append(prompt)
            batch_targets.append(_target_text(candidate.grid))
            batch_refs.append(candidate)
            if len(batch_refs) >= adaptive_batch_size:
                flush()
    flush()

    feature_rows = _feature_rows_by_key(per_key_candidates)

    methods: dict[str, tuple[Any, ...]] = {
        "vote": ("vote", False, False, 0.0, 0.0),
        "symbolic_vote": ("vote", True, False, 0.0, 0.0),
        "strict_symbolic_vote": ("vote", False, True, 0.0, 0.0),
        "kgmon": ("kgmon", False, False, 0.0, 0.0),
        "symbolic_kgmon": ("kgmon", True, False, 0.0, 0.0),
        "strict_symbolic_kgmon": ("kgmon", False, True, 0.0, 0.0),
        "full_probmul_3": ("full_probmul_3", False, False, 0.0, 0.0),
        "symbolic_full_probmul_3": ("full_probmul_3", True, False, 0.0, 0.0),
        "strict_symbolic_full_probmul_3": ("full_probmul_3", False, True, 0.0, 0.0),
        "nll_avg": ("nll_avg", False, False, 0.0, 0.0),
        "symbolic_nll_avg": ("nll_avg", True, False, 0.0, 0.0),
        "strict_symbolic_nll_avg": ("nll_avg", False, True, 0.0, 0.0),
    }
    for weight in (0.05, 0.1, 0.25, 0.5, 1.0):
        label = str(weight).replace(".", "p")
        methods[f"nll_vote_w{label}"] = ("nll_vote", False, False, weight, 0.0)
        methods[f"symbolic_nll_vote_w{label}"] = ("nll_vote", True, False, weight, 0.0)
        methods[f"strict_symbolic_nll_vote_w{label}"] = ("nll_vote", False, True, weight, 0.0)
        for soft_scale in (0.05, 0.1, 0.25):
            soft_label = str(soft_scale).replace(".", "p")
            methods[f"soft_nll_vote_w{label}_s{soft_label}"] = ("nll_vote", False, False, weight, soft_scale)
            methods[f"strict_soft_nll_vote_w{label}_s{soft_label}"] = ("nll_vote", False, True, weight, soft_scale)
    for weight in (0.25, 0.5, 1.0, 2.0):
        label = str(weight).replace(".", "p")
        methods[f"fusion_a{label}"] = ("rank_fusion", False, False, weight, 0.0)
        methods[f"symbolic_fusion_a{label}"] = ("rank_fusion", True, False, weight, 0.0)
        methods[f"strict_symbolic_fusion_a{label}"] = ("rank_fusion", False, True, weight, 0.0)

    manual_linear_methods = {
        "linear_vote_nll_avg": {"vote_rank": 1.0, "nll_avg": 1.0},
        "linear_kgmon_soft": {"kgmon_rank": 1.0, "soft_penalty": 0.25},
        "linear_kgmon_nll_avg": {"kgmon_rank": 1.0, "nll_avg": 0.5},
        "linear_vote_inv_nll_avg": {"vote_rank": 1.0, "nll_avg": -1.0},
        "linear_vote_nll_sum": {"vote_rank": 1.0, "nll_sum": 1.0},
        "linear_vote_logvotes": {"vote_rank": 1.0, "neg_log_votes": 0.5},
        "linear_vote_symbolic_shape": {
            "vote_rank": 1.0,
            "soft_penalty": 0.5,
            "symbolic_rejected": 1.0,
            "strict_rejected": 1.0,
            "shape_prior": 0.5,
            "size_prior": 0.5,
            "color_prior": 0.5,
        },
        "linear_vote_nll_symbolic_shape": {
            "vote_rank": 1.0,
            "nll_avg": 0.5,
            "soft_penalty": 0.5,
            "symbolic_rejected": 1.0,
            "strict_rejected": 1.0,
            "shape_prior": 0.5,
            "size_prior": 0.5,
            "color_prior": 0.5,
        },
    }
    for name, weights in manual_linear_methods.items():
        methods[name] = ("linear", False, False, 0.0, 0.0, weights)

    sweep_methods, feature_sweep = _run_feature_sweep(per_key_candidates, solutions, feature_rows)
    methods.update(sweep_methods)

    summary, per_item = _evaluate(per_key_candidates, solutions, methods, feature_rows=feature_rows)
    correct_candidate_diagnostics = _correct_candidate_diagnostics(per_key_candidates, solutions, per_item)
    output = {
        "run_log": str(args.run_log),
        "model_path": str(args.model_path),
        "challenges": str(args.challenges),
        "solutions": str(args.solutions),
        "candidate_stats": dict(candidate_stats),
        "feature_sweep": feature_sweep,
        "summary": summary,
        "per_item": per_item,
        "correct_candidate_diagnostics": correct_candidate_diagnostics,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2))
    args.summary_md.parent.mkdir(parents=True, exist_ok=True)
    _write_markdown(args.summary_md, output)
    print(args.summary_md.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
