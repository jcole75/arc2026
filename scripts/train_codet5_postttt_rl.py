#!/usr/bin/env python3
"""Support-only post-TTT verifier and group-relative RL for CodeT5.

The trainer never reads ARC evaluation solutions.  Supervision is constructed
only by holding out one *training demonstration* at a time, applying a
deterministic task-consistent D4/color transformation, and asking the model to
recover the held-out demonstration output from the remaining demonstrations.

Two modes are provided:

``verifier``
    Sample frozen-policy rollout groups and train a small correctness head on
    target-independent candidate features.  This is a cheap test of whether
    post-TTT candidates can be reranked before changing the generator.

``grpo``
    Continue the exact post-TTT checkpoint with either sequence-level or true
    cell/token-level group-relative policy updates, a frozen-reference KL
    penalty, and a supervised-loss mix.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.grid_utils import (
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    output_to_grid,
)


Grid = list[list[int]]


@dataclass(frozen=True)
class SupportRecord:
    task_id: str
    heldout_index: int
    transform_index: int
    color_seed: int
    prompt: str
    target_text: str
    target_grid: Grid


@dataclass(frozen=True)
class Candidate:
    text: str
    token_ids: list[int]
    parsed_grid: Grid | None
    exact: bool
    dimensions_correct: bool
    cell_accuracy: float
    reward: float
    mean_log_prob: float
    min_log_prob: float
    token_log_probs: list[float] | None = None


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _grid_tuple(grid: Grid | None) -> tuple[tuple[int, ...], ...] | None:
    if not is_grid(grid):
        return None
    return tuple(tuple(int(v) for v in row) for row in grid)


def _transpose(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid, strict=True)]


def _rotate90(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1], strict=True)]


def _d4(grid: Grid, transform_index: int) -> Grid:
    transformed = [list(row) for row in grid]
    if transform_index >= 4:
        transformed = _transpose(transformed)
    for _ in range(transform_index % 4):
        transformed = _rotate90(transformed)
    return transformed


def _color_permutation(seed: int) -> list[int]:
    rng = random.Random(seed)
    colors = list(range(10))
    rng.shuffle(colors)
    return colors


def _transform_grid(grid: Grid, transform_index: int, color_seed: int) -> Grid:
    permutation = _color_permutation(color_seed)
    return [
        [permutation[int(value)] for value in row]
        for row in _d4(grid, transform_index % 8)
    ]


def _inverse_d4(grid: Grid, transform_index: int) -> Grid:
    """Invert the repository's D4 transform, including rectangular grids."""

    for inverse_index in range(8):
        candidate = _d4(grid, inverse_index)
        if _d4(candidate, transform_index % 8) == grid:
            return candidate
    raise ValueError(f"could not invert D4 transform {transform_index}")


def _inverse_transform_grid(
    grid: Grid, transform_index: int, color_seed: int
) -> Grid:
    permutation = _color_permutation(color_seed)
    inverse_colors = {mapped: original for original, mapped in enumerate(permutation)}
    uncolored = [
        [inverse_colors[int(value)] for value in row]
        for row in grid
    ]
    return _inverse_d4(uncolored, transform_index)


def _target_text(grid: Grid) -> str:
    return " " + output_prefix(grid) + grid_to_string(grid) + "."


def build_support_records(
    challenge_path: Path,
    *,
    transforms_per_holdout: int,
    seed: int,
) -> list[SupportRecord]:
    challenges = json.loads(challenge_path.read_text())
    records: list[SupportRecord] = []
    for task_id, task in sorted(challenges.items()):
        train_examples = list(task.get("train", []) or [])
        valid = [
            example
            for example in train_examples
            if is_grid(example.get("input")) and is_grid(example.get("output"))
        ]
        if len(valid) < 2:
            continue
        for heldout_index, heldout in enumerate(valid):
            for transform_index in range(transforms_per_holdout):
                d4_index = transform_index % 8
                color_round = transform_index // 8
                color_seed = seed + 1_000_003 * color_round + 1009 * heldout_index
                supports = []
                for support_index, support in enumerate(valid):
                    if support_index == heldout_index:
                        continue
                    supports.append(
                        {
                            "input": _transform_grid(
                                support["input"], d4_index, color_seed
                            ),
                            "output": _transform_grid(
                                support["output"], d4_index, color_seed
                            ),
                        }
                    )
                target_input = _transform_grid(
                    heldout["input"], d4_index, color_seed
                )
                target_grid = _transform_grid(
                    heldout["output"], d4_index, color_seed
                )
                prompt_task = {
                    "train": supports,
                    "test": [{"input": target_input}],
                }
                prompt = makeprompt(prompt_task, style="legacy").rstrip() + " "
                records.append(
                    SupportRecord(
                        task_id=str(task_id),
                        heldout_index=heldout_index,
                        transform_index=transform_index,
                        color_seed=color_seed,
                        prompt=prompt,
                        target_text=_target_text(target_grid),
                        target_grid=target_grid,
                    )
                )
    return records


def split_records(
    records: Sequence[SupportRecord], *, validation_modulus: int = 5
) -> tuple[list[SupportRecord], list[SupportRecord]]:
    train, validation = [], []
    for record in records:
        bucket = (
            record.transform_index + 3 * record.heldout_index
        ) % validation_modulus
        (validation if bucket == 0 else train).append(record)
    return train, validation


def group_records_by_semantic_item(
    records: Sequence[SupportRecord],
) -> list[list[SupportRecord]]:
    groups: dict[tuple[str, int], list[SupportRecord]] = {}
    for record in records:
        groups.setdefault((record.task_id, record.heldout_index), []).append(record)
    return [
        sorted(group, key=lambda record: record.transform_index)
        for _, group in sorted(groups.items())
    ]


def score_grid(candidate: Grid | None, target: Grid) -> tuple[bool, bool, float, float]:
    if not is_grid(candidate):
        return False, False, 0.0, -0.25
    dimensions_correct = (
        len(candidate) == len(target)
        and len(candidate[0]) == len(target[0])
    )
    if not dimensions_correct:
        return False, False, 0.0, 0.0
    total = len(target) * len(target[0])
    correct = sum(
        int(candidate[row][col] == target[row][col])
        for row in range(len(target))
        for col in range(len(target[0]))
    )
    cell_accuracy = correct / max(total, 1)
    exact = correct == total
    reward = 2.0 * float(exact) + 0.5 + 0.5 * cell_accuracy
    return exact, True, cell_accuracy, reward


def _normalize_group(values: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
    standard_deviation = values.std(dim=dim, unbiased=False, keepdim=True)
    return (values - values.mean(dim=dim, keepdim=True)) / standard_deviation.clamp_min(1e-4)


def _decoded_token_spans(tokenizer, token_ids: Sequence[int]) -> tuple[str, list[tuple[int, int]]]:
    """Decode tokens independently and return their character spans.

    CodeT5 uses byte-level BPE and may merge several grid digits into one
    token.  Independent decoding preserves the leading-space marker and lets
    one policy token receive the mean advantage of every cell it emitted.
    """

    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for token_id in token_ids:
        if int(token_id) in special_ids:
            piece = ""
        else:
            piece = tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        pieces.append(piece)
        spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    return "".join(pieces), spans


def _grid_cell_character_spans(text: str, target: Grid) -> list[tuple[int, int]] | None:
    """Locate canonical serialized output cells after the four prefix fields."""

    primary = text.split(".", 1)[0]
    fields = list(re.finditer(r"\S+", primary))
    height, width = len(target), len(target[0])
    rows = fields[4:]
    if len(rows) != height:
        return None
    spans: list[tuple[int, int]] = []
    for row in rows:
        value = row.group(0)
        if len(value) != width or not value.isdigit():
            return None
        spans.extend((row.start() + column, row.start() + column + 1) for column in range(width))
    return spans


def token_cell_indices(tokenizer, candidate: Candidate, target: Grid) -> list[list[int]]:
    """Map each generated policy token to the flattened output cells it emits."""

    text, token_spans = _decoded_token_spans(tokenizer, candidate.token_ids)
    cell_spans = _grid_cell_character_spans(text, target)
    mapping: list[list[int]] = [[] for _ in candidate.token_ids]
    if cell_spans is None:
        return mapping
    for token_index, (token_start, token_end) in enumerate(token_spans):
        if token_start == token_end:
            continue
        mapping[token_index] = [
            cell_index
            for cell_index, (cell_start, cell_end) in enumerate(cell_spans)
            if token_start < cell_end and cell_start < token_end
        ]
    return mapping


def cell_level_advantages(
    candidates: Sequence[Candidate],
    target: Grid,
    tokenizer,
    *,
    global_coef: float,
    cell_coef: float,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Build localized token advantages from group-relative cell correctness.

    Parse/dimension validity and the exact-grid bonus are global.  Individual
    cell correctness is normalized across rollouts independently for each grid
    coordinate and applied only to tokens whose character span emitted that
    coordinate.
    """

    device = torch.device("cpu")
    cell_count = len(target) * len(target[0])
    global_rewards = []
    cell_rewards = torch.zeros((len(candidates), cell_count), dtype=torch.float32)
    for candidate_index, candidate in enumerate(candidates):
        if not is_grid(candidate.parsed_grid):
            global_rewards.append(-0.25)
            continue
        if not candidate.dimensions_correct:
            global_rewards.append(0.0)
            continue
        global_rewards.append(0.5 + 2.0 * float(candidate.exact))
        flat_candidate = [value for row in candidate.parsed_grid for value in row]
        flat_target = [value for row in target for value in row]
        cell_rewards[candidate_index] = torch.tensor(
            [float(value == expected) for value, expected in zip(flat_candidate, flat_target, strict=True)]
        )
    global_advantages = _normalize_group(torch.tensor(global_rewards, dtype=torch.float32), dim=0)
    cell_advantages = _normalize_group(cell_rewards, dim=0)
    token_advantages: list[torch.Tensor] = []
    mapped_cell_tokens = mapped_cells = active_tokens = 0
    for candidate_index, candidate in enumerate(candidates):
        mapping = token_cell_indices(tokenizer, candidate, target)
        advantages = torch.full(
            (len(candidate.token_ids),),
            global_coef * global_advantages[candidate_index],
            dtype=torch.float32,
            device=device,
        )
        for token_index, cell_indices in enumerate(mapping):
            if not cell_indices:
                continue
            advantages[token_index] += cell_coef * cell_advantages[
                candidate_index, cell_indices
            ].mean()
            mapped_cell_tokens += 1
            mapped_cells += len(cell_indices)
        active_tokens += sum(
            int(token_id not in set(getattr(tokenizer, "all_special_ids", []) or []))
            for token_id in candidate.token_ids
        )
        token_advantages.append(advantages)
    metrics = {
        "mapped_cell_tokens": float(mapped_cell_tokens),
        "mapped_cells": float(mapped_cells),
        "cell_count_per_group": float(cell_count * len(candidates)),
        "mapped_token_fraction": mapped_cell_tokens / max(active_tokens, 1),
        "cell_reward_mean": float(cell_rewards.mean().item()),
        "global_reward_mean": float(torch.tensor(global_rewards).mean().item()),
    }
    return token_advantages, metrics


def _token_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    token_log_probs = logits.log_softmax(dim=-1).gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(~mask, 0.0)
    lengths = mask.sum(dim=-1).clamp_min(1)
    return token_log_probs, lengths


def normalized_masked_sum(
    values: torch.Tensor,
    mask: torch.Tensor,
    total_count: int,
) -> torch.Tensor:
    """Normalize a microbatch sum by the full logical batch token count."""

    if total_count < 1:
        raise ValueError("total_count must be positive")
    return values.masked_select(mask).sum() / total_count


def _encode_targets(tokenizer, texts: Sequence[str], device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=800,
        return_tensors="pt",
    )
    labels = encoded["input_ids"].to(device)
    labels = labels.masked_fill(labels.eq(tokenizer.pad_token_id), -100)
    return {"labels": labels}


@contextmanager
def mc_dropout_rollout_mode(
    model: nn.Module,
    *,
    enabled: bool,
    dropout_rate: float | None = None,
):
    """Enable full-model MC dropout without breaking cached generation.

    T5 disables the autoregressive cache when gradient checkpointing and
    training mode are both active. MC-dropout rollouts need training mode,
    so suspend gradient checkpointing only for generation and restore every
    affected flag and dropout rate exactly afterward.
    """

    training_states = [(module, bool(module.training)) for module in model.modules()]
    checkpointing_states = [
        (module, bool(module.gradient_checkpointing))
        for module in model.modules()
        if hasattr(module, "gradient_checkpointing")
    ]
    dropout_module_states = [
        (module, float(module.p))
        for module in model.modules()
        if isinstance(module, nn.Dropout)
    ]
    float_dropout_states = [
        (module, float(module.dropout))
        for module in model.modules()
        if isinstance(getattr(module, "dropout", None), float)
    ]
    try:
        if enabled:
            for module, _ in checkpointing_states:
                module.gradient_checkpointing = False
            if dropout_rate is not None:
                for module, _ in dropout_module_states:
                    module.p = dropout_rate
                for module, _ in float_dropout_states:
                    module.dropout = dropout_rate
            model.train()
        else:
            model.eval()
        yield
    finally:
        for module, dropout in dropout_module_states:
            module.p = dropout
        for module, dropout in float_dropout_states:
            module.dropout = dropout
        for module, training in training_states:
            module.training = training
        for module, checkpointing in checkpointing_states:
            module.gradient_checkpointing = checkpointing


def generated_policy_token_ids(
    generated: torch.Tensor, generation_logits: torch.Tensor
) -> torch.Tensor:
    """Return only generated tokens that have corresponding rollout logits."""

    if generated.ndim != 2 or generation_logits.ndim != 3:
        raise ValueError("generated must be rank 2 and generation_logits rank 3")
    generated_steps = generation_logits.shape[1]
    if generated_steps < 1 or generated_steps > generated.shape[1]:
        raise ValueError("generation logits do not align with generated sequences")
    return generated[:, -generated_steps:]


@torch.no_grad()
def generate_group(
    model,
    tokenizer,
    record: SupportRecord,
    *,
    group_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    device: torch.device,
    mc_dropout: bool = False,
    mc_dropout_rate: float | None = None,
) -> list[Candidate]:
    encoded = tokenizer(
        record.prompt,
        truncation=True,
        max_length=3200,
        return_tensors="pt",
    ).to(device)
    with mc_dropout_rollout_mode(
        model,
        enabled=mc_dropout,
        dropout_rate=mc_dropout_rate,
    ):
        generated_output = model.generate(
            **encoded,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=group_size,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=False,
            output_logits=True,
        )
    generated = generated_output.sequences
    raw_generation_logits = torch.stack(generated_output.logits, dim=1)
    selected_ids = generated_policy_token_ids(generated, raw_generation_logits)
    labels = selected_ids.masked_fill(selected_ids.eq(tokenizer.pad_token_id), -100)
    token_log_probs = raw_generation_logits.log_softmax(dim=-1).gather(
        -1, selected_ids.unsqueeze(-1)
    ).squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(labels.eq(-100), 0.0)
    lengths = labels.ne(-100).sum(dim=-1).clamp_min(1)
    mean_log_probs = token_log_probs.sum(-1) / lengths
    masked_min = token_log_probs.masked_fill(labels.eq(-100), float("inf"))
    min_log_probs = masked_min.min(-1).values
    decoded = tokenizer.batch_decode(selected_ids, skip_special_tokens=True)
    candidates = []
    for index, text in enumerate(decoded):
        parsed = output_to_grid(text)
        exact, dimensions_correct, cell_accuracy, reward = score_grid(
            parsed, record.target_grid
        )
        candidates.append(
            Candidate(
                text=text,
                token_ids=[int(v) for v in selected_ids[index].tolist()],
                parsed_grid=parsed if is_grid(parsed) else None,
                exact=exact,
                dimensions_correct=dimensions_correct,
                cell_accuracy=cell_accuracy,
                reward=reward,
                mean_log_prob=float(mean_log_probs[index].item()),
                min_log_prob=float(min_log_probs[index].item()),
                token_log_probs=[float(value) for value in token_log_probs[index].tolist()],
            )
        )
    return candidates


def generate_multiview_group(
    model,
    tokenizer,
    records: Sequence[SupportRecord],
    *,
    group_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    device: torch.device,
    mc_dropout: bool,
    mc_dropout_rate: float | None,
) -> list[list[Candidate]]:
    """Generate one candidate group for each augmented view."""

    return [
        generate_group(
            model,
            tokenizer,
            record,
            group_size=group_size,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            device=device,
            mc_dropout=mc_dropout,
            mc_dropout_rate=mc_dropout_rate,
        )
        for record in records
    ]


def generalization_bundle_rewards(
    records: Sequence[SupportRecord],
    view_candidates: Sequence[Sequence[Candidate]],
    *,
    minimum_weight: float,
    consistency_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Score each rollout index across several equivalent augmented views."""

    if len(records) != len(view_candidates) or not records:
        raise ValueError("records and candidate views must be non-empty and aligned")
    group_size = len(view_candidates[0])
    if any(len(group) != group_size for group in view_candidates):
        raise ValueError("all augmented views must have the same rollout group size")
    bundle_rewards = []
    consistencies = []
    mean_view_rewards = []
    minimum_view_rewards = []
    for rollout_index in range(group_size):
        candidates = [
            view_candidates[view_index][rollout_index]
            for view_index in range(len(records))
        ]
        rewards = [candidate.reward for candidate in candidates]
        canonical = []
        for record, candidate in zip(records, candidates, strict=True):
            if not is_grid(candidate.parsed_grid):
                continue
            canonical.append(
                _grid_tuple(
                    _inverse_transform_grid(
                        candidate.parsed_grid,
                        record.transform_index,
                        record.color_seed,
                    )
                )
            )
        consistency = (
            max(Counter(canonical).values()) / len(records)
            if canonical
            else 0.0
        )
        mean_reward = sum(rewards) / len(rewards)
        minimum_reward = min(rewards)
        bundle_rewards.append(
            mean_reward
            + minimum_weight * minimum_reward
            + consistency_weight * consistency
        )
        consistencies.append(consistency)
        mean_view_rewards.append(mean_reward)
        minimum_view_rewards.append(minimum_reward)
    return torch.tensor(bundle_rewards, dtype=torch.float32), {
        "generalization_reward_mean": sum(bundle_rewards) / max(len(bundle_rewards), 1),
        "view_reward_mean": sum(mean_view_rewards) / max(len(mean_view_rewards), 1),
        "view_reward_min_mean": sum(minimum_view_rewards) / max(len(minimum_view_rewards), 1),
        "canonical_consistency_mean": sum(consistencies) / max(len(consistencies), 1),
    }


def candidate_features(candidates: Sequence[Candidate]) -> torch.Tensor:
    counts = Counter(_grid_tuple(candidate.parsed_grid) for candidate in candidates)
    rows = []
    for candidate in candidates:
        grid = candidate.parsed_grid
        height = len(grid) if is_grid(grid) else 0
        width = len(grid[0]) if is_grid(grid) else 0
        rows.append(
            [
                candidate.mean_log_prob,
                candidate.min_log_prob,
                min(len(candidate.token_ids), 800) / 800.0,
                float(is_grid(grid)),
                height / 30.0,
                width / 30.0,
                counts[_grid_tuple(grid)] / max(len(candidates), 1),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


class CorrectnessHead(nn.Module):
    def __init__(self, feature_count: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_count),
            nn.Linear(feature_count, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    positives = [score for label, score in zip(labels, scores, strict=True) if label]
    negatives = [score for label, score in zip(labels, scores, strict=True) if not label]
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def collect_rollouts(
    model,
    tokenizer,
    records: Sequence[SupportRecord],
    args,
    device: torch.device,
) -> list[dict[str, Any]]:
    output = []
    for index, record in enumerate(records):
        candidates = generate_group(
            model,
            tokenizer,
            record,
            group_size=args.group_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        output.append(
            {
                "record": asdict(record),
                "features": candidate_features(candidates).tolist(),
                "candidates": [asdict(candidate) for candidate in candidates],
            }
        )
        if (index + 1) % 10 == 0:
            print(f"[rollout] {index + 1}/{len(records)}", flush=True)
    return output


def train_verifier(args, model, tokenizer, train_records, validation_records, device):
    rng = random.Random(args.seed)
    train_sample = rng.sample(train_records, min(args.verifier_train_prompts, len(train_records)))
    validation_sample = rng.sample(
        validation_records,
        min(args.verifier_validation_prompts, len(validation_records)),
    )
    model.eval()
    train_rollouts = collect_rollouts(model, tokenizer, train_sample, args, device)
    validation_rollouts = collect_rollouts(
        model, tokenizer, validation_sample, args, device
    )
    rollout_path = args.output_dir / "verifier_rollouts.json"
    _json_dump(
        rollout_path,
        {"train": train_rollouts, "validation": validation_rollouts},
    )

    x_train = torch.cat(
        [torch.tensor(group["features"], dtype=torch.float32) for group in train_rollouts]
    ).to(device)
    y_train = torch.tensor(
        [
            float(candidate["exact"])
            for group in train_rollouts
            for candidate in group["candidates"]
        ],
        device=device,
    )
    head = CorrectnessHead(x_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.verifier_lr, weight_decay=0.01)
    positives = float(y_train.sum().item())
    negatives = float(y_train.numel() - positives)
    positive_weight = torch.tensor(
        [negatives / max(positives, 1.0)], device=device
    )
    for epoch in range(args.verifier_epochs):
        permutation = torch.randperm(x_train.shape[0], device=device)
        for start in range(0, x_train.shape[0], 128):
            index = permutation[start : start + 128]
            logits = head(x_train[index])
            loss = F.binary_cross_entropy_with_logits(
                logits, y_train[index], pos_weight=positive_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    labels, scores = [], []
    selected_correct = baseline_correct = oracle_correct = 0
    with torch.no_grad():
        for group in validation_rollouts:
            features = torch.tensor(group["features"], device=device)
            group_scores = head(features).sigmoid().cpu().tolist()
            group_labels = [int(candidate["exact"]) for candidate in group["candidates"]]
            labels.extend(group_labels)
            scores.extend(group_scores)
            selected_correct += group_labels[max(range(len(group_scores)), key=group_scores.__getitem__)]
            baseline_index = max(
                range(len(group["candidates"])),
                key=lambda idx: group["candidates"][idx]["mean_log_prob"],
            )
            baseline_correct += group_labels[baseline_index]
            oracle_correct += int(any(group_labels))
    metrics = {
        "validation_candidates": len(labels),
        "validation_groups": len(validation_rollouts),
        "validation_positive_fraction": sum(labels) / max(len(labels), 1),
        "auc": _auc(labels, scores),
        "head_top1_exact": selected_correct / max(len(validation_rollouts), 1),
        "logprob_top1_exact": baseline_correct / max(len(validation_rollouts), 1),
        "oracle_exact": oracle_correct / max(len(validation_rollouts), 1),
    }
    torch.save(
        {"state_dict": head.state_dict(), "feature_count": x_train.shape[1], "metrics": metrics},
        args.output_dir / "correctness_head.pt",
    )
    _json_dump(args.output_dir / "verifier_metrics.json", metrics)
    if args.wandb_project:
        import wandb

        wandb.log({f"verifier/{key}": value for key, value in metrics.items() if value is not None})
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)


def _prepare_policy_batch(tokenizer, record, candidates, device):
    prompts = tokenizer(
        [record.prompt] * len(candidates),
        padding=True,
        truncation=True,
        max_length=3200,
        return_tensors="pt",
    ).to(device)
    max_length = max(len(candidate.token_ids) for candidate in candidates)
    labels = torch.full(
        (len(candidates), max_length),
        int(tokenizer.pad_token_id),
        dtype=torch.long,
        device=device,
    )
    for index, candidate in enumerate(candidates):
        values = torch.tensor(candidate.token_ids, dtype=torch.long, device=device)
        labels[index, : values.numel()] = values
    labels = labels.masked_fill(labels.eq(tokenizer.pad_token_id), -100)
    return prompts, labels


def save_policy_checkpoint(model, tokenizer, output_dir: Path, step: int, metadata: dict):
    target = output_dir / f"step_{step}"
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    _json_dump(target / "postttt_rl_metadata.json", metadata)


@torch.no_grad()
def evaluate_support_policy(model, tokenizer, records, args, device, *, seed: int):
    rng = random.Random(seed)
    sample = rng.sample(records, min(args.milestone_eval_prompts, len(records)))
    model.eval()
    top1 = top2 = oracle = 0
    reward_sum = unique_sum = 0.0
    for record in sample:
        candidates = generate_group(
            model,
            tokenizer,
            record,
            group_size=args.group_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        ranked = sorted(candidates, key=lambda item: item.mean_log_prob, reverse=True)
        top1 += int(ranked[0].exact)
        top2 += int(any(candidate.exact for candidate in ranked[:2]))
        oracle += int(any(candidate.exact for candidate in ranked))
        reward_sum += sum(candidate.reward for candidate in candidates) / len(candidates)
        unique_sum += len({_grid_tuple(candidate.parsed_grid) for candidate in candidates}) / len(candidates)
    denominator = max(len(sample), 1)
    return {
        "prompts": len(sample),
        "top1_exact": top1 / denominator,
        "top2_exact": top2 / denominator,
        "oracle_exact": oracle / denominator,
        "reward_mean": reward_sum / denominator,
        "unique_fraction": unique_sum / denominator,
    }


def train_grpo(args, model, tokenizer, train_records, validation_records, device):
    reference = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    rng = random.Random(args.seed)
    milestones = sorted(set(args.milestones + [args.steps]))
    history = []
    start_time = time.time()
    for step in range(1, args.steps + 1):
        record = train_records[rng.randrange(len(train_records))]
        model.eval()
        candidates = generate_group(
            model,
            tokenizer,
            record,
            group_size=args.group_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        rewards = torch.tensor([candidate.reward for candidate in candidates], device=device)
        reward_std = rewards.std(unbiased=False)
        advantages = _normalize_group(rewards, dim=0)
        prompts, labels = _prepare_policy_batch(
            tokenizer, record, candidates, device
        )
        # Keep dropout disabled so old-policy, recomputed-policy, and
        # frozen-reference probabilities describe the same inference policy.
        # ``eval`` does not disable autograd for trainable parameters.
        model.eval()
        outputs = model(**prompts, labels=labels, use_cache=False)
        token_log_probs, lengths = _token_log_probs(outputs.logits, labels)
        policy_log_probs = token_log_probs.sum(-1) / lengths
        with torch.no_grad():
            ref_outputs = reference(**prompts, labels=labels, use_cache=False)
            ref_token_log_probs, ref_lengths = _token_log_probs(
                ref_outputs.logits, labels
            )
            ref_log_probs = ref_token_log_probs.sum(-1) / ref_lengths
        cell_metrics: dict[str, float] = {}
        if args.credit_assignment == "cell":
            raw_token_advantages, cell_metrics = cell_level_advantages(
                candidates,
                record.target_grid,
                tokenizer,
                global_coef=args.global_advantage_coef,
                cell_coef=args.cell_advantage_coef,
            )
            token_advantages = torch.zeros_like(token_log_probs)
            old_token_log_probs = torch.zeros_like(token_log_probs)
            for candidate_index, candidate in enumerate(candidates):
                count = min(len(candidate.token_ids), token_log_probs.shape[1])
                token_advantages[candidate_index, :count] = raw_token_advantages[
                    candidate_index
                ][:count].to(device=device, dtype=token_log_probs.dtype)
                if candidate.token_log_probs is None:
                    raise RuntimeError("cell-level GRPO requires rollout token log probabilities")
                old_values = torch.tensor(
                    candidate.token_log_probs[:count],
                    device=device,
                    dtype=token_log_probs.dtype,
                )
                old_token_log_probs[candidate_index, : old_values.numel()] = old_values
            token_mask = labels.ne(-100)
            ratio = torch.exp((token_log_probs - old_token_log_probs).clamp(-8, 8))
            clipped_ratio = ratio.clamp(1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
            surrogate = torch.minimum(
                ratio * token_advantages,
                clipped_ratio * token_advantages,
            )
            policy_loss = -surrogate.masked_select(token_mask).mean()
            token_log_ratio_ref = token_log_probs - ref_token_log_probs
            token_kl = torch.exp(-token_log_ratio_ref) + token_log_ratio_ref - 1.0
            kl = token_kl.masked_select(token_mask).mean()
        else:
            old_log_probs = torch.tensor(
                [candidate.mean_log_prob for candidate in candidates], device=device
            )
            ratio = torch.exp((policy_log_probs - old_log_probs).clamp(-8, 8))
            clipped_ratio = ratio.clamp(1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
            policy_loss = -torch.minimum(
                ratio * advantages, clipped_ratio * advantages
            ).mean()
            log_ratio_ref = policy_log_probs - ref_log_probs
            kl = (torch.exp(-log_ratio_ref) + log_ratio_ref - 1.0).mean()
        sft_prompt = tokenizer(
            record.prompt,
            truncation=True,
            max_length=3200,
            return_tensors="pt",
        ).to(device)
        sft_labels = _encode_targets(
            tokenizer, [record.target_text], device
        )["labels"]
        sft_loss = model(
            **sft_prompt, labels=sft_labels, use_cache=False
        ).loss
        loss = policy_loss + args.kl_coef * kl + args.sft_coef * sft_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.max_grad_norm
        )
        optimizer.step()
        row = {
            "step": step,
            "loss": float(loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "kl": float(kl.detach().item()),
            "sft_loss": float(sft_loss.detach().item()),
            "reward_mean": float(rewards.mean().item()),
            "reward_std": float(reward_std.item()),
            "exact_fraction": sum(candidate.exact for candidate in candidates)
            / len(candidates),
            "parsed_candidate_fraction": sum(
                is_grid(candidate.parsed_grid) for candidate in candidates
            ) / len(candidates),
            "dimension_candidate_fraction": sum(
                candidate.dimensions_correct for candidate in candidates
            ) / len(candidates),
            "unique_fraction": len({_grid_tuple(candidate.parsed_grid) for candidate in candidates})
            / len(candidates),
            "grad_norm": float(grad_norm.detach().item()),
            "elapsed_seconds": time.time() - start_time,
            "credit_assignment": args.credit_assignment,
            **cell_metrics,
        }
        history.append(row)
        if step == args.rollout_preflight_steps:
            preflight = rollout_preflight_metrics(history)
            preflight["mc_dropout"] = False
            preflight["mc_dropout_rate"] = None
            _json_dump(args.output_dir / "rollout_preflight.json", preflight)
            _json_dump(args.output_dir / "train_history.json", history)
            print(json.dumps({"rollout_preflight": preflight}, sort_keys=True), flush=True)
            if args.wandb_project:
                import wandb

                wandb.log(
                    {
                        f"preflight/{key}": value
                        for key, value in preflight.items()
                        if isinstance(value, (int, float))
                    },
                    step=step,
                )
            enforce_rollout_preflight(
                preflight,
                min_mapped_step_fraction=args.rollout_min_mapped_step_fraction,
                min_dimension_step_fraction=args.rollout_min_dimension_step_fraction,
                min_active_policy_step_fraction=args.rollout_min_active_policy_step_fraction,
            )
        if step == 1 or step % args.log_every == 0:
            print(json.dumps(row, sort_keys=True), flush=True)
            _json_dump(args.output_dir / "train_history.json", history)
            if args.wandb_project:
                import wandb

                wandb.log({f"rl/{key}": value for key, value in row.items() if key != "step"}, step=step)
        if step in milestones:
            save_policy_checkpoint(
                model,
                tokenizer,
                args.output_dir,
                step,
                {
                    "source_model": str(args.model_path),
                    "challenge_path": str(args.challenge_path),
                    "support_only": True,
                    "steps": step,
                    "seed": args.seed,
                    "group_size": args.group_size,
                    "learning_rate": args.learning_rate,
                    "kl_coef": args.kl_coef,
                    "sft_coef": args.sft_coef,
                    "credit_assignment": args.credit_assignment,
                    "mc_dropout_generation_mode": "full_model_gc_suspended",
                    "policy_token_alignment": "decoder_start_stripped",
                    "global_advantage_coef": args.global_advantage_coef,
                    "cell_advantage_coef": args.cell_advantage_coef,
                },
            )
            validation_metrics = evaluate_support_policy(
                model,
                tokenizer,
                validation_records,
                args,
                device,
                seed=args.seed + step,
            )
            _json_dump(
                args.output_dir / f"step_{step}" / "support_validation_metrics.json",
                validation_metrics,
            )
            print(
                json.dumps(
                    {"step": step, "support_validation": validation_metrics},
                    sort_keys=True,
                ),
                flush=True,
            )
            if args.wandb_project:
                import wandb

                wandb.log(
                    {f"support_validation/{key}": value for key, value in validation_metrics.items()},
                    step=step,
                )
        # The longest ARC prompts can leave several large encoder-attention
        # tensors live until the next loop iteration.  Release them before the
        # next rollout so variable-length batches do not ratchet peak memory.
        del (
            candidates,
            prompts,
            labels,
            outputs,
            token_log_probs,
            policy_log_probs,
            ref_outputs,
            ref_token_log_probs,
            ref_log_probs,
            sft_prompt,
            sft_labels,
            sft_loss,
            loss,
        )
        if device.type == "cuda" and step % 25 == 0:
            torch.cuda.empty_cache()
    _json_dump(args.output_dir / "train_history.json", history)


def rollout_preflight_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Summarize whether early rollouts are parseable and trainable."""

    if not rows:
        raise ValueError("rollout preflight requires at least one row")
    count = len(rows)
    return {
        "steps": float(count),
        "mapped_step_fraction": sum(
            float(row.get("mapped_cells", 0.0)) > 0.0 for row in rows
        ) / count,
        "parsed_step_fraction": sum(
            float(row.get("parsed_candidate_fraction", 0.0)) > 0.0 for row in rows
        ) / count,
        "dimension_step_fraction": sum(
            float(row.get("dimension_candidate_fraction", 0.0)) > 0.0
            for row in rows
        ) / count,
        "active_policy_step_fraction": sum(
            abs(float(row.get("policy_loss", 0.0))) > 1e-8 for row in rows
        ) / count,
        "mean_parsed_candidate_fraction": sum(
            float(row.get("parsed_candidate_fraction", 0.0)) for row in rows
        ) / count,
        "mean_dimension_candidate_fraction": sum(
            float(row.get("dimension_candidate_fraction", 0.0)) for row in rows
        ) / count,
    }


def enforce_rollout_preflight(
    metrics: dict[str, float],
    *,
    min_mapped_step_fraction: float,
    min_dimension_step_fraction: float,
    min_active_policy_step_fraction: float,
) -> None:
    thresholds = {
        "mapped_step_fraction": min_mapped_step_fraction,
        "dimension_step_fraction": min_dimension_step_fraction,
        "active_policy_step_fraction": min_active_policy_step_fraction,
    }
    failures = [
        f"{key}={metrics[key]:.3f} < {minimum:.3f}"
        for key, minimum in thresholds.items()
        if metrics[key] < minimum
    ]
    if failures:
        raise RuntimeError("rollout preflight failed: " + "; ".join(failures))


def train_robust_grpo(
    args, model, tokenizer, train_records, validation_records, device
):
    """GRPO over coupled augmented views and/or MC-dropout behavior samples."""

    reference = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    semantic_groups = [
        group
        for group in group_records_by_semantic_item(train_records)
        if len(group) >= args.augmentation_views
    ]
    if not semantic_groups:
        raise RuntimeError(
            f"no semantic groups have {args.augmentation_views} augmented views"
        )
    rng = random.Random(args.seed)
    milestones = sorted(set(args.milestones + [args.steps]))
    history = []
    start_time = time.time()
    for step in range(1, args.steps + 1):
        semantic_group = semantic_groups[rng.randrange(len(semantic_groups))]
        records = rng.sample(semantic_group, args.augmentation_views)
        model.eval()
        view_candidates = generate_multiview_group(
            model,
            tokenizer,
            records,
            group_size=args.group_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device=device,
            mc_dropout=args.mc_dropout,
            mc_dropout_rate=args.mc_dropout_rate,
        )
        bundle_rewards, generalization_metrics = generalization_bundle_rewards(
            records,
            view_candidates,
            minimum_weight=args.generalization_minimum_weight,
            consistency_weight=args.generalization_consistency_weight,
        )
        bundle_advantages = _normalize_group(bundle_rewards, dim=0)
        optimizer.zero_grad(set_to_none=True)
        policy_losses = []
        kls = []
        sft_losses = []
        behavior_log_differences = []
        cell_metric_totals: Counter[str] = Counter()
        all_candidates = [
            candidate for candidates in view_candidates for candidate in candidates
        ]
        for view_index, (record, candidates) in enumerate(
            zip(records, view_candidates, strict=True)
        ):
            raw_token_advantages, cell_metrics = cell_level_advantages(
                candidates,
                record.target_grid,
                tokenizer,
                global_coef=args.global_advantage_coef,
                cell_coef=args.cell_advantage_coef,
            )
            for key, value in cell_metrics.items():
                cell_metric_totals[key] += float(value)
            microbatch_size = args.policy_microbatch_size or len(candidates)
            total_policy_tokens = sum(
                token_id != tokenizer.pad_token_id
                for candidate in candidates
                for token_id in candidate.token_ids
            )
            if total_policy_tokens < 1:
                raise RuntimeError("robust GRPO rollout group contains no policy tokens")
            view_policy_loss = 0.0
            view_kl = 0.0
            view_behavior_log_difference = 0.0
            for candidate_start in range(0, len(candidates), microbatch_size):
                candidate_end = min(candidate_start + microbatch_size, len(candidates))
                candidate_chunk = candidates[candidate_start:candidate_end]
                prompts, labels = _prepare_policy_batch(
                    tokenizer, record, candidate_chunk, device
                )
                model.eval()
                outputs = model(**prompts, labels=labels, use_cache=False)
                token_log_probs, _ = _token_log_probs(outputs.logits, labels)
                token_advantages = torch.zeros_like(token_log_probs)
                old_token_log_probs = torch.zeros_like(token_log_probs)
                for chunk_index, candidate in enumerate(candidate_chunk):
                    candidate_index = candidate_start + chunk_index
                    count = min(len(candidate.token_ids), token_log_probs.shape[1])
                    localized = raw_token_advantages[candidate_index][:count].to(
                        device=device, dtype=token_log_probs.dtype
                    )
                    localized = localized + (
                        args.generalization_advantage_coef
                        * bundle_advantages[candidate_index].to(
                            device=device, dtype=token_log_probs.dtype
                        )
                    )
                    token_advantages[chunk_index, :count] = localized
                    if candidate.token_log_probs is None:
                        raise RuntimeError(
                            "robust GRPO requires captured behavior token probabilities"
                        )
                    old_values = torch.tensor(
                        candidate.token_log_probs[:count],
                        device=device,
                        dtype=token_log_probs.dtype,
                    )
                    old_token_log_probs[chunk_index, : old_values.numel()] = old_values
                token_mask = labels.ne(-100)
                if (
                    args.mc_dropout
                    and args.mc_dropout_policy_objective == "reinforce"
                ):
                    # Normalize each microbatch sum by the full logical rollout
                    # token count so summing gradients is exactly the full-batch
                    # score-function mean.
                    policy_loss = -normalized_masked_sum(
                        token_log_probs * token_advantages,
                        token_mask,
                        total_policy_tokens,
                    )
                    ratio = clipped_ratio = surrogate = None
                else:
                    ratio = torch.exp(
                        (token_log_probs - old_token_log_probs).clamp(-8, 8)
                    )
                    clipped_ratio = ratio.clamp(
                        1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon
                    )
                    surrogate = torch.minimum(
                        ratio * token_advantages,
                        clipped_ratio * token_advantages,
                    )
                    policy_loss = -normalized_masked_sum(
                        surrogate,
                        token_mask,
                        total_policy_tokens,
                    )
                with torch.no_grad():
                    ref_outputs = reference(
                        **prompts, labels=labels, use_cache=False
                    )
                    ref_token_log_probs, _ = _token_log_probs(
                        ref_outputs.logits, labels
                    )
                token_log_ratio_ref = token_log_probs - ref_token_log_probs
                token_kl = (
                    torch.exp(-token_log_ratio_ref) + token_log_ratio_ref - 1.0
                )
                kl = normalized_masked_sum(
                    token_kl,
                    token_mask,
                    total_policy_tokens,
                )
                behavior_log_difference = normalized_masked_sum(
                    (token_log_probs - old_token_log_probs).abs(),
                    token_mask,
                    total_policy_tokens,
                )
                policy_component = (
                    policy_loss + args.kl_coef * kl
                ) / len(records)
                policy_component.backward()
                view_policy_loss += float(policy_loss.detach().item())
                view_kl += float(kl.detach().item())
                view_behavior_log_difference += float(
                    behavior_log_difference.detach().item()
                )
                del (
                    prompts,
                    labels,
                    outputs,
                    token_log_probs,
                    token_advantages,
                    old_token_log_probs,
                    policy_loss,
                    ref_outputs,
                    ref_token_log_probs,
                    token_kl,
                    kl,
                    behavior_log_difference,
                    policy_component,
                )
                del ratio, clipped_ratio, surrogate
            sft_prompt = tokenizer(
                record.prompt,
                truncation=True,
                max_length=3200,
                return_tensors="pt",
            ).to(device)
            sft_labels = _encode_targets(
                tokenizer, [record.target_text], device
            )["labels"]
            sft_loss = model(
                **sft_prompt, labels=sft_labels, use_cache=False
            ).loss
            sft_component = args.sft_coef * sft_loss / len(records)
            sft_component.backward()
            policy_losses.append(view_policy_loss)
            kls.append(view_kl)
            sft_losses.append(float(sft_loss.detach().item()))
            behavior_log_differences.append(view_behavior_log_difference)
            del sft_prompt, sft_labels, sft_loss, sft_component
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.max_grad_norm
        )
        optimizer.step()
        row = {
            "step": step,
            "loss": sum(policy_losses) / len(policy_losses)
            + args.kl_coef * sum(kls) / len(kls)
            + args.sft_coef * sum(sft_losses) / len(sft_losses),
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "kl": sum(kls) / len(kls),
            "sft_loss": sum(sft_losses) / len(sft_losses),
            "behavior_log_prob_abs_delta": sum(behavior_log_differences)
            / len(behavior_log_differences),
            "reward_mean": sum(candidate.reward for candidate in all_candidates)
            / len(all_candidates),
            "exact_fraction": sum(candidate.exact for candidate in all_candidates)
            / len(all_candidates),
            "parsed_candidate_fraction": sum(
                is_grid(candidate.parsed_grid) for candidate in all_candidates
            ) / len(all_candidates),
            "dimension_candidate_fraction": sum(
                candidate.dimensions_correct for candidate in all_candidates
            ) / len(all_candidates),
            "unique_fraction": len(
                {_grid_tuple(candidate.parsed_grid) for candidate in all_candidates}
            )
            / len(all_candidates),
            "grad_norm": float(grad_norm.detach().item()),
            "elapsed_seconds": time.time() - start_time,
            "credit_assignment": "cell",
            "augmentation_views": args.augmentation_views,
            "mc_dropout": args.mc_dropout,
            "mc_dropout_rate": args.mc_dropout_rate if args.mc_dropout else None,
            "policy_microbatch_size": args.policy_microbatch_size or args.group_size,
            "policy_objective": (
                args.mc_dropout_policy_objective
                if args.mc_dropout
                else "clipped_ppo"
            ),
            **generalization_metrics,
            **{
                key: value / len(records)
                for key, value in cell_metric_totals.items()
            },
        }
        history.append(row)
        if step == args.rollout_preflight_steps:
            preflight = rollout_preflight_metrics(history)
            preflight["mc_dropout"] = args.mc_dropout
            preflight["mc_dropout_rate"] = (
                args.mc_dropout_rate if args.mc_dropout else None
            )
            _json_dump(args.output_dir / "rollout_preflight.json", preflight)
            _json_dump(args.output_dir / "train_history.json", history)
            print(json.dumps({"rollout_preflight": preflight}, sort_keys=True), flush=True)
            if args.wandb_project:
                import wandb

                wandb.log(
                    {
                        f"preflight/{key}": value
                        for key, value in preflight.items()
                        if isinstance(value, (int, float))
                    },
                    step=step,
                )
            enforce_rollout_preflight(
                preflight,
                min_mapped_step_fraction=args.rollout_min_mapped_step_fraction,
                min_dimension_step_fraction=args.rollout_min_dimension_step_fraction,
                min_active_policy_step_fraction=args.rollout_min_active_policy_step_fraction,
            )
        if step == 1 or step % args.log_every == 0:
            print(json.dumps(row, sort_keys=True), flush=True)
            _json_dump(args.output_dir / "train_history.json", history)
            if args.wandb_project:
                import wandb

                wandb.log(
                    {
                        f"rl/{key}": value
                        for key, value in row.items()
                        if key != "step"
                    },
                    step=step,
                )
        if step in milestones:
            save_policy_checkpoint(
                model,
                tokenizer,
                args.output_dir,
                step,
                {
                    "source_model": str(args.model_path),
                    "challenge_path": str(args.challenge_path),
                    "support_only": True,
                    "steps": step,
                    "seed": args.seed,
                    "group_size": args.group_size,
                    "learning_rate": args.learning_rate,
                    "kl_coef": args.kl_coef,
                    "sft_coef": args.sft_coef,
                    "credit_assignment": "cell",
                    "augmentation_views": args.augmentation_views,
                    "mc_dropout": args.mc_dropout,
                    "mc_dropout_rate": args.mc_dropout_rate if args.mc_dropout else None,
                    "policy_microbatch_size": (
                        args.policy_microbatch_size or args.group_size
                    ),
                    "mc_dropout_generation_mode": "full_model_gc_suspended",
                    "policy_token_alignment": "decoder_start_stripped",
                    "policy_objective": (
                        args.mc_dropout_policy_objective
                        if args.mc_dropout
                        else "clipped_ppo"
                    ),
                    "generalization_minimum_weight": args.generalization_minimum_weight,
                    "generalization_consistency_weight": args.generalization_consistency_weight,
                    "generalization_advantage_coef": args.generalization_advantage_coef,
                },
            )
            validation_metrics = evaluate_support_policy(
                model,
                tokenizer,
                validation_records,
                args,
                device,
                seed=args.seed + step,
            )
            _json_dump(
                args.output_dir
                / f"step_{step}"
                / "support_validation_metrics.json",
                validation_metrics,
            )
            if args.wandb_project:
                import wandb

                wandb.log(
                    {
                        f"support_validation/{key}": value
                        for key, value in validation_metrics.items()
                    },
                    step=step,
                )
        del view_candidates, all_candidates
        if device.type == "cuda" and step % 10 == 0:
            torch.cuda.empty_cache()
    _json_dump(args.output_dir / "train_history.json", history)


def train_sft(args, model, tokenizer, train_records, validation_records, device):
    """Matched support-only SFT control with the same update/checkpoint budget."""

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    rng = random.Random(args.seed)
    milestones = sorted(set(args.milestones + [args.steps]))
    history = []
    start_time = time.time()
    for step in range(1, args.steps + 1):
        record = train_records[rng.randrange(len(train_records))]
        prompt = tokenizer(
            record.prompt,
            truncation=True,
            max_length=3200,
            return_tensors="pt",
        ).to(device)
        labels = _encode_targets(tokenizer, [record.target_text], device)["labels"]
        model.train()
        loss = model(**prompt, labels=labels, use_cache=False).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        row = {
            "step": step,
            "loss": float(loss.detach().item()),
            "sft_loss": float(loss.detach().item()),
            "grad_norm": float(grad_norm.detach().item()),
            "elapsed_seconds": time.time() - start_time,
            "credit_assignment": "sft",
        }
        history.append(row)
        if step == 1 or step % args.log_every == 0:
            print(json.dumps(row, sort_keys=True), flush=True)
            _json_dump(args.output_dir / "train_history.json", history)
            if args.wandb_project:
                import wandb

                wandb.log(
                    {f"sft/{key}": value for key, value in row.items() if key != "step"},
                    step=step,
                )
        if step in milestones:
            save_policy_checkpoint(
                model,
                tokenizer,
                args.output_dir,
                step,
                {
                    "source_model": str(args.model_path),
                    "challenge_path": str(args.challenge_path),
                    "support_only": True,
                    "steps": step,
                    "seed": args.seed,
                    "learning_rate": args.learning_rate,
                    "credit_assignment": "sft",
                },
            )
            validation_metrics = evaluate_support_policy(
                model,
                tokenizer,
                validation_records,
                args,
                device,
                seed=args.seed + step,
            )
            _json_dump(
                args.output_dir / f"step_{step}" / "support_validation_metrics.json",
                validation_metrics,
            )
            if args.wandb_project:
                import wandb

                wandb.log(
                    {f"support_validation/{key}": value for key, value in validation_metrics.items()},
                    step=step,
                )
        del prompt, labels, loss
        if device.type == "cuda" and step % 25 == 0:
            torch.cuda.empty_cache()
    _json_dump(args.output_dir / "train_history.json", history)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["verifier", "grpo", "sft"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--challenge-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=515151)
    parser.add_argument("--transforms-per-holdout", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=800)
    parser.add_argument("--verifier-train-prompts", type=int, default=400)
    parser.add_argument("--verifier-validation-prompts", type=int, default=100)
    parser.add_argument("--verifier-epochs", type=int, default=100)
    parser.add_argument("--verifier-lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--milestones", type=int, nargs="*", default=[250, 500, 1000, 2000])
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--sft-coef", type=float, default=0.25)
    parser.add_argument(
        "--credit-assignment",
        choices=["sequence", "cell"],
        default="sequence",
    )
    parser.add_argument("--global-advantage-coef", type=float, default=1.0)
    parser.add_argument("--cell-advantage-coef", type=float, default=1.0)
    parser.add_argument("--augmentation-views", type=int, default=1)
    parser.add_argument("--mc-dropout", action="store_true")
    parser.add_argument("--mc-dropout-rate", type=float, default=0.025)
    parser.add_argument(
        "--mc-dropout-policy-objective",
        choices=["reinforce", "ppo"],
        default="reinforce",
    )
    parser.add_argument("--generalization-minimum-weight", type=float, default=0.5)
    parser.add_argument("--generalization-consistency-weight", type=float, default=0.25)
    parser.add_argument("--generalization-advantage-coef", type=float, default=1.0)
    parser.add_argument(
        "--policy-microbatch-size",
        type=int,
        default=0,
        help="Candidates per policy/reference forward; 0 uses the full rollout group.",
    )
    parser.add_argument("--rollout-preflight-steps", type=int, default=10)
    parser.add_argument("--rollout-min-mapped-step-fraction", type=float, default=0.8)
    parser.add_argument("--rollout-min-dimension-step-fraction", type=float, default=0.8)
    parser.add_argument("--rollout-min-active-policy-step-fraction", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--milestone-eval-prompts", type=int, default=50)
    parser.add_argument("--wandb-project", default="ARC-2026-CodeT5-RL")
    parser.add_argument("--wandb-run-name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.mc_dropout_rate < 1.0:
        raise ValueError("--mc-dropout-rate must be in [0, 1)")
    if args.policy_microbatch_size < 0:
        raise ValueError("--policy-microbatch-size must be nonnegative")
    if not 1 <= args.rollout_preflight_steps <= args.steps:
        raise ValueError("--rollout-preflight-steps must be between 1 and --steps")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = build_support_records(
        args.challenge_path,
        transforms_per_holdout=args.transforms_per_holdout,
        seed=args.seed,
    )
    train_records, validation_records = split_records(records)
    manifest = {
        "mode": args.mode,
        "model_path": str(args.model_path.resolve()),
        "challenge_path": str(args.challenge_path.resolve()),
        "support_only": True,
        "reads_evaluation_solutions": False,
        "records": len(records),
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "seed": args.seed,
        "mc_dropout_generation_mode": "full_model_gc_suspended",
        "policy_token_alignment": "decoder_start_stripped",
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    _json_dump(args.output_dir / "manifest.json", manifest)
    if args.wandb_project:
        import wandb

        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"codet5_postttt_{args.mode}_{int(time.time())}",
            config=manifest,
        )
    model_path_resolved = args.model_path.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_path_resolved)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path_resolved,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    if args.mode == "verifier":
        train_verifier(
            args, model, tokenizer, train_records, validation_records, device
        )
    elif args.mode == "sft":
        train_sft(
            args, model, tokenizer, train_records, validation_records, device
        )
    elif (
        args.augmentation_views > 1
        or args.mc_dropout
        or (
            args.credit_assignment == "cell"
            and args.policy_microbatch_size > 0
        )
    ):
        train_robust_grpo(
            args,
            model,
            tokenizer,
            train_records,
            validation_records,
            device,
        )
    else:
        train_grpo(
            args,
            model,
            tokenizer,
            train_records,
            validation_records,
            device,
        )
    if args.wandb_project:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main()
