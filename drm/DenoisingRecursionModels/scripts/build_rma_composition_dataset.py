#!/usr/bin/env python3
"""Build paired ID/compositional-OOD episodes for RMA-DRM.

The generated tasks use a compact square canvas so local GPU experiments test
the memory mechanism rather than spending most of their time on 30x30 padding.
Every episode has three support pairs and one held-out query.  Training uses
single primitives and a fixed subset of unordered primitive pairings; OOD-pair
evaluation uses disjoint pairings, while OOD-triple evaluation composes three
primitives whose adjacent pairs were individually seen during training.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np


PAD_ID = 0
EOS_ID = 1
COLOR_OFFSET = 2
MASK_TOKEN_ID = 12
VOCAB_SIZE = 13


@dataclass(frozen=True)
class Primitive:
    name: str
    apply: Callable[[np.ndarray], np.ndarray]


def _shift(grid: np.ndarray, dr: int, dc: int) -> np.ndarray:
    output = np.zeros_like(grid)
    source_r0 = max(0, -dr)
    source_r1 = grid.shape[0] - max(0, dr)
    source_c0 = max(0, -dc)
    source_c1 = grid.shape[1] - max(0, dc)
    dest_r0 = max(0, dr)
    dest_r1 = grid.shape[0] - max(0, -dr)
    dest_c0 = max(0, dc)
    dest_c1 = grid.shape[1] - max(0, -dc)
    output[dest_r0:dest_r1, dest_c0:dest_c1] = grid[
        source_r0:source_r1,
        source_c0:source_c1,
    ]
    return output


def _color_cycle(grid: np.ndarray) -> np.ndarray:
    return np.where(grid == 0, 0, 1 + (grid % 9)).astype(np.uint8)


PRIMITIVES = (
    Primitive("rot90", lambda grid: np.rot90(grid, 1).copy()),
    Primitive("rot180", lambda grid: np.rot90(grid, 2).copy()),
    Primitive("flip_h", lambda grid: np.fliplr(grid).copy()),
    Primitive("flip_v", lambda grid: np.flipud(grid).copy()),
    Primitive("transpose", lambda grid: grid.T.copy()),
    Primitive("shift_up", lambda grid: _shift(grid, -1, 0)),
    Primitive("shift_down", lambda grid: _shift(grid, 1, 0)),
    Primitive("shift_left", lambda grid: _shift(grid, 0, -1)),
    Primitive("shift_right", lambda grid: _shift(grid, 0, 1)),
    Primitive("color_cycle", _color_cycle),
)
PRIMITIVE_BY_NAME = {primitive.name: primitive for primitive in PRIMITIVES}


def apply_rule(grid: np.ndarray, rule: Sequence[str]) -> np.ndarray:
    output = np.asarray(grid, dtype=np.uint8)
    for name in rule:
        output = PRIMITIVE_BY_NAME[name].apply(output)
    return np.asarray(output, dtype=np.uint8)


def _stable_bucket(seed: int, left: str, right: str) -> float:
    payload = f"{seed}:{min(left, right)}:{max(left, right)}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _equivalence_probes() -> tuple[np.ndarray, ...]:
    """Asymmetric grids representative of the episode generator.

    The one-cell margin is deliberate: it makes the equivalence screen match
    the generated task distribution.  In particular, opposite one-cell shifts
    are correctly recognized as an identity rather than admitted as a fake
    composition task.
    """
    probes: list[np.ndarray] = []
    for side in (6, 7, 9):
        grid = np.zeros((side, side), dtype=np.uint8)
        for index, (row, column) in enumerate(
            (
                (1, 1),
                (1, side - 2),
                (side - 2, 2),
                (side - 3, side - 2),
                (side // 2, side // 2 - 1),
            ),
            start=1,
        ):
            grid[row, column] = index
        grid[2 : min(4, side - 1), 1] = 7
        probes.append(grid)
    return tuple(probes)


EQUIVALENCE_PROBES = _equivalence_probes()


def _rule_signature(rule: Sequence[str]) -> tuple[bytes, ...]:
    return tuple(
        apply_rule(probe, rule).tobytes()
        for probe in EQUIVALENCE_PROBES
    )


def _not_equivalent_to_shorter_rules(
    rule: Sequence[str],
    shorter_signatures: set[tuple[bytes, ...]],
) -> bool:
    return _rule_signature(rule) not in shorter_signatures


def candidate_pair_rules() -> list[tuple[str, str]]:
    """Return ordered pairs that do not collapse to identity/a primitive.

    Pair membership is kept symmetric: an unordered pair is admitted only if
    both application orders survive the shortcut screen.  This lets the split
    keep both directions on the same side without leaking an unordered pair.
    """
    names = [primitive.name for primitive in PRIMITIVES]
    shorter_signatures = {
        _rule_signature(()),
        *(_rule_signature((name,)) for name in names),
    }
    pairs: list[tuple[str, str]] = []
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            ordered = ((left, right), (right, left))
            if all(
                _not_equivalent_to_shorter_rules(rule, shorter_signatures)
                for rule in ordered
            ):
                pairs.extend(ordered)
    if not pairs:
        raise RuntimeError("primitive library produced no nontrivial pairs")
    return pairs


def split_pair_rules(
    *,
    seed: int,
    train_fraction: float = 0.7,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    train_pairs: list[tuple[str, str]] = []
    heldout_pairs: list[tuple[str, str]] = []
    candidates = candidate_pair_rules()
    for pair_index in range(0, len(candidates), 2):
        left, right = candidates[pair_index]
        reverse = candidates[pair_index + 1]
        assert reverse == (right, left)
        destination = (
            train_pairs
            if _stable_bucket(seed, left, right) < train_fraction
            else heldout_pairs
        )
        destination.extend(((left, right), reverse))
    if not train_pairs or not heldout_pairs:
        raise RuntimeError("pair split produced an empty cohort")
    return train_pairs, heldout_pairs


def triple_rules_from_seen_pairs(
    train_pairs: Sequence[tuple[str, str]],
) -> list[tuple[str, str, str]]:
    seen_unordered = {
        frozenset(pair)
        for pair in train_pairs
    }
    names = [primitive.name for primitive in PRIMITIVES]
    pair_rules = candidate_pair_rules()
    shorter_signatures = {
        _rule_signature(()),
        *(_rule_signature((name,)) for name in names),
        *(_rule_signature(rule) for rule in pair_rules),
    }
    triples = [
        (first, second, third)
        for first in names
        for second in names
        for third in names
        if len({first, second, third}) == 3
        and frozenset((first, second)) in seen_unordered
        and frozenset((second, third)) in seen_unordered
        and _not_equivalent_to_shorter_rules(
            (first, second, third), shorter_signatures
        )
    ]
    if not triples:
        raise RuntimeError("seen-pair split produced no length-three rules")
    return triples


def _random_grid(
    rng: np.random.Generator,
    side: int,
    *,
    palette_size: int,
) -> np.ndarray:
    # A sparse-object generator makes the all-background predictor deceptively
    # strong.  Keep recognizable rectangles/L-shapes, but enforce enough
    # foreground that cell accuracy and exact accuracy reflect rule execution.
    for _attempt in range(20):
        grid = np.zeros((side, side), dtype=np.uint8)
        colors = np.arange(1, palette_size + 1, dtype=np.uint8)
        object_count = int(rng.integers(4, 8))
        for object_index in range(object_count):
            height = int(rng.integers(1, min(5, side) + 1))
            width = int(rng.integers(1, min(5, side) + 1))
            row = int(rng.integers(0, side - height + 1))
            column = int(rng.integers(0, side - width + 1))
            color = colors[object_index % len(colors)]
            if rng.random() < 0.55:
                grid[row : row + height, column : column + width] = color
            else:
                grid[row, column : column + width] = color
                grid[row : row + height, column] = color

        target_fraction = float(rng.uniform(0.38, 0.55))
        target_cells = int(round(target_fraction * grid.size))
        missing = max(0, target_cells - int(np.count_nonzero(grid)))
        if missing:
            empty = np.flatnonzero(grid.reshape(-1) == 0)
            chosen = rng.choice(
                empty,
                size=min(missing, empty.size),
                replace=False,
            )
            grid.reshape(-1)[chosen] = rng.choice(colors, size=chosen.size)

        fraction = np.count_nonzero(grid) / grid.size
        if 0.35 <= fraction <= 0.65:
            return grid
    raise RuntimeError("could not generate a balanced structured grid")


def _example_for_rule(
    rng: np.random.Generator,
    rule: Sequence[str],
    *,
    min_grid_side: int,
    max_grid_side: int,
    palette_size: int,
) -> dict[str, list[list[int]]]:
    for _ in range(100):
        side = int(rng.integers(min_grid_side, max_grid_side + 1))
        input_grid = _random_grid(
            rng,
            side,
            palette_size=palette_size,
        )
        output_grid = apply_rule(input_grid, rule)
        foreground_fraction = np.count_nonzero(output_grid) / output_grid.size
        if foreground_fraction < 0.30:
            continue
        if np.array_equal(input_grid, output_grid):
            continue
        return {
            "input": input_grid.tolist(),
            "output": output_grid.tolist(),
        }
    raise RuntimeError(f"could not generate a nontrivial example for {rule}")


def _episode(
    rng: np.random.Generator,
    rule: Sequence[str],
    *,
    support_examples: int,
    min_grid_side: int,
    max_grid_side: int,
    palette_size: int,
) -> dict[str, Any]:
    examples = [
        _example_for_rule(
            rng,
            rule,
            min_grid_side=min_grid_side,
            max_grid_side=max_grid_side,
            palette_size=palette_size,
        )
        for _ in range(support_examples + 1)
    ]
    return {
        "train": examples[:support_examples],
        "test": examples[support_examples:],
    }


def _rule_slug(rule: Sequence[str]) -> str:
    return "-then-".join(rule)


def _build_episodes(
    rng: np.random.Generator,
    rules: Sequence[tuple[str, ...]],
    *,
    count: int,
    cohort: str,
    support_examples: int,
    min_grid_side: int,
    max_grid_side: int,
    palette_size: int,
) -> tuple[dict[str, Any], dict[str, tuple[str, ...]]]:
    if count <= 0:
        raise ValueError("episode count must be positive")
    order = rng.permutation(len(rules))
    tasks: dict[str, Any] = {}
    assignments: dict[str, tuple[str, ...]] = {}
    for episode_index in range(count):
        if episode_index and episode_index % len(rules) == 0:
            order = rng.permutation(len(rules))
        rule = tuple(rules[int(order[episode_index % len(rules)])])
        task_id = (
            f"{cohort}::{_rule_slug(rule)}::"
            f"episode_{episode_index:06d}"
        )
        tasks[task_id] = _episode(
            rng,
            rule,
            support_examples=support_examples,
            min_grid_side=min_grid_side,
            max_grid_side=max_grid_side,
            palette_size=palette_size,
        )
        assignments[task_id] = rule
    return tasks, assignments


def _encode_grid(grid: Sequence[Sequence[int]], canvas_side: int) -> np.ndarray:
    array = np.asarray(grid, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError("grid must be two-dimensional")
    if array.shape[0] >= canvas_side or array.shape[1] >= canvas_side:
        raise ValueError("grid must leave room for an EOS boundary")
    canvas = np.full(
        (canvas_side, canvas_side),
        PAD_ID,
        dtype=np.uint8,
    )
    height, width = array.shape
    canvas[:height, :width] = array + COLOR_OFFSET
    canvas[height, :width] = EOS_ID
    canvas[:height, width] = EOS_ID
    return canvas.reshape(-1)


def _metadata(
    *,
    canvas_side: int,
    puzzle_count: int,
    example_count: int,
) -> dict[str, Any]:
    return {
        "seq_len": canvas_side * canvas_side,
        "vocab_size": VOCAB_SIZE,
        "pad_id": PAD_ID,
        "ignore_label_id": PAD_ID,
        "blank_identifier_id": 0,
        "mask_token_id": MASK_TOKEN_ID,
        "num_puzzle_identifiers": puzzle_count + 1,
        "total_groups": puzzle_count,
        "mean_puzzle_examples": example_count / puzzle_count,
        "total_puzzles": puzzle_count,
        "sets": ["all"],
    }


def _write_split(
    output_dir: Path,
    split: str,
    task_items: Sequence[tuple[str, Sequence[dict[str, Any]]]],
    identifier_ids: dict[str, int],
    *,
    canvas_side: int,
) -> None:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    puzzle_identifiers: list[int] = []
    puzzle_indices = [0]
    group_indices = [0]
    for puzzle_index, (task_id, examples) in enumerate(task_items):
        for example in examples:
            inputs.append(_encode_grid(example["input"], canvas_side))
            labels.append(_encode_grid(example["output"], canvas_side))
        puzzle_identifiers.append(identifier_ids[task_id])
        puzzle_indices.append(len(inputs))
        group_indices.append(puzzle_index + 1)
    if not inputs:
        raise ValueError(f"split {split!r} has no examples")
    arrays = {
        "inputs": np.stack(inputs),
        "labels": np.stack(labels),
        "puzzle_identifiers": np.asarray(
            puzzle_identifiers,
            dtype=np.int32,
        ),
        "puzzle_indices": np.asarray(puzzle_indices, dtype=np.int32),
        "group_indices": np.asarray(group_indices, dtype=np.int32),
    }
    for name, values in arrays.items():
        np.save(split_dir / f"all__{name}.npy", values)
    (split_dir / "dataset.json").write_text(
        json.dumps(
            _metadata(
                canvas_side=canvas_side,
                puzzle_count=len(task_items),
                example_count=len(inputs),
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def write_training_dataset(
    output_dir: Path,
    tasks: dict[str, Any],
    *,
    canvas_side: int,
) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    identifiers = ["<blank>", *tasks]
    identifier_ids = {
        task_id: index
        for index, task_id in enumerate(identifiers)
        if index > 0
    }
    train_items = [
        (task_id, [*task["train"], *task["test"]])
        for task_id, task in tasks.items()
    ]
    _write_split(
        output_dir,
        "train",
        train_items,
        identifier_ids,
        canvas_side=canvas_side,
    )
    (output_dir / "identifiers.json").write_text(
        json.dumps(identifiers) + "\n",
        encoding="utf-8",
    )
    (output_dir / "test_puzzles.json").write_text("{}\n", encoding="utf-8")


def write_evaluation_dataset(
    output_dir: Path,
    tasks: dict[str, Any],
    *,
    canvas_side: int,
) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    identifiers = ["<blank>", *tasks]
    identifier_ids = {
        task_id: index
        for index, task_id in enumerate(identifiers)
        if index > 0
    }
    _write_split(
        output_dir,
        "train",
        [(task_id, task["train"]) for task_id, task in tasks.items()],
        identifier_ids,
        canvas_side=canvas_side,
    )
    _write_split(
        output_dir,
        "test",
        [(task_id, task["test"]) for task_id, task in tasks.items()],
        identifier_ids,
        canvas_side=canvas_side,
    )
    (output_dir / "identifiers.json").write_text(
        json.dumps(identifiers) + "\n",
        encoding="utf-8",
    )
    (output_dir / "test_puzzles.json").write_text(
        json.dumps(tasks) + "\n",
        encoding="utf-8",
    )


def build_datasets(
    *,
    train_output: Path,
    eval_output: Path,
    source_output: Path,
    seed: int,
    train_episodes: int,
    eval_episodes_per_cohort: int,
    support_examples: int,
    canvas_side: int,
    min_grid_side: int,
    max_grid_side: int,
    palette_size: int = 1,
) -> dict[str, Any]:
    if max_grid_side >= canvas_side:
        raise ValueError("max_grid_side must leave room for an EOS boundary")
    if min_grid_side < 4 or min_grid_side > max_grid_side:
        raise ValueError("invalid generated grid-side range")
    if not 1 <= palette_size <= 9:
        raise ValueError("palette_size must be in [1, 9]")
    train_pairs, heldout_pairs = split_pair_rules(seed=seed)
    triple_rules = triple_rules_from_seen_pairs(train_pairs)
    single_rules = [(primitive.name,) for primitive in PRIMITIVES]
    train_rules = [*single_rules, *train_pairs]

    train_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 1)
    train_tasks, train_assignments = _build_episodes(
        train_rng,
        train_rules,
        count=train_episodes,
        cohort="rma_train",
        support_examples=support_examples,
        min_grid_side=min_grid_side,
        max_grid_side=max_grid_side,
        palette_size=palette_size,
    )
    id_tasks, id_assignments = _build_episodes(
        eval_rng,
        train_rules,
        count=eval_episodes_per_cohort,
        cohort="rma_id",
        support_examples=support_examples,
        min_grid_side=min_grid_side,
        max_grid_side=max_grid_side,
        palette_size=palette_size,
    )
    pair_tasks, pair_assignments = _build_episodes(
        eval_rng,
        heldout_pairs,
        count=eval_episodes_per_cohort,
        cohort="rma_ood_pair",
        support_examples=support_examples,
        min_grid_side=min_grid_side,
        max_grid_side=max_grid_side,
        palette_size=palette_size,
    )
    triple_tasks, triple_assignments = _build_episodes(
        eval_rng,
        triple_rules,
        count=eval_episodes_per_cohort,
        cohort="rma_ood_triple",
        support_examples=support_examples,
        min_grid_side=min_grid_side,
        max_grid_side=max_grid_side,
        palette_size=palette_size,
    )
    eval_tasks = {**id_tasks, **pair_tasks, **triple_tasks}

    write_training_dataset(
        train_output,
        train_tasks,
        canvas_side=canvas_side,
    )
    write_evaluation_dataset(
        eval_output,
        eval_tasks,
        canvas_side=canvas_side,
    )
    source_output.mkdir(parents=True, exist_ok=True)
    train_challenges = {
        task_id: {
            "train": task["train"],
            "test": [
                {"input": example["input"]}
                for example in task["test"]
            ],
        }
        for task_id, task in train_tasks.items()
    }
    eval_challenges = {
        task_id: {
            "train": task["train"],
            "test": [
                {"input": example["input"]}
                for example in task["test"]
            ],
        }
        for task_id, task in eval_tasks.items()
    }
    eval_solutions = {
        task_id: [example["output"] for example in task["test"]]
        for task_id, task in eval_tasks.items()
    }
    source_files = {
        "training_challenges.json": train_challenges,
        "evaluation_challenges.json": eval_challenges,
        "evaluation_solutions.json": eval_solutions,
    }
    for name, payload in source_files.items():
        (source_output / name).write_text(
            json.dumps(payload) + "\n",
            encoding="utf-8",
        )

    assignments = {
        **train_assignments,
        **id_assignments,
        **pair_assignments,
        **triple_assignments,
    }
    all_examples = [
        example
        for task in (*train_tasks.values(), *eval_tasks.values())
        for split in ("train", "test")
        for example in task[split]
    ]
    input_foreground = np.asarray(
        [
            np.count_nonzero(example["input"])
            / np.asarray(example["input"]).size
            for example in all_examples
        ],
        dtype=np.float64,
    )
    output_foreground = np.asarray(
        [
            np.count_nonzero(example["output"])
            / np.asarray(example["output"]).size
            for example in all_examples
        ],
        dtype=np.float64,
    )
    manifest = {
        "format_version": 3,
        "experiment": "rma_drm_compositional_memory",
        "seed": seed,
        "canvas_side": canvas_side,
        "grid_side_range": [min_grid_side, max_grid_side],
        "support_examples": support_examples,
        "palette_size": palette_size,
        "primitive_names": [primitive.name for primitive in PRIMITIVES],
        "train_pair_rules": [list(rule) for rule in train_pairs],
        "heldout_pair_rules": [list(rule) for rule in heldout_pairs],
        "triple_rule_count": len(triple_rules),
        "episode_counts": {
            "train": len(train_tasks),
            "id": len(id_tasks),
            "ood_pair": len(pair_tasks),
            "ood_triple": len(triple_tasks),
        },
        "foreground_fraction": {
            "input_min": float(input_foreground.min()),
            "input_mean": float(input_foreground.mean()),
            "input_max": float(input_foreground.max()),
            "output_min": float(output_foreground.min()),
            "output_mean": float(output_foreground.mean()),
            "output_max": float(output_foreground.max()),
        },
        "train_output": str(train_output.resolve()),
        "eval_output": str(eval_output.resolve()),
        "task_rules": {
            task_id: list(rule)
            for task_id, rule in assignments.items()
        },
    }
    (source_output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-output",
        type=Path,
        default=Path("data/rma_composition_train"),
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=Path("data/rma_composition_eval"),
    )
    parser.add_argument(
        "--source-output",
        type=Path,
        default=Path("data/rma_composition_source"),
    )
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--train-episodes", type=int, default=20_000)
    parser.add_argument(
        "--eval-episodes-per-cohort",
        type=int,
        default=2_000,
    )
    parser.add_argument("--support-examples", type=int, default=3)
    parser.add_argument("--canvas-side", type=int, default=10)
    parser.add_argument("--min-grid-side", type=int, default=6)
    parser.add_argument("--max-grid-side", type=int, default=9)
    parser.add_argument("--palette-size", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = build_datasets(
        train_output=args.train_output,
        eval_output=args.eval_output,
        source_output=args.source_output,
        seed=args.seed,
        train_episodes=args.train_episodes,
        eval_episodes_per_cohort=args.eval_episodes_per_cohort,
        support_examples=args.support_examples,
        canvas_side=args.canvas_side,
        min_grid_side=args.min_grid_side,
        max_grid_side=args.max_grid_side,
        palette_size=args.palette_size,
    )
    print(json.dumps(manifest["episode_counts"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
