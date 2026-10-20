"""Augmentation for ARC SFT puzzles.

Each augmentation transforms a puzzle dict {key, train: [...], test: [{...}]}
into a new puzzle with the same SEMANTIC RULE but different PRESENTATION.

Supported (mirrors NVARC's arc_loader.py augmentations):
  - rot90 (×0/1/2/3)
  - transpose
  - random color permutation (samples a permutation of [0..9])
  - demo reorder (shuffles train pairs)
  - drop-one demo (removes one train pair, leaves at least 2)

Usage in DataLoader:
    aug = ARCAugmenter(seed=42)
    augmented = aug.augment(puzzle)  # returns new puzzle dict
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np


def _grid_to_np(g: list[list[int]]) -> np.ndarray:
    return np.asarray(g, dtype=np.int64)


def _grid_to_list(g: np.ndarray) -> list[list[int]]:
    return g.tolist()


def _apply_to_pair(pair: dict, fn) -> dict:
    return {
        "input": _grid_to_list(fn(_grid_to_np(pair["input"]))),
        "output": _grid_to_list(fn(_grid_to_np(pair["output"]))),
    }


def _apply_color_perm(pair: dict, perm: np.ndarray) -> dict:
    # perm[c] = new color for original color c
    def f(g: np.ndarray) -> np.ndarray:
        return perm[g]
    return _apply_to_pair(pair, f)


class ARCAugmenter:
    def __init__(self, seed: int = 42, p_drop_demo: float = 0.3):
        self.rng = random.Random(seed)
        self.p_drop_demo = p_drop_demo

    def augment(self, puzzle: dict) -> dict:
        train = list(puzzle["train"])
        test = list(puzzle["test"])

        # 1. D₈ symmetry: pick uniform from {identity, rot90, rot180, rot270,
        #    transpose, transpose+rot90, transpose+rot180, transpose+rot270}.
        rot_k = self.rng.randint(0, 3)
        do_transpose = self.rng.random() < 0.5

        def geo(g: np.ndarray) -> np.ndarray:
            if do_transpose:
                g = g.T
            if rot_k:
                g = np.rot90(g, k=rot_k)
            return g.copy()

        train = [_apply_to_pair(p, geo) for p in train]
        test = [_apply_to_pair(p, geo) for p in test]

        # 2. Random color permutation
        perm = np.array(self.rng.sample(range(10), 10), dtype=np.int64)
        train = [_apply_color_perm(p, perm) for p in train]
        test = [_apply_color_perm(p, perm) for p in test]

        # 3. Demo reorder
        self.rng.shuffle(train)

        # 4. Drop-one demo (leave at least 2)
        if len(train) >= 3 and self.rng.random() < self.p_drop_demo:
            drop_idx = self.rng.randrange(len(train))
            train = train[:drop_idx] + train[drop_idx + 1:]

        return {
            "key": puzzle.get("key", ""),
            "train": train,
            "test": test,
        }


def format_puzzle_qwen(puzzle: dict, include_output: bool = True) -> str:
    """Render a puzzle as the Qwen prompt format used by NVARC's arc_loader.

    <|im_start|>user\n{input_grid}<|im_end|>
    <|im_start|>assistant\n{output_grid}<|im_end|>
    ... (one user/assistant turn per train pair) ...
    <|im_start|>user\n{test_input}<|im_end|>
    <|im_start|>assistant\n{test_output}<|im_end|>   ← only if include_output

    During SFT, include_output=True (the model learns to predict test_output).
    During inference (TTT/eval), include_output=False (model generates it).
    """
    def grid_str(g: list[list[int]]) -> str:
        return "\n".join("".join(str(int(c)) for c in row) for row in g)

    parts = []
    for pair in puzzle["train"]:
        parts.append("<|im_start|>user\n" + grid_str(pair["input"]) + "<|im_end|>")
        parts.append("<|im_start|>assistant\n" + grid_str(pair["output"]) + "<|im_end|>")
    test = puzzle["test"][0]
    parts.append("<|im_start|>user\n" + grid_str(test["input"]) + "<|im_end|>")
    if include_output:
        parts.append("<|im_start|>assistant\n" + grid_str(test["output"]) + "<|im_end|>")
    else:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)
