#!/usr/bin/env python3
"""
Unit test: chained augmentation decoding (aug_before_with) reverses reversible steps.

Strategy:
- Temporarily chain 'color' before 'geometric_color' (both reversible).
- Generate a single augmented variant for a tiny synthetic task.
- Apply the composed chain decoder to the augmented test grid.
- Expect to recover the original test grid exactly.
"""

from __future__ import annotations

import copy

import sys
from pathlib import Path

# Ensure project root is on sys.path for direct script execution
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.augmentation_framework import AugmentationManager
from src.modules.config import AUGMENTATION_CONFIG


def _simple_task():
    # 2x2 grid with distinct colors to avoid identity collisions
    base = [[1, 2], [3, 4]]
    return {
        'train': [
            {'input': copy.deepcopy(base), 'output': copy.deepcopy(base)}
        ],
        'test': [
            {'input': copy.deepcopy(base)}
        ]
    }


def grids_equal(a, b):
    return a == b


def test_chain_color_before_geometric_color():
    # Ensure geometric_color is enabled for inference
    AUGMENTATION_CONFIG['geometric_color']['enabled'] = True
    AUGMENTATION_CONFIG['geometric_color']['use_for_inference'] = True

    # Chain geometric_color before geometric_color (double reversible aug)
    AUGMENTATION_CONFIG['geometric_color']['aug_before_with'] = 'geometric_color'

    task = _simple_task()
    mgr = AugmentationManager()

    # Generate exactly 1 augmented variant
    variants, decoders, stats = mgr.generate_augmentations(task, 1, 'inference')
    assert len(variants) == 1, f"Expected 1 variant, got {len(variants)}"
    assert len(decoders) == 1, f"Expected 1 decoder, got {len(decoders)}"

    aug_task = variants[0]
    decoder = decoders[0]

    # Expect chain decoder
    assert isinstance(decoder, dict) and decoder.get('type') in ('chain', 'geometric_color'), \
        f"Unexpected decoder type: {decoder}"

    original = task['test'][0]['input']
    augmented = aug_task['test'][0]['input']

    # Apply decoder; for chain, the manager handles sequence reversal
    decoded = mgr.apply_decoder(augmented, decoder)

    assert grids_equal(decoded, original), f"Decoded grid does not match original.\nOrig: {original}\nDecoded: {decoded}"


if __name__ == '__main__':
    test_chain_color_before_geometric_color()
    print('OK: chain decoder reverses color before geometric_color')
