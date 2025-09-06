#!/usr/bin/env python3
"""
Test: Combine augmentation inference decoding with malformed model output.

We simulate a combined test grid and then tamper with its dimensions to
trigger the lenient decoder path. The decoder should salvage and split
into the expected number of sub-grids with expected dimensions.
"""

from __future__ import annotations

import copy
from typing import Dict, List

import sys
from pathlib import Path

# Ensure project root is on sys.path for direct script execution
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.augmentation_framework import AugmentationManager
from src.modules.config import AUGMENTATION_CONFIG


def _task_from_grid(g: List[List[int]]) -> Dict:
    return {'train': [{'input': copy.deepcopy(g), 'output': copy.deepcopy(g)}], 'test': [{'input': copy.deepcopy(g)}]}


def _mk_grid(w: int, h: int, fill: int) -> List[List[int]]:
    return [[fill for _ in range(w)] for _ in range(h)]


def _dominant_color(g: List[List[int]]) -> int:
    counts = {}
    for r in g:
        for v in r:
            counts[v] = counts.get(v, 0) + 1
    return max(counts, key=counts.get) if counts else 0


def test_combine_inference_decoder_salvage():
    # Enable combine for inference; keep geometric_color chaining by default
    AUGMENTATION_CONFIG['combine']['enabled'] = True
    AUGMENTATION_CONFIG['combine']['use_for_inference'] = True

    # Create two small boards with different patterns
    a = _mk_grid(3, 2, 1)
    b = _mk_grid(2, 2, 2)
    task = _task_from_grid(a)

    mgr = AugmentationManager()
    combine_aug = mgr.augmentations.get('combine')
    assert combine_aug is not None, 'Combine augmentation not available'

    # Force a horizontal combine of exactly 2 tasks (a with a variant of itself)
    combined, decs = combine_aug.augment(task, 1, method='horizontal', num_to_combine=2)
    assert combined and decs, 'Failed to create combined task'

    decoder = decs[0]
    sizes = decoder.get('original_sizes', [])
    assert len(sizes) == 2, f'Expected 2 sizes, got {sizes}'

    # Malform the combined grid by deleting last column to create width mismatch
    cgrid = combined[0]['test'][0]['input']
    mal = [row[:-1] for row in cgrid] if cgrid and cgrid[0] else cgrid

    # Apply inference decoder (lenient path should adjust dims and split)
    decoded, adjusted = combine_aug.apply_decoder_multi_task(mal, decoder)
    assert decoded, 'Decoder did not return any splits'
    assert len(decoded) == 2, f'Expected 2 decoded splits, got {len(decoded)}'

    # Validate dimensions match expected
    for g, s in zip(decoded, sizes):
        exp_h = s.get('height', 0)
        exp_w = s.get('width', 0)
        assert len(g) == exp_h and (len(g[0]) if g else 0) == exp_w, (
            f'Decoded grid dims mismatch. Expected {exp_w}x{exp_h}, got '
            f"{(len(g[0]) if g else 0)}x{len(g)}"
        )


def test_combine_separator_vertical_salvage():
    # Enable combine for inference; keep geocolor chaining default
    AUGMENTATION_CONFIG['combine']['enabled'] = True
    AUGMENTATION_CONFIG['combine']['use_for_inference'] = True

    # Two simple boards
    a = _mk_grid(3, 3, 7)
    task = _task_from_grid(a)

    mgr = AugmentationManager()
    combine_aug = mgr.augmentations.get('combine')
    assert combine_aug is not None

    combined, decs = combine_aug.augment(task, 1, method='color_separator_vertical', num_to_combine=2)
    assert combined and decs, 'Failed to create combined with separator vertical'

    decoder = decs[0]
    sizes = decoder.get('original_sizes', [])
    assert len(sizes) == 2

    cgrid = combined[0]['test'][0]['input']
    # Remove the separator column to force separator detection failure
    idx = int(sizes[0].get('width', 0))
    if cgrid and cgrid[0] and idx < len(cgrid[0]):
        mal = [row[:idx] + row[idx+1:] for row in cgrid]
    else:
        mal = cgrid

    decoded, adjusted = combine_aug.apply_decoder_multi_task(mal, decoder)
    assert decoded, 'No decoded splits returned'
    assert len(decoded) == 2, f'Expected 2 splits, got {len(decoded)}'

    for g, s in zip(decoded, sizes):
        exp_h = s.get('height', 0)
        exp_w = s.get('width', 0)
        assert len(g) == exp_h and (len(g[0]) if g else 0) == exp_w, (
            f'Decoded grid dims mismatch. Expected {exp_w}x{exp_h}, got '
            f"{(len(g[0]) if g else 0)}x{len(g)}"
        )


if __name__ == '__main__':
    test_combine_inference_decoder_salvage()
    test_combine_separator_vertical_salvage()
    print('OK: combine inference decoder salvages mismatched grids and splits correctly for horizontal and separator vertical')
