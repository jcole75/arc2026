"""Checks for the label-safe D4 and palette content-overlap screen."""

from scripts.audit_diffusiongemma_code_pair_overlap import (
    grid_signature,
    pair_signature,
    parse_grid_blocks,
    parse_visible_pairs,
)
from scripts.diffusiongemma_arc_aug64 import GEOMETRIES, geometry_grid


def recolor(board, mapping):
    return [[mapping[cell] for cell in row] for row in board]


def test_pair_signature_survives_common_geometry_and_palette():
    source = [[0, 1, 1], [2, 0, 1]]
    target = [[2, 2], [1, 0], [0, 1]]
    baseline = pair_signature(source, target)
    grid_baseline = grid_signature(source)
    mapping = {0: 7, 1: 4, 2: 9}
    for geometry in GEOMETRIES:
        transformed_source = recolor(geometry_grid(source, geometry), mapping)
        transformed_target = recolor(geometry_grid(target, geometry), mapping)
        assert pair_signature(transformed_source, transformed_target) == baseline
        assert grid_signature(transformed_source) == grid_baseline


def test_prompt_parser_handles_wide_augmented_rows():
    source = 'a' * 44
    target = 'b' * 44
    prompt = f'Train Example 1:\n\nInput:\n{source}\n\nOutput:\n{target}\n'
    pairs, rejected = parse_visible_pairs(prompt)
    assert rejected == 0
    assert len(pairs) == 1
    assert len(parse_grid_blocks(prompt)) == 2
