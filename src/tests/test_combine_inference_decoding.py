#!/usr/bin/env python3
"""
Test: Combine augmentation inference decoding with malformed model output.

We simulate a combined test grid and then tamper with its dimensions to
trigger the lenient decoder path. The decoder should salvage and split
into the expected number of sub-grids with expected dimensions.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys


# Ensure project root is on sys.path for direct script execution
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.augmentation_framework import AugmentationManager
from src.modules.config import AUGMENTATION_CONFIG
from src.modules.grid_utils import grid_to_string, output_prefix
from src.modules.pipeline_orchestrator import (
    PostprocessContext,
    _init_postprocess_state,
    _process_single_prediction,
)
from src.modules.transformations import apply_decoder_description


def _task_from_grid(g: list[list[int]]) -> dict:
    return {"train": [{"input": copy.deepcopy(g), "output": copy.deepcopy(g)}], "test": [{"input": copy.deepcopy(g)}]}


def _mk_grid(w: int, h: int, fill: int) -> list[list[int]]:
    return [[fill for _ in range(w)] for _ in range(h)]


def _dominant_color(g: list[list[int]]) -> int:
    counts = {}
    for r in g:
        for v in r:
            counts[v] = counts.get(v, 0) + 1
    return max(counts, key=counts.get) if counts else 0


def test_combine_inference_decoder_salvage():
    # Enable combine for inference; keep geometric_color chaining by default
    AUGMENTATION_CONFIG["combine"]["enabled"] = True
    AUGMENTATION_CONFIG["combine"]["use_for_inference"] = True

    # Create two small boards with different patterns
    a = _mk_grid(3, 2, 1)
    task = _task_from_grid(a)

    mgr = AugmentationManager()
    combine_aug = mgr.augmentations.get("combine")
    assert combine_aug is not None, "Combine augmentation not available"

    # Force a horizontal combine of exactly 2 tasks (a with a variant of itself)
    combined, decs = combine_aug.augment(task, 1, method="horizontal", num_to_combine=2)
    assert combined and decs, "Failed to create combined task"

    decoder = decs[0]
    sizes = decoder.get("original_sizes", [])
    assert len(sizes) == 2, f"Expected 2 sizes, got {sizes}"

    # Malform the combined grid by deleting last column to create width mismatch
    cgrid = combined[0]["test"][0]["input"]
    mal = [row[:-1] for row in cgrid] if cgrid and cgrid[0] else cgrid

    # Apply inference decoder (lenient path should adjust dims and split)
    decoded, _adjusted = combine_aug.apply_decoder_multi_task(mal, decoder)
    assert decoded, "Decoder did not return any splits"
    assert len(decoded) == 2, f"Expected 2 decoded splits, got {len(decoded)}"

    # Validate dimensions match expected
    for g, s in zip(decoded, sizes, strict=False):
        exp_h = s.get("height", 0)
        exp_w = s.get("width", 0)
        assert len(g) == exp_h and (len(g[0]) if g else 0) == exp_w, (
            f"Decoded grid dims mismatch. Expected {exp_w}x{exp_h}, got {(len(g[0]) if g else 0)}x{len(g)}"
        )


def test_combine_separator_vertical_salvage():
    # Enable combine for inference; keep geocolor chaining default
    AUGMENTATION_CONFIG["combine"]["enabled"] = True
    AUGMENTATION_CONFIG["combine"]["use_for_inference"] = True

    # Two simple boards
    a = _mk_grid(3, 3, 7)
    task = _task_from_grid(a)

    mgr = AugmentationManager()
    combine_aug = mgr.augmentations.get("combine")
    assert combine_aug is not None

    combined, decs = combine_aug.augment(task, 1, method="color_separator_vertical", num_to_combine=2)
    assert combined and decs, "Failed to create combined with separator vertical"

    decoder = decs[0]
    sizes = decoder.get("original_sizes", [])
    assert len(sizes) == 2

    cgrid = combined[0]["test"][0]["input"]
    # Remove the separator column to force separator detection failure
    idx = int(sizes[0].get("width", 0))
    mal = (
        [row[:idx] + row[idx + 1 :] for row in cgrid]
        if cgrid and cgrid[0] and idx < len(cgrid[0])
        else cgrid
    )

    decoded, _adjusted = combine_aug.apply_decoder_multi_task(mal, decoder)
    assert decoded, "No decoded splits returned"
    assert len(decoded) == 2, f"Expected 2 splits, got {len(decoded)}"

    for g, s in zip(decoded, sizes, strict=False):
        exp_h = s.get("height", 0)
        exp_w = s.get("width", 0)
        assert len(g) == exp_h and (len(g[0]) if g else 0) == exp_w, (
            f"Decoded grid dims mismatch. Expected {exp_w}x{exp_h}, got {(len(g[0]) if g else 0)}x{len(g)}"
        )


def test_combine_pipeline_multi_candidate_decoding():
    backup_config = copy.deepcopy(AUGMENTATION_CONFIG)
    try:
        for name, cfg in AUGMENTATION_CONFIG.items():
            if name == "combine":
                cfg["enabled"] = True
                cfg["use_for_inference"] = True
                cfg["max_tasks_to_combine"] = 2
                cfg["weight_inference"] = 1.0
                cfg["aug_before_with"] = "geometric_color"
            elif name == "geometric_color":
                cfg["enabled"] = True
                cfg["use_for_inference"] = False
            else:
                cfg["enabled"] = False
                cfg["use_for_inference"] = False

        mgr = AugmentationManager()
        task = _task_from_grid(_mk_grid(2, 2, 1))
        augmented, decoders, _stats = mgr.generate_augmentations(task, 1, "inference")
        assert augmented and decoders, "Expected combine augmentation with decoder chain"

        decoder = decoders[0]
        sequence = decoder.get("sequence") or []
        assert sequence and sequence[0].get("type") == "combine", "Combine decoder not in sequence head"
        combine_dec = sequence[0]
        post_sequence = sequence[1:]

        combined_grid = augmented[0]["test"][0]["input"]
        combined_txt = f"{output_prefix(combined_grid)}{grid_to_string(combined_grid)}"

        counters = {"total_raw": 0, "total_parsed": 0, "total_valid": 0, "max_empty_samples": 0, "empty_samples": 0}
        ctx = PostprocessContext(
            model_basename="model",
            model_settings={},
            per_run_store={},
            per_model_store={},
            aggregated_store={},
            task_postprocess_debug={},
            model_idx=0,
            run_idx=0,
            enable_self_ensemble=False,
            enable_model_ensemble=False,
            averaged_mode=False,
        )
        state = _init_postprocess_state(counters, ctx)

        results = _process_single_prediction(
            "task_key",
            0,
            0,
            combined_txt,
            "PROMPT",
            decoder,
            counters,
            ctx,
            state,
        )
        expected_count = len(combine_dec.get("original_sizes") or [])
        assert len(results) == expected_count, f"Expected {expected_count} decoded grids, got {len(results)}"
        assert counters["total_valid"] == expected_count, "Counters did not record all valid splits"

        combine_aug = mgr.augmentations["combine"]
        decoded_splits, _ = combine_aug.apply_decoder_multi_task(combined_grid, combine_dec)
        tail_desc = None
        if post_sequence:
            tail_desc = post_sequence[0] if len(post_sequence) == 1 else {"type": "chain", "sequence": post_sequence}

        expected = []
        for split in decoded_splits:
            decoded_split = apply_decoder_description(split, tail_desc) if tail_desc else split
            expected.append(decoded_split)
        assert results == expected, "Decoded grids do not match expected per-board splits"
    finally:
        AUGMENTATION_CONFIG.clear()
        AUGMENTATION_CONFIG.update(backup_config)


def test_raw_prediction_metadata_is_forwarded_without_undefined_augmentation_variable():
    grid = _mk_grid(2, 2, 3)
    counters = {"total_raw": 0, "total_parsed": 0, "total_valid": 0, "max_empty_samples": 0}
    ctx = PostprocessContext(
        model_basename="model",
        model_settings={},
        per_run_store={},
        per_model_store={},
        aggregated_store={},
        task_postprocess_debug={},
        model_idx=0,
        run_idx=0,
        enable_self_ensemble=False,
        enable_model_ensemble=False,
        averaged_mode=False,
    )
    state = _init_postprocess_state(counters, ctx)
    results = _process_single_prediction(
        "task_key",
        0,
        0,
        f"{output_prefix(grid)}{grid_to_string(grid)}",
        "PROMPT",
        {},
        counters,
        ctx,
        state,
        aug_res={
            "query_input": [[1, 2], [3, 4]],
            "legacy_output_metadata_enabled": True,
        },
    )
    assert results[0]["candidate_metadata"]["query_input"] == [[1, 2], [3, 4]]
    sidecar = results[0]["candidate_metadata"]["legacy_output_metadata"]
    assert sidecar["strict_match"] is True
    assert results[0]["candidate_metadata"]["samples"][0]["legacy_output_metadata"] == sidecar


if __name__ == "__main__":
    test_combine_inference_decoder_salvage()
    test_combine_separator_vertical_salvage()
    test_combine_pipeline_multi_candidate_decoding()
    print(

            "OK: combine inference decoder salvages mismatched grids and splits correctly "
            "for horizontal and separator vertical"

    )
