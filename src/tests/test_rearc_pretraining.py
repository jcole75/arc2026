"""Tests for RE-ARC powered pretraining dataset utilities."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


try:
    from src.modules.grid_utils import format_grid_display, is_grid
    from src.modules.rearc_pretraining import build_rearc_pretrain_records, load_rearc_puzzles
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.grid_utils import format_grid_display, is_grid
    from src.modules.rearc_pretraining import build_rearc_pretrain_records, load_rearc_puzzles


@pytest.mark.slow
def test_rearc_pretraining_sample_generation():
    """Ensure we can synthesize at least one prompt/answer pair from RE-ARC."""
    records = build_rearc_pretrain_records(
        include=["ARC-1 train"],
        shuffle=False,
        use_generators=False,
        augment=False,
        limit=1,
        max_examples_per_puzzle=4,
        min_examples_per_puzzle=2,
    )
    assert records, "Expected at least one pretraining record"
    sample = records[0]
    assert "prompt" in sample and sample["prompt"].startswith("solve:"), "Prompt missing expected format"
    assert "correct_answer" in sample and sample["correct_answer"].strip().endswith("."), (
        "Answer missing terminating period"
    )


@pytest.mark.slow
def test_rearc_pretraining_respects_target_records():
    """The builder should backfill records so callers only specify a target count."""
    target_records = 10
    records = build_rearc_pretrain_records(
        include=["ARC-1 train"],
        shuffle=False,
        use_generators=False,
        augment=False,
        limit=1,
        max_examples_per_puzzle=4,
        min_examples_per_puzzle=2,
        target_records=target_records,
    )
    assert len(records) == target_records, "Expected builder to repeat/reuse records to hit the target size"


@pytest.mark.slow
def test_rearc_puzzle_visualization_snapshot():
    """Load a puzzle and create ASCII visualizations of train/test grids."""
    puzzles = load_rearc_puzzles(
        include=["ARC-1 train"],
        shuffle=False,
        use_generators=False,
        augment=False,
        limit=1,
    )
    assert puzzles, "Expected at least one puzzle from RE-ARC"
    puzzle = puzzles[0]
    train_examples = puzzle.get("train", [])
    test_examples = puzzle.get("test", [])
    assert train_examples and is_grid(train_examples[0]["input"]), "Missing valid train example"
    assert test_examples and is_grid(test_examples[0]["input"]), "Missing valid test example"

    train_visual = format_grid_display(train_examples[0]["input"])
    test_visual = format_grid_display(test_examples[0]["input"])

    # Visualization should contain multiple rows separated by newlines.
    assert "\n" in train_visual and len(train_visual.splitlines()) >= len(train_examples[0]["input"])
    assert "\n" in test_visual and len(test_visual.splitlines()) >= len(test_examples[0]["input"])


@pytest.mark.slow
def test_rearc_loader_multiple_epochs_respects_limit():
    """Ensure multi-epoch sampling can exceed the base puzzle count."""
    puzzles = load_rearc_puzzles(
        include=["ARC-1 train"],
        shuffle=False,
        use_generators=False,
        augment=False,
        limit=450,
        epochs=2,
    )
    assert len(puzzles) == 450, "Expected loader to repeat to satisfy limit"
