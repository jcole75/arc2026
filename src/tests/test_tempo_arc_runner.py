from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_tempo_arc_qwen35_smoke import (  # noqa: E402
    TaskResult,
    _aggregate_task_metrics,
    _format_answer,
    _nvarc_row_to_sft_example,
    _task_reward_metrics,
)


def test_format_answer_can_emit_grid_tags():
    args = argparse.Namespace(answer_contract="grid_tags")

    assert _format_answer([[1, 2], [3, 4]], args) == "<grid>\n12\n34\n</grid><|im_end|>"


def test_nvarc_row_to_arc_prompt_sft_example():
    args = argparse.Namespace(
        answer_contract="grid_tags",
        nvarc_warmup_format="arc_prompt",
        nvarc_warmup_max_grid_cells=0,
        nvarc_warmup_weight=0.5,
    )
    row = {
        "prompt": (
            "solve: train input1 12 34 output1 5 2 2 12 21 43. "
            "input2 56 78 output2 5 2 2 56 65 87. "
            "test tinput1 90 12"
        ),
        "correct_answer": "5 2 2 90 09 21.",
        "puzzle_name": "unit_nvarc",
    }

    example = _nvarc_row_to_sft_example(row, 0, args, source_path="dummy.jsonl.gz")

    assert example is not None
    assert "## Pair 1" in example["prompt"]
    assert "# Test" in example["prompt"]
    assert example["target_grid"] == [[0, 9], [2, 1]]
    assert example["answer"] == "<grid>\n09\n21\n</grid><|im_end|>"
    assert example["weight"] == 0.5


def test_task_reward_metrics_include_shape_and_reward():
    row = TaskResult(
        task_id="task_0",
        base_id="task",
        test_idx=0,
        exact_top1=False,
        exact_top2=True,
        seconds=1.2,
        target_grid=[[1, 2], [3, 4]],
        attempts=[[[1, 2], [3, 0]], [[1, 2], [3, 4]]],
        checkpoint_dir="",
        error=None,
        timed_out=False,
    )

    metrics = _task_reward_metrics(row)
    aggregate = _aggregate_task_metrics([metrics])

    assert metrics["top1_shape_ok"] is True
    assert metrics["top1_reward"] < metrics["topk_best_reward"]
    assert metrics["topk_best_reward"] == 1.0
    assert metrics["top1_pixel_acc"] == 0.75
    assert metrics["topk_best_pixel_acc"] == 1.0
    assert aggregate["top1_shape_ok"] == 1
    assert aggregate["mean_topk_best_reward"] == 1.0
    assert aggregate["mean_top1_pixel_acc"] == 0.75


def test_task_reward_metrics_rowwise_pixel_allows_wrong_size():
    row = TaskResult(
        task_id="task_0",
        base_id="task",
        test_idx=0,
        exact_top1=False,
        exact_top2=False,
        seconds=1.2,
        target_grid=[[1, 2, 3], [4, 5, 6]],
        attempts=[[[1, 2, 3, 9], [4]]],
        checkpoint_dir="",
        error=None,
        timed_out=False,
    )

    metrics = _task_reward_metrics(row)

    assert metrics["top1_shape_ok"] is False
    assert metrics["top1_pixel_acc"] == (1.0 + (1 / 3)) / 2
