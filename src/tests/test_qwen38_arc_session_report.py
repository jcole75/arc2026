from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from qwen38_arc_session_report import cell_stats, enrich_item, format_item_line, summarize_items


def test_cell_stats_exact_and_partial():
    gold = [[1, 2], [3, 4]]
    exact = cell_stats([[1, 2], [3, 4]], gold)
    assert exact["exact"] is True
    assert exact["shape_match"] is True
    assert exact["cell_correct"] == 4
    assert exact["cell_accuracy"] == 1.0

    partial = cell_stats([[1, 9], [3, 4]], gold)
    assert partial["exact"] is False
    assert partial["cell_correct"] == 3
    assert partial["cell_accuracy"] == 0.75

    mismatch_shape = cell_stats([[1, 2, 0]], gold)
    assert mismatch_shape["shape_match"] is False
    assert mismatch_shape["cell_correct"] == 2
    assert mismatch_shape["cell_total"] == 4


def test_enrich_item_line_contains_per_item_stats():
    item = enrich_item(
        {
            "task_id": "task_24",
            "test_index": 0,
            "correct": True,
            "seconds": 12.5,
            "pred": [[0, 1], [2, 3]],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "content": "[[0,1],[2,3]]",
            "reasoning": "think",
        },
        task={
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[9, 9], [8, 8]]}],
        },
        gold=[[0, 1], [2, 3]],
    )
    line = format_item_line(item)
    assert item["shape_match"] is True
    assert item["cell_accuracy"] == 1.0
    assert item["tokens_per_sec"] == 1.6
    assert "task_24[0] HIT" in line
    assert "cells=4/4" in line
    assert item["submission_status"] == "explicit_json"


def test_hit_max_tokens_uses_finish_reason_not_cumulative_usage():
    common = {
        "task_id": "task_x",
        "pred": [[1]],
        "usage": {"completion_tokens": 50000},
        "max_tokens": 24576,
    }
    stopped = enrich_item({**common, "finish_reason": "stop"}, task=None, gold=[[1]])
    limited = enrich_item({**common, "finish_reason": "length"}, task=None, gold=[[1]])
    assert stopped["hit_max_tokens"] is False
    assert limited["hit_max_tokens"] is True


def test_code_only_prediction_is_reported_as_no_submission():
    item = enrich_item(
        {
            "task_id": "task_code",
            "correct": True,
            "pred": [[1, 2], [3, 4]],
            "content": (
                "<tool_call><parameter=code>\n"
                "candidate = [[1, 2], [3, 4]]\n"
                "</parameter></tool_call>"
            ),
        },
        task=None,
        gold=[[1, 2], [3, 4]],
    )
    assert item["submission_status"] == "no_submission"
    assert item["pred"] is None
    assert item["correct"] is False
    assert item["cell_correct"] == 0


def test_nvidia_boxed_grid_is_reported_as_explicit_grid():
    item = enrich_item(
        {
            "task_id": "task_boxed",
            "content": "\\boxed{\n12\n34\n}",
            "usage": {},
        },
        task=None,
        gold=[[1, 2], [3, 4]],
    )
    assert item["submission_status"] == "explicit_grid"
    assert item["pred"] == [[1, 2], [3, 4]]
    assert item["correct"] is True


def test_summary_recomputes_task_exact_and_no_submission():
    summary = summarize_items(
        [
            {"task_id": "a", "correct": True, "top1_correct": True, "submission_status": "explicit_json"},
            {"task_id": "b", "correct": False, "top1_correct": False, "submission_status": "no_submission"},
        ]
    )
    assert summary["task_exact"] == 1
    assert summary["no_submission"] == 1
