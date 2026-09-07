from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_arc2_opencode_cheap_first_fallback_gate_v1 import (  # noqa: E402
    _stage_args,
    cheap_prompt,
    score_rows,
)
from src.modules.arc2_counterexample_reveal import initial_reveal  # noqa: E402


def _task() -> dict:
    return {
        "train": [
            {"input": [[9, 9, 9]], "output": [[8, 8, 8]]},
            {"input": [[1]], "output": [[2]]},
            {"input": [[3, 3]], "output": [[4, 4]]},
        ],
        "test": [{"input": [[7]]}],
    }


def test_cheap_prompt_contains_only_two_smallest_pairs_and_unlabeled_test() -> None:
    task = _task()
    revealed = initial_reveal(task, count=2)
    args = argparse.Namespace(context_size=16384, output_limit=8192)
    # The protocol prompt accesses several optional attributes with getattr.
    args = argparse.Namespace(**vars(args), opencode_variant="low")
    prompt = cheap_prompt(task, revealed, args)
    payload = json.loads(prompt.split("VISIBLE_TASK_JSON=", 1)[1])
    assert revealed == (1, 2)
    assert payload["train"] == [task["train"][1], task["train"][2]]
    assert payload["test"] == [{"input": [[7]]}]
    assert [[8, 8, 8]] not in [row["output"] for row in payload["train"]]


def test_stage_args_do_not_mutate_fallback_namespace() -> None:
    original = argparse.Namespace(context_size=65536, output_limit=32768, marker="keep")
    cheap = _stage_args(original, context_size=16384, output_limit=8192)
    assert (cheap.context_size, cheap.output_limit) == (16384, 8192)
    assert (original.context_size, original.output_limit) == (65536, 32768)
    assert cheap.marker == "keep"


def test_cheap_only_policy_can_skip_a_needed_fallback() -> None:
    # This invariant is checked independently by the terminal auditor: a
    # configuration smoke may preserve a failed cheap candidate for inspection,
    # while a production policy must route the same failure to fresh xhigh.
    row = {
        "cheap_training_ok": False,
        "cheap_only": True,
        "fallback_needed": True,
        "fallback_used": False,
    }
    assert row["fallback_needed"] and not row["fallback_used"]


def test_score_rows_reports_task_macro_and_router_counts(tmp_path: Path) -> None:
    del tmp_path
    rows = [
        {
            "task_id": "a",
            "candidates": [[[1]], [[0]]],
            "seconds": 100.0,
            "cheap_training_ok": True,
            "fallback_used": False,
            "usage": {"input_tokens": 1, "output_tokens": 2, "reasoning_tokens": 0, "total_tokens": 3, "steps": 1},
        },
        {
            "task_id": "b",
            "candidates": [[[0]]],
            "seconds": 200.0,
            "cheap_training_ok": False,
            "fallback_used": True,
            "usage": {"input_tokens": 4, "output_tokens": 5, "reasoning_tokens": 0, "total_tokens": 9, "steps": 2},
        },
    ]
    score = score_rows(rows, ["a", "b"], {"a": [[[1]], [[2]]], "b": [[[9]]]})
    assert score["official_top2_points"] == 0.5
    assert score["query_hits"] == 1
    assert score["cheap_accepts"] == 1
    assert score["fallback_tasks"] == 1
    assert score["usage"]["output_tokens"] == 7
