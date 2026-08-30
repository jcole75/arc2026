from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "score_qwen38_light_ttt_airv",
    ROOT / "scripts" / "score_qwen38_light_ttt_airv.py",
)
assert SPEC is not None and SPEC.loader is not None
scorer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scorer
SPEC.loader.exec_module(scorer)


def test_score_arm_uses_task_macro_and_three_vote_consensus_only():
    arm = {
        "consensus": {
            "a": {"attempt_1": [[[1]], [[9]]], "attempt_2": [[[8]], [[2]]]},
            "b": {"attempt_1": None, "attempt_2": None},
        },
        "elapsed_seconds": 360,
        "parsed_rows": 8,
        "generated_tokens": 100,
        "capped_rows": 0,
    }
    result = scorer._score_arm(
        arm,
        ["a", "b"],
        {"a": [[[1]], [[2]]], "b": [[[3]]]},
        training_seconds=0,
    )

    assert result["official_top1"] == 0.5
    assert result["official_top2"] == 1.0
    assert result["strict_top1"] == 0.0
    assert result["strict_top2"] == 1.0
    assert result["exact_top2_task_ids"] == ["a"]
