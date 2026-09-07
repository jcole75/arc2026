from __future__ import annotations

import pytest

from src.modules.qwen_drm_ensemble import classify_qwen_slots, grid_key
from src.modules.qwen_drm_giotto_cascade import (
    merge_qwen_drm_giotto,
    qwen_unanswered_base_keys,
)


def _challenges():
    return {
        "missing": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        },
        "copy": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[4, 4]]}],
        },
        "kept": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[5]]}],
        },
    }


def test_cascade_assigns_drm_first_and_giotto_second_for_qwen_holes():
    challenges = _challenges()
    qwen = {
        "missing": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "copy": [{"attempt_1": [[4, 4]], "attempt_2": [[8, 8]]}],
        "kept": [{"attempt_1": [[6]], "attempt_2": [[7]]}],
    }
    report = classify_qwen_slots(qwen, challenges)
    assert qwen_unanswered_base_keys(report) == ["missing_0"]

    merged, stats = merge_qwen_drm_giotto(
        qwen,
        {
            "missing_0": [[[9]], [[2]]],
            "copy_0": [[[1, 1]]],
            "kept_0": [[[2, 2]]],
        },
        {
            "missing_0": [[[9]], [[8]]],
            "copy_0": [[[3, 3]]],
        },
        challenges,
        report,
    )

    assert merged["missing"][0] == {"attempt_1": [[9]], "attempt_2": [[8]]}
    assert merged["copy"][0] == {"attempt_1": [[1, 1]], "attempt_2": [[8, 8]]}
    assert merged["kept"] == qwen["kept"]
    assert stats["drm_attempt_1"] == 2
    assert stats["giotto_attempt_2"] == 1


def test_cascade_keeps_second_drm_candidate_until_giotto_commits():
    challenges = {"missing": _challenges()["missing"]}
    qwen = {"missing": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    report = classify_qwen_slots(qwen, challenges)

    before, before_stats = merge_qwen_drm_giotto(
        qwen,
        {"missing_0": [[[7]], [[8]]]},
        {},
        challenges,
        report,
    )
    after, after_stats = merge_qwen_drm_giotto(
        qwen,
        {"missing_0": [[[7]], [[8]]]},
        {"missing_0": [[[6]]]},
        challenges,
        report,
    )

    assert before["missing"][0] == {"attempt_1": [[7]], "attempt_2": [[8]]}
    assert before_stats["drm_attempt_2"] == 1
    assert after["missing"][0] == {"attempt_1": [[7]], "attempt_2": [[6]]}
    assert after_stats["giotto_attempt_2"] == 1


def test_giotto_never_replaces_a_qwen_answered_query():
    challenges = {"kept": _challenges()["kept"]}
    qwen = {"kept": [{"attempt_1": [[6]], "attempt_2": [[7]]}]}
    report = classify_qwen_slots(qwen, challenges)
    merged, _stats = merge_qwen_drm_giotto(
        qwen,
        {},
        {"kept_0": [[[9]]]},
        challenges,
        report,
    )
    assert merged == qwen


def test_low_occurrence_second_is_replaced_only_after_drm_candidate_exists():
    challenges = {"kept": _challenges()["kept"]}
    qwen = {"kept": [{"attempt_1": [[6]], "attempt_2": [[7]]}]}
    occurrence_counts = {
        "kept_0": {
            grid_key([[6]]): 3,
            grid_key([[7]]): 1,
        }
    }
    report = classify_qwen_slots(qwen, challenges, occurrence_counts=occurrence_counts)
    assert report["kept"][0]["attempt_2"]["reason"] == "low_occurrence"

    before, _ = merge_qwen_drm_giotto(qwen, {}, {}, challenges, report)
    after, _ = merge_qwen_drm_giotto(
        qwen,
        {"kept_0": [[[8]]]},
        {"kept_0": [[[9]]]},
        challenges,
        report,
    )

    assert before == qwen
    assert after["kept"][0] == {"attempt_1": [[6]], "attempt_2": [[8]]}


def test_candidate_filter_rejects_query_copy_placeholder_and_duplicate():
    challenges = {"missing": _challenges()["missing"]}
    qwen = {"missing": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    report = classify_qwen_slots(qwen, challenges)

    merged, _ = merge_qwen_drm_giotto(
        qwen,
        {"missing_0": [[[3]], [[0]], [[8]], [[8]], [[9]]]},
        {"missing_0": [[[3]], [[0]], [[8]], [[7]]]},
        challenges,
        report,
    )

    assert merged["missing"][0] == {"attempt_1": [[8]], "attempt_2": [[7]]}


def test_merge_fails_closed_when_frozen_slot_report_is_incomplete():
    challenges = {"kept": _challenges()["kept"]}
    qwen = {"kept": [{"attempt_1": [[6]], "attempt_2": [[7]]}]}

    with pytest.raises(ValueError, match="missing task"):
        merge_qwen_drm_giotto(qwen, {}, {}, challenges, {})
