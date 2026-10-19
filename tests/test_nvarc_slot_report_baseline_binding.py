from __future__ import annotations

from copy import deepcopy

import pytest

from src.modules.nvarc_opencode_ensemble import (
    classify_nvarc_slots,
    merge_nvarc_with_opencode,
    validate_slot_report,
)


def _challenges() -> dict[str, dict[str, object]]:
    return {
        "task": {
            "train": [],
            "test": [{"input": [[9]]}],
        }
    }


def _submission() -> dict[str, list[dict[str, list[list[int]]]]]:
    return {
        "task": [{"attempt_1": [[2]], "attempt_2": [[0]]}],
    }


def test_current_slot_report_binds_and_retains_primary_grid():
    challenges = _challenges()
    submission = _submission()
    report = classify_nvarc_slots(submission, challenges)

    validate_slot_report(report, challenges, baseline_submission=submission)
    merged, _stats = merge_nvarc_with_opencode(
        submission,
        [],
        challenges,
        report,
    )

    assert merged["task"][0]["attempt_1"] == [[2]]


def test_stale_same_shape_report_cannot_erase_current_primary_grid():
    challenges = _challenges()
    submission = _submission()
    stale = classify_nvarc_slots(submission, challenges)
    stale = deepcopy(stale)
    stale_row = stale["task"][0]
    stale_row["attempt_1"] = {
        **stale_row["attempt_1"],
        "grid": [[1]],  # same 1x1 shape, different older NVARC value
        "keep": False,
    }
    stale_row["attempt_2"]["keep"] = True
    stale_row["kept"] = ["attempt_2"]
    stale_row["empty"] = ["attempt_1"]

    with pytest.raises(ValueError, match="current NVARC baseline"):
        validate_slot_report(stale, challenges, baseline_submission=submission)

    with pytest.raises(ValueError, match="current NVARC baseline"):
        merge_nvarc_with_opencode(submission, [], challenges, stale)
