import copy

import pytest
from scripts.account_rlm_crossmodel_timing import account_comparison


def clocks():
    def phase(start, ready, dispatch, finish):
        return dict(
            status="complete",
            expected_tasks=15,
            completed_tasks=15,
            terminal=True,
            exit_code=0,
            clock_domain="controller-A",
            startup_mode="fresh",
            server_started_unix=start,
            server_ready_unix=ready,
            dispatch_unix=dispatch,
            finished_unix=finish,
            handoff_sha256="a" * 64,
        )

    return dict(
        schema="rlm-crossmodel-phase-clocks-v1",
        clock_domain="controller-A",
        handoff_sha256="a" * 64,
        teacher=phase(100, 120, 130, 230),
        handoff_frozen_unix=235,
        coders={"27b": phase(240, 260, 270, 300), "9b": phase(350, 360, 370, 390)},
    )


def test_shared_teacher_is_charged_to_both_candidates_and_gaps_are_visible():
    report = account_comparison(clocks())
    assert report["arms"]["27b"]["reconstructed_generation_seconds"] == 130
    assert report["arms"]["9b"]["reconstructed_generation_seconds"] == 120
    assert report["arms"]["27b"]["reconstructed_cold_inclusive_seconds"] == 195
    assert report["arms"]["9b"]["reconstructed_cold_inclusive_seconds"] == 175
    assert report["arms"]["9b"]["teacher_start_to_arm_finish_receipt_span_seconds"] == 290
    assert report["observed_experiment_receipt_span_seconds"] == 290
    assert report["promotion_eligible"] is False


def test_warm_server_never_becomes_zero_cost_cold_start():
    receipt = clocks()
    receipt["coders"]["9b"]["startup_mode"] = "reused"
    report = account_comparison(receipt)["arms"]["9b"]
    assert report["coder"]["server_startup_seconds"] is None
    assert report["both_cold_starts_measured"] is False
    assert report["reconstructed_cold_inclusive_seconds"] is None
    assert report["reconstructed_incremental_window_seconds"] == 155


@pytest.mark.parametrize(
    "change",
    [
        {"status": "provider_interrupted"},
        {"terminal": False},
        {"completed_tasks": 14},
        {"exit_code": 1},
        {"clock_domain": "other-host"},
        {"server_started_unix": 200},
        {"finished_unix": None},
        {"finished_unix": float("nan")},
        {"finished_unix": 100},
        {"server_ready_unix": 500},
        {"dispatch_unix": True},
        {"handoff_sha256": "b" * 64},
    ],
)
def test_incomplete_or_inconsistent_receipts_do_not_produce_comparisons(change):
    receipt = copy.deepcopy(clocks())
    receipt["coders"]["9b"].update(change)
    with pytest.raises(ValueError):
        account_comparison(receipt)


def test_no_coder_before_shared_handoff():
    receipt = clocks()
    receipt["handoff_frozen_unix"] = 275
    with pytest.raises(ValueError, match="before handoff"):
        account_comparison(receipt)
