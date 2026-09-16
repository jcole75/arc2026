from scripts.finalize_opencode_c15_rescue_only_20260915 import (
    REQUIRED_WIRE_CHECKS,
    choose_branch,
    live_wire_valid,
)


def valid_wire():
    return {
        'status': 'live_wire_match_with_expected_run_identity_paths',
        'comparison': {key: True for key in REQUIRED_WIRE_CHECKS},
    }


def test_live_wire_gate_requires_every_equality_including_seed():
    wire = valid_wire()
    assert live_wire_valid(wire)
    del wire['comparison']['seed_equal']
    assert not live_wire_valid(wire)


def test_live_wire_gate_rejects_wrong_summary_status():
    wire = valid_wire()
    wire['status'] = 'partial'
    assert not live_wire_valid(wire)


def test_branch_rule_selects_rescue_replication_for_better_score():
    assert choose_branch(11.0, 3600.0, 10.5, 3605.0, True)[0] == 'rescue_only_vs_on'


def test_branch_rule_selects_on_off_when_repair_removal_loses_score():
    assert choose_branch(9.0, 3600.0, 10.5, 3605.0, True)[0] == 'on_vs_off'


def test_branch_rule_holds_invalid_isolation():
    assert choose_branch(11.0, 3600.0, 10.5, 3605.0, False)[0] == 'hold_for_review'
