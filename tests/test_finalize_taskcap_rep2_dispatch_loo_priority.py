import json

import scripts.finalize_taskcap_rep2_dispatch_loo_priority_20260919 as finalizer


def _write(path, value):
    path.write_text(json.dumps(value) + "\n")


def test_decision_selects_capped_only_when_replication_gate_passes(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    result_path = tmp_path / "result.json"
    decision_path = tmp_path / "decision.json"
    _write(source, {"startup_through_cleanup_seconds": 3600.0, "top2_exact_outputs": 7})
    _write(result_path, {"sealed": True})
    monkeypatch.setattr(finalizer, "SOURCE_RESULT", source)
    monkeypatch.setattr(finalizer, "RESULT", result_path)
    monkeypatch.setattr(finalizer, "DECISION", decision_path)
    base = {
        "score_sealed": True,
        "legitimacy_audit_passed": True,
        "query_labels_deployed": False,
        "startup_through_cleanup_seconds": 3600.0,
        "top2_exact_outputs": 4,
        "top2_exact_outputs_per_hour": 4.0,
        "official_top2_points": 1.5,
    }
    decision = finalizer.decide(base)
    assert decision["selected_variant"] == "capped"
    assert decision["cap_replication_gate_passed"] is True
    assert decision["two_cap_run_pooled"]["top2_exact_outputs_per_hour"] == 5.5

    base["official_top2_points"] = 1.0
    decision = finalizer.decide(base)
    assert decision["selected_variant"] == "uncapped"
    assert decision["cap_replication_gate_passed"] is False


def test_rl_successor_preserves_loo_bundle_without_dispatch_instruction(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    result_path = tmp_path / "result.json"
    decision_path = tmp_path / "decision.json"
    _write(source, {"startup_through_cleanup_seconds": 3600.0, "top2_exact_outputs": 7})
    _write(result_path, {"sealed": True})
    monkeypatch.setattr(finalizer, "SOURCE_RESULT", source)
    monkeypatch.setattr(finalizer, "RESULT", result_path)
    monkeypatch.setattr(finalizer, "DECISION", decision_path)
    decision = finalizer.decide({
        "score_sealed": True,
        "legitimacy_audit_passed": True,
        "query_labels_deployed": False,
        "startup_through_cleanup_seconds": 3600.0,
        "top2_exact_outputs": 4,
        "top2_exact_outputs_per_hour": 4.0,
        "official_top2_points": 1.5,
    }, successor="rl")
    assert "hand GPU to harness-adaptation RL" in decision["next_action"]
    assert "dispatch" not in decision["next_action"]
