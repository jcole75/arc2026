import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("receipt_analyzer", Path(__file__).resolve().parents[1] / "scripts/analyze_hidden_receipts.py")
analyzer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyzer)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_decode_windows_cross_midnight_and_use_cumulative_preemptions():
    start = datetime(2026, 12, 31, 23, 59, 50, tzinfo=timezone.utc).timestamp()
    log = "\n".join([
        "INFO 01-01 00:00:00 Engine 000: Avg generation throughput: 100 tokens/s, Running: 12 reqs, GPU KV cache usage: 64%",
        "WARNING 01-01 00:00:02 Sequence group is preempted; total_num_cumulative_preemption=51",
        "INFO 01-01 00:00:10 Engine 000: Avg generation throughput: 200 tokens/s, Running: 10 reqs, GPU KV cache usage: 90%",
        "WARNING 01-01 00:00:11 Sequence group is preempted; total_num_cumulative_preemption=53",
        "WARNING 01-01 00:00:12 Sequence group is preempted; total_num_cumulative_preemption=1",  # restart
        "INFO 01-01 00:00:20 Engine 000: Avg generation throughput: 300 tokens/s, Running: 8 reqs, GPU KV cache usage: 95%",
    ])
    result = analyzer.log_windows(log, start, start + 30, window_seconds=20)
    assert result["generation_tok_s"] == 200
    assert [w["tok_s"] for w in result["windows"]] == [150, 300]
    assert [w["preemptions"] for w in result["windows"]] == [51, 3]
    assert result["preemptions"] == 54


def test_log_integrates_engines_deduplicates_samples_and_leaves_gaps_unfilled():
    start = datetime(2026, 10, 10, tzinfo=timezone.utc).timestamp()
    a = "INFO 10-10 00:00:10 Engine 000: Avg generation throughput: 100 tokens/s"
    b = "INFO 10-10 00:00:10 Engine 001: Avg generation throughput: 200 tokens/s"
    result = analyzer.log_windows("\n".join([a, a, b]), start, start + 30, window_seconds=10)
    assert [w["tok_s"] for w in result["windows"]] == [300, None, None]
    assert result["generation_tok_s"] == 100  # no extrapolation into final 20 s


def test_equal_candidates_report_shared_provenance_and_invalid_grids_are_empty():
    published = {"t": [{"attempt_1": [[1]], "attempt_2": [[2]]}, {"attempt_1": [[0]], "attempt_2": [[1], [1, 2]]}]}
    direct = {"t": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}
    slots = {"slots": {"t": [{"attempt_1": {"grid": [[1]], "keep": True}}]}}
    result = analyzer.slot_sources(published, direct, slots, second_guess=True)
    assert result["counts"] == {"27B_a1+NVARC_a1": 1, "27B_sg": 1, "empty": 2}


def test_nested_bundle_reports_real_timing_coverage_caps_and_truncated_journal(tmp_path):
    root, run = tmp_path, tmp_path / "run"
    start = datetime(2026, 10, 10, tzinfo=timezone.utc).timestamp()
    dump(root / "canonical_nvarc_primary_receipt.json", {"primary_elapsed_seconds": 123.5})
    dump(run / "DIRECT_FINISHED.json", {"started_unix": start, "finished_unix": start + 30,
         "requests": 4, "target_count": 3, "capped": 1, "timed_out": True})
    dump(run / "FINAL_RECEIPT.json", {"run_id": "r", "training_phase_seconds": 0,
         "competition": {"mode": "competition_rerun"}})
    rows = [
        {"task": "t", "test_index": 0, "attempt": 1, "parsed": True, "finish": "stop"},
        {"task": "t", "test_index": 0, "attempt": 2, "second_guess": True, "finish": "length"},
        {"task": "t", "test_index": 1, "attempt": 1, "error": "HTTP 400"},
        {"task": "t", "test_index": 2, "attempt": 1, "skipped": "deadline"},
    ]
    (run / "direct").mkdir()
    (run / "direct/records.jsonl").write_text("\n".join(map(json.dumps, rows)) + '\n{"task":')
    r = analyzer.analyze_bundle(root)[0]
    assert r["nvarc_seconds"] == 123.5
    assert r["outputs_reached"] == 2
    assert r["outputs_answered"] == 1
    assert r["followups_asked"] == 1
    assert r["cap_hits"] == {"second_guess": 1}
    assert r["server_log"] is None
    assert any("malformed" in w for w in r["warnings"])
    assert any("lower bounds" in w for w in r["warnings"])
    assert "unknown" in analyzer.markdown([r])


def test_absent_nvarc_timing_is_not_zero_training_phase(tmp_path):
    dump(tmp_path / "FINAL_RECEIPT.json", {"training_phase_seconds": 0})
    r = analyzer.analyze_bundle(tmp_path)[0]
    assert r["nvarc_seconds"] is None
    assert r["outputs_reached"] is None
    assert r["cap_hits"] is None


def test_protected_directories_and_symlinks_are_not_indexed(tmp_path, monkeypatch):
    dump(tmp_path / "normal/DIRECT_FINISHED.json", {})
    (tmp_path / "alias").symlink_to(tmp_path / "normal", target_is_directory=True)

    def walk(*args, **kwargs):
        dirs = ["arc3-protected", "normal", "alias"]  # synthetic name only; no protected directory is created/read
        yield str(tmp_path), dirs, []
        assert dirs == ["normal"]
        yield str(tmp_path / "normal"), [], ["DIRECT_FINISHED.json"]

    monkeypatch.setattr(analyzer.os, "walk", walk)
    assert [p.relative_to(tmp_path).as_posix() for p in analyzer.safe_files(tmp_path)] == ["normal/DIRECT_FINISHED.json"]
    with pytest.raises(ValueError, match="protected path"):
        list(analyzer.safe_files(tmp_path / "arc3-protected"))
