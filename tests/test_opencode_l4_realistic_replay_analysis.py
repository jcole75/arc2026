from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "realistic_replay_analysis",
    ROOT / "scripts/analyze_opencode_l4_realistic_replay.py",
)
ANALYZER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ANALYZER)


def _wave(
    rate: float,
    ttft: float,
    *,
    count: int,
    complete: bool = True,
    hash_prefix: str = "h",
):
    requests = [
        {"status": "ok", "valid": True, "response_sha256": f"{hash_prefix}{index}"}
        for index in range(count if complete else count - 1)
    ]
    return {
        "requested": count,
        "complete_requests": len(requests),
        "completion_tokens_per_second": rate,
        "median_ttft_seconds": ttft,
        "requests": requests,
    }


def _arm(name: str, replicas: int, *, complete: bool = True, rate: float = 100.0):
    receipts = [
        {"success": True, "status": "reset_succeeded"}
        for _ in range(replicas)
    ]
    return {
        "arm": {
            "name": name,
            "tp": 4 if name == "tp4_mtp2_replay" else 2,
            "replicas": replicas,
            "mtp": 2,
            "batch": 8192,
        },
        "status": "complete" if complete else "partial_or_failed",
        "cases": [
            {
                "label": "c8",
                "concurrency": 8,
                "cold": {
                    "reset_receipts": receipts,
                    **_wave(rate, 0.2, count=8, complete=complete),
                },
                "repeat": _wave(rate * 1.1, 0.1, count=8, complete=complete),
            },
            {
                "label": "c16",
                "concurrency": 16,
                "cold": {
                    "reset_receipts": receipts,
                    **_wave(rate, 0.2, count=16, complete=complete),
                },
                "repeat": _wave(rate * 1.1, 0.1, count=16, complete=complete),
            },
        ],
    }


def test_complete_receipt_compares_speed_ttft_and_response_hashes():
    baseline = {"arms": [_arm("tp4_mtp2_replay", 1, rate=100.0)]}
    current = {
        "arms": [
            _arm("tp4_mtp2_replay", 1, rate=100.0),
            _arm("tp2x2_mtp2_replay", 2, rate=250.0),
        ]
    }

    summary = ANALYZER.summarize(current, baseline=baseline)

    assert summary["complete"] is True
    assert summary["complete_wave_count"] == 8
    assert summary["successful_reset_receipt_count"] == 6
    fairness = summary["fairness"]
    assert fairness["request_wave_concurrencies"] == [8, 16]
    assert fairness["arms"]["tp4_mtp2_replay"]["per_replica_max_num_seqs"] == 16
    assert fairness["arms"]["tp2x2_mtp2_replay"]["per_replica_max_num_seqs"] == 8
    assert fairness["arms"]["tp2x2_mtp2_replay"]["aggregate_max_num_batched_tokens"] == 16384
    assert fairness["attention_config"] == {"use_trtllm_attention": False}
    wins = [row for row in summary["speed_wins"] if row["arm"] == "tp2x2_mtp2_replay"]
    assert len(wins) == 4
    assert wins[0]["throughput_ratio_vs_baseline"] == 2.5
    assert wins[0]["ttft_delta_seconds_vs_baseline"] == 0.0
    assert wins[0]["response_hash_match_fraction"] == 1.0

    control_summary = ANALYZER.summarize(current)
    assert control_summary["baseline_mode"] == "control_arm_in_receipt"
    assert len(
        [row for row in control_summary["speed_wins"] if row["arm"] == "tp2x2_mtp2_replay"]
    ) == 4


def test_incomplete_wave_is_censored_and_cannot_be_a_speed_win():
    baseline = {"arms": [_arm("tp4_mtp2_replay", 1, rate=100.0)]}
    current = {
        "arms": [
            _arm("tp4_mtp2_replay", 1, rate=100.0),
            _arm("tp2x2_mtp2_replay", 2, complete=False, rate=9999.0),
        ]
    }

    summary = ANALYZER.summarize(current, baseline=baseline)

    assert summary["complete"] is False
    assert summary["complete_wave_count"] == 4
    assert summary["speed_wins"] == []
    incomplete = [
        row for row in summary["rows"] if row["arm"] == "tp2x2_mtp2_replay"
    ]
    assert all(row["complete"] is False for row in incomplete)
    assert all(row["comparison"]["eligible"] is False for row in incomplete)
    assert all("throughput_ratio_vs_baseline" not in row["comparison"] for row in incomplete)


def test_failed_reset_receipt_blocks_speed_win_even_when_waves_have_rows():
    baseline = {"arms": [_arm("tp4_mtp2_replay", 1, rate=100.0)]}
    current_arm = _arm("tp2x2_mtp2_replay", 2, rate=500.0)
    current_arm["cases"][0]["cold"]["reset_receipts"][1] = {
        "success": False,
        "status": "reset_failed",
    }

    summary = ANALYZER.summarize(
        {
            "arms": [_arm("tp4_mtp2_replay", 1), current_arm],
        },
        baseline=baseline,
    )

    assert summary["speed_wins"] == []
    blocked = [row for row in summary["rows"] if row["arm"] == "tp2x2_mtp2_replay"]
    assert all(row["comparison"]["reason"] == "current_arm_incomplete" for row in blocked)


def test_missing_and_failed_arms_are_reported():
    summary = ANALYZER.summarize(
        {"arms": [_arm("tp4_mtp2_replay", 1), {"arm": {"name": "other"}, "status": "error"}]}
    )

    assert summary["missing_arms"] == ["tp2x2_mtp2_replay"]
    assert {row["arm"] for row in summary["failed_or_incomplete_arms"]} == {
        "other"
    }


def test_malformed_arm_config_is_censored_without_crashing():
    summary = ANALYZER.summarize({"arms": [{"arm": [], "status": "complete"}]})
    assert summary["complete"] is False
    assert summary["failed_or_incomplete_arms"][0]["arm"] is None
