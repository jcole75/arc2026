from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_qwen38_server import (  # noqa: E402
    completion_tokens,
    response_text,
    run_concurrency_trial,
    run_one,
)


def fake_request(_url, payload, _timeout):
    return {
        "choices": [{"message": {"content": "READY"}, "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": payload["max_tokens"],
            "total_tokens": 12 + payload["max_tokens"],
        },
    }


def test_completion_tokens_prefers_server_usage():
    assert completion_tokens({"usage": {"completion_tokens": 123}}) == 123


def test_response_text_preserves_reasoning_then_final_answer():
    payload = {"choices": [{"message": {"reasoning_content": "think", "content": "READY"}}]}
    assert response_text(payload) == "thinkREADY"


def test_run_one_records_usage_and_finish_reason():
    result = run_one(
        endpoint="http://server",
        model="model",
        max_tokens=64,
        timeout=1,
        prompt="test",
        request_fn=fake_request,
    )
    assert result["ok"] is True
    assert result["completion_tokens"] == 64
    assert result["finish_reason"] == "length"
    assert len(result["response_sha256"]) == 64
    assert result["response_bytes"] == 5


def test_concurrency_trial_aggregates_all_requests():
    result = run_concurrency_trial(
        endpoint="http://server",
        model="model",
        concurrency=3,
        requests_per_worker=2,
        max_tokens=32,
        timeout=1,
        prompt="test",
        request_fn=fake_request,
    )
    assert result["request_count"] == 6
    assert result["successful_requests"] == 6
    assert result["total_completion_tokens"] == 192
    assert result["aggregate_completion_tokens_per_second"] > 0
    assert len(result["response_sha256s"]) == 6
