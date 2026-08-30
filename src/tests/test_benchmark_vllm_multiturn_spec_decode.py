from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK = load(
    "benchmark_vllm_multiturn_spec_decode",
    "scripts/benchmark_vllm_multiturn_spec_decode.py",
)
COMPARE = load(
    "compare_vllm_spec_decode_benchmarks",
    "scripts/compare_vllm_spec_decode_benchmarks.py",
)
COMPARE_MTP = load(
    "compare_vllm_mtp_benchmarks",
    "scripts/compare_vllm_mtp_benchmarks.py",
)


def test_parse_prometheus_sums_labels_and_filters_delta() -> None:
    before = BENCHMARK.parse_prometheus(
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 10\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="1"} 5\n'
        "unrelated 3\n"
    )
    after = BENCHMARK.parse_prometheus(
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 20\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="1"} 8\n'
        "unrelated 9\n"
    )
    assert before["vllm:spec_decode_num_accepted_tokens_total"] == 15
    assert BENCHMARK.metric_delta(before, after) == {
        "vllm:spec_decode_num_accepted_tokens_total": 13
    }


def test_append_tool_feedback_preserves_call_id() -> None:
    messages = []
    count = BENCHMARK.append_tool_feedback(
        messages,
        {
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {"name": "arc_python_executor", "arguments": "{}"},
                }
            ]
        },
    )
    assert count == 1
    assert messages[0]["tool_call_id"] == "call-1"
    assert "TRAIN_0_EXACT=true" in messages[0]["content"]


def document(label: str, wall: float, throughput: float) -> dict:
    return {
        "label": label,
        "contract": {"same": True},
        "repetitions": [
            {
                "wall_seconds": wall,
                "aggregate_completion_tokens_per_second": throughput,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "tool_calls": 2,
                "sessions": [
                    {"rounds": [{"response_sha256": "a"}, {"response_sha256": "b"}]}
                ],
            }
        ],
    }


def test_comparator_requires_matched_outputs_and_ten_percent() -> None:
    report = COMPARE.compare(document("mtp", 12.0, 100.0), document("dflash", 10.0, 120.0), 1.1)
    assert report["promoted"]
    changed = document("dflash", 10.0, 120.0)
    changed["repetitions"][0]["sessions"][0]["rounds"][1]["response_sha256"] = "c"
    assert not COMPARE.compare(document("mtp", 12.0, 100.0), changed, 1.1)["promoted"]


def test_mtp_comparator_requires_acceptance_and_speed() -> None:
    baseline = document("nomtp", 12.0, 100.0)
    mtp = document("mtp", 10.0, 120.0)
    mtp["repetitions"][0]["speculative_metric_delta"] = {
        COMPARE_MTP.ACCEPTED_METRIC: 90,
        COMPARE_MTP.DRAFT_METRIC: 100,
    }
    report = COMPARE_MTP.compare(
        baseline,
        mtp,
        minimum_speedup=1.05,
        minimum_acceptance=0.8,
    )
    assert report["promoted"]
    assert report["mtp_acceptance"] == 0.9

    mtp["repetitions"][0]["speculative_metric_delta"][COMPARE_MTP.ACCEPTED_METRIC] = 50
    assert not COMPARE_MTP.compare(
        baseline,
        mtp,
        minimum_speedup=1.05,
        minimum_acceptance=0.8,
    )["promoted"]
