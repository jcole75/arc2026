from copy import deepcopy

from scripts.compare_matched_spec_decode_benchmarks import compare


def _document(label: str, wall: float, throughput: float) -> dict:
    return {
        "label": label,
        "contract": {"temperature": 0, "seed": 7},
        "repetitions": [
            {
                "wall_seconds": wall,
                "aggregate_completion_tokens_per_second": throughput,
                "prompt_tokens": 120,
                "completion_tokens": 80,
                "tool_calls": 2,
                "sessions": [
                    {"rounds": [{"response_sha256": "same"}]},
                ],
            }
        ],
    }


def test_promotes_only_matched_faster_challenger() -> None:
    report = compare(_document("control", 12.0, 10.0), _document("fast", 10.0, 12.0), 1.10)
    assert report["promoted"] is True
    assert report["wall_speedup"] == 1.2
    assert report["throughput_speedup"] == 1.2


def test_rejects_changed_response_even_when_faster() -> None:
    control = _document("control", 12.0, 10.0)
    challenger = deepcopy(_document("changed", 9.0, 14.0))
    challenger["repetitions"][0]["sessions"][0]["rounds"][0]["response_sha256"] = "different"
    report = compare(control, challenger, 1.10)
    assert report["promoted"] is False
    assert report["responses_equal"] is False
