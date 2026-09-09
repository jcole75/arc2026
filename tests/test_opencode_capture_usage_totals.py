import json

from scripts.opencode_capture_usage_totals import capture_usage_totals


def test_cumulative_usage_not_double_counted_and_missing_requests_visible(tmp_path):
    for i, value in enumerate([
        dict(method="POST", path="/v1/chat/completions", complete=True,
             usage=dict(prompt_tokens=100, completion_tokens=20,
                        completion_tokens_details=dict(reasoning_tokens=15)),
             usage_events=[dict(prompt_tokens=100, completion_tokens=10),
                           dict(prompt_tokens=100, completion_tokens=20)]),
        dict(method="POST", path="/v1/responses", complete=False, error="disconnect",
             usage=dict(input_tokens=30, output_tokens=4)),
        dict(method="GET", path="/health", complete=True),
    ]):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "result.json").write_text(json.dumps(value))
    d = tmp_path / "active"
    d.mkdir()
    (d / "request.json").write_text(json.dumps(dict(method="POST", path="/v1/chat/completions")))
    result = capture_usage_totals(tmp_path)
    assert result["total"] == 154
    assert result["generation_requests"] == 3
    assert result["requests_missing_usage"] == 1
    assert result["unfinished_or_failed_requests"] == 2
    assert result["incomplete"] and not result["exact"]


def test_zero_usage_is_available_but_invalid_counts_are_not(tmp_path):
    d = tmp_path / "one"
    d.mkdir()
    base = dict(method="POST", path="/v1/chat/completions", complete=True)
    (d / "result.json").write_text(json.dumps(dict(base, usage=dict(prompt_tokens=0, completion_tokens=0))))
    result = capture_usage_totals(tmp_path)
    assert result["available"] and not result["incomplete"] and result["total"] == 0
    (d / "result.json").write_text(json.dumps(dict(base, usage=dict(prompt_tokens=True, completion_tokens=-1))))
    result = capture_usage_totals(tmp_path)
    assert not result["available"] and result["requests_missing_usage"] == 1
