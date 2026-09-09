import io
import json

import pytest
from scripts.smoke_rlm_model_admission import check_admission


def stream(*, tokens=40_001, finish="stop", model="synthetic", done=True):
    events = [
        {"model": model, "choices": [{"delta": {"content": "READY"}, "finish_reason": None}]},
        {
            "model": model,
            "choices": [{"delta": {}, "finish_reason": finish}],
            "usage": {"prompt_tokens": tokens, "completion_tokens": 1, "total_tokens": tokens + 1},
        },
    ]
    text = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    if done:
        text += "data: [DONE]\n\n"
    return io.BytesIO(text.encode())


def test_reserves_real_native_output_allowance_without_a_task_deadline(monkeypatch, tmp_path):
    def open_url(request, timeout):
        body = json.loads(request.data)
        assert timeout is None
        assert body["max_tokens"] == 32000
        assert body["stream"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return stream()

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    report = check_admission("http://127.0.0.1:8006", "synthetic", tmp_path / "smoke")
    assert report["admission_tokens"] == 72001
    assert report["official_score_claimed"] is False


@pytest.mark.parametrize("change", [{"tokens": 100}, {"finish": "length"}, {"model": "wrong"}, {"done": False}])
def test_false_admission_success_rejected_and_failure_preserved(change, monkeypatch, tmp_path):
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: stream(**change))
    with pytest.raises(ValueError):
        check_admission("http://127.0.0.1:8006", "synthetic", tmp_path / "smoke")
    assert (tmp_path / "smoke/FAILED.json").is_file()
    assert (tmp_path / "smoke/stream.sse").is_file()
    assert not (tmp_path / "smoke/RECEIPT.json").exists()


def test_remote_target_rejected_before_writes(tmp_path):
    with pytest.raises(ValueError):
        check_admission("https://example.com", "synthetic", tmp_path / "smoke")
    assert not (tmp_path / "smoke").exists()
