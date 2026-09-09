import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import run_opencode_single_call_pseudocode_teacher as teacher
from scripts.opencode_rlm_pseudocode_handoff import HandoffError, load_handoff


PANEL = {
    "task-b": {
        "train": [{"input": [[0, 1]], "output": [[1, 0]]}],
        "test": [{"input": [[8, 8]]}],
    },
    "task-a": {
        "train": [{"input": [[2]], "output": [[3]]}],
        "test": [{"input": [[7]]}],
    },
}


class _Response:
    def __init__(self, payload: bytes, status: int = 200):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


def _args(challenges: Path, output: Path) -> SimpleNamespace:
    return SimpleNamespace(
        challenges=challenges,
        output=output,
        base_url="http://127.0.0.1:8000/v1",
        model_id="qwen-teacher",
        model_family="Qwen3.8-27B",
        seed=20260910,
        concurrency=2,
        context_size=teacher.CONTEXT_SIZE,
        output_limit=teacher.OUTPUT_LIMIT,
        thinking_token_budget=None,
        request_timeout=None,
    )


def _write_panel(path: Path, panel=PANEL) -> bytes:
    raw = (json.dumps(panel, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(raw)
    return raw


def test_completion_url_accepts_only_loopback_api_shapes():
    assert teacher.completion_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/chat/completions"
    assert teacher.completion_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1/chat/completions"
    assert teacher.completion_url("http://127.0.0.1:8000/v1/chat/completions") == (
        "http://127.0.0.1:8000/v1/chat/completions"
    )
    with pytest.raises(ValueError, match="loopback"):
        teacher.completion_url("https://example.invalid/v1")
    with pytest.raises(ValueError, match="path"):
        teacher.completion_url("http://127.0.0.1:8000/custom")


def test_request_body_has_one_reasoning_enabled_call_and_no_tools():
    body = teacher.request_body(
        model_id="teacher",
        prompt="training prompt",
        seed=3,
        output_limit=teacher.OUTPUT_LIMIT,
        thinking_token_budget=None,
    )
    assert body["stream"] is False
    assert body["max_tokens"] == 32768
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "thinking_token_budget" not in body
    assert "temperature" not in body
    assert "tools" not in body and "functions" not in body


def test_explicit_reasoning_budget_is_opt_in():
    body = teacher.request_body(
        model_id="teacher",
        prompt="training prompt",
        seed=3,
        output_limit=teacher.OUTPUT_LIMIT,
        thinking_token_budget=8192,
    )
    assert body["thinking_token_budget"] == 8192


def test_prompt_contains_training_pairs_and_query_inputs_but_no_query_outputs():
    prompt = teacher.build_prompt(PANEL["task-a"])
    assert "Training pair 0 output" in prompt
    assert "3" in prompt
    assert "Query input 0:\n\n7" in prompt
    assert "Query output 0" not in prompt


def test_panel_makes_one_call_per_task_preserves_raw_response_and_builds_handoff(tmp_path, monkeypatch):
    panel_path = tmp_path / "challenges.json"
    panel_raw = _write_panel(panel_path)
    calls = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        calls.append((request.full_url, timeout, body))
        task_text = body["messages"][1]["content"]
        content = (
            "Find the marked object in each input, then reverse the order of its cells "
            "while preserving the canvas dimensions and relative colors."
            if "Training pair 0 input:\n\n0 1" in task_text
            else "For every non-background cell, increment its color modulo the palette and preserve shape."
        )
        payload = {
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": "I compared the training pairs."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 17, "reasoning_tokens": 9},
        }
        return _Response(json.dumps(payload).encode())

    monkeypatch.setattr(teacher, "urlopen", fake_urlopen)
    args = _args(panel_path, tmp_path / "run")
    result = teacher.run_panel(args)

    assert result["status"] == "complete"
    assert len(calls) == 2
    assert all(call[0].endswith("/v1/chat/completions") and call[1] is None for call in calls)
    assert all(call[2]["chat_template_kwargs"]["enable_thinking"] is True for call in calls)
    assert all("tools" not in call[2] for call in calls)
    assert all("thinking_token_budget" not in call[2] for call in calls)
    assert all("Query input 0" in call[2]["messages"][1]["content"] for call in calls)
    records = json.loads((args.output / "records.json").read_text())
    assert set(records["tasks"]) == set(PANEL)
    assert all(item["status"] == "complete" for item in records["tasks"].values())
    assert all(item["response"]["reasoning"] for item in records["tasks"].values())
    assert all((args.output / task_id / "response.raw.json").is_file() for task_id in PANEL)
    handoff = load_handoff(args.output / "handoff.json", panel_raw)
    assert handoff["coverage"] == 2
    assert handoff["query_inputs_visible_to_teacher"] is True
    assert handoff["query_labels_deployed"] is False
    assert (args.output / "COMPLETED.json").is_file()


def test_non_natural_finish_is_rejected_and_no_handoff_is_published(tmp_path, monkeypatch):
    panel_path = tmp_path / "challenges.json"
    _write_panel(panel_path, {"task-a": PANEL["task-a"]})

    def fake_urlopen(_request, timeout):
        assert timeout is None
        return _Response(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "A complete-looking hypothesis."},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 32768},
                }
            ).encode()
        )

    monkeypatch.setattr(teacher, "urlopen", fake_urlopen)
    args = _args(panel_path, tmp_path / "run")
    result = teacher.run_panel(args)

    assert result["status"] == "failed"
    task_result = json.loads((args.output / "task-a" / "result.json").read_text())
    assert task_result["status"] == "rejected"
    assert "non-natural" in task_result["error"]
    assert (args.output / "task-a" / "response.raw.json").is_file()
    assert not (args.output / "handoff.json").exists()
    assert (args.output / "FAILED.json").is_file()


def test_http_error_retains_raw_provider_body(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    panel_path = tmp_path / "challenges.json"
    _write_panel(panel_path, {"task-a": PANEL["task-a"]})
    error_body = b'{"error":{"message":"busy"}}'

    def fake_urlopen(_request, timeout):
        assert timeout is None
        raise HTTPError("http://127.0.0.1:8000/v1/chat/completions", 503, "busy", {}, _Body(error_body))

    monkeypatch.setattr(teacher, "urlopen", fake_urlopen)
    args = _args(panel_path, tmp_path / "run")
    result = teacher.run_panel(args)

    assert result["status"] == "failed"
    task_root = args.output / "task-a"
    assert (task_root / "response.raw.json").read_bytes() == error_body
    task_result = json.loads((task_root / "result.json").read_text())
    assert task_result["response"]["http_status"] == 503
    assert task_result["response"]["raw_sha256"]


def test_query_labels_are_rejected_before_any_output(tmp_path):
    labeled = json.loads(json.dumps(PANEL))
    labeled["task-a"]["test"][0]["output"] = [[3]]
    panel_path = tmp_path / "labeled.json"
    panel_path.write_text(json.dumps(labeled), encoding="utf-8")
    with pytest.raises(HandoffError, match="query label"):
        teacher.load_panel(panel_path)


def test_nonempty_output_root_is_not_reused(tmp_path, monkeypatch):
    panel_path = tmp_path / "challenges.json"
    _write_panel(panel_path, {"task-a": PANEL["task-a"]})
    output = tmp_path / "run"
    output.mkdir()
    (output / "old").write_text("preserve", encoding="utf-8")
    args = _args(panel_path, output)
    monkeypatch.setattr(teacher, "urlopen", lambda *_args, **_kwargs: pytest.fail("must not call model"))
    with pytest.raises(FileExistsError, match="nonempty"):
        teacher.run_panel(args)


class _Body:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def close(self):
        return None
