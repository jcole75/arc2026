import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import arc_rlm_support as rlm
from arc_training_repl import namespace


def write_config(workspace, *, deadline=None, base_url="http://127.0.0.1:8000"):
    (workspace / rlm.CONFIG_NAME).write_text(
        json.dumps(
            {
                "base_url": base_url,
                "deadline_unix": deadline if deadline is not None else time.time() + 600,
                "model_id": "helper-model",
                "seed": 100,
            }
        )
    )


class FakeSocket:
    def __init__(self):
        self.timeouts = []

    def settimeout(self, seconds):
        self.timeouts.append(seconds)


class FakeResponse:
    def __init__(self, lines, *, socket=None):
        self.lines = iter(lines)
        self.fp = type("FP", (), {})()
        self.fp.raw = type("Raw", (), {})()
        self.fp.raw._sock = socket or FakeSocket()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def readline(self):
        return next(self.lines, b"")


class FragmentedResponse(FakeResponse):
    """A line-buffering response whose SSE frames arrive in fragments."""

    def __init__(self, fragments, *, socket=None, delay_seconds=0.0):
        super().__init__([], socket=socket)
        self.fragments = iter(fragments)
        self.buffer = b""
        self.delay_seconds = delay_seconds

    def readline(self):
        while b"\n" not in self.buffer:
            try:
                fragment = next(self.fragments)
            except StopIteration:
                line, self.buffer = self.buffer, b""
                return line
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
            self.buffer += fragment
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line + b"\n"


def sse(*events):
    return [
        (b"data: " + json.dumps(event).encode() + b"\n")
        for event in events
    ] + [b"data: [DONE]\n"]


def test_helper_streams_content_reasoning_and_usage(monkeypatch, tmp_path):
    write_config(tmp_path)
    sock = FakeSocket()
    captured = {}

    def urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(req.data)
        return FakeResponse(
            sse(
                {"choices": [{"delta": {"reasoning_content": "inspect "}}]},
                {"choices": [{"delta": {"content": "transform(grid)"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}},
            ),
            socket=sock,
        )

    monkeypatch.setattr(rlm.request, "urlopen", urlopen)
    result = rlm.make_helper(tmp_path)("Which hypothesis fits?", {"example": "selected"})

    assert result == {
        "content": "transform(grid)",
        "reasoning": "inspect ",
        "finish_reason": "stop",
        "error": None,
    }
    assert captured["url"].endswith("/v1/arc-rlm/chat/completions")
    assert captured["payload"]["stream"] is True
    assert captured["payload"]["stream_options"] == {"include_usage": True}
    assert captured["payload"]["max_tokens"] == rlm.MAX_TOKENS
    assert captured["payload"]["seed"] == 101
    assert captured["payload"]["messages"][1]["content"].endswith(
        '{"example": "selected"}'
    )
    # The default finite wall budget, rather than a new 30-second transport
    # cap, controls the initial request timeout.
    assert captured["timeout"] > 30
    assert captured["timeout"] <= rlm.CALL_SECONDS
    assert sock.timeouts and all(timeout > 0 for timeout in sock.timeouts)

    events = [json.loads(line) for line in (tmp_path / rlm.JOURNAL_NAME).read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "finished"]
    assert events[1]["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    assert events[1]["usage_incomplete"] is False
    assert events[0]["helper_deadline_unix"] is not None
    assert events[1]["helper_deadline_unix"] == events[0]["helper_deadline_unix"]
    assert events[1]["helper_wall_seconds"] == rlm.DEFAULT_HELPER_WALL_SECONDS
    assert events[1]["helper_max_tokens"] == rlm.DEFAULT_HELPER_MAX_TOKENS
    assert events[1]["request_seed"] == 101
    assert events[1]["transport_idle_seconds"] == rlm.TRANSPORT_IDLE_SECONDS
    assert events[1]["timeout_kind"] is None
    assert events[0]["response_headers_received_unix"] is None
    assert events[0]["first_sse_data_seconds"] is None
    assert events[1]["response_headers_received_unix"] is not None
    assert events[1]["first_sse_data_unix"] is not None
    assert events[1]["first_reasoning_unix"] is not None
    assert events[1]["first_final_content_unix"] is not None
    assert events[1]["last_sse_data_unix"] is not None
    assert events[1]["first_reasoning_seconds"] <= events[1]["first_final_content_seconds"]
    assert events[1]["first_final_content_seconds"] <= events[1]["last_sse_data_seconds"]
    assert events[1]["sse_data_event_count"] == 4
    assert events[1]["sse_data_bytes"] > 0
    assert events[1]["request_elapsed_seconds"] >= 0
    assert rlm.helper_stages(tmp_path)[0]["event"] == "finished"


def test_helper_rejects_unsafe_endpoint_and_oversized_input(tmp_path):
    write_config(tmp_path, base_url="https://model.example.invalid")
    with pytest.raises(ValueError, match="isolated local"):
        rlm.make_helper(tmp_path)

    write_config(tmp_path)
    helper = rlm.make_helper(tmp_path)
    with pytest.raises(ValueError, match="nonempty"):
        helper("   ", "context")
    with pytest.raises(ValueError, match="smaller context"):
        helper("question", "x" * rlm.MAX_INPUT_CHARS)
    assert not (tmp_path / rlm.STATE_NAME).exists()


def test_mixed_helper_model_uses_controlled_relay_and_records_identity(monkeypatch, tmp_path):
    write_config(tmp_path, base_url="http://127.0.0.1:8123")
    path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(path.read_text())
    config.update(helper_base_url="http://127.0.0.1:8999", helper_model_id="qwen35-9b")
    path.write_text(json.dumps(config))
    calls = []
    def urlopen(req, timeout):
        calls.append((req.full_url, json.loads(req.data)))
        return FakeResponse(sse({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}))
    monkeypatch.setattr(rlm.request, "urlopen", urlopen)
    assert rlm.make_helper(tmp_path)("question", "training observations")["content"] == "answer"
    assert calls[0][0] == "http://127.0.0.1:8123/v1/arc-rlm/chat/completions"
    assert calls[0][1]["model"] == "qwen35-9b"
    assert calls[0][1]["max_tokens"] == 8192
    events = [json.loads(line) for line in (tmp_path / rlm.JOURNAL_NAME).read_text().splitlines()]
    assert all(event["model_id"] == "qwen35-9b" for event in events)


def test_self_contained_helper_question_keeps_budget_and_input_limits(monkeypatch, tmp_path):
    write_config(tmp_path)
    captured = []

    def urlopen(req, timeout):
        captured.append(json.loads(req.data))
        return FakeResponse(sse({'choices': [{'delta': {'content': 'hypothesis'}, 'finish_reason': 'stop'}]}))

    monkeypatch.setattr(rlm.request, 'urlopen', urlopen)
    helper = rlm.make_helper(tmp_path)
    with pytest.raises(ValueError, match='smaller context'):
        helper('x' * rlm.MAX_INPUT_CHARS)
    assert not (tmp_path / rlm.STATE_NAME).exists()
    assert helper('Selected training observations: objects move right. Why?')['content'] == 'hypothesis'
    assert (tmp_path / rlm.STATE_NAME).read_text() == '1'
    assert len(captured) == 1
    assert captured[0]['messages'][1]['content'].endswith('Selected training context:\n')


def test_optional_reasoning_budget_preserves_room_for_answer(monkeypatch, tmp_path):
    write_config(tmp_path)
    path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(path.read_text())
    config.update(helper_thinking_budget=2048, helper_reasoning_effort='medium')
    path.write_text(json.dumps(config))
    captured = []

    def urlopen(req, timeout):
        captured.append(json.loads(req.data))
        return FakeResponse(sse({'choices': [{'delta': {'content': 'answer'}, 'finish_reason': 'stop'}]}))

    monkeypatch.setattr(rlm.request, 'urlopen', urlopen)
    result = rlm.make_helper(tmp_path)('question', 'training context')
    assert result['content'] == 'answer'
    assert captured[0]['thinking_token_budget'] == 2048
    assert captured[0]['max_tokens'] == 8192
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking': True, 'reasoning_effort': 'medium'}
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt['thinking_token_budget'] == 2048
    assert receipt['reasoning_effort'] == 'medium'


def test_explicit_helper_max_tokens_reaches_request_and_journal(monkeypatch, tmp_path):
    write_config(tmp_path)
    path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(path.read_text())
    config.update(helper_max_tokens=32768, helper_wall_seconds=None, deadline_unix=None)
    path.write_text(json.dumps(config))
    captured = []

    def urlopen(req, timeout):
        captured.append(json.loads(req.data))
        return FakeResponse(sse({'choices': [{'delta': {'content': 'long-cap'}, 'finish_reason': 'stop'}]}))

    monkeypatch.setattr(rlm.request, 'urlopen', urlopen)
    result = rlm.make_helper(tmp_path)('question', 'training context')
    assert result['content'] == 'long-cap'
    assert captured[0]['max_tokens'] == 32768
    assert captured[0]['seed'] == 101
    event = rlm.helper_stages(tmp_path)[0]
    assert event['max_tokens'] == 32768
    assert event['helper_max_tokens'] == 32768
    assert event['request_seed'] == 101


def test_per_call_max_tokens_and_optional_context_reach_request(monkeypatch, tmp_path):
    write_config(tmp_path)
    captured = []

    def urlopen(req, timeout):
        captured.append(json.loads(req.data))
        return FakeResponse(sse({'choices': [{'delta': {'content': 'brief'},
                                               'finish_reason': 'stop'}]}))

    monkeypatch.setattr(rlm.request, 'urlopen', urlopen)
    result = rlm.make_helper(tmp_path)('Summarize the selected evidence', max_tokens=256)
    assert result['content'] == 'brief'
    assert captured[0]['max_tokens'] == 256
    assert 'Selected training context:\n' in captured[0]['messages'][1]['content']
    event = rlm.helper_stages(tmp_path)[0]
    assert event['max_tokens'] == 256
    assert event['helper_max_tokens'] == rlm.DEFAULT_HELPER_MAX_TOKENS


@pytest.mark.parametrize('cap', [0, -1, 8193, True, 256.0, '256'])
def test_per_call_max_tokens_rejects_invalid_before_consuming_call(tmp_path, cap):
    write_config(tmp_path)
    helper = rlm.make_helper(tmp_path)
    with pytest.raises(ValueError, match='max_tokens'):
        helper('question', max_tokens=cap)
    assert not (tmp_path / rlm.STATE_NAME).exists()


@pytest.mark.parametrize('cap', [0, -1, 32769, True, 8192.0, '8192'])
def test_helper_max_tokens_rejects_invalid_config(tmp_path, cap):
    write_config(tmp_path)
    path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(path.read_text())
    config['helper_max_tokens'] = cap
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='max tokens'):
        rlm.make_helper(tmp_path)


@pytest.mark.parametrize('budget', [0, -1, 8192, True])
def test_helper_rejects_budget_that_cannot_preserve_reasoning_and_answer(tmp_path, budget):
    write_config(tmp_path)
    path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(path.read_text())
    config['helper_thinking_budget'] = budget
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='leave room'):
        rlm.make_helper(tmp_path)


def test_helper_call_budget_persists_across_helper_instances(monkeypatch, tmp_path):
    write_config(tmp_path)
    responses = iter(
        [
            FakeResponse(sse({"choices": [{"delta": {"content": "one"}}]})),
            FakeResponse(sse({"choices": [{"delta": {"content": "two"}}]})),
        ]
    )
    calls = []

    def urlopen(req, timeout):
        calls.append(json.loads(req.data))
        return next(responses)

    monkeypatch.setattr(rlm.request, "urlopen", urlopen)
    first = rlm.make_helper(tmp_path)
    assert first("q1", "c1")["content"] == "one"
    assert rlm.make_helper(tmp_path)("q2", "c2")["content"] == "two"
    assert (tmp_path / rlm.STATE_NAME).read_text() == "2"

    with pytest.raises(RuntimeError, match="already used"):
        rlm.make_helper(tmp_path)("q3", "c3")
    assert len(calls) == 2


def test_helper_honors_task_deadline_before_network_call(tmp_path):
    write_config(tmp_path, deadline=time.time() + 4)
    helper = rlm.make_helper(tmp_path)
    with pytest.raises(TimeoutError, match="Original task deadline"):
        helper("question", "context")
    assert not (tmp_path / rlm.STATE_NAME).exists()
    assert not (tmp_path / rlm.JOURNAL_NAME).exists()


def test_helper_records_partial_interruption_and_consumes_slot(monkeypatch, tmp_path):
    write_config(tmp_path)
    sock = FakeSocket()

    class InterruptedResponse(FakeResponse):
        def readline(self):
            if not hasattr(self, "sent"):
                self.sent = True
                return b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
            raise ConnectionResetError("relay closed")

    monkeypatch.setattr(
        rlm.request,
        "urlopen",
        lambda req, timeout: InterruptedResponse([], socket=sock),
    )
    result = rlm.make_helper(tmp_path)("question", "context")

    assert result["content"] == "partial"
    assert result["error"].startswith("ConnectionResetError:")
    assert (tmp_path / rlm.STATE_NAME).read_text() == "1"
    events = [json.loads(line) for line in (tmp_path / rlm.JOURNAL_NAME).read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "finished"]
    assert events[1]["usage_incomplete"] is True
    assert rlm.helper_stages(tmp_path)[0]["error"].startswith("ConnectionResetError:")


def test_helper_telemetry_tracks_fragmented_delayed_sse(monkeypatch, tmp_path):
    write_config(tmp_path)
    sock = FakeSocket()
    frames = sse(
        {"choices": [{"delta": {"reasoning_content": "inspect"}}]},
        {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]},
    )
    fragments = []
    for frame in frames:
        split = max(1, len(frame) // 3)
        fragments.extend((frame[:split], frame[split:]))

    monkeypatch.setattr(
        rlm.request,
        "urlopen",
        lambda req, timeout: FragmentedResponse(
            fragments, socket=sock, delay_seconds=0.002
        ),
    )
    result = rlm.make_helper(tmp_path)("question", "context")

    assert result["content"] == "answer"
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt["response_complete"] is True
    assert receipt["complete_answer_delivered"] is True
    assert receipt["response_headers_received_seconds"] >= 0
    assert receipt["first_sse_data_seconds"] >= receipt["response_headers_received_seconds"]
    assert receipt["first_reasoning_seconds"] < receipt["first_final_content_seconds"]
    assert receipt["first_final_content_seconds"] <= receipt["last_sse_data_seconds"]
    assert receipt["sse_data_event_count"] == 3
    assert receipt["sse_data_bytes"] > 0


def test_helper_telemetry_records_timeout_partial_reasoning(monkeypatch, tmp_path):
    write_config(tmp_path)
    sock = FakeSocket()

    class TimeoutAfterReasoning(FakeResponse):
        def __init__(self):
            super().__init__([], socket=sock)
            self.sent = False

        def readline(self):
            if not self.sent:
                self.sent = True
                return b'data: {"choices":[{"delta":{"reasoning_content":"partial"}}]}\n'
            raise TimeoutError("timed out")

    monkeypatch.setattr(
        rlm.request,
        "urlopen",
        lambda req, timeout: TimeoutAfterReasoning(),
    )
    result = rlm.make_helper(tmp_path)("question", "context")

    assert result["reasoning"] == "partial"
    assert result["content"] == ""
    assert result["error"].startswith("TimeoutError:")
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt["helper_deadline_unix"] > receipt["request_started_unix"]
    assert receipt["first_reasoning_unix"] is not None
    assert receipt["first_final_content_unix"] is None
    assert receipt["last_sse_data_unix"] is not None
    assert receipt["sse_data_event_count"] == 1
    assert receipt["sse_data_bytes"] > 0
    assert receipt["response_complete"] is False
    assert receipt["complete_answer_delivered"] is False
    assert receipt["usage_incomplete"] is True
    assert receipt["timeout_kind"] == "transport_idle"


def test_helper_longer_wall_budget_changes_only_absolute_cap(monkeypatch, tmp_path):
    write_config(tmp_path)
    config_path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(config_path.read_text())
    config["helper_wall_seconds"] = 180
    config_path.write_text(json.dumps(config))
    captured = {}
    sock = FakeSocket()

    def urlopen(req, timeout):
        captured["timeout"] = timeout
        return FakeResponse(
            sse({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}),
            socket=sock,
        )

    monkeypatch.setattr(rlm.request, "urlopen", urlopen)
    assert rlm.make_helper(tmp_path)("question", "context")["content"] == "answer"
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt["helper_wall_seconds"] == 180.0
    assert receipt["helper_deadline_seconds"] > 179
    assert captured["timeout"] > 30
    assert captured["timeout"] <= 180
    assert sock.timeouts and all(30 < timeout <= rlm.TRANSPORT_IDLE_SECONDS for timeout in sock.timeouts)


def test_helper_uncapped_wall_budget_still_uses_transport_idle(monkeypatch, tmp_path):
    write_config(tmp_path)
    config_path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(config_path.read_text())
    config.update(deadline_unix=None, helper_wall_seconds=None)
    config_path.write_text(json.dumps(config))
    captured = {}

    def urlopen(req, timeout):
        captured["timeout"] = timeout
        return FakeResponse(sse({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}))

    monkeypatch.setattr(rlm.request, "urlopen", urlopen)
    assert rlm.make_helper(tmp_path)("question", "context")["content"] == "answer"
    receipt = rlm.helper_stages(tmp_path)[0]
    assert captured["timeout"] == rlm.TRANSPORT_IDLE_SECONDS
    assert receipt["helper_wall_seconds"] is None
    assert receipt["helper_deadline_unix"] is None
    assert receipt["helper_deadline_seconds"] is None
    assert receipt["wall_deadline_enabled"] is False


def test_helper_task_deadline_precedes_long_helper_wall_budget(monkeypatch, tmp_path):
    task_deadline = time.time() + 12
    write_config(tmp_path, deadline=task_deadline)
    config_path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(config_path.read_text())
    config["helper_wall_seconds"] = 180
    config_path.write_text(json.dumps(config))

    monkeypatch.setattr(
        rlm.request,
        "urlopen",
        lambda req, timeout: FakeResponse(
            sse({"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]})
        ),
    )
    assert rlm.make_helper(tmp_path)("question", "context")["content"] == "answer"
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt["helper_wall_seconds"] == 180.0
    assert receipt["helper_deadline_unix"] <= task_deadline - 1.9
    assert receipt["helper_deadline_seconds"] < 12


def test_helper_wall_timeout_is_distinct_from_transport_idle(monkeypatch, tmp_path):
    write_config(tmp_path)
    config_path = tmp_path / rlm.CONFIG_NAME
    config = json.loads(config_path.read_text())
    config["helper_wall_seconds"] = 0.05
    config_path.write_text(json.dumps(config))

    class SlowTimeoutResponse(FakeResponse):
        def readline(self):
            time.sleep(0.08)
            raise TimeoutError("socket read timed out")

    monkeypatch.setattr(
        rlm.request,
        "urlopen",
        lambda req, timeout: SlowTimeoutResponse([]),
    )
    result = rlm.make_helper(tmp_path)("question", "context")
    assert result["content"] == ""
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt["timeout_kind"] == "wall_deadline"
    assert receipt["response_complete"] is False


def test_helper_stages_preserves_a_started_call_after_process_interruption(tmp_path):
    write_config(tmp_path)
    started = {
        "event": "started",
        "name": "rlm_helper_1",
        "depth": 1,
        "prompt": "selected training context",
        "content": "",
        "reasoning": "",
        "usage": {},
        "usage_incomplete": True,
        "finish_reason": None,
        "error": None,
        "max_tokens": rlm.MAX_TOKENS,
    }
    (tmp_path / rlm.JOURNAL_NAME).write_text(json.dumps(started) + "\n")

    stages = rlm.helper_stages(tmp_path)
    assert len(stages) == 1
    assert stages[0]["event"] == "started"
    assert stages[0]["usage_incomplete"] is True


def test_helper_stages_surfaces_malformed_events_without_counting_them(tmp_path):
    write_config(tmp_path)
    (tmp_path / rlm.JOURNAL_NAME).write_text(
        "not-json\n"
        + json.dumps({"event": "finished", "content": "missing name"})
        + "\n"
        + json.dumps({"event": "finished", "name": "rlm_helper_1", "depth": True,
                      "usage": {"total_tokens": 99}})
        + "\n"
        + json.dumps({"event": "finished", "name": "rlm_helper_2", "depth": 1,
                      "usage": {"total_tokens": 7}, "content": "ok"})
        + "\n"
    )

    stages = rlm.helper_stages(tmp_path)

    assert len(stages) == 4
    invalid = stages[:3]
    assert all(stage["event"] == "malformed" for stage in invalid)
    assert all(stage["depth"] == 0 for stage in invalid)
    assert all(stage["audit_invalid_metadata"] is True for stage in invalid)
    assert all(stage["usage_incomplete"] is True for stage in invalid)
    assert all(stage["model_result"]["usage"] == {} for stage in invalid)
    assert stages[3]["name"] == "rlm_helper_2"
    assert stages[3]["model_result"]["usage"] == {"total_tokens": 7}


@pytest.mark.parametrize('missing', ['terminal', 'finish'])
def test_helper_eof_cannot_masquerade_as_complete_response(monkeypatch, tmp_path, missing):
    write_config(tmp_path)
    choice = {'delta': {'content': 'partial answer'}}
    if missing != 'finish':
        choice['finish_reason'] = 'stop'
    lines = sse({'choices': [choice], 'usage': {'completion_tokens': 3}})
    if missing == 'terminal':
        lines = lines[:-1]
    monkeypatch.setattr(rlm.request, 'urlopen', lambda req, timeout: FakeResponse(lines))
    result = rlm.make_helper(tmp_path)('question', 'context')
    assert result['content'] == 'partial answer'
    assert 'Incomplete helper stream' in result['error']
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt['response_complete'] is False
    assert receipt['complete_answer_delivered'] is False
    assert receipt['usage_incomplete'] is True
    assert (tmp_path / rlm.STATE_NAME).read_text() == '1'


def test_length_stop_preserves_reasoning_but_is_not_delivered_answer(monkeypatch, tmp_path):
    write_config(tmp_path)
    lines = sse({'choices': [{'delta': {'reasoning_content': 'partial hypothesis'},
                             'finish_reason': 'length'}],
                 'usage': {'completion_tokens': 8192}})
    monkeypatch.setattr(rlm.request, 'urlopen', lambda req, timeout: FakeResponse(lines))
    result = rlm.make_helper(tmp_path)('question', 'context')
    assert result['reasoning'] == 'partial hypothesis'
    assert result['error'] is None
    receipt = rlm.helper_stages(tmp_path)[0]
    assert receipt['response_complete'] is True
    assert receipt['complete_answer_delivered'] is False
    assert receipt['usage_incomplete'] is False


def test_repl_namespace_exposes_only_training_pairs_to_rlm(tmp_path):
    (tmp_path / "arc_data.json").write_text(
        json.dumps(
            {
                "train": [{"input": [[1]], "output": [[2]]}],
                "test": [],
            }
        )
    )
    write_config(tmp_path)
    state = namespace(tmp_path)

    assert state["train"] == [{"input": [[1]], "output": [[2]]}]
    assert "test" not in state
    assert "test_input" not in state
    assert callable(state["llm_query"])


def test_repl_namespace_rejects_any_query_data(tmp_path):
    (tmp_path / "arc_data.json").write_text(
        json.dumps(
            {
                "train": [{"input": [[1]], "output": [[2]]}],
                "test_input": [[9]],
            }
        )
    )
    with pytest.raises(ValueError, match="training-only"):
        namespace(tmp_path)


def test_null_task_deadline_retains_local_helper_guard(monkeypatch, tmp_path):
    write_config(tmp_path)
    config = json.loads((tmp_path / rlm.CONFIG_NAME).read_text())
    config['deadline_unix'] = None
    (tmp_path / rlm.CONFIG_NAME).write_text(json.dumps(config))
    def urlopen(req, timeout):
        assert 0 < timeout <= rlm.CALL_SECONDS
        return FakeResponse(sse({'choices': [{'delta': {'content': 'ok'}, 'finish_reason': 'stop'}]}))
    monkeypatch.setattr(rlm.request, 'urlopen', urlopen)
    assert rlm.make_helper(tmp_path)('question', [])['content'] == 'ok'
