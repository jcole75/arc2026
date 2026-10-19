import importlib.util
import json
import os
import sys
import pytest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_capture_wrapper_uses_rl_runtime_proxy_not_frozen_harness(tmp_path, monkeypatch):
    source = tmp_path / "frozen" / "scripts"
    runtime = tmp_path / "runtime"
    source.mkdir(parents=True)
    runtime.mkdir()
    (source / "capture_openai_http_traffic.py").write_text(
        "raise RuntimeError('the frozen proxy must not be imported')\n"
    )
    runtime_proxy = runtime / "capture_openai_http_traffic.py"
    runtime_proxy.write_bytes((ROOT / "scripts/capture_openai_http_traffic.py").read_bytes())
    wrapper = runtime / "rlvr_harness_capture.py"
    wrapper.write_bytes((ROOT / "scripts/rlvr_harness_capture.py").read_bytes())
    monkeypatch.setenv("ARC_RLVR_SOURCE", str(tmp_path / "frozen"))
    monkeypatch.syspath_prepend(str(runtime))
    sys.modules.pop("capture_openai_http_traffic", None)
    spec = importlib.util.spec_from_file_location("capture_wrapper_under_test", wrapper)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert Path(module.native.__file__).resolve() == runtime_proxy.resolve()

    body = json.dumps({"model": "policy", "stream": True, "messages": [],
                       "presence_penalty": 2, "frequency_penalty": 1, "min_p": 0.2}).encode()
    forwarded, receipt = module.prepare(
        body, method="POST", path="/v1/chat/completions", enabled=True
    )
    payload = json.loads(forwarded)
    assert payload["logprobs"] is True
    assert payload["return_token_ids"] is True
    assert payload["temperature"] == 1.0
    assert payload["presence_penalty"] == payload["frequency_penalty"] == payload["min_p"] == 0
    assert receipt["native_rlvr_telemetry"] is True
    monkeypatch.setattr(module, "_tokenize_request", lambda request: (33537, 65536))
    crowded = json.dumps({"model": "policy", "stream": True, "messages": [],
                          "max_tokens": 32000}).encode()
    forwarded, receipt = module.prepare(
        crowded, method="POST", path="/v1/chat/completions", enabled=True
    )
    assert json.loads(forwarded)["max_tokens"] == 31935
    assert receipt["context_budget"] == {
        "prompt_tokens": 33537,
        "max_model_len": 65536,
        "requested_output_tokens": 32000,
        "forwarded_output_tokens": 31935,
    }
    assert "max_tokens" not in receipt["preserved_fields"]
    assert json.loads(crowded)["max_tokens"] == 32000
    from io import BytesIO
    seen = []
    def tokenize_reply(query, **kwargs):
        seen.append(json.loads(query.data))
        return BytesIO(b'{"count": 10, "max_model_len": 65536}')
    # Check the actual tokenizer request, including non-thinking compaction.
    monkeypatch.undo()
    monkeypatch.setattr(module.urllib.request, 'urlopen', tokenize_reply)
    monkeypatch.setattr(sys, 'argv', ['capture', '--upstream-port', '18081'])
    request = {'model': 'native', 'messages': [], 'chat_template_kwargs': {'enable_thinking': False},
               'add_generation_prompt': True, 'continue_final_message': False}
    assert module._tokenize_request(request) == (10, 65536)
    assert seen[0] == request
    monkeypatch.setattr(module, "_tokenize_request", lambda request: (65500, 65536))
    with pytest.raises(ValueError, match="no room"):
        module.prepare(crowded, method="POST", path="/v1/chat/completions", enabled=True)
    with pytest.raises(ValueError, match="masked"):
        module.prepare(json.dumps({"model": "policy", "response_format": {"type": "json_schema"}}).encode(),
                       method="POST", path="/v1/chat/completions", enabled=True)
    for settings in ({"thinking_token_budget": 32}, {"min_tokens": 5},
                     {"tool_choice": {"type": "function", "function": {"name": "solve"}}},
                     {"allowed_token_ids": [1, 2]}):
        with pytest.raises(ValueError):
            module.prepare(json.dumps({"model": "policy", **settings}).encode(),
                           method="POST", path="/v1/chat/completions", enabled=True)
