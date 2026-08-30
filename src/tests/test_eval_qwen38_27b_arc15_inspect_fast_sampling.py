from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_qwen38_27b_arc15_hard10_inspect_fast as eval_mod


def test_chat_completion_forwards_sampling_controls(monkeypatch):
    captured = {}

    def fake_http_json(url, payload, timeout_s):
        captured["url"] = url
        captured["payload"] = payload
        captured["timeout_s"] = timeout_s
        return {"choices": []}

    monkeypatch.setattr(eval_mod, "http_json", fake_http_json)

    eval_mod.chat_completion(
        "http://127.0.0.1:8000",
        [{"role": "user", "content": "solve"}],
        max_tokens=65536,
        reasoning_budget=16384,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        seed=1234,
        tools=[eval_mod.RUN_PYTHON_TOOL],
    )

    payload = captured["payload"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["top_k"] == 20
    assert payload["min_p"] == 0.0
    assert payload["presence_penalty"] == 0.0
    assert payload["repetition_penalty"] == 1.0
    assert payload["seed"] == 1234
    assert payload["max_tokens"] == 65536
    assert payload["reasoning_budget"] == 16384
    assert payload["reasoning_budget_tokens"] == 16384
    assert payload["tool_choice"] == "auto"

