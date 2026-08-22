from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qwen38_27b_arc15_hard10 import (
    format_grid,
    build_user_prompt,
    setup_tool_environment,
    run_python,
    http_json,
    run_chat_with_tools,
    grids_equal,
    SYSTEM_PROMPT,
    RUN_PYTHON_TOOL,
)
from src.modules.tempo_arc_parse import parse_explicit_grid_attempts, parse_grid_from_text


def test_build_user_prompt_includes_shapes():
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]},
        ],
        "test": [
            {"input": [[5, 6, 7], [8, 9, 0]]}
        ],
    }
    prompt = build_user_prompt(task, 0)
    assert "Example 1 input (shape 2x2):" in prompt
    assert "Example 1 output (shape 2x2):" in prompt
    assert "Test input (shape 2x3):" in prompt
    assert "12\n34" in prompt


def test_run_python_preloaded_environment(tmp_path, monkeypatch):
    import eval_qwen38_27b_arc15_hard10 as eval_mod
    monkeypatch.setattr(eval_mod, "TOOL_SCRATCH", tmp_path)

    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}
        ],
        "test": [{"input": [[5, 6], [7, 8]]}]
    }
    setup_tool_environment(task, 0)

    code = (
        "def transform(grid):\n"
        "    return [row[::-1] for row in grid]\n\n"
        "for pair in TRAIN:\n"
        "    assert transform(pair['input']) == pair['output']\n\n"
        "res = transform(TEST_INPUT)\n"
        "print('SUCCESS')\n"
        "print(res)\n"
    )
    output = run_python(code)
    assert "SUCCESS" in output
    assert "[[6, 5], [8, 7]]" in output


def test_http_json_retries_on_500(monkeypatch):
    calls = []

    def mock_urlopen(request, timeout):
        calls.append(len(calls))
        if len(calls) < 2:
            import urllib.error
            import io
            fp = io.BytesIO(b'{"error":{"code":500,"message":"Failed to parse tool call arguments as JSON"}}')
            raise urllib.error.HTTPError(request.full_url, 500, "Internal Server Error", {}, fp)

        class MockResp:
            status = 200
            def read(self):
                return b'{"choices":[{"message":{"content":"[[1, 2], [3, 4]]"}}]}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        return MockResp()

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)
    res = http_json("http://127.0.0.1:8085/v1/chat/completions", {"prompt": "test"}, max_retries=3, retry_delay_s=0.01)
    assert len(calls) == 2
    assert "choices" in res


def test_run_chat_with_tools_recovery_and_final_completion(monkeypatch):
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        tools = kwargs.get("tools")
        if step[0] == 1:
            # First turn: raises 500 parse error
            raise RuntimeError("HTTP 500: Failed to parse tool call arguments as JSON")
        elif step[0] == 2:
            # Second turn (recovery): returns tool call
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "Let me test the transform.",
                        "tool_calls": [{
                            "id": "call_1",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "print([[9, 9], [9, 9]])"}),
                            }
                        }]
                    }
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20}
            }
        elif step[0] == 3:
            # Final completion turn (tools disabled)
            assert tools is None
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "[[9, 9], [9, 9]]"
                    }
                }],
                "usage": {"prompt_tokens": 15, "completion_tokens": 10}
            }

    monkeypatch.setattr("eval_qwen38_27b_arc15_hard10.chat_completion", mock_chat_completion)
    messages = [{"role": "user", "content": "solve"}]
    last, content, reasoning, usage, trace = run_chat_with_tools(
        "http://127.0.0.1:8085",
        messages,
        max_tokens=1000,
        timeout_s=10,
        reasoning_effort="high",
        reasoning_budget=1000,
        tools=[RUN_PYTHON_TOOL],
        max_tool_rounds=1,
    )
    assert content == "[[9, 9], [9, 9]]"
    assert parse_grid_from_text(content) == [[9, 9], [9, 9]]
    assert len(trace) == 1


def test_parse_attempts_from_text():
    from eval_qwen38_27b_arc15_hard10 import parse_attempts_from_text

    t1 = """
    Here are the top candidate predictions:
    {
      "attempt_1": [[1, 2], [3, 4]],
      "attempt_2": [[5, 6], [7, 8]]
    }
    """
    a1, a2 = parse_attempts_from_text(t1)
    assert a1 == [[1, 2], [3, 4]]
    assert a2 == [[5, 6], [7, 8]]

    t2 = "[[1, 2], [3, 4]]"
    a1, a2 = parse_attempts_from_text(t2)
    assert a1 == [[1, 2], [3, 4]]
    assert a2 == [[1, 2], [3, 4]]


def test_explicit_submission_parser_rejects_code_only_tool_call():
    text = """<tool_call>
<function=run_python>
<parameter=code>
def transform(grid):
    offsets = [[1, 2], [3, 4]]
    return grid
</parameter>
</function>
</tool_call>"""
    assert parse_explicit_grid_attempts(text) == (None, None)


def test_explicit_submission_parser_accepts_marked_json_after_tool_call():
    text = """<tool_call><parameter=code>print([[9,9]])</parameter></tool_call>
Final answer: [[1, 2], [3, 4]]"""
    assert parse_explicit_grid_attempts(text) == (
        [[1, 2], [3, 4]],
        [[1, 2], [3, 4]],
    )


def test_geom_transforms_invertibility():
    from src.modules.arc_tools import GEOM_TRANSFORMS

    sample_grid = [[1, 2, 3], [4, 5, 6]]
    for name, (fwd, inv) in GEOM_TRANSFORMS.items():
        transformed = fwd(sample_grid)
        restored = inv(transformed)
        assert restored == sample_grid, f"Failed roundtrip for {name}: {restored} != {sample_grid}"


def test_find_objects():
    from src.modules.arc_tools import find_objects

    g = [[0, 1, 1], [0, 1, 0], [2, 2, 0]]
    objs = find_objects(g, connectivity=4, background=0)
    assert len(objs) == 2
    colors = {o["color"] for o in objs}
    assert colors == {1, 2}


def test_multi_format_conversions():
    from src.modules.arc_tools import to_str, to_space, to_comma, to_np

    g = [[1, 2], [3, 4]]
    assert to_str(g) == ["12", "34"]
    assert to_space(g) == ["1 2", "3 4"]
    assert to_comma(g) == ["1, 2", "3, 4"]
    assert to_np(g).shape == (2, 2)
