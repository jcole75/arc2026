from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from argparse import Namespace

from eval_qwen38_27b_code_harness import (  # noqa: E402
    FAIL_NUDGE_PROMPT,
    PASS_NUDGE_PROMPT,
    HARD11_TASK_IDS,
    HOLDOUT_CHALLENGES,
    HOLDOUT_FAST10_TASK_IDS,
    HOLDOUT_SOLUTIONS,
    TESTS_TEMPLATE,
    apply_named_split,
    apply_runtime_env,
    auto_submit_solver,
    build_harness_user_prompt,
    build_opencode_sandbox_command,
    execute_bash,
    execute_file_tool,
    execute_harness_tool,
    extract_opencode_text,
    resolve_workspace_path,
    run_opencode_agent,
    score_generated_record,
    score_attempts,
    seed_code_workspace,
    strip_scoring_fields,
)
import eval_qwen38_27b_arc15_hard10_inspect_fast as base  # noqa: E402


TINY_TASK = {
    "train": [{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}],
    "test": [{"input": [[5, 6], [7, 8]]}],
}


def test_resolve_workspace_path_rejects_escape(tmp_path):
    try:
        resolve_workspace_path(tmp_path, "../secret.txt")
        assert False, "expected escape to fail"
    except ValueError as exc:
        assert "escapes workspace" in str(exc)


def test_seed_workspace_and_file_tools(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(
        TINY_TASK,
        0,
        scratch,
        base_url="http://127.0.0.1:8085",
        model_id="qwen3.8-27b-ud-q4-k-xl",
    )
    assert (scratch / "README.md").is_file()
    assert (scratch / "solver.py").is_file()
    assert (scratch / "tests.py").is_file()
    assert (scratch / "arc_data.json").is_file()
    assert "qwen3.8-27b-ud-q4-k-xl" in (scratch / "opencode.json").read_text()
    config = json.loads((scratch / "opencode.json").read_text())
    assert config["permission"]["external_directory"] == "deny"
    assert config["permission"]["webfetch"] == "deny"
    assert config["permission"]["websearch"] == "deny"
    read_out = execute_file_tool("read_file", {"path": "solver.py"}, scratch)
    assert "def transform" in read_out
    execute_file_tool(
        "write_file",
        {
            "path": "solver.py",
            "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
        },
        scratch,
    )
    edit_out = execute_file_tool(
        "edit_file",
        {"path": "solver.py", "old_string": "row[::-1]", "new_string": "list(reversed(row))"},
        scratch,
    )
    assert "edited" in edit_out
    assert "list(reversed(row))" in (scratch / "solver.py").read_text()


def test_bash_tests_py_emits_candidate(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    (scratch / "solver.py").write_text("def transform(grid):\n    return [row[::-1] for row in grid]\n")
    output = execute_bash("python tests.py", scratch)  # rewritten to python3
    assert "CANDIDATE_BASE_OK=true" in output
    assert "[[6,5],[8,7]]" in output.replace(" ", "")


def test_holdout_fast10_task_builds_user_prompt():
    import json
    from eval_qwen38_27b_code_harness import HOLDOUT_CHALLENGES, HOLDOUT_FAST10_TASK_IDS

    challenges = json.loads(Path(HOLDOUT_CHALLENGES).read_text())
    tid = HOLDOUT_FAST10_TASK_IDS[0]
    prompt = build_harness_user_prompt(challenges[tid], 0)
    assert "Example 1 input" in prompt
    assert "Test input" in prompt


def test_apply_named_split_hard11_and_holdout_fast10():
    hard11 = apply_named_split(Namespace(split="hard11", task_ids="x", challenges="c", solutions="s"))
    assert hard11.task_ids == ",".join(HARD11_TASK_IDS)
    assert len(HARD11_TASK_IDS) == 11
    hold = apply_named_split(Namespace(split="holdout_fast10", task_ids="x", challenges="c", solutions="s"))
    assert hold.task_ids == ",".join(HOLDOUT_FAST10_TASK_IDS)
    assert Path(hold.challenges).is_file()
    assert Path(hold.solutions).is_file()
    assert hold.challenges == str(HOLDOUT_CHALLENGES)


def test_apply_runtime_env_sets_vllm_model_id(monkeypatch):
    monkeypatch.delenv("QWEN_CHAT_MODEL", raising=False)
    apply_runtime_env(Namespace(model_id="qwen38-nvfp4"))
    assert os.environ["QWEN_CHAT_MODEL"] == "qwen38-nvfp4"


def test_build_harness_user_prompt_includes_grids():
    prompt = build_harness_user_prompt(TINY_TASK, 0)
    assert "Example 1 input (shape 2x2):" in prompt
    assert "12" in prompt.replace("\n", "") or "12\n34" in prompt
    assert "Do not leave the answer only in the Python REPL" in prompt


def test_auto_submit_prefers_live_session_transform_over_stub(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    session = base.PersistentPythonSession(scratch, ROOT)
    try:
        session.run("def transform(grid):\n    return [row[::-1] for row in grid]\n")
        output = auto_submit_solver(session, scratch)
    finally:
        session.close()
    assert "AUTO_SUBMIT_SOURCE=session" in output
    assert "CANDIDATE_BASE_OK=true" in output
    att1, _att2 = base.parse_committed_candidates([{"output": output}])
    assert att1 == [[6, 5], [8, 7]]
    assert "NotImplementedError" in (scratch / "solver.py").read_text()


def test_output_shows_training_match_and_stub_solver(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    assert base.solver_file_unimplemented(scratch)
    assert base.output_shows_training_match("Pair 0: MATCH\nPair 1: MATCH\nPair 2: MATCH")
    assert not base.output_shows_training_match("Pair 0: MATCH\nPair 1: MISMATCH")
    (scratch / "solver.py").write_text("def transform(grid):\n    return grid\n")
    assert not base.solver_file_unimplemented(scratch)


def test_auto_submit_stub_only_session_is_not_exact(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    session = base.PersistentPythonSession(scratch, ROOT)
    try:
        output = auto_submit_solver(session, scratch)
    finally:
        session.close()
    assert "CANDIDATE_BASE_OK=true" not in output
    assert "AUTO_SUBMIT_SOURCE=session" not in output
    att1, att2 = base.parse_committed_candidates([{"output": output}])
    assert att1 is None and att2 is None
    assert "NotImplementedError" in (scratch / "solver.py").read_text()


def test_auto_submit_solver_uses_workspace_transform(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    (scratch / "solver.py").write_text("def transform(grid):\n    return [row[::-1] for row in grid]\n")
    session = base.PersistentPythonSession(scratch, ROOT)
    try:
        output = auto_submit_solver(session, scratch)
    finally:
        session.close()
    assert "AUTO_SUBMIT=true" in output
    assert "CANDIDATE_BASE_OK=true" in output
    att1, att2 = base.parse_committed_candidates([{"output": output}])
    assert att1 == [[6, 5], [8, 7]]
    assert att2 == [[6, 5], [8, 7]]


def test_execute_harness_tool_dispatches_write(tmp_path):
    scratch = tmp_path / "ws"
    scratch.mkdir()
    call = {
        "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": "note.txt", "content": "hello"}),
        }
    }
    out = execute_harness_tool(call, scratch, ROOT)
    assert "wrote" in out
    assert (scratch / "note.txt").read_text() == "hello"


def test_score_attempts_prefers_top1():
    gold = [[1, 2], [3, 4]]
    hit1, hit2, best = score_attempts(gold, [[9]], gold)
    assert hit1 and hit2 and best == gold
    hit1, hit2, best = score_attempts([[9]], gold, gold)
    assert (not hit1) and hit2 and best == gold


def test_scoring_is_separate_from_generation_record():
    generated = {
        "task_id": "tiny",
        "test_index": 0,
        "attempt_1": [[9]],
        "attempt_2": [[5, 6], [7, 8]],
    }
    assert "gold" not in generated
    scored = score_generated_record(generated, {"tiny": [[[5, 6], [7, 8]]]})
    assert not scored["top1_correct"]
    assert scored["top2_correct"]
    stripped = strip_scoring_fields(scored)
    assert "gold" not in stripped
    assert "top2_correct" not in stripped
    assert stripped["attempt_2"] == generated["attempt_2"]


def test_build_sandbox_command_hides_host_root_and_unshares_network(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    scratch.mkdir()
    relay = tmp_path / "relay"
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    monkeypatch.setenv("HOME", str(tmp_path / "config-home"))
    (tmp_path / "config-home" / ".config" / "opencode").mkdir(parents=True)
    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=relay,
        model="llama.cpp/local",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="bwrap",
    )
    joined = " ".join(command)
    assert "--unshare-net" in command
    assert "--clearenv" in command
    assert "--ro-bind / /" not in joined
    assert str(HOLDOUT_SOLUTIONS) not in joined
    assert "/opt/arc-runtime/src/modules/arc_tools.py" in command


def test_build_sandbox_command_accepts_followup_prompt_and_session(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    scratch.mkdir()
    relay = tmp_path / "relay"
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    monkeypatch.setenv("HOME", str(tmp_path / "config-home"))
    (tmp_path / "config-home" / ".config" / "opencode").mkdir(parents=True)
    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=relay,
        model="llama.cpp/local",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="bwrap",
        prompt="reconcile the candidates",
        session_id="ses_test",
    )
    assert "--session" in command
    assert "ses_test" in command
    assert command[-1] == "reconcile the candidates"


def test_chat_completion_sends_llama_cpp_reasoning_budget_tokens(monkeypatch):
    captured = {}

    def fake_http_json(url, payload, timeout_s=1800, max_retries=4, retry_delay_s=2.0):
        captured["payload"] = payload
        return {"choices": []}

    monkeypatch.setattr(base, "http_json", fake_http_json)
    base.chat_completion(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "hi"}],
        reasoning_budget=24576,
        model="qwen38-nvfp4",
    )
    assert captured["payload"]["reasoning_budget"] == 24576
    assert captured["payload"]["reasoning_budget_tokens"] == 24576
    assert captured["payload"]["model"] == "qwen38-nvfp4"


def test_chat_completion_payload_sends_write_file_tool_choice(monkeypatch):
    captured = {}

    def fake_http_json(url, payload, timeout_s=1800, max_retries=4, retry_delay_s=2.0):
        captured["payload"] = payload
        return {"choices": []}

    monkeypatch.setattr(base, "http_json", fake_http_json)
    choice = {"type": "function", "function": {"name": "write_file"}}
    base.chat_completion(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "write solver.py"}],
        tools=[{"type": "function", "function": {"name": "write_file"}}],
        tool_choice=choice,
        reasoning_budget=1024,
        model="qwen38-nvfp4",
    )
    assert captured["payload"]["tool_choice"] == choice
    assert captured["payload"]["tools"][0]["function"]["name"] == "write_file"


def test_run_chat_forwards_seed_to_chat_completion(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    seen = []

    def mock_chat_completion(base_url, messages, **kwargs):
        seen.append(kwargs.get("seed"))
        return {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=32,
        timeout_s=5,
        intermediate_budget=128,
        final_budget=0,
        seed=7,
        max_tool_rounds=1,
    )
    assert seen
    assert seen[0] == 7


def test_chat_completion_model_from_env(monkeypatch):
    captured = {}

    def fake_http_json(url, payload, timeout_s=1800, max_retries=4, retry_delay_s=2.0):
        captured["payload"] = payload
        return {"choices": []}

    monkeypatch.setattr(base, "http_json", fake_http_json)
    monkeypatch.setenv("QWEN_CHAT_MODEL", "qwen38-nvfp4")
    base.chat_completion(
        "http://127.0.0.1:8000",
        [{"role": "user", "content": "hi"}],
        reasoning_budget=1024,
    )
    assert captured["payload"]["model"] == "qwen38-nvfp4"


def test_should_retry_empty_tool_turn_on_budget_exhaustion():
    assert base.should_retry_empty_tool_turn(
        enabled=True,
        finish_reason="length",
        tool_calls=[],
        completion_tokens=16384,
        intermediate_budget=16384,
        content="",
        reasoning="thinking",
        has_later_round=True,
    )
    assert base.should_retry_empty_tool_turn(
        enabled=True,
        finish_reason="stop",
        tool_calls=[],
        completion_tokens=16500,
        intermediate_budget=16384,
        content="I'll start by reading the files.",
        reasoning="long analysis",
        has_later_round=True,
    )
    assert not base.should_retry_empty_tool_turn(
        enabled=False,
        finish_reason="length",
        tool_calls=[],
        completion_tokens=16384,
        intermediate_budget=16384,
        content="",
        reasoning="thinking",
        has_later_round=True,
    )
    assert not base.should_retry_empty_tool_turn(
        enabled=True,
        finish_reason="stop",
        tool_calls=[{"id": "x"}],
        completion_tokens=100,
        intermediate_budget=16384,
        content="",
        reasoning="",
        has_later_round=True,
    )


def test_sanitize_keeps_only_last_assistant_reasoning():
    messages = [
        {"role": "assistant", "content": "a", "reasoning_content": "old think"},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": "b", "reasoning_content": "latest think"},
    ]
    stripped = base.sanitize_messages_for_next_turn(messages)
    assert "reasoning_content" not in stripped[0]
    assert "reasoning_content" not in stripped[2]
    kept = base.sanitize_messages_for_next_turn(messages, keep_last_reasoning=True)
    assert "reasoning_content" not in kept[0]
    assert kept[2]["reasoning_content"] == "latest think"


def test_run_chat_with_tools_retries_empty_budget_turn(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if step[0] == 1:
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "still thinking about the overlay rule",
                    },
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 16384},
            }
        if step[0] == 2:
            assistants = [m for m in messages if m.get("role") == "assistant"]
            assert assistants
            assert "overlay rule" in str(assistants[-1].get("reasoning_content") or "")
            assert kwargs.get("reasoning_budget") <= 4096
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "writing solver",
                        "tool_calls": [{
                            "id": "call_1",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 40},
            }
        return {
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "done"},
            }],
            "usage": {"prompt_tokens": 8, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    last, content, reasoning, usage, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=1000,
        timeout_s=10,
        reasoning_effort="xhigh",
        intermediate_budget=16384,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "write_file"}}],
        max_tool_rounds=3,
        force_tool_on_empty_turn=True,
    )
    assert step[0] >= 2
    assert any(item.get("name") == "write_file" for item in trace)
    assert "def transform" in (scratch / "solver.py").read_text()
    assert last.get("choices")
    assert usage["completion_tokens"] >= 16384 + 40


def test_run_chat_with_tools_nudges_after_repl_match_with_stub(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]
    seen_nudge = []

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if any("solver.py is still unimplemented" in str(m.get("content") or "") for m in messages):
            seen_nudge.append(True)
        if step[0] == 1:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c1",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "print('Pair 0: MATCH')"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 8},
            }
        if step[0] == 2:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c2",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 6, "completion_tokens": 9},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }

    def fake_execute(call, scratch_dir, root_path, session=None):
        name = (call.get("function") or {}).get("name")
        if name == "run_python":
            return "Pair 0: MATCH\nPair 1: MATCH\nPair 2: MATCH"
        return execute_harness_tool(call, scratch_dir, root_path, session=session)

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", fake_execute)
    _last, _c, _r, _u, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=1000,
        timeout_s=10,
        intermediate_budget=16384,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=4,
        match_nudge_prompt="Training pairs matched in the REPL, but solver.py is still unimplemented.",
    )
    assert seen_nudge
    assert any(t.get("name") == "write_file" for t in trace)
    assert "def transform" in (scratch / "solver.py").read_text()


def test_run_chat_pass_nudge_after_first_train_pass(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    (scratch / "solver.py").write_text(
        "def transform(grid):\n    return [row[::-1] for row in grid]\n"
    )
    seen = []
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if any("overfit rule can still miss the test" in str(m.get("content") or "") for m in messages):
            seen.append(True)
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "keeping current rule"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "python3 tests.py"}),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(
        base,
        "execute_tool_call",
        lambda *a, **k: "ALL 1 base training pairs: PASSED\nCANDIDATE_BASE_OK=true\nCANDIDATE_NAME=solver.py",
    )
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        task_id_info="task_x:0",
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "bash"}}],
        max_tool_rounds=4,
        pass_nudge_prompt=PASS_NUDGE_PROMPT,
    )
    out = capsys.readouterr().out
    assert seen
    assert step[0] >= 2
    assert "asking for one simpler alternative" in out


def test_output_shows_training_fail_ignores_tests_py_source():
    assert "training verification failed" in TESTS_TEMPLATE
    assert not base.output_shows_training_fail(TESTS_TEMPLATE)
    assert base.output_shows_training_fail(
        "FAILED on base training pairs.\nBase pair 0: MISMATCH (res shape 2x2 vs gold 2x2)"
    )
    assert base.output_shows_training_fail("CANDIDATE_BASE_OK=false\nCANDIDATE_REPORT=mismatch")


def test_run_chat_fail_nudge_after_tests_py_mismatch(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    (scratch / "solver.py").write_text("def transform(grid):\n    return grid\n")
    seen = []
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if any("python3 tests.py failed" in str(m.get("content") or "") for m in messages):
            seen.append(True)
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c2",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "old_string": "return grid",
                                    "new_string": "return [row[::-1] for row in grid]",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 6, "completion_tokens": 8},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "python3 tests.py"}),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    def fake_execute(call, scratch_dir, root_path, session=None):
        name = (call.get("function") or {}).get("name")
        if name == "bash":
            return "FAILED on base training pairs.\nBase pair 0: MISMATCH (res shape 2x2 vs gold 2x2)\ntraining verification failed"
        return execute_harness_tool(call, scratch_dir, root_path, session=session)

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", fake_execute)
    last, content, reasoning, usage, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "bash"}}, {"type": "function", "function": {"name": "edit_file"}}],
        max_tool_rounds=4,
        fail_nudge_prompt=FAIL_NUDGE_PROMPT,
    )
    assert seen
    assert any(t.get("name") == "edit_file" for t in trace)
    assert "row[::-1]" in (scratch / "solver.py").read_text()


def test_output_reports_candidate_ok_ignores_tests_py_source():
    assert 'print("CANDIDATE_BASE_OK=true")' in TESTS_TEMPLATE
    assert not base.output_reports_candidate_ok(TESTS_TEMPLATE)
    assert not base.output_shows_training_match(TESTS_TEMPLATE)
    assert base.output_reports_candidate_ok("CANDIDATE_BASE_OK=true\nCANDIDATE_NAME=solver.py")


def test_run_chat_read_file_tests_py_does_not_stop_loop(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if step[0] == 1:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c1",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "tests.py"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5},
            }
        if step[0] == 2:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c2",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 6, "completion_tokens": 7},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", execute_harness_tool)
    last, content, reasoning, usage, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "read_file"}}, {"type": "function", "function": {"name": "write_file"}}],
        max_tool_rounds=4,
    )
    assert step[0] >= 2
    names = [t.get("name") for t in trace]
    assert "read_file" in names
    assert "write_file" in names
    assert "def transform" in (scratch / "solver.py").read_text()
    assert "NotImplementedError" not in (scratch / "solver.py").read_text()


def test_format_round_tool_names_uses_actual_tool():
    assert base.format_round_tool_names([]) == "tool"
    assert (
        base.format_round_tool_names(
            [{"function": {"name": "write_file"}}, {"function": {"name": "bash"}}]
        )
        == "write_file, bash"
    )
    assert base.format_round_tool_names([{"function": {"name": "run_python"}}]) == "run_python"


def test_run_chat_round_log_prints_write_file_not_run_python(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")

    def mock_chat_completion(base_url, messages, **kwargs):
        if any((m.get("role") == "tool") for m in messages):
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({
                                "path": "solver.py",
                                "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                            }),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        task_id_info="task_x:0",
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "write_file"}}],
        max_tool_rounds=3,
    )
    out = capsys.readouterr().out
    assert "called `write_file`" in out
    assert "called `run_python`" not in out


def test_run_chat_inspect_nudge_after_three_run_python_rounds(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]
    seen = []

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if any("inspecting in run_python without writing solver.py" in str(m.get("content") or "") for m in messages):
            seen.append(True)
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": f"c{step[0]}",
                        "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})},
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", lambda *a, **k: "ok")
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=6,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    assert seen
    assert step[0] >= 4


def test_run_chat_forces_write_file_tool_choice_after_inspect_nudge(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    choices = []
    forced_tools = []
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        choices.append(kwargs.get("tool_choice"))
        forced_tools.append([
            (t.get("function") or {}).get("name") for t in (kwargs.get("tools") or [])
        ])
        if any("inspecting in run_python without writing solver.py" in str(m.get("content") or "") for m in messages):
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "w1",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": f"c{step[0]}",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps({"code": "print(1)"}),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", execute_harness_tool)
    _last, _c, _r, _u, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[
            {"type": "function", "function": {"name": "run_python"}},
            {"type": "function", "function": {"name": "write_file"}},
        ],
        max_tool_rounds=6,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    assert any(
        isinstance(c, dict) and (c.get("function") or {}).get("name") == "write_file"
        for c in choices
    )
    assert any(names == ["write_file"] for names in forced_tools)
    assert any(t.get("name") == "write_file" for t in trace)
    assert "def transform" in (scratch / "solver.py").read_text()
    assert "NotImplementedError" not in (scratch / "solver.py").read_text()


def test_write_file_only_tools_drops_run_python():
    tools = [
        {"type": "function", "function": {"name": "run_python"}},
        {"type": "function", "function": {"name": "write_file"}},
        {"type": "function", "function": {"name": "bash"}},
    ]
    only = base.write_file_only_tools(tools)
    assert only is not None
    assert [t["function"]["name"] for t in only] == ["write_file"]
    assert base.write_file_only_tools([tools[0]]) == [tools[0]]
    assert base.write_file_only_tools(None) is None


def test_run_chat_empty_budget_forces_write_file_only_tools(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    seen_tools = []
    seen_choice = []
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        seen_tools.append(kwargs.get("tools"))
        seen_choice.append(kwargs.get("tool_choice"))
        if step[0] == 1:
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "", "reasoning_content": "think"},
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 4096},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({
                                "path": "solver.py",
                                "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                            }),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 6},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", execute_harness_tool)
    _last, _c, _r, _u, trace = base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[
            {"type": "function", "function": {"name": "run_python"}},
            {"type": "function", "function": {"name": "write_file"}},
        ],
        max_tool_rounds=4,
        force_tool_on_empty_turn=True,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    assert step[0] >= 2
    assert seen_choice[0] == "auto"
    assert [t["function"]["name"] for t in seen_tools[1]] == ["write_file"]
    assert isinstance(seen_choice[1], dict)
    assert (seen_choice[1].get("function") or {}).get("name") == "write_file"
    assert any(t.get("name") == "write_file" for t in trace)
    assert "NotImplementedError" not in (scratch / "solver.py").read_text()


def test_run_chat_keeps_write_file_only_tools_until_write(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    seen_tools = []
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        seen_tools.append([
            (t.get("function") or {}).get("name") for t in (kwargs.get("tools") or [])
        ])
        if any("inspecting in run_python without writing solver.py" in str(m.get("content") or "") for m in messages):
            if step[0] == 4:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "r4",
                                "function": {
                                    "name": "run_python",
                                    "arguments": json.dumps({"code": "print(1)"}),
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 5},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "w1",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({
                                    "path": "solver.py",
                                    "content": "def transform(grid):\n    return [row[::-1] for row in grid]\n",
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6},
            }
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": f"c{step[0]}",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps({"code": "print(1)"}),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", execute_harness_tool)
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[
            {"type": "function", "function": {"name": "run_python"}},
            {"type": "function", "function": {"name": "write_file"}},
        ],
        max_tool_rounds=6,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    assert seen_tools[0] == ["run_python", "write_file"]
    assert seen_tools[3] == ["write_file"]
    assert seen_tools[4] == ["write_file"]
    assert "NotImplementedError" not in (scratch / "solver.py").read_text()


def test_run_chat_stops_after_six_inspect_only_rounds_with_stub(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": f"c{step[0]}",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps({"code": "print(1)"}),
                        },
                    }],
                },
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", lambda *a, **k: "ok")
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        task_id_info="task_x:0",
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=1024,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=16,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    out = capsys.readouterr().out
    assert step[0] == 6
    assert "stopping tool loop" in out
    assert "NotImplementedError" in (scratch / "solver.py").read_text()


def test_run_chat_stops_after_three_consecutive_empty_budget_turns(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        return {
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "still thinking",
                },
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 16384},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        task_id_info="task_x:0",
        max_tokens=32768,
        timeout_s=10,
        intermediate_budget=16384,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=16,
        force_tool_on_empty_turn=True,
    )
    out = capsys.readouterr().out
    assert step[0] == 3
    assert "consecutive empty/budget turns; stopping tool loop" in out


def test_run_chat_empty_budget_with_stub_injects_inspect_nudge(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    step = [0]
    seen = []

    def mock_chat_completion(base_url, messages, **kwargs):
        step[0] += 1
        if any("inspecting in run_python without writing solver.py" in str(m.get("content") or "") for m in messages):
            seen.append(True)
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        return {
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "still thinking",
                },
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 16384},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=200,
        timeout_s=10,
        intermediate_budget=16384,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=4,
        force_tool_on_empty_turn=True,
        inspect_nudge_prompt="You have been inspecting in run_python without writing solver.py.",
    )
    assert seen
    assert step[0] >= 2


def test_run_chat_keeps_reduced_budget_after_empty_then_tool_round(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    budgets = []
    max_tokens_seen = []

    def mock_chat_completion(base_url, messages, **kwargs):
        budgets.append(kwargs.get("reasoning_budget"))
        max_tokens_seen.append(kwargs.get("max_tokens"))
        n = len(budgets)
        if n == 1:
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "thinking",
                    },
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 16384},
            }
        if n <= 3:
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": f"c{n}",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "print(1)"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }

    monkeypatch.setattr(base, "chat_completion", mock_chat_completion)
    monkeypatch.setattr(base, "execute_tool_call", lambda *a, **k: "ok")
    base.run_chat_with_tools(
        "http://127.0.0.1:8085",
        [{"role": "user", "content": "solve"}],
        scratch,
        ROOT,
        max_tokens=32768,
        timeout_s=10,
        intermediate_budget=16384,
        final_budget=0,
        tools=[{"type": "function", "function": {"name": "run_python"}}],
        max_tool_rounds=5,
        force_tool_on_empty_turn=True,
    )
    assert len(budgets) >= 3
    assert budgets[0] == 16384
    assert budgets[1] <= 4096
    assert budgets[2] <= 4096
    assert max_tokens_seen[0] == 32768
    assert max_tokens_seen[1] <= 8192
    assert max_tokens_seen[2] <= 8192


def test_auto_submit_missing_transform_is_not_a_nameerror_traceback(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    session = base.PersistentPythonSession(scratch, ROOT)
    try:
        output = auto_submit_solver(session, scratch)
    finally:
        session.close()
    assert "CANDIDATE_ERROR=no transform in session" in output
    assert "Traceback" not in output
    assert "CANDIDATE_BASE_OK=true" not in output


def test_run_python_dispatch_does_not_recurse(tmp_path):
    scratch = tmp_path / "ws"
    seed_code_workspace(TINY_TASK, 0, scratch, base_url="http://127.0.0.1:8085", model_id="local")
    session = base.PersistentPythonSession(scratch, ROOT)
    call = {
        "function": {
            "name": "run_python",
            "arguments": json.dumps({"code": "print(len(TRAIN))"}),
        }
    }
    original = base.execute_tool_call
    base.execute_tool_call = execute_harness_tool
    try:
        out = execute_harness_tool(call, scratch, ROOT, session=session)
        patched = base.execute_tool_call(call, scratch, ROOT, session=session)
    finally:
        base.execute_tool_call = original
        session.close()
    assert "Invalid JSON arguments" not in out
    assert "1" in out
    assert "1" in patched


def test_extract_opencode_text_from_json_events():
    events = [
        {"type": "text", "part": {"text": "working on solver.py"}},
        {"message": {"content": "done"}},
    ]
    text = extract_opencode_text(events)
    assert "working on solver.py" in text
    assert "done" in text


def test_run_opencode_agent_timeout_returns_partial_trace(tmp_path, monkeypatch):
    scratch = tmp_path / "ws"
    scratch.mkdir()

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd="opencode",
            timeout=1,
            output='{"type":"text","part":{"text":"still inspecting"}}\n',
            stderr="hung",
        )

    monkeypatch.setattr("eval_qwen38_27b_code_harness.subprocess.run", boom)
    result, content, trace = run_opencode_agent(
        scratch,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/qwen38-nvfp4",
        timeout_s=1,
        opencode_bin="opencode",
        sandbox=False,
        bwrap_bin="bwrap",
    )
    assert result["returncode"] == -1
    assert "timed out" in (result.get("stderr") or "")
    assert trace and trace[0]["name"] == "opencode"
    assert "still inspecting" in content or "timed out" in (trace[0].get("output") or "")
