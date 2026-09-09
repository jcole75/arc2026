import json
from pathlib import Path
import time
from types import SimpleNamespace

from scripts.run_opencode_reasoning_code_handoff import checked_task, handoff_prompt, run_job


def test_checked_task_rejects_query_labels():
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]], "output": [[3]]}]}
    try:
        checked_task(task)
    except ValueError as exc:
        assert "query outputs" in str(exc)
    else:
        raise AssertionError("query labels were accepted")


def test_prompt_contains_prior_reasoning_and_content_but_no_query_output():
    item = {
        "source": "def transform(grid):\n    return grid",
        "feedback": "training pair 0 mismatch",
        "prior_reasoning": "The object moves right.",
        "prior_content": "```python\ndef transform(grid):\n    return grid\n```",
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        },
    }
    protocol = SimpleNamespace(build_pseudocode_user_prompt=lambda task: json.dumps(task))
    prompt = handoff_prompt(item, protocol)
    assert "The object moves right." in prompt
    assert "return grid" in prompt
    assert '"output": [[3]]' not in prompt


def test_run_job_uses_same_seed_no_thinking_and_training_only(tmp_path):
    source = "def transform(grid):\n    return [[1]]\n"
    calls = []

    def request(**kwargs):
        calls.append(kwargs)
        return {
            "content": source,
            "reasoning": "",
            "model_result": {"usage": {"completion_tokens": 9}},
        }

    def seed(task, scratch, **kwargs):
        assert kwargs["include_test_inputs"] is False
        scratch.mkdir()

    def verify(scratch, **kwargs):
        assert kwargs["test_inputs"] == []
        assert kwargs["sandbox"] is True
        assert kwargs["sandbox_network_mode"] == "isolated"
        assert (scratch / "solver.py").read_text() == source
        return {"training_ok": True, "candidates": [], "error": None}

    protocol = SimpleNamespace(
        _direct_chat_stage=request,
        _extract_seed_python=lambda text: text,
        build_pseudocode_user_prompt=lambda task: repr(task),
        harness=SimpleNamespace(seed_task_code_workspace=seed),
        DETAILED_TRAIN_ONLY_TESTS="# training-only tests",
        execute_task_solver=verify,
    )
    item = {
        "task_id": "12345678",
        "source_sample_key": "identity-0000",
        "view": "identity",
        "seed": 20260907,
        "source": "bad draft",
        "feedback": "training mismatch",
        "prior_arm": "repair_think4k",
        "prior_training_ok": False,
        "prior_reasoning": "old reasoning",
        "prior_content": "old draft",
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        },
    }
    args = SimpleNamespace(
        root=tmp_path,
        runtime=Path("/frozen"),
        base_url="http://127.0.0.1:8001",
        model_id="qwen38-nvfp4-base",
        bwrap_bin="/usr/bin/bwrap",
    )
    report = run_job(item, args, protocol, time.time() + 60)
    assert report["training_ok"] is True
    assert report["query_inputs_executed"] is False
    assert calls[0]["seed"] == 20260907
    assert calls[0]["thinking_budget"] == 0
    assert calls[0]["max_tokens"] == 8192
    assert calls[0]["enable_thinking"] is False
    assert "old reasoning" in (tmp_path / "code_handoff" / "12345678" / "code_handoff.prompt.txt").read_text()
