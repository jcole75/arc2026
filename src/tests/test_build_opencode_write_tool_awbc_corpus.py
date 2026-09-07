import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_opencode_write_tool_awbc_corpus as corpus  # noqa: E402


def _vector(*, passed=False, pair_passes=0, accuracy=0.0):
    return {
        "passed": passed,
        "pair_count": 2,
        "pair_passes": pair_passes,
        "mean_pair_cell_accuracy": accuracy,
        "pairs": [],
    }


def test_improving_write_requires_native_write_and_quality_gain():
    row = {
        "tool": "write",
        "mutation": True,
        "mutation_error": None,
        "state_before": {"verifier": _vector(pair_passes=0)},
        "state_after": {"verifier": _vector(pair_passes=1)},
    }
    assert corpus.improving_write(row)
    row["tool"] = "edit"
    assert not corpus.improving_write(row)


def test_build_example_is_native_write_call_and_label_safe(tmp_path):
    task_id = "metadata-only-task-id"
    before_source = "def transform(grid):\n    raise NotImplementedError\n"
    after_source = "def transform(grid):\n    return [row[:] for row in grid]\n"
    before_sha = corpus.common.sha256_bytes(before_source.encode())
    after_sha = corpus.common.sha256_bytes(after_source.encode())
    state_root = tmp_path / "solver_states" / task_id
    state_root.mkdir(parents=True)
    (state_root / f"{before_sha}.py").write_text(before_source)
    row = {
        "task_id": task_id,
        "task_state_sha256": "a" * 64,
        "stage_file": "solver.events.jsonl",
        "event_index": 4,
        "message_id": "message-1",
        "action_sha256": "b" * 64,
        "tool": "write",
        "mutation": True,
        "mutation_error": None,
        "action": {"file": "/workspace/solver.py", "content": after_source},
        "state_before": {
            "solver_sha256": before_sha,
            "verifier": _vector(pair_passes=0),
        },
        "state_after": {
            "solver_sha256": after_sha,
            "verifier": _vector(passed=True, pair_passes=2, accuracy=1.0),
        },
    }
    task = {
        "train": [{"input": [[1]], "output": [[1]]}],
        "test": [{"input": [[9]]}],
    }

    example = corpus.build_example(row, task=task, journal_root=tmp_path)
    rendered = json.dumps(example["messages"])
    user = json.loads(example["messages"][1]["content"])
    assistant = example["messages"][2]
    call = assistant["tool_calls"][0]

    assert task_id not in rendered
    assert user["training_demonstrations"] == task["train"]
    assert "test" not in user and "test_inputs" not in user
    assert call == {
        "type": "function",
        "function": {
            "name": "write",
            "arguments": {
                "content": after_source,
                "filePath": "/workspace/solver.py",
            },
        },
    }
    assert assistant["content"] == ""
    assert example["tools"] == [corpus.WRITE_TOOL]
    assert example["metadata"]["after_solver_sha256"] == after_sha


def test_qwen_tool_fragment_matches_pinned_template_order():
    call = {
        "type": "function",
        "function": {
            "name": "write",
            "arguments": {
                "content": "def transform(grid):\n    return grid\n",
                "filePath": "/workspace/solver.py",
            },
        },
    }
    assert corpus.qwen_tool_fragment(call) == (
        "<tool_call>\n"
        "<function=write>\n"
        "<parameter=content>\n"
        "def transform(grid):\n    return grid\n\n"
        "</parameter>\n"
        "<parameter=filePath>\n"
        "/workspace/solver.py\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


def test_native_write_call_rejects_normalized_or_wrong_file_argument():
    source = "def transform(grid):\n    return grid\n"
    row = {
        "action": {"file": "solver.py", "content": source},
        "state_after": {
            "solver_sha256": corpus.common.sha256_bytes(source.encode())
        },
    }
    try:
        corpus.native_write_call(row)
    except ValueError as exc:
        assert "exact solver.py write" in str(exc)
    else:
        raise AssertionError("relative path must fail closed")
