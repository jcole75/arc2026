from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_qwen38_native_write_proposal_screen as runner  # noqa: E402
from scripts import score_qwen38_native_write_proposal_screen as scorer  # noqa: E402


def response(*, arguments, content="", finish_reason="tool_calls", calls=1):
    tool_calls = [{"function": {"name": "write", "arguments": arguments}, "type": "function"} for _ in range(calls)]
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": content, "tool_calls": tool_calls},
            }
        ]
    }


def test_messages_exclude_test_inputs_and_task_identity() -> None:
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[9, 9, 9]]}],
    }
    messages = runner.messages_for(task)
    rendered = str(messages)
    assert "[[1]]" in rendered
    assert "[[2]]" in rendered
    assert "[[9, 9, 9]]" not in rendered
    assert "/workspace/solver.py" in messages[0]["content"]


def test_parse_accepts_exact_native_write_call() -> None:
    source = "def transform(grid):\n    return grid\n"
    parsed = runner.parse_native_write(response(arguments={"content": source, "filePath": "/workspace/solver.py"}))
    assert parsed["valid"] is True
    assert parsed["source"] == source


def test_parse_accepts_json_arguments_but_rejects_mixed_text() -> None:
    arguments = '{"content":"def transform(grid):\\n return grid\\n","filePath":"/workspace/solver.py"}'
    assert runner.parse_native_write(response(arguments=arguments))["valid"] is True
    assert runner.parse_native_write(response(arguments=arguments, content="done"))["valid"] is False


def test_parse_rejects_multiple_or_wrong_target_calls() -> None:
    good = {"content": "def transform(grid): return grid", "filePath": "/workspace/solver.py"}
    wrong = {"content": "def transform(grid): return grid", "filePath": "/tmp/solver.py"}
    assert runner.parse_native_write(response(arguments=good, calls=2))["valid"] is False
    assert runner.parse_native_write(response(arguments=wrong))["valid"] is False


def test_host_scorer_runs_only_after_frozen_generation(tmp_path: Path, monkeypatch) -> None:
    challenges = {"identity": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}}
    solutions = {"identity": [[[2]]]}
    challenge_path = tmp_path / "challenges.json"
    solution_path = tmp_path / "solutions.json"
    generated_path = tmp_path / "generated.json"
    output_path = tmp_path / "score.json"
    scratch_root = tmp_path / "scratch"
    challenge_path.write_text(json.dumps(challenges), encoding="utf-8")
    solution_path.write_text(json.dumps(solutions), encoding="utf-8")
    source = "def transform(grid):\n    return [row[:] for row in grid]\n"
    generated = {
        "status": "complete",
        "inputs": {
            "challenges_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
            "task_ids": ["identity"],
            "model_id": "test-model",
            "seeds": [17],
        },
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_in_model_messages": False,
            "generated_code_executed": False,
            "training_outputs_used": True,
        },
        "records": [
            {
                "task_id": "identity",
                "seed": 17,
                "native_write": {"valid": True, "error": None, "source": source},
                "usage": {"completion_tokens": 12},
            }
        ],
        "counts": {"completion_tokens": 12},
        "wall_seconds": 1.25,
    }
    generated_path.write_text(json.dumps(generated), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--generated",
            str(generated_path),
            "--challenges",
            str(challenge_path),
            "--solutions",
            str(solution_path),
            "--scratch-root",
            str(scratch_root),
            "--output",
            str(output_path),
        ],
    )
    assert scorer.main() == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["summary"]["training_pass_samples"] == 1
    assert report["summary"]["solve_at_k_official_points"] == 1
    assert report["summary"]["solve_at_k_exact_tasks"] == 1
    assert report["label_safety"]["host_execution_after_model_sessions_frozen"] is True
