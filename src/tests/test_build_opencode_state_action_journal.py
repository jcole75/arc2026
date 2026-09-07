import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_opencode_state_action_journal as journal  # noqa: E402


def test_parse_training_vector_records_compact_pair_diagnostics():
    passed = journal.parse_training_vector(
        "ALL 2 training pairs: PASSED\nTRAINING_ONLY_VERIFICATION=true\n",
        "",
        returncode=0,
        pair_count=2,
    )
    assert passed["passed"] is True
    assert passed["pair_passes"] == 2
    assert passed["mean_pair_cell_accuracy"] == 1.0

    failed = journal.parse_training_vector(
        "training pair 0: MISMATCH matched=3/4 accuracy=0.7500\n"
        "training pair 1: ERROR ValueError: bad\n",
        "",
        returncode=1,
        pair_count=2,
    )
    assert failed["passed"] is False
    assert failed["pair_passes"] == 0
    assert failed["mean_pair_cell_accuracy"] == 0.375
    assert [row["status"] for row in failed["pairs"]] == [
        "mismatch",
        "runtime_error",
    ]


def test_process_task_reconstructs_state_action_transitions(tmp_path, monkeypatch):
    task_id = "abc12345"
    task_root = tmp_path / f"scratch_{task_id}"
    sandbox = task_root / ".sandbox"
    sandbox.mkdir(parents=True)
    first_source = "def transform(grid):\n    return grid\n"
    second_source = "def transform(grid):\n    return [[2]]\n"
    events = [
        {
            "type": "tool_use",
            "timestamp": 10,
            "part": {
                "type": "tool",
                "tool": "read",
                "callID": "call-read",
                "messageID": "m1",
                "state": {
                    "status": "completed",
                    "input": {"filePath": "/workspace/solver.py"},
                    "output": "stub",
                    "time": {"end": 11},
                },
            },
        },
        {
            "type": "tool_use",
            "timestamp": 12,
            "part": {
                "type": "tool",
                "tool": "write",
                "callID": "call-write",
                "messageID": "m1",
                "state": {
                    "status": "completed",
                    "input": {
                        "filePath": "/workspace/solver.py",
                        "content": first_source,
                    },
                    "output": "written",
                    "time": {"end": 13},
                },
            },
        },
        {
            "type": "step_finish",
            "timestamp": 14,
            "part": {
                "messageID": "m1",
                "tokens": {"input": 100, "output": 20, "reasoning": 5},
            },
        },
        {
            "type": "tool_use",
            "timestamp": 15,
            "part": {
                "type": "tool",
                "tool": "edit",
                "callID": "call-edit",
                "messageID": "m2",
                "state": {
                    "status": "completed",
                    "input": {
                        "filePath": "/workspace/solver.py",
                        "oldString": "    return grid",
                        "newString": "    return [[2]]",
                    },
                    "output": "edited",
                    "time": {"end": 16},
                },
            },
        },
        {
            "type": "step_finish",
            "timestamp": 17,
            "part": {
                "messageID": "m2",
                "tokens": {"input": 50, "output": 10, "reasoning": 0},
            },
        },
        {
            "type": "step_finish",
            "timestamp": 18,
            "part": {
                "messageID": "m3",
                "tokens": {"input": 5, "output": 3, "reasoning": 1},
            },
        },
    ]
    event_path = sandbox / "solver.events.jsonl"
    event_path.write_text("\n".join(json.dumps(row) for row in events) + "\n")

    def fake_verify(source, **_kwargs):
        passed = "return [[2]]" in source
        return {
            "passed": passed,
            "pair_count": 1,
            "pair_passes": int(passed),
            "mean_pair_cell_accuracy": float(passed),
            "pairs": [
                {
                    "pair_index": 0,
                    "status": "pass" if passed else "runtime_error",
                    "cell_accuracy": float(passed),
                }
            ],
            "returncode": 0 if passed else 1,
            "training_only_marker": passed,
            "diagnostic_sha256": "0" * 64,
        }

    monkeypatch.setattr(journal, "verify_source", fake_verify)
    output_root = tmp_path / "output"
    actions, turns, summary, unsupported = journal.process_task(
        task_id=task_id,
        task_root=task_root,
        task={"train": [{"input": [[1]], "output": [[2]]}]},
        stage_files=("solver.events.jsonl",),
        output_root=output_root,
        scratch_root=tmp_path / "scratch",
        bwrap_bin="/usr/bin/bwrap",
    )

    assert len(actions) == 3
    assert [row["mutation"] for row in actions] == [False, True, True]
    assert actions[1]["turn_usage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "reasoning_tokens": 5,
    }
    assert actions[1]["state_after"]["verifier"]["passed"] is False
    assert actions[2]["state_after"]["verifier"]["passed"] is True
    assert actions[2]["state_after"]["solver_sha256"] == journal.sha256_bytes(
        second_source.encode()
    )
    assert len(turns) == 3
    assert turns[0]["completed_actions"] == 2
    assert turns[0]["solver_mutations"] == 1
    assert turns[0]["tokens"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "reasoning_tokens": 5,
    }
    assert turns[1]["completed_actions"] == 1
    assert turns[1]["solver_mutations"] == 1
    assert turns[2]["completed_actions"] == 0
    assert turns[2]["state_before"] is None
    assert summary["turns_without_actions"] == 1
    assert summary["solver_mutations"] == 2
    assert summary["unique_solver_states"] == 3
    assert summary["ever_training_passed"] is True
    assert unsupported == []


def test_process_task_fails_closed_on_shell_solver_mutation(tmp_path, monkeypatch):
    task_id = "def67890"
    sandbox = tmp_path / f"scratch_{task_id}" / ".sandbox"
    sandbox.mkdir(parents=True)
    event = {
        "type": "tool_use",
        "timestamp": 10,
        "part": {
            "type": "tool",
            "tool": "bash",
            "callID": "call-bash",
            "messageID": "m1",
            "state": {
                "status": "completed",
                "input": {"command": "echo bad > /workspace/solver.py"},
                "output": "",
                "time": {"end": 11},
            },
        },
    }
    (sandbox / "solver.events.jsonl").write_text(json.dumps(event) + "\n")
    monkeypatch.setattr(
        journal,
        "verify_source",
        lambda *_args, **_kwargs: {
            "passed": False,
            "pair_count": 1,
            "pair_passes": 0,
            "mean_pair_cell_accuracy": 0.0,
            "pairs": [],
            "returncode": 1,
            "training_only_marker": False,
            "diagnostic_sha256": "0" * 64,
        },
    )
    actions, turns, summary, unsupported = journal.process_task(
        task_id=task_id,
        task_root=sandbox.parent,
        task={"train": [{"input": [[1]], "output": [[2]]}]},
        stage_files=("solver.events.jsonl",),
        output_root=tmp_path / "output",
        scratch_root=tmp_path / "scratch",
        bwrap_bin="/usr/bin/bwrap",
    )

    assert actions[0]["mutation"] is False
    assert actions[0]["mutation_error"] == "unreplayed shell mutation of solver.py"
    assert turns == []
    assert summary["unsupported_mutations"] == unsupported
    assert len(unsupported) == 1
