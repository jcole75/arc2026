from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_nooa_arc2 as nooa_eval  # noqa: E402
from watch_arc_taskgroup_dashboard import build_dashboard_data  # noqa: E402


def _task() -> dict:
    return {
        "train": [
            {
                "input": [[1, 0], [0, 0]],
                "output": [[0, 1], [0, 0]],
            }
        ],
        "test": [
            {"input": [[1, 0], [0, 1]]},
            {"input": [[0, 1], [1, 0]]},
        ],
    }


def test_label_free_projection_is_whole_task_and_has_no_test_labels() -> None:
    projection = nooa_eval.label_free_projection(_task())

    assert projection["train"][0]["output"] == [[0, 1], [0, 0]]
    assert projection["test_inputs"] == [
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
    ]
    serialized = json.dumps(projection).lower()
    assert "test_outputs" not in serialized
    assert "solution" not in serialized
    assert "gold" not in serialized


def test_direct_and_code_workspaces_are_disjoint_and_label_safe(tmp_path: Path) -> None:
    direct = tmp_path / "direct"
    code = tmp_path / "code"
    direct_audit = nooa_eval.prepare_direct_workspace(_task(), direct)
    code_audit, _fixture = nooa_eval.prepare_code_workspace(
        _task(),
        code,
        base_url="http://127.0.0.1:8085",
        model_id="local-model",
    )

    assert direct_audit["label_free_test_projection"] is True
    assert code_audit["label_free_test_projection"] is True
    assert (direct / "task_projection.json").is_file()
    assert not (code / "task_projection.json").exists()
    assert not any("direct" in path.name or "answer" in path.name for path in code.rglob("*"))
    arc_data = json.loads((code / "arc_data.json").read_text())
    assert set(arc_data) == {"train", "test_inputs"}


def test_bwrap_command_has_hard_network_boundary_and_narrow_mounts(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    relay = tmp_path / "relay"
    runtime = tmp_path / "runtime"
    scratch.mkdir()
    relay.mkdir()
    command = nooa_eval.build_nooa_bwrap_command(
        scratch_dir=scratch,
        relay_dir=relay,
        stage="code",
        nooa_root=nooa_eval.DEFAULT_NOOA_ROOT,
        bwrap_bin="bwrap",
        port=8085,
        model_id="local-model",
        output_tokens=4096,
        max_iterations=3,
        max_tool_calls=8,
        runtime_dir=runtime,
    )
    rendered = " ".join(command)

    assert "--unshare-net" in command
    assert "--cap-drop ALL" in rendered
    assert f"--bind {scratch.resolve()} /workspace" in rendered
    assert f"--bind {relay.resolve()} /bridge" in rendered
    assert f"--ro-bind {nooa_eval.DEFAULT_NOOA_ROOT.resolve()} /opt/nooa" in rendered
    assert str(nooa_eval.DEFAULT_SOLUTIONS) not in rendered
    assert str(nooa_eval.ROOT / "scripts/nooa_arc2_agent.py") not in rendered
    assert "http://127.0.0.1:8085/v1" in command
    assert "LITELLM_LOCAL_MODEL_COST_MAP" in command


def test_parse_and_validate_two_whole_task_direct_sets() -> None:
    payload = {
        "candidate_sets": [
            {"test_outputs": [[[1]], [[2]]]},
            {"test_outputs": [[[3]], [[4]]]},
        ]
    }
    assert nooa_eval._valid_direct_sets(payload, 2) == [
        [[[1]], [[2]]],
        [[[3]], [[4]]],
    ]
    assert nooa_eval._valid_direct_sets(payload, 1) is None


def test_records_are_dashboard_compatible_and_labels_open_last(
    tmp_path: Path, monkeypatch
) -> None:
    task_id = "abc12345"
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    output = tmp_path / "result.json"
    challenges.write_text(json.dumps({task_id: _task()}))
    solutions.write_text(
        json.dumps(
            {
                task_id: [
                    [[0, 1], [1, 0]],
                    [[1, 0], [0, 1]],
                ]
            }
        )
    )

    class Relay:
        directory = tmp_path / "relay"

        def __enter__(self):
            self.directory.mkdir()
            return self

        def __exit__(self, *_exc):
            return None

    stage_order: list[str] = []

    def fake_stage(*, stage: str, **_kwargs):
        stage_order.append(stage)
        if stage == "direct":
            return {
                "name": "nooa_direct",
                "seconds": 1.0,
                "returncode": 0,
                "timed_out": False,
                "content": "direct",
                "stderr": "",
                "result": {
                    "candidate_sets": [
                        {"test_outputs": [[[1]], [[2]]]},
                        {"test_outputs": [[[3]], [[4]]]},
                    ]
                },
                "tool_trace": [],
                "error": None,
            }
        return {
            "name": "nooa_code",
            "seconds": 2.0,
            "returncode": 0,
            "timed_out": False,
            "content": "code",
            "stderr": "",
            "result": {"training_verified": True},
            "tool_trace": [{"name": "run_training_tests", "arguments": {}}],
            "error": None,
        }

    monkeypatch.setattr(nooa_eval.workspace, "LocalModelRelay", lambda _url: Relay())
    monkeypatch.setattr(nooa_eval, "run_nooa_stage", fake_stage)
    monkeypatch.setattr(
        nooa_eval.grouped,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [
                [[0, 1], [1, 0]],
                [[1, 0], [0, 1]],
            ],
            "training_ok": True,
            "error": None,
        },
    )

    args = argparse.Namespace(
        base_url="http://127.0.0.1:8085",
        port=8085,
        model_id="local-model",
        task_id=task_id,
        challenges=str(challenges),
        solutions=str(solutions),
        nooa_root=str(nooa_eval.DEFAULT_NOOA_ROOT),
        scratch_root=str(tmp_path / "scratch"),
        run_label="test",
        output=str(output),
        bwrap_bin="bwrap",
        output_tokens=4096,
        max_iterations=3,
        max_tool_calls=8,
        direct_timeout_s=30.0,
        code_timeout_s=30.0,
    )
    payload = nooa_eval.run(args)

    assert stage_order == ["direct", "code"]
    assert len(payload["records"]) == 2
    assert all(record["attempt_1_source"] == "nooa_shared_solver" for record in payload["records"])
    assert all("stages" in record and "audit" in record for record in payload["records"])
    assert payload["records"][0]["audit"]["direct_and_code_workspaces_disjoint"] is True
    assert payload["records"][0]["audit"]["solutions_opened_after_model_and_verifier_exit"] is True
    assert output.is_file()
    dashboard = build_dashboard_data(
        payload=payload,
        challenges={task_id: _task()},
        solutions={
            task_id: [
                [[0, 1], [1, 0]],
                [[1, 0], [0, 1]],
            ]
        },
        phases={},
        state={"active": False, "final": True},
        source=str(output),
        updated_at="2026-08-26 00:00:00Z",
        task_ids=[task_id],
    )
    assert dashboard["metrics"]["completed_tasks"] == 1
    assert dashboard["tasks"][0]["solver_source_final"]
    assert len(dashboard["tasks"][0]["queries"]) == 2


def test_public_nooa_adapter_does_not_claim_avo_reproduction() -> None:
    facts = nooa_eval.PUBLISHED_SYSTEM_FACTS
    assert facts["nvidia_avo_arc3_public_score"] == 100.0
    assert facts["nvidia_avo_model"] == "Claude Opus 5"
    assert facts["public_nooa_adapter_is_avo_reproduction"] is False
