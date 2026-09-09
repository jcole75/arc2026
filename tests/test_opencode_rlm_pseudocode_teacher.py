import argparse
import json
import math
from pathlib import Path

import pytest
from scripts import run_opencode_rlm_pseudocode_teacher as teacher
from scripts.opencode_rlm_pseudocode_handoff import HandoffError


TASK = {
    "train": [
        {"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]},
        {"input": [[2, 0]], "output": [[0, 2]]},
    ],
    "test": [{"input": [[3, 0], [0, 3]]}],
}


class _FakeHarness:
    def __init__(self, path: Path):
        self.__file__ = str(path)

    @staticmethod
    def build_training_user_prompt(task, *, board_encoding):
        return f"TRAINING={json.dumps(task['train'], sort_keys=True)} encoding={board_encoding}"

    @staticmethod
    def format_grid_compact(grid, *, encoding):
        assert encoding == "digits"
        return "\n".join("".join(str(cell) for cell in row) for row in grid)

    @staticmethod
    def seed_task_code_workspace(
        task,
        root,
        *,
        base_url,
        model_id,
        include_test_inputs,
        board_encoding,
    ):
        assert include_test_inputs is False
        assert board_encoding == "digits"
        root.mkdir(parents=True, exist_ok=True)
        (root / "arc_data.json").write_text(
            json.dumps({"train": task["train"]}, sort_keys=True) + "\n", encoding="utf-8"
        )
        (root / "README.md").write_text("seed README\n", encoding="utf-8")
        (root / "solver.py").write_text("# untouched stub\n", encoding="utf-8")
        (root / "tests.py").write_text("print('TRAINING_ONLY_VERIFICATION=true')\n", encoding="utf-8")
        (root / "opencode.json").write_text(
            json.dumps(
                {
                    "model": "llama.cpp/old",
                    "provider": {
                        "llama.cpp": {
                            "options": {"baseURL": base_url},
                            "models": {"old": {"name": "old", "limit": {}}},
                        }
                    },
                    "permission": {},
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )


class _FakeProtocol:
    def __init__(
        self,
        root: Path,
        *,
        failure: bool = False,
        bad_stage: bool = False,
        fixture_mutations=None,
        fixture_audit_failure: bool = False,
    ):
        scripts = root / "scripts"
        scripts.mkdir(parents=True)
        evaluator = scripts / "eval_opencode_precommit_reconcile_arc2.py"
        harness = scripts / "harness.py"
        evaluator.write_text("# fake frozen evaluator\n", encoding="utf-8")
        harness.write_text("# fake frozen harness\n", encoding="utf-8")
        (scripts / "arc_training_repl.py").write_text("# repl\n", encoding="utf-8")
        (scripts / "arc_rlm_support.py").write_text(
            "RLM_PROMPT = 'Inspect train from the persistent REPL.'\n"
            "def external_context_readme():\n"
            "    return '# ARC task workspace\\n\\n' + RLM_PROMPT + '\\n'\n",
            encoding="utf-8",
        )
        self.__file__ = str(evaluator)
        self.harness = _FakeHarness(harness)
        self.failure = failure
        self.bad_stage = bad_stage
        self.fixture_mutations = fixture_mutations or []
        self.fixture_audit_failure = fixture_audit_failure
        self.stage_calls = []
        self.run_stage_called = False

    @staticmethod
    def audit_seeded_workspace(task, root, *, prompt_only_test_inputs):
        assert prompt_only_test_inputs is True
        actual = json.loads((root / "arc_data.json").read_text(encoding="utf-8"))
        assert actual == {"train": task["train"]}
        assert "test" not in actual and "test_inputs" not in actual
        return {"passed": True, "label_free_test_projection": True}

    @staticmethod
    def set_workspace_phase(root, **kwargs):
        config = json.loads((root / "opencode.json").read_text(encoding="utf-8"))
        config["model"] = f"llama.cpp/{kwargs['model_id']}"
        config["phase"] = kwargs
        (root / "opencode.json").write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def create_agent_stage_host_fixture(root, args):
        protected = ("README.md", "arc_data.json", "tests.py", "opencode.json", "rlm_config.json")
        return {
            "host_fixture_dir": str(root / ".fixture"),
            "protected_files": list(protected),
            "sha256": {name: "fixture" for name in protected},
        }

    def protected_fixture_mutations(self, root, fixture):
        if self.fixture_audit_failure:
            raise RuntimeError("simulated fixture audit failure")
        return self.fixture_mutations

    @staticmethod
    def audit_precommit_protocol(stages, **kwargs):
        assert stages[0]["name"] == "solver"
        assert stages[0]["teacher_stage_name"] == "pseudocode_teacher"
        return {"protocol_clean": True, "projected_stage": stages[0]["name"]}

    def run_stage(self, root, **kwargs):
        self.run_stage_called = True
        self.stage_calls.append(kwargs)
        assert kwargs["name"] == "pseudocode_teacher"
        assert kwargs["stop_path"] is None
        assert kwargs["stop_on_training_pass"] is False
        assert math.isinf(kwargs["timeout_s"])
        # A teacher may do ordinary source/REPL analysis, but only this text is
        # eligible for the cross-model handoff.
        (root / "solver.py").write_text("def transform(grid):\n    return grid\n", encoding="utf-8")
        (root / "rlm_calls.jsonl").write_text('{"helper": "training-only"}\n', encoding="utf-8")
        if self.failure:
            raise RuntimeError("simulated transport failure after partial journals")
        (root / "pseudocode.txt").write_text(
            "For each row, reverse the order of its cells while preserving dimensions and colors.\n",
            encoding="utf-8",
        )
        model_result = {
            "error": "provider error" if self.bad_stage else None,
            "returncode": getattr(self, "returncode", 0),
            "timed_out": getattr(self, "timed_out", False),
            "stop_reason": getattr(self, "stop_reason", None),
            "stopped_after_artifact": False,
            "stopped_after_step_cap": False,
            "stopped_after_unmodified_step_cap": False,
            "usage": {"steps": 3},
        }
        return {
            "name": "pseudocode_teacher",
            "status": "natural_complete",
            "stop_reason": "model_stopped",
            "usage": {"steps": 3},
            "model_result": model_result,
        }


def _args(output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output=output,
        base_url="http://127.0.0.1:8000/v1",
        model_id="teacher-27b",
        seed=20260909,
        board_encoding="digits",
        variant="xhigh",
    )


def test_teacher_prompt_exposes_query_inputs_without_query_outputs(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime")
    prompt = teacher.build_teacher_prompt(TASK, protocol)

    assert "TRAINING=" not in prompt
    assert "persistent REPL" in prompt
    assert "Query input 0" in prompt
    assert "30" in prompt
    assert "pseudocode.txt" in prompt
    assert "Python" in prompt and "persistent" in prompt
    assert "Test output" not in prompt
    assert "query outputs or scores" in prompt
    assert "query_outputs" not in prompt


def test_teacher_stage_is_uncapped_prompt_only_and_handoff_is_pseudocode(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime")
    run_root = tmp_path / "run"
    result = teacher.run_teacher_task("task-a", TASK, _args(run_root), protocol=protocol)

    assert result["status"] == "complete"
    assert result["error"] is None
    assert result["teacher_artifact"]["handoff_source"] == "pseudocode.txt_only"
    assert result["source_code_in_handoff"] is False
    assert result["query_inputs_in_workspace"] is False
    assert result["query_execution_by_adapter"] is False
    assert result["runtime_hashes"]["rlm_config_sha256"]
    assert result["protocol_audit"]["projected_stage"] == "solver"
    assert (run_root / "task-a" / "workspace" / "solver.py").is_file()
    assert "test" not in json.loads((run_root / "task-a" / "workspace" / "arc_data.json").read_text())
    assert protocol.run_stage_called
    call = protocol.stage_calls[0]
    assert math.isinf(call["timeout_s"])
    assert call["stop_on_training_pass"] is False
    assert call["args"].context_size == teacher.CONTEXT_SIZE
    assert call["args"].output_limit == teacher.OUTPUT_LIMIT
    assert call["args"].rlm_training_context is True
    settings = json.loads((run_root / "task-a" / "settings.json").read_text())
    assert settings["root_deadline_mode"] == "none"
    assert settings["query_labels_deployed"] is False
    rlm_config = json.loads((run_root / "task-a" / "workspace" / "rlm_config.json").read_text())
    assert rlm_config["root_deadline_mode"] == "none"
    stage = json.loads((run_root / "task-a" / "stage.json").read_text())
    assert stage["model_result"]["error"] is None
    assert rlm_config["deadline_unix"] is None


def test_partial_teacher_failure_preserves_workspace_and_journals(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime", failure=True)
    run_root = tmp_path / "run"
    result = teacher.run_teacher_task("task-a", TASK, _args(run_root), protocol=protocol)

    task_root = run_root / "task-a"
    assert result["status"] == "failed"
    assert "simulated transport failure" in result["error"]
    assert result["teacher_artifact"] is None
    assert (task_root / "workspace" / "rlm_calls.jsonl").is_file()
    assert (task_root / "workspace" / "solver.py").is_file()
    assert not (task_root / "workspace" / "pseudocode.txt").exists()
    assert (task_root / "result.json").is_file()


def test_failed_stage_with_pseudocode_is_retained_as_partial_not_promoted(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime", bad_stage=True)
    result = teacher.run_teacher_task("task-a", TASK, _args(tmp_path / "run"), protocol=protocol)

    assert result["status"] == "failed"
    assert result["teacher_artifact"] is None
    assert result["partial_teacher_artifact"]["validated"] is False
    assert "model stage error" in result["partial_teacher_artifact"]["validation_error"]


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("returncode", 9, "return code"),
        ("timed_out", True, "timed out"),
    ],
)
def test_non_natural_stage_cannot_promote_valid_pseudocode(tmp_path, attribute, value, message):
    protocol = _FakeProtocol(tmp_path / "runtime")
    setattr(protocol, attribute, value)
    result = teacher.run_teacher_task("task-a", TASK, _args(tmp_path / "run"), protocol=protocol)

    assert result["status"] == "failed"
    assert result["teacher_artifact"] is None
    assert message in result["partial_teacher_artifact"]["validation_error"]


def test_fixture_mutation_downgrades_validated_artifact_to_partial(tmp_path):
    protocol = _FakeProtocol(
        tmp_path / "runtime",
        fixture_mutations=[{"file": "arc_data.json", "reason": "changed"}],
    )
    result = teacher.run_teacher_task("task-a", TASK, _args(tmp_path / "run"), protocol=protocol)

    assert result["status"] == "failed"
    assert result["teacher_artifact"] is None
    assert result["partial_teacher_artifact"]["validated"] is False
    assert "protected fixture mutation" in result["error"]


def test_fixture_audit_exception_downgrades_validated_artifact_to_partial(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime", fixture_audit_failure=True)
    result = teacher.run_teacher_task("task-a", TASK, _args(tmp_path / "run"), protocol=protocol)

    assert result["status"] == "failed"
    assert result["teacher_artifact"] is None
    assert result["partial_teacher_artifact"]["validated"] is False
    assert "fixture audit failed" in result["error"]


def test_unsafe_network_policy_is_rejected_before_workspace_creation(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime")
    args = _args(tmp_path / "run")
    args.sandbox_network_mode = "proot"
    with pytest.raises(ValueError, match="isolated networking"):
        teacher.run_teacher_task("task-a", TASK, args, protocol=protocol)
    assert not (tmp_path / "run").exists()


def test_unsandboxed_teacher_and_finite_cutoff_are_rejected_before_workspace(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime")
    args = _args(tmp_path / "run")
    args.opencode_sandbox = False
    with pytest.raises(ValueError, match="requires the OpenCode sandbox"):
        teacher.run_teacher_task("task-a", TASK, args, protocol=protocol)
    assert not (tmp_path / "run").exists()

    args = _args(tmp_path / "run-finite")
    args.stage_timeout = 60
    with pytest.raises(ValueError, match="wall cutoff"):
        teacher.run_teacher_task("task-a", TASK, args, protocol=protocol)
    assert not (tmp_path / "run-finite").exists()


def test_query_labels_are_rejected_before_workspace_or_model_stage(tmp_path):
    protocol = _FakeProtocol(tmp_path / "runtime")
    labeled = json.loads(json.dumps(TASK))
    labeled["test"][0]["output"] = [[0, 0], [0, 0]]
    with pytest.raises(HandoffError, match="query label"):
        teacher.run_teacher_task("task-a", labeled, _args(tmp_path / "run"), protocol=protocol)
    assert protocol.run_stage_called is False
    assert not (tmp_path / "run").exists()
