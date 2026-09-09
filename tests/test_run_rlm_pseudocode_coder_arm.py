import argparse
import json
from pathlib import Path

import pytest
from scripts import run_rlm_pseudocode_coder_arm as arm
from scripts.opencode_rlm_pseudocode_handoff import build_handoff, sha256_bytes, write_handoff


PANEL = {
    "task-b": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]},
    "task-a": {"train": [{"input": [[1]], "output": [[0]]}], "test": [{"input": [[3]]}]},
}
PSEUDOCODE = {
    "task-a": "Reverse each row while preserving the grid dimensions and colors.\n",
    "task-b": "Reverse each row while preserving the grid dimensions and colors.\n",
}


def _inputs(tmp_path: Path):
    panel = tmp_path / "challenges.json"
    panel_bytes = (json.dumps(PANEL, sort_keys=True, separators=(",", ":")) + "\n").encode()
    panel.write_bytes(panel_bytes)
    handoff = tmp_path / "handoff.json"
    payload = build_handoff(
        panel_bytes,
        PSEUDOCODE,
        teacher_model_family="Qwen3.8-27B",
        teacher_model_id="teacher-27b",
        teacher_endpoint="http://127.0.0.1:8000/v1",
        seed=20260909,
        prompt_sha256="a" * 64,
        rlm_config_sha256="b" * 64,
        helper_journal_sha256=[],
        teacher_records_sha256="c" * 64,
        query_inputs_visible_to_teacher=True,
    )
    write_handoff(handoff, payload)
    baseline = tmp_path / "empty_baseline.json"
    baseline.write_text(
        json.dumps({task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for task_id in PANEL}) + "\n",
        encoding="utf-8",
    )
    return panel, handoff, baseline, panel_bytes


def _args(tmp_path: Path, panel: Path, handoff: Path, baseline: Path, **overrides):
    values = dict(
        challenges=panel,
        pseudocode_handoff=handoff,
        panel_sha256=sha256_bytes(panel.read_bytes()),
        handoff_sha256=sha256_bytes(handoff.read_bytes()),
        nvarc_submission=baseline,
        output=tmp_path / "arm-output",
        scratch_root=tmp_path / "arm-output" / "scratch",
        base_url="http://127.0.0.1:8001/v1",
        model_id="qwen3.8-27b",
        arm_name="rlm27b_pseudocode_to_27b_code",
        fallback_script=arm.DEFAULT_FALLBACK,
        python_executable="python3",
        repo_root=arm.ROOT,
        opencode_bin="/opt/opencode",
        bwrap_bin="/usr/bin/bwrap",
        board_encoding="digits",
        seed=20260909,
        concurrency=15,
        context_size=65536,
        output_limit=32768,
        opencode_variant="xhigh",
        sandbox_network_mode="isolated",
        opencode_sandbox=True,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_validate_and_build_fixed_uncapped_single_airv_command(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)

    provenance = arm.validate_coder_arm(args)
    command = arm.build_fallback_command(args)

    assert provenance["policy"] == {
        "seed": 20260909,
        "concurrency": 15,
        "context_size": 65536,
        "output_limit": 32768,
        "board_encoding": "digits",
        "opencode_variant": "xhigh",
        "airv_mode": "single",
        "single_code_only": True,
        "prompt_only_test_inputs": True,
        "no_task_timeout": True,
        "deadline_seconds": 0.0,
        "final_buffer_seconds": 0.0,
        "max_agent_steps": 0,
        "max_unmodified_solver_steps": 0,
        "code_delivery_reserve_seconds": 0.0,
        "detailed_training_feedback": True,
        "disable_direct_candidates": True,
        "disable_runtime_recovery": True,
        "stop_on_training_pass": True,
        "repair_or_direct_grid_fallback": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }
    assert command[command.index("--airv-mode") + 1] == "single"
    assert "--single-code-only" in command
    assert "--prompt-only-test-inputs" in command
    assert "--no-task-timeout" in command
    assert "--disable-direct-candidates" in command
    assert "--disable-runtime-recovery" in command
    assert command[command.index("--concurrency") + 1] == "15"
    assert command[command.index("--context-size") + 1] == "65536"
    assert command[command.index("--output-limit") + 1] == "32768"
    assert "--deadline-seconds" in command and command[command.index("--deadline-seconds") + 1] == "0"
    assert "--final-buffer-seconds" in command and command[command.index("--final-buffer-seconds") + 1] == "0"
    assert "--rlm-training-context" not in command


def test_wrong_panel_or_handoff_hash_fails_before_output_creation(tmp_path):
    panel, handoff, baseline, panel_bytes = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline, panel_sha256="0" * 64)
    with pytest.raises(arm.CoderArmError, match="panel SHA-256"):
        arm.validate_coder_arm(args)
    assert not args.output.exists()

    args = _args(tmp_path, panel, handoff, baseline, handoff_sha256="1" * 64)
    with pytest.raises(arm.CoderArmError, match="handoff SHA-256"):
        arm.validate_coder_arm(args)
    assert not args.output.exists()
    assert sha256_bytes(panel_bytes) == args.panel_sha256


def test_query_label_is_rejected_even_with_matching_new_panel_hash(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    labeled = json.loads(panel.read_text())
    labeled["task-a"]["test"][0]["output"] = [[9]]
    panel.write_text(json.dumps(labeled), encoding="utf-8")
    args = _args(
        tmp_path,
        panel,
        handoff,
        baseline,
        panel_sha256=sha256_bytes(panel.read_bytes()),
    )
    with pytest.raises(arm.CoderArmError, match=r"label-safe|query label|handoff"):
        arm.validate_coder_arm(args)
    assert not args.output.exists()


class _FakeProcess:
    pid = 8123

    def __init__(self, returncode):
        self.returncode = returncode

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        return None


def test_success_receipt_captures_command_environment_and_provenance(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)

    def fake_popen(command, **kwargs):
        output = Path(command[command.index("--output") + 1]).parent
        submission = {
            task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]}]
            for task_id in PANEL
        }
        records = {
            "records": [
                {"task_id": task_id, "test_index": 0}
                for task_id in PANEL
            ]
        }
        (output / "submission.json").write_text(json.dumps(submission) + "\n", encoding="utf-8")
        (output / "records.json").write_text(json.dumps(records) + "\n", encoding="utf-8")
        assert kwargs["env"]["ARC_OPENCODE_SAMPLING_SEED"] == "20260909"
        assert kwargs["start_new_session"] is True
        return _FakeProcess(0)

    receipt = arm.run_coder_arm(args, popen_factory=fake_popen)
    assert receipt["status"] == "complete"
    assert receipt["complete"] is True
    assert receipt["exit_code"] == 0
    assert receipt["query_labels_deployed"] is False
    assert receipt["provenance"]["inputs"]["panel_sha256"] == args.panel_sha256
    assert receipt["provenance"]["inputs"]["handoff_sha256"] == args.handoff_sha256
    dispatch = json.loads((args.output / "DISPATCH.json").read_text())
    assert dispatch["status"] == "dispatched"
    assert dispatch["environment"]["ARC_OPENCODE_SAMPLING_SEED"] == "20260909"
    assert dispatch["configuration"]["model_id"] == "qwen3.8-27b"
    assert dispatch["configuration"]["arm_name"] == "rlm27b_pseudocode_to_27b_code"
    assert json.loads((args.output / "ARM_RECEIPT.json").read_text())["complete"] is True


def test_nonzero_child_preserves_partial_predictions_and_is_not_complete(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)

    def fake_popen(command, **kwargs):
        output = Path(command[command.index("--output") + 1]).parent
        (output / "submission.json").write_text('{"task-a": []}\n', encoding="utf-8")
        return _FakeProcess(7)

    receipt = arm.run_coder_arm(args, popen_factory=fake_popen)
    assert receipt["status"] == "failed"
    assert receipt["complete"] is False
    assert receipt["exit_code"] == 7
    assert receipt["partial_predictions_preserved"] is True
    assert (args.output / "submission.json").read_text() == '{"task-a": []}\n'
    assert "exited with code 7" in receipt["error"]


def test_zero_exit_with_partial_files_is_incomplete_and_preserved(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)

    def fake_popen(command, **kwargs):
        output = Path(command[command.index("--output") + 1]).parent
        (output / "submission.json").write_text("{}\n", encoding="utf-8")
        (output / "records.json").write_text(json.dumps({"records": []}) + "\n", encoding="utf-8")
        return _FakeProcess(0)

    receipt = arm.run_coder_arm(args, popen_factory=fake_popen)
    assert receipt["status"] == "failed"
    assert receipt["complete"] is False
    assert receipt["exit_code"] == 0
    assert receipt["partial_predictions_preserved"] is True
    assert "complete terminal query coverage" in receipt["error"]
    assert receipt["child_outputs"]["validation_errors"]


def test_zero_exit_duplicate_or_invalid_coverage_is_incomplete(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)

    def fake_popen(command, **kwargs):
        output = Path(command[command.index("--output") + 1]).parent
        submission = {
            "task-a": [{"attempt_1": [[1, 2], [3]], "attempt_2": [[0]]}],
            "task-b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        }
        records = {"records": [{"task_id": "task-a", "test_index": 0}] * 2}
        (output / "submission.json").write_text(json.dumps(submission) + "\n", encoding="utf-8")
        (output / "records.json").write_text(json.dumps(records) + "\n", encoding="utf-8")
        return _FakeProcess(0)

    receipt = arm.run_coder_arm(args, popen_factory=fake_popen)
    assert receipt["status"] == "failed"
    assert "complete terminal query coverage" in receipt["error"]
    assert any("not an ARC grid" in error for error in receipt["child_outputs"]["validation_errors"])
    assert any("duplicate record" in error for error in receipt["child_outputs"]["validation_errors"])
    assert any("missing query coverage" in error for error in receipt["child_outputs"]["validation_errors"])


def test_filled_baseline_is_rejected_even_when_shape_is_valid(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    filled = json.loads(baseline.read_text())
    filled["task-a"][0]["attempt_1"] = [[1]]
    baseline.write_text(json.dumps(filled), encoding="utf-8")
    args = _args(tmp_path, panel, handoff, baseline)
    with pytest.raises(arm.CoderArmError, match="empty NVARC baseline"):
        arm.validate_coder_arm(args)


def test_nonempty_output_is_rejected_as_a_new_run_violation(tmp_path):
    panel, handoff, baseline, _ = _inputs(tmp_path)
    args = _args(tmp_path, panel, handoff, baseline)
    args.output.mkdir()
    (args.output / "old.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(arm.CoderArmError, match="already exists"):
        arm.validate_coder_arm(args)
