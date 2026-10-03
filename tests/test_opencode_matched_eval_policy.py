from pathlib import Path
import sys

import pytest

from opencode_matched_eval_policy import build_generation_command


def _plan(**updates):
    plan = {
        "public_eval_comparison": True,
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "concurrency": 15,
        "seed": 20260910,
        "capture_port": 8017,
        "run_deadline": None,
        "root_task_deadline": None,
        "python": "/opt/arc/bin/python",
        "opencode": "/opt/arc/bin/opencode",
        "model_id": "qwen38-nvfp4",
    }
    plan.update(updates)
    return plan


def _command(policy, plan=None):
    return build_generation_command(
        plan or _plan(),
        {"name": policy, "policy": policy, "vision": False},
        Path("/remote/run") / policy,
        Path("/remote/bundle"),
    )


def _value(command, option):
    return command[command.index(option) + 1]


def test_builder_freezes_common_public_comparison_contract():
    original = _command("original")
    rlm = _command("rlm")
    for command in (original, rlm):
        assert _value(command, "--context-size") == "65536"
        assert _value(command, "--output-limit") == "32768"
        assert _value(command, "--concurrency") == "15"
        assert _value(command, "--base-url") == "http://127.0.0.1:8017"
        assert _value(command, "--board-encoding") == "digits"
        assert _value(command, "--deadline-seconds") == "0"
        assert "--prompt-only-test-inputs" in command
        assert "--rlm-vision" not in command


def test_original_arm_retains_established_caps_and_no_rlm_flags():
    command = _command("original")
    assert _value(command, "--stage-timeout") == "1200"
    assert _value(command, "--max-unmodified-solver-steps") == "6"
    assert _value(command, "--no-write-rescue-timeout") == "600"
    assert _value(command, "--no-write-rescue-max-steps") == "8"
    assert "--structured-synthesis-prompt" in command
    assert "--code-only-phase2-prompt" in command
    assert "--rlm-training-context" not in command
    assert "--stop-on-training-pass" not in command
    assert "--disable-runtime-recovery" not in command
    assert "--disable-direct-candidates" not in command
    assert "--no-task-timeout" not in command


def test_rlm_arm_matches_current_uncapped_reference_flags():
    command = _command("rlm")
    for option in (
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--no-task-timeout",
        "--stop-on-training-pass",
    ):
        assert option in command
    assert "--stage-timeout" not in command
    assert "--structured-synthesis-prompt" not in command


def test_rlm_arm_can_add_an_explicit_total_task_budget():
    command = _command("rlm", _plan(per_task_budget_seconds=1200))
    assert _value(command, "--task-budget-seconds") == "1200.0"
    assert "--no-task-timeout" in command


@pytest.mark.parametrize("value", [True, 0, 59, 3601, float("inf")])
def test_builder_rejects_invalid_total_task_budget(value):
    with pytest.raises(ValueError, match="per_task_budget_seconds"):
        _command("rlm", _plan(per_task_budget_seconds=value))


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"public_eval_comparison": False}, "public_eval_comparison=true"),
        ({"seed": 20260909}, "seed=20260910"),
        ({"root_context_size": 131072}, "root_context_size=65536"),
        ({"shared_task_slots": 15}, "isolated sequential"),
    ],
)
def test_builder_rejects_unmatched_plan(update, message):
    with pytest.raises(ValueError, match=message):
        _command("original", _plan(**update))


def test_builder_rejects_vision_or_unknown_policy():
    with pytest.raises(ValueError, match="text-only"):
        build_generation_command(
            _plan(), {"name": "images", "policy": "original", "vision": True}, "/r", "/b"
        )
    with pytest.raises(ValueError, match=r"original.*rlm"):
        build_generation_command(
            _plan(), {"name": "bad", "policy": "something", "vision": False}, "/r", "/b"
        )


@pytest.mark.parametrize("policy", ["original", "rlm"])
def test_generated_argv_is_accepted_by_real_fallback_parser(monkeypatch, policy):
    # This is a parser-only check: importing/using the parser does not start a
    # server, execute a task, or contact a model.
    import run_nvarc_opencode_fallback as fallback

    command = _command(policy)
    monkeypatch.setattr(sys, "argv", ["run_nvarc_opencode_fallback.py", *command[3:]])
    args = fallback.parse_args()
    assert args.context_size == 65536
    assert args.output_limit == 32768
    assert args.concurrency == 15
    assert args.deadline_seconds == 0
    assert args.single_code_only is True
    assert args.rlm_training_context is (policy == "rlm")
