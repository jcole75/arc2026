import sys
from pathlib import Path
import shutil
import subprocess

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import watch_opencode_rlm_public_run as watcher


def _plan(**overrides):
    plan = {
        "terminal_artifact_recovery": False,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "root_thinking_preserved": True,
        "no_write_rescue_disable_thinking_scope": (
            "Only the same-session no_write_rescue OpenCode process; "
            "helper route and initial solver stage unchanged."
        ),
        "single_factor_treatment": {
            "flag": "--early-runnable-hypothesis",
            "treatment_enabled": True,
        },
    }
    plan.update(overrides)
    return plan


def test_nonthinking_rescue_is_labelled_as_reasoning_first_code_delivery():
    variant = watcher._plan_variant(
        _plan(no_write_rescue_disable_thinking=True)
    )

    assert variant["key"] == "six_step_no_write_resume_nonthinking_rescue"
    assert "reasoning first, nonthinking rescue code delivery" in variant["title"]
    assert variant["variant"] == (
        "direct27B RLM · reasoning first, nonthinking rescue code delivery"
    )
    assert "initial six-step solver stage retains ordinary root reasoning" in variant[
        "provenance"
    ]
    assert "helper route and initial solver stage are unchanged" in variant[
        "provenance"
    ]
    assert variant["treatment"]["no_write_rescue_disable_thinking"] is True
    assert variant["treatment"]["initial_root_thinking_retained"] is True
    assert variant["treatment"]["helpers_unchanged"] is True


def test_inherited_single_factor_flag_does_not_relabel_ordinary_no_write_resume():
    variant = watcher._plan_variant(_plan())

    assert variant["key"] == "six_step_no_write_resume"
    assert variant["variant"] == "direct27B RLM · six-step no-write resume"
    assert "nonthinking rescue code delivery" not in variant["provenance"]


def test_first_candidate_repair_is_distinct_from_full_nonthinking_rescue():
    variant = watcher._plan_variant(_plan(no_write_rescue_disable_thinking=True, first_candidate_thinking_repair=True))
    assert variant["key"] == "first_candidate_thinking_repair"
    assert "thinking repair" in variant["title"]
    assert "Training failure resumes the same session" in variant["provenance"]
    assert variant["treatment"]["initial_root_thinking_retained"] is True


def test_first_candidate_preload_keeps_repair_and_preload_visible():
    variant = watcher._plan_variant(_plan(no_write_rescue_disable_thinking=True,
        first_candidate_thinking_repair=True, visible_context_preload={"enabled": True}))
    assert "thinking repair" in variant["title"]
    assert "visible training preload" in variant["title"]
    assert variant["treatment"]["visible_context_preload"]["enabled"] is True


def test_first_candidate_executable_prompt_is_visible_in_variant():
    variant = watcher._plan_variant(_plan(
        no_write_rescue_disable_thinking=True,
        first_candidate_thinking_repair=True,
        solver_prompt_delta={"factor": "initial executable-first instruction"},
    ))
    assert "executable hypothesis first" in variant["variant"]
    assert variant["treatment"]["solver_prompt_delta_factor"] == (
        "initial executable-first instruction"
    )


def test_step12_first_candidate_control_keeps_prompt_and_repair_contract():
    variant = watcher._plan_variant(_plan(
        first_candidate_thinking_repair=True,
        max_unmodified_solver_steps=12,
    ))

    assert variant["key"] == "first_candidate_thinking_repair"
    assert "provisional code after 12 unchanged steps" in variant["variant"]
    assert variant["treatment"]["max_unmodified_solver_steps"] == 12
    assert "executable hypothesis first" not in variant["variant"]
    assert "initial executable-first instruction" not in variant["provenance"]


def test_first_candidate_commit_only_rescue_is_visible_in_variant():
    variant = watcher._plan_variant(_plan(
        no_write_rescue_disable_thinking=True,
        first_candidate_thinking_repair=True,
        no_write_rescue_commit_only=True,
        no_write_rescue_commit_only_scope=(
            "rescue only; native read/write/edit allowed, bash denied"
        ),
        no_write_rescue_commit_only_prompt=(
            "write one executable solver hypothesis, then stop"
        ),
    ))
    assert "commit-only rescue" in variant["variant"]
    assert variant["treatment"]["no_write_rescue_commit_only"] is True
    assert "commit-only" in variant["provenance"]


def test_initial_training_repair_is_visible_in_variant():
    variant = watcher._plan_variant(_plan(
        initial_candidate_training_repair={
            "enabled": True,
            "same_session": True,
            "training_only_feedback": True,
            "natural_nonstub_only": True,
        },
        solver_prompt_delta={"factor": "initial executable-first instruction"},
    ))
    assert variant["key"] == "initial_candidate_training_repair"
    assert "initial training repair" in variant["variant"]
    assert "executable hypothesis first" in variant["variant"]
    assert variant["treatment"]["initial_candidate_training_repair"]["enabled"] is True
    assert variant["treatment"]["solver_prompt_delta_factor"] == (
        "initial executable-first instruction"
    )


def test_rsync_command_allowlists_pending_task_artifacts(tmp_path):
    key = tmp_path / "ssh_key"
    key.write_text("fixture key\n", encoding="utf-8")
    command = watcher._rsync_command(
        remote_host="fixture",
        remote_port=22,
        ssh_key=key,
        remote_root="/remote/run",
        archive_root=tmp_path / "archive",
        task_ids=["a1b2c3d4"],
    )

    assert "text/pilot/scratch/" in command
    assert "text/pilot/scratch/scratch_a1b2c3d4/solver.py" in command
    assert "text/pilot/scratch/scratch_a1b2c3d4/training_repl_journal.jsonl" in command
    assert "text/pilot/scratch/scratch_a1b2c3d4/.sandbox/*.events.jsonl" in command
    assert "text/pilot/scratch/scratch_a1b2c3d4/.sandbox/*.stderr" in command
    assert "text/pilot/scratch/scratch_a1b2c3d4/.sandbox/*.stdout" in command
    assert "text/pilot/scratch/airv_views/a1b2c3d4/*/scratch_a1b2c3d4/solver.py" in command
    assert "text/pilot/scratch/airv_views/a1b2c3d4/*/scratch_a1b2c3d4/.sandbox/*.events.jsonl" in command
    assert "opencode.db" not in command
    assert ".cache" not in command


def test_rsync_command_copies_nested_outer_airv_artifacts_without_secrets(tmp_path):
    if shutil.which("rsync") is None:
        pytest.skip("rsync is required for the local filter smoke")

    key = tmp_path / "ssh_key"
    key.write_text("fixture key\n", encoding="utf-8")
    remote_root = tmp_path / "remote-run"
    sample_root = (
        remote_root / "text" / "pilot" / "scratch" / "airv_views"
        / "a1b2c3d4" / "rot90-0001" / "scratch_a1b2c3d4"
    )
    (sample_root / ".sandbox").mkdir(parents=True)
    (sample_root / "solver.py").write_text(
        "def transform(grid):\n    return [[7]]\n", encoding="utf-8",
    )
    (sample_root / "training_repl_journal.jsonl").write_text(
        '{"kind":"training","ok":true}\n', encoding="utf-8",
    )
    (sample_root / ".sandbox" / "solver.events.jsonl").write_text(
        '{"type":"tool_call","name":"arc_training_repl"}\n', encoding="utf-8",
    )
    (sample_root / ".sandbox" / "opencode.raw.stdout").write_text(
        "candidate output\n", encoding="utf-8",
    )
    (sample_root / ".sandbox" / "secret.json").write_text(
        "must remain remote\n", encoding="utf-8",
    )
    (remote_root / "text" / "pilot" / "opencode.db").parent.mkdir(parents=True, exist_ok=True)
    (remote_root / "text" / "pilot" / "opencode.db").write_text(
        "must remain remote\n", encoding="utf-8",
    )

    archive_root = tmp_path / "archive"
    command = watcher._rsync_command(
        remote_host="fixture",
        remote_port=22,
        ssh_key=key,
        remote_root="/remote/run",
        archive_root=archive_root,
        task_ids=["a1b2c3d4"],
    )
    # Execute the generated filter locally against a fixture source.  Only
    # transport is replaced; include/exclude ordering is the production argv.
    local_command = list(command)
    local_command[-2] = str(remote_root) + "/"
    e_index = local_command.index("-e")
    del local_command[e_index:e_index + 2]
    subprocess.run(local_command, check=True, capture_output=True, text=True)

    copied = archive_root / "text" / "pilot" / "scratch" / "airv_views" / "a1b2c3d4" / "rot90-0001" / "scratch_a1b2c3d4"
    assert (copied / "solver.py").read_text(encoding="utf-8").startswith("def transform")
    assert (copied / "training_repl_journal.jsonl").is_file()
    assert (copied / ".sandbox" / "solver.events.jsonl").is_file()
    assert (copied / ".sandbox" / "opencode.raw.stdout").is_file()
    assert not (copied / ".sandbox" / "secret.json").exists()
    assert not (archive_root / "text" / "pilot" / "opencode.db").exists()


def test_rsync_command_rejects_unsafe_pending_task_id(tmp_path):
    key = tmp_path / "ssh_key"
    key.write_text("fixture key\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsafe task id"):
        watcher._rsync_command(
            remote_host="fixture",
            remote_port=22,
            ssh_key=key,
            remote_root="/remote/run",
            archive_root=tmp_path / "archive",
            task_ids=["../outside"],
        )
