from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator
from scripts import run_nvarc_opencode_fallback as fallback
from scripts.arc_opencode_autonomous_contract import (
    AUTONOMOUS_ARTIFACT_CONTRACT,
    EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM,
    EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
    EARLY_RUNNABLE_HYPOTHESIS_SHA256,
    effective_autonomous_artifact_contract,
)


def _config() -> dict:
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": "llama.cpp/synthetic",
        "provider": {
            "llama.cpp": {
                "options": {"baseURL": "http://127.0.0.1:8085/v1", "apiKey": "keep"},
                "models": {
                    "synthetic": {
                        "id": "synthetic",
                        "limit": {"context": 65536, "output": 32768},
                    }
                },
            }
        },
        "agent": {
            "build": {"model": "llama.cpp/synthetic", "variant": "xhigh"},
            "compaction": {"model": "llama.cpp/synthetic"},
        },
        "permission": {"*": "deny", "read": "allow", "edit": "allow"},
        "compaction": {"auto": True, "reserved": 256},
    }


def _args(*, enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(autonomous_artifact_contract=enabled)


def _stage_args(*, enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(
        autonomous_artifact_contract=enabled,
        base_url="http://127.0.0.1:8085",
        model_id="synthetic",
        opencode_variant="xhigh",
        stage_timeout=30.0,
        opencode_bin="/nonexistent",
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        atomic_commit_tool=False,
        raw_tool_recovery_rounds=0,
        max_agent_steps=1,
        max_unmodified_solver_steps=0,
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )


def test_default_configuration_does_not_mutate_workspace(tmp_path: Path) -> None:
    config_path = tmp_path / "opencode.json"
    original = _config()
    original_bytes = (json.dumps(original, indent=2) + "\n").encode()
    config_path.write_bytes(original_bytes)

    receipt = evaluator.configure_autonomous_artifact(tmp_path, _args(enabled=False))

    assert receipt == {}
    assert config_path.read_bytes() == original_bytes
    assert not (tmp_path / "autonomous-artifact-contract.txt").exists()


def test_opt_in_changes_only_additive_instruction_reference_and_records_identity(tmp_path: Path) -> None:
    config_path = tmp_path / "opencode.json"
    original = _config()
    config_path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")

    receipt = evaluator.configure_autonomous_artifact(tmp_path, _args(enabled=True))

    configured = json.loads(config_path.read_text(encoding="utf-8"))
    expected = copy.deepcopy(original)
    expected["instructions"] = ["./autonomous-artifact-contract.txt"]
    assert configured == expected
    assert (tmp_path / "autonomous-artifact-contract.txt").read_text(encoding="utf-8").strip() == (
        AUTONOMOUS_ARTIFACT_CONTRACT
    )
    assert receipt["autonomous_artifact_contract"] == "opencode-autonomous-artifact-contract-v1"
    assert receipt["config_receipt"]["instruction_path"] == "./autonomous-artifact-contract.txt"
    assert receipt["config_receipt"]["prompt_appended"] is False


def test_early_runnable_opt_in_preserves_provider_config_and_binds_effective_hash(tmp_path: Path) -> None:
    config_path = tmp_path / "opencode.json"
    original = _config()
    config_path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    args = SimpleNamespace(
        autonomous_artifact_contract=True,
        early_runnable_hypothesis=True,
    )

    receipt = evaluator.configure_autonomous_artifact(tmp_path, args)
    configured = json.loads(config_path.read_text(encoding="utf-8"))
    expected = copy.deepcopy(original)
    expected["instructions"] = ["./autonomous-artifact-contract.txt"]
    assert configured == expected
    effective = effective_autonomous_artifact_contract(early_runnable_hypothesis=True)
    assert (tmp_path / "autonomous-artifact-contract.txt").read_text(encoding="utf-8") == effective + "\n"
    assert receipt["early_runnable_hypothesis"] is True
    assert receipt["early_runnable_hypothesis_schema"] == EARLY_RUNNABLE_HYPOTHESIS_SCHEMA
    assert receipt["early_runnable_hypothesis_sha256"] == EARLY_RUNNABLE_HYPOTHESIS_SHA256
    assert receipt["early_runnable_hypothesis_effective_prompt_sha256"] == hashlib.sha256(
        effective.encode("utf-8")
    ).hexdigest()
    assert EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM in effective


def test_early_runnable_identity_rejects_missing_autonomous_contract() -> None:
    with pytest.raises(ValueError, match="requires --autonomous-artifact-contract"):
        evaluator.autonomous_artifact_identity(
            SimpleNamespace(
                autonomous_artifact_contract=False,
                early_runnable_hypothesis=True,
            )
        )


def test_run_stage_native_call_sees_instruction_and_preserves_provider_config(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "opencode.json"
    original = _config()
    config_path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run_opencode_agent(scratch: Path, **kwargs):
        captured["config"] = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
        captured["instruction"] = (scratch / "autonomous-artifact-contract.txt").read_text(encoding="utf-8")
        captured["kwargs"] = kwargs
        return (
            {
                "event_log": "",
                "stderr_log": "",
                "stop_reason": "step_cap",
                "usage": {"steps": 1},
            },
            "synthetic completion",
            [],
        )

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    args = SimpleNamespace(
        autonomous_artifact_contract=True,
        base_url="http://127.0.0.1:8085",
        model_id="synthetic",
        opencode_variant="xhigh",
        stage_timeout=30.0,
        opencode_bin="/nonexistent",
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        atomic_commit_tool=False,
        raw_tool_recovery_rounds=0,
        max_agent_steps=1,
        max_unmodified_solver_steps=0,
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )

    result = evaluator.run_stage(
        tmp_path,
        name="solver",
        prompt="synthetic training-only prompt",
        session_id=None,
        stop_path=None,
        args=args,
    )

    configured = captured["config"]
    assert isinstance(configured, dict)
    expected = copy.deepcopy(original)
    expected["instructions"] = ["./autonomous-artifact-contract.txt"]
    assert configured == expected
    assert captured["instruction"].strip() == AUTONOMOUS_ARTIFACT_CONTRACT
    assert result["model_result"]["autonomous_artifact"]["config_receipt"]["prompt_appended"] is False


def test_pseudocode_stage_is_unchanged_without_explicit_opt_in(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "opencode.json"
    original = _config()
    config_path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run_opencode_agent(scratch: Path, **kwargs):
        captured["config"] = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
        return ({"event_log": "", "stderr_log": "", "stop_reason": "step_cap", "usage": {"steps": 1}}, "", [])

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    args = _args(enabled=False)
    for key, value in {
        "base_url": "http://127.0.0.1:8085",
        "model_id": "synthetic",
        "opencode_variant": "xhigh",
        "stage_timeout": 30.0,
        "opencode_bin": "/nonexistent",
        "opencode_sandbox": False,
        "sandbox_network_mode": "isolated",
        "bwrap_bin": "/usr/bin/bwrap",
        "atomic_commit_tool": False,
        "raw_tool_recovery_rounds": 0,
        "max_agent_steps": 1,
        "max_unmodified_solver_steps": 0,
        "context_compaction_threshold_chars": 0,
        "context_compaction_tail_chars": 0,
    }.items():
        setattr(args, key, value)

    evaluator.run_stage(
        tmp_path,
        name="pseudocode_teacher",
        prompt="synthetic teacher prompt",
        session_id=None,
        stop_path=None,
        args=args,
    )

    assert captured["config"] == original
    assert config_path.read_text(encoding="utf-8") == json.dumps(original, indent=2) + "\n"


def test_opt_in_fixture_snapshot_survives_run_stage_and_restore(
    tmp_path: Path, monkeypatch
) -> None:
    original = _config()
    for name, content in {
        "README.md": "synthetic fixture\n",
        "arc_data.json": json.dumps({"train": [], "test_inputs": []}) + "\n",
        "tests.py": "print('TRAINING_ONLY_VERIFICATION=true')\n",
    }.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    (tmp_path / "opencode.json").write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    args = _stage_args(enabled=True)

    host_fixture = evaluator.create_agent_stage_host_fixture(tmp_path, args)
    assert "autonomous-artifact-contract.txt" in host_fixture["protected_files"]
    assert evaluator.protected_fixture_mutations(tmp_path, host_fixture) == []

    def fake_run_opencode_agent(scratch: Path, **kwargs):
        return (
            {"event_log": "", "stderr_log": "", "stop_reason": "step_cap", "usage": {"steps": 1}},
            "synthetic completion",
            [],
        )

    monkeypatch.setattr(evaluator.harness, "run_opencode_agent", fake_run_opencode_agent)
    evaluator.run_stage(
        tmp_path,
        name="solver",
        prompt="synthetic training-only prompt",
        session_id=None,
        stop_path=None,
        args=args,
        host_fixture=host_fixture,
    )

    restored = evaluator.restore_host_fixture(tmp_path, host_fixture)
    assert restored["mutations_detected"] == []
    assert json.loads((tmp_path / "opencode.json").read_text(encoding="utf-8"))["instructions"] == [
        "./autonomous-artifact-contract.txt"
    ]
    assert (tmp_path / "autonomous-artifact-contract.txt").read_text(encoding="utf-8").strip() == (
        AUTONOMOUS_ARTIFACT_CONTRACT
    )


def _fallback_args(*, enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(
        autonomous_artifact_contract=enabled,
        airv_mode="single",
        model_id="synthetic",
        opencode_variant="xhigh",
        progressive_repair_opencode_variant=None,
        adaptive_first_variant="medium",
        adaptive_second_variant="xhigh",
        adaptive_first_stage_timeout=900,
        adaptive_second_stage_timeout=900,
        adaptive_first_max_agent_steps=12,
        adaptive_second_max_agent_steps=0,
        adaptive_first_reasoning_budget=4096,
        adaptive_second_min_remaining_seconds=60,
        job_order="challenge",
        context_size=65536,
        output_limit=32768,
        no_task_timeout=False,
        stage_timeout=1800,
        max_agent_steps=0,
        max_unmodified_solver_steps=0,
        recovery_timeout=600,
        final_candidate_timeout=600,
        direct_output_limit=32768,
        direct_candidate_output_limit=32768,
        final_candidate_reasoning_budget=0,
        precommit_unrestricted_reasoning=False,
        precommit_format_repair=True,
        solver_tool_first=False,
        structured_synthesis_prompt=False,
        detailed_training_feedback=False,
        no_write_rescue_timeout=0,
        no_write_rescue_variant="xhigh",
        no_write_rescue_max_steps=8,
        stop_on_training_pass=False,
        atomic_commit_tool=False,
        atomic_tool_runtime_node_modules=None,
        single_code_only=True,
        code_only_phase2_prompt=False,
        post_code_second_candidate=False,
        prompt_only_test_inputs=True,
        solver_use_precommit_reasoning=False,
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
        proot_allow_bash=False,
        proot_native_tools_verified=False,
        sandbox_python_bin=None,
        sandbox_python_prefix=None,
        task_panel_metadata=None,
        pseudocode_handoff_sha256=None,
        rlm_state_ledger=False,
        rlm_training_context=False,
        opencode_bash_default_timeout_ms=None,
        early_source_prompt=False,
        early_source_queue=None,
        shared_slot_pool=None,
        shared_slot_capacity=None,
        shared_slot_server_fingerprint=None,
        shared_slot_run_id=None,
        shared_slot_arm=None,
    )


def test_fallback_resume_identity_differs_for_opt_in_contract() -> None:
    challenges = {"task-1": {"train": [], "test": [{"input": [[0]]}]}}
    selected_jobs = [{"task_id": "task-1", "queries": [{"test_index": 0, "empty_slots": [0]}], "all_test_indices": [0]}]
    disabled = fallback._resume_manifest(
        _fallback_args(enabled=False),
        challenges=challenges,
        nvarc_submission={},
        slot_report={},
        selected_jobs=selected_jobs,
    )
    enabled = fallback._resume_manifest(
        _fallback_args(enabled=True),
        challenges=challenges,
        nvarc_submission={},
        slot_report={},
        selected_jobs=selected_jobs,
    )

    assert disabled != enabled
    assert "autonomous_artifact_contract" not in disabled["settings"]
    assert enabled["settings"]["autonomous_artifact_contract"] == (
        "opencode-autonomous-artifact-contract-v1"
    )
    assert enabled["settings"]["autonomous_artifact_contract_sha256"]


def test_fallback_resume_identity_binds_early_runnable_effective_prompt() -> None:
    args = _fallback_args(enabled=True)
    args.early_runnable_hypothesis = True
    manifest = fallback._resume_manifest(
        args,
        challenges={"task-1": {"train": [], "test": [{"input": [[0]]}]}},
        nvarc_submission={},
        slot_report={},
        selected_jobs=[
            {"task_id": "task-1", "queries": [{"test_index": 0, "empty_slots": [0]}],
             "all_test_indices": [0]}
        ],
    )
    settings = manifest["settings"]
    assert settings["early_runnable_hypothesis"] is True
    assert settings["early_runnable_hypothesis_schema"] == "opencode-early-runnable-hypothesis-v1"
    assert len(settings["early_runnable_hypothesis_effective_prompt_sha256"]) == 64
