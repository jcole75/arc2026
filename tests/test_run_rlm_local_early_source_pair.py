import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_rlm_local_early_source_pair_20260908 as runner


SOURCE_BUNDLE = (
    Path(__file__).parents[1]
    / "eval_out/opencode_rlm_qwen35_9b_training15_l4_context131072_20260908/bundle"
)


def _clock(tmp_path):
    path = tmp_path / "SERVER_CLOCK.json"
    path.write_text(json.dumps({
        "launch_started_unix": 100.0,
        "server_ready_unix": 150.0,
    }) + "\n")
    return path


def _source_plan(tmp_path):
    manifest_hash, _entries = runner.verify_manifest(SOURCE_BUNDLE)
    plan, plan_hash = runner.load_plan(SOURCE_BUNDLE)
    clock = _clock(tmp_path)
    return runner.arm_plan(
        plan, arm_name="control", prompted=False, bundle=SOURCE_BUNDLE,
        source_manifest_sha256=manifest_hash, source_plan_sha256=plan_hash,
        output_root=tmp_path / "control", server_clock=clock,
        server_clock_sha256=runner.sha256_file(clock),
        server_launch_field="launch_started_unix", model_port=8086,
        capture_port=8087, model_id="qwen35-9b-q4-local-pair",
        python="/usr/bin/python3", opencode="/home/jcole75/.opencode/bin/opencode",
        concurrency=4, run_id="local-pair",
    )


def test_local_policy_changes_only_concurrency_and_treatment_prompt():
    plan = json.loads((SOURCE_BUNDLE / "PLAN.json").read_text())
    control = runner.local_fixed_arguments(plan, prompted=False, concurrency=4)
    treatment = runner.local_fixed_arguments(plan, prompted=True, concurrency=4)
    assert "--early-source-prompt" not in control
    assert treatment == [*control, "--early-source-prompt"]
    assert control[control.index("--concurrency") + 1] == "4"
    assert control[control.index("--context-size") + 1] == "65536"
    assert control[control.index("--output-limit") + 1] == "32768"
    assert control[control.index("--sandbox-network-mode") + 1] == "landlock"


def test_arm_plan_binds_actual_clock_and_local_runtime(tmp_path):
    plan = _source_plan(tmp_path)
    clock = _clock(tmp_path)
    assert plan["runtime"]["server_clock_path"] == str(clock.resolve())
    assert plan["runtime"]["server_clock_sha256"] == runner.sha256_file(clock)
    assert plan["runtime"]["model_port"] == 8086
    assert plan["runtime"]["capture_port"] == 8087
    assert plan["runtime"]["output_root"] == str((tmp_path / "control").resolve())
    assert plan["local_pair"]["query_outputs_on_remote"] is False


def test_derived_arm_bundle_is_manifest_valid_and_preserves_source_bytes(tmp_path):
    source_manifest_hash, source_entries = runner.verify_manifest(SOURCE_BUNDLE)
    source_plan, source_plan_hash = runner.load_plan(SOURCE_BUNDLE)
    clock = _clock(tmp_path)
    plan = runner.arm_plan(
        source_plan, arm_name="early_source", prompted=True, bundle=SOURCE_BUNDLE,
        source_manifest_sha256=source_manifest_hash, source_plan_sha256=source_plan_hash,
        output_root=tmp_path / "early_source", server_clock=clock,
        server_clock_sha256=runner.sha256_file(clock),
        server_launch_field="launch_started_unix", model_port=8086,
        capture_port=8087, model_id="qwen35-9b-q4-local-pair",
        python="/usr/bin/python3", opencode="/home/jcole75/.opencode/bin/opencode",
        concurrency=4, run_id="local-pair",
    )
    derived = tmp_path / "bundle"
    hashes = runner.prepare_arm_bundle(
        SOURCE_BUNDLE, derived, plan, source_entries, source_manifest_hash
    )
    derived_manifest_hash, _ = runner.verify_manifest(derived)
    assert derived_manifest_hash == hashes["manifest_sha256"]
    assert runner.sha256_file(derived / "scripts/run_nvarc_opencode_fallback.py") == (
        runner.sha256_file(SOURCE_BUNDLE / "scripts/run_nvarc_opencode_fallback.py")
    )
    assert json.loads((derived / "PLAN.json").read_text())["runtime"]["model_id"] == (
        "qwen35-9b-q4-local-pair"
    )


def test_controller_command_is_fresh_bundle_and_validate_only():
    bundle = Path("/tmp/local-pair-bundle")
    command = runner.controller_command(bundle, "/usr/bin/python3", validate_only=True)
    assert command == [
        "/usr/bin/python3", "-u", str(bundle / "scripts/run_rlm_l4_early_pilot.py"),
        "--bundle", str(bundle), "--validate-only",
    ]


def test_child_completion_requires_durable_dispatch_and_final_status(tmp_path):
    (tmp_path / "DISPATCH.json").write_text(
        json.dumps({"run_id": "arm", "generation_dispatched_unix": 12.0})
    )
    (tmp_path / "FINAL_STATUS.json").write_text(json.dumps({
        "status": "complete", "generation_exit_code": 0, "consumer_exit_code": 0,
    }))
    (tmp_path / "TERMINAL").write_text("13")
    assert runner.child_completion_error(tmp_path, 0) == (
        "controller exit 0 without required completion markers: ['COMPLETED']"
    )
    (tmp_path / "COMPLETED").write_text("14")
    assert runner.child_completion_error(tmp_path, 0) is None


def test_clock_rejects_missing_ready_field(tmp_path):
    clock = tmp_path / "bad.json"
    clock.write_text(json.dumps({"launch_started_unix": 1}) + "\n")
    with pytest.raises(ValueError, match="launch field and server_ready"):
        runner.load_server_clock(clock)
