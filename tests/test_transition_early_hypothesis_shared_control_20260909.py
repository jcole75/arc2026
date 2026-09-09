"""Synthetic, non-live tests for the shared-control transition guard."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/transition_early_hypothesis_shared_control_20260909.py"
SPEC = importlib.util.spec_from_file_location("transition_shared_control", MODULE_PATH)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


def test_local_guard_accepts_exact_waiters_and_rejects_children():
    targets = [MOD.LocalTarget("x", 10, ("python", "-u", "worker"))]
    assert MOD.validate_local_targets(
        targets,
        argv_reader=lambda pid: ["python", "-u", "worker"],
        state_reader=lambda pid: "S",
        children_reader=lambda pid: [],
    )[0]["pid"] == 10
    try:
        MOD.validate_local_targets(
            targets,
            argv_reader=lambda pid: ["python", "-u", "different"],
            state_reader=lambda pid: "S",
            children_reader=lambda pid: [],
        )
    except MOD.TransitionError:
        pass
    else:
        raise AssertionError("argv mismatch was accepted")
    try:
        MOD.validate_local_targets(
            targets,
            argv_reader=lambda pid: ["python", "-u", "worker"],
            state_reader=lambda pid: "S",
            children_reader=lambda pid: [11],
        )
    except MOD.TransitionError:
        pass
    else:
        raise AssertionError("owned child was accepted")


def test_remote_guard_rejects_markers_and_accepts_exact_waiters():
    pids = {
        "early_control_controller": MOD.REMOTE_EARLY_CONTROL_CONTROLLER_PID,
        "early_treatment_controller": MOD.REMOTE_EARLY_TREATMENT_CONTROLLER_PID,
    }
    probe = {
        "processes": {
            name: {"pid": pid, "argv": MOD.remote_controller_argv(
                MOD.EARLY_CONTROL if name.startswith("early_control") else MOD.EARLY_TREATMENT
            ), "state": "S", "children": []}
            for name, pid in pids.items()
        },
        "markers": {"early_control": [], "early_treatment": []},
    }
    assert len(MOD.validate_remote_probe(probe)["processes"]) == 2
    bad = copy.deepcopy(probe)
    bad["markers"]["early_control"] = ["STARTED"]
    try:
        MOD.validate_remote_probe(bad)
    except MOD.TransitionError:
        pass
    else:
        raise AssertionError("started arm was accepted")


def test_plan_and_command_rebind_preserve_treatment_identity():
    plan = {
        "run_id": MOD.EARLY_TREATMENT,
        "remote_output": MOD.EARLY_TREATMENT_REMOTE,
        "early_runnable_hypothesis": True,
        "predecessor": MOD.EARLY_CONTROL_REMOTE,
        "predecessor_summary_path": MOD.EARLY_CONTROL_REMOTE + "/COMPLETED",
        "predecessor_contract": {"path": MOD.EARLY_CONTROL_REMOTE,
                                 "summary_path": MOD.EARLY_CONTROL_REMOTE + "/COMPLETED"},
    }
    commands = {"run_id": MOD.EARLY_TREATMENT, "early_runnable_hypothesis": True,
                "predecessor": MOD.EARLY_CONTROL_REMOTE}
    rebound = MOD.update_predecessor(plan, predecessor=MOD.NATIVE_TREATMENT_REMOTE)
    rebound_commands = MOD.update_commands(commands, predecessor=MOD.NATIVE_TREATMENT_REMOTE)
    assert rebound["run_id"] == plan["run_id"]
    assert rebound["remote_output"] == plan["remote_output"]
    assert rebound["predecessor"] == MOD.NATIVE_TREATMENT_REMOTE
    assert rebound["predecessor_contract"]["path"] == MOD.NATIVE_TREATMENT_REMOTE
    assert rebound_commands["run_id"] == commands["run_id"]
    assert rebound_commands["predecessor"] == MOD.NATIVE_TREATMENT_REMOTE


def test_skip_receipt_cannot_be_mistaken_for_success():
    receipt = MOD.skip_reference_receipt()
    assert receipt["status"] == "SKIPPED_REFERENCE"
    assert receipt["success_marker_written"] is False
    assert receipt["terminal_marker_written"] is False
    assert "COMPLETED" not in receipt
    assert "TERMINAL" not in receipt


def test_remote_launch_and_probe_code_are_syntactically_valid_and_bound():
    compile(MOD.build_remote_treatment_launch_code(), "remote-launch", "exec")
    compile(MOD.remote_process_probe_code(705018, MOD.remote_controller_argv(MOD.EARLY_TREATMENT)),
            "remote-probe", "exec")
    argv = MOD.remote_python_argv("print('safe')")
    assert argv[-1].encode("ascii").decode("ascii") == argv[-1]
    assert "early_hypothesis_random15_20260909_importfix1" in MOD.build_remote_treatment_launch_code()


def test_manifest_rewrite_updates_only_changed_hashes():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        one = root / "one.txt"
        two = root / "two.txt"
        manifest = root / "SHA256SUMS"
        one.write_text("old\n", encoding="utf-8")
        two.write_text("keep\n", encoding="utf-8")
        manifest.write_text(
            f"{hashlib.sha256(one.read_bytes()).hexdigest()}  one.txt\n"
            f"{hashlib.sha256(two.read_bytes()).hexdigest()}  two.txt\n",
            encoding="utf-8",
        )
        one.write_text("new\n", encoding="utf-8")
        MOD.rewrite_sums(manifest, {"one.txt": one, "two.txt": two})
        rows = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
        assert rows["one.txt"] == hashlib.sha256(b"new\n").hexdigest()
        assert rows["two.txt"] == hashlib.sha256(b"keep\n").hexdigest()


def run_self_test() -> None:
    test_local_guard_accepts_exact_waiters_and_rejects_children()
    test_remote_guard_rejects_markers_and_accepts_exact_waiters()
    test_plan_and_command_rebind_preserve_treatment_identity()
    test_skip_receipt_cannot_be_mistaken_for_success()
    test_remote_launch_and_probe_code_are_syntactically_valid_and_bound()
    test_manifest_rewrite_updates_only_changed_hashes()


if __name__ == "__main__":
    run_self_test()
    print("transition synthetic tests passed")


def test_generated_remote_probes_execute_and_decode_real_proc_argv():
    import os
    import subprocess
    expected = [v.decode() for v in Path(f'/proc/{os.getpid()}/cmdline').read_bytes().split(bytes([0])) if v]
    code = MOD.remote_probe_code({'self': os.getpid()})
    actual = json.loads(subprocess.check_output([sys.executable, '-c', code], text=True))
    assert actual['processes']['self']['argv'] == expected
    assert set(actual['markers']) == {'early_control', 'early_treatment'}
    code = MOD.remote_process_probe_code(os.getpid(), expected)
    actual = json.loads(subprocess.check_output([sys.executable, '-c', code], text=True))
    assert actual['argv'] == expected
