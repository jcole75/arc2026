from __future__ import annotations

import argparse
import ast
import base64
import copy
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import pytest
from scripts.opencode_kaggle_runtime_overlay_20260922 import patch_bundle


ROOT = Path(__file__).resolve().parents[1]
PROMOTED_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1_prepared/bundle"
)
RUNNER = "scripts/run_nvarc_opencode_fallback.py"
EVALUATOR = "scripts/eval_opencode_precommit_reconcile_arc2.py"
ENSEMBLE = "src/modules/nvarc_opencode_ensemble.py"
OPENCODE_RUNNER = "src/modules/opencode_arc_runner.py"
CAPTURE = "scripts/capture_openai_http_traffic.py"
PUBLIC2H_NOTEBOOK = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"


def _promoted_files() -> dict[str, bytes]:
    if not PROMOTED_BUNDLE.is_dir():
        pytest.skip("promoted NVFP4 bundle is not mounted")
    names = (RUNNER, EVALUATOR, ENSEMBLE, OPENCODE_RUNNER, CAPTURE)
    return {name: (PROMOTED_BUNDLE / name).read_bytes() for name in names}


def _notebook_bundle() -> dict[str, bytes]:
    if not PUBLIC2H_NOTEBOOK.is_file():
        pytest.skip("public2h donor notebook is not present")
    notebook = json.loads(PUBLIC2H_NOTEBOOK.read_text(encoding="utf-8"))
    constants = None
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "BUNDLE_B64" not in source:
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in node.targets):
                continue
            value = ast.literal_eval(node.value)
            if isinstance(value, dict) and "BUNDLE_B64" in value:
                constants = value
                break
        if constants is not None:
            break
    assert constants is not None
    packed = gzip.decompress(base64.b64decode(constants["BUNDLE_B64"]))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        return {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }


def _promoted_bundle_all_files() -> dict[str, bytes]:
    if not PROMOTED_BUNDLE.is_dir():
        pytest.skip("promoted NVFP4 bundle is not mounted")
    return {
        str(path.relative_to(PROMOTED_BUNDLE)): path.read_bytes()
        for path in PROMOTED_BUNDLE.rglob("*")
        if path.is_file()
    }


def _write_bundle(root: Path, files: dict[str, bytes]) -> None:
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _function(source: str, name: str) -> str:
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1 : node.end_lineno])


def test_overlay_transplants_current_budget_and_ensemble_and_preserves_deadline():
    files = _promoted_files()
    patched = patch_bundle(files)
    runner = patched[RUNNER].decode()
    evaluator = patched[EVALUATOR].decode()

    bounded = _function(runner, "_bounded_worker_args")
    adaptive = _function(runner, "_evaluate_job")
    assert "task_budget_seconds" in bounded
    assert "if math.isfinite(stop_at):" in bounded
    assert "evaluate_adaptive_two_pass_task" in adaptive
    assert "scheduler_stop_unix(args, started)" in runner
    assert '"--global-stop-unix"' in runner
    assert '"--task-budget-seconds"' in runner
    assert "baseline_submission=nvarc_submission" in runner
    assert "validate_slot_report(" in runner
    assert "--task-budget-seconds must be finite and at least 60 seconds" in runner
    assert '"task_budget_seconds": getattr(args, "task_budget_seconds", None)' in runner
    runner_tree = ast.parse(runner)
    main = next(
        node for node in runner_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [
        node for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_opencode_jobs"
    ]
    assert len(calls) == 1
    baseline_keyword = next(
        keyword for keyword in calls[0].keywords if keyword.arg == "baseline_submission"
    )
    assert isinstance(baseline_keyword.value, ast.Name)
    assert baseline_keyword.value.id == "nvarc_submission"
    assert "return worker_args  # run_stage enforces the shared absolute deadline." not in bounded

    assert "stage_remaining_seconds(args, stage_budget" in evaluator
    assert evaluator.count('deadline_unix=getattr(args, "stop_at_unix", None)') == 7
    assert evaluator.count("from opencode_kaggle_deadline_20260918 import stage_remaining_seconds") == 1
    assert '"global_generation_stop_unix": getattr(args, "stop_at_unix", None)' in evaluator
    assert patched[ENSEMBLE] == (ROOT / ENSEMBLE).read_bytes()
    assert patched[CAPTURE] == (ROOT / CAPTURE).read_bytes()
    opencode = patched[OPENCODE_RUNNER].decode()
    assert "def _signal_opencode_process_group(" in opencode
    assert "os.killpg(process.pid" not in opencode
    assert "body_prefix = bytearray(body_prefix)" in opencode
    assert '"TMPDIR",\n            "/workspace/.tmp"' in opencode
    assert "scripts/opencode_kaggle_deadline_20260918.py" in patched


def test_overlay_is_idempotent_and_rejects_missing_runtime_sources():
    files = _promoted_files()
    patched = patch_bundle(files)
    snapshot = dict(patched)
    assert patch_bundle(patched) == snapshot

    with pytest.raises(ValueError, match="missing byte source"):
        patch_bundle({RUNNER: snapshot[RUNNER]})


def test_unpacked_donor_command_parses_and_policy_rejects_wrong_proot_mode(tmp_path):
    """Exercise the packed runner's real argparse and bridge admission path."""
    # Start from the actual promoted quick-conclusion bundle, whose frozen
    # runner/evaluator intentionally lack the bridge.  Use the public2h
    # notebook only as a content-addressed argv template and donor source.
    files = patch_bundle(_promoted_bundle_all_files())
    bundle = tmp_path / "bundle"
    _write_bundle(bundle, files)
    donor_files = _notebook_bundle()
    commands = json.loads(donor_files["COMMANDS.json"].decode(encoding="utf-8"))["actual_argv"]
    arguments = list(commands[3:])
    # The public2h command template predates one promoted quick-runner
    # removal; keep the smoke focused on the bridge contract itself.
    arguments = [argument for argument in arguments if argument != "--disable-first-candidate-thinking-repair"]

    def set_after(flag: str, value: object) -> None:
        index = arguments.index(flag)
        arguments[index + 1] = str(value)

    set_after("--challenges", bundle / "challenges.json")
    set_after("--nvarc-submission", bundle / "empty_baseline.json")
    set_after("--output", tmp_path / "submission.json")
    set_after("--records-output", tmp_path / "records.json")
    set_after("--scratch-root", tmp_path / "scratch")
    set_after("--sandbox-network-mode", "proot")
    if "--proot-rlm-bridge" not in arguments:
        arguments.append("--proot-rlm-bridge")
    if "--proot-allow-bash" not in arguments:
        arguments.append("--proot-allow-bash")
    if "--sandbox-python-bin" in arguments:
        set_after("--sandbox-python-bin", sys.executable)
    else:
        arguments.extend(["--sandbox-python-bin", sys.executable])
    if "--global-stop-unix" in arguments:
        set_after("--global-stop-unix", time.time() + 3600)
    else:
        arguments.extend(["--global-stop-unix", str(time.time() + 3600)])

    parse_child = r'''
import importlib.util, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "scripts")]
argv = json.loads(sys.argv[2])
path = root / "scripts/run_nvarc_opencode_fallback.py"
sys.argv = [str(path)] + argv
spec = importlib.util.spec_from_file_location("packed_runner", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parsed = module.parse_args()
assert parsed.proot_rlm_bridge is True
assert parsed.sandbox_network_mode == "proot"
assert parsed.rlm_training_context and parsed.single_code_only
assert parsed.prompt_only_test_inputs and parsed.proot_allow_bash
print(json.dumps({"parsed": True, "proot_rlm_bridge": parsed.proot_rlm_bridge}))
'''
    result = subprocess.run(
        [sys.executable, "-c", parse_child, str(bundle), json.dumps(arguments)],
        cwd=bundle,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert '"proot_rlm_bridge": true' in result.stdout

    bad_arguments = list(arguments)
    bad_index = bad_arguments.index("--sandbox-network-mode") + 1
    bad_arguments[bad_index] = "isolated"
    policy_child = r'''
import importlib.util, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "scripts")]
argv = __import__("json").loads(sys.argv[2])
path = root / "scripts/run_nvarc_opencode_fallback.py"
sys.argv = [str(path)] + argv
spec = importlib.util.spec_from_file_location("packed_runner_policy", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module.main()
except SystemExit as exc:
    message = str(exc)
    assert "--proot-rlm-bridge requires" in message, message
    print("policy rejected")
else:
    raise AssertionError("incompatible PRoot bridge policy was accepted")
'''
    result = subprocess.run(
        [sys.executable, "-c", policy_child, str(bundle), json.dumps(bad_arguments)],
        cwd=bundle,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert "policy rejected" in result.stdout


def test_frozen_bounded_worker_keeps_task_budget_when_no_task_timeout_uses_none():
    files = _promoted_files()
    patched = patch_bundle(files)
    runner = patched[RUNNER].decode()
    namespace = {"argparse": argparse, "copy": copy, "math": math, "time": time}
    exec(_function(runner, "_bounded_worker_args"), namespace)
    args = argparse.Namespace(
        base_url="http://old-endpoint",
        stop_at_unix=time.time() + 3600.0,
        no_task_timeout=True,
        stage_timeout=None,
        no_write_rescue_timeout=90.0,
        task_budget_seconds=120.0,
    )
    worker = namespace["_bounded_worker_args"](args, "http://new-endpoint")
    assert worker.base_url == "http://new-endpoint"
    assert math.isclose(worker.stage_timeout, 90.0)
    assert math.isclose(worker.no_write_rescue_timeout, 30.0)
    assert worker.scheduler_remaining_seconds_at_dispatch > 120.0
    assert worker.task_budget_seconds == 120.0

    # A shared stop without a per-task budget must reserve rescue time too.
    args.task_budget_seconds = 0.0
    args.no_write_rescue_timeout = 180.0
    args.stop_at_unix = time.time() + 600.0
    worker = namespace["_bounded_worker_args"](args, "http://new-endpoint")
    assert math.isclose(
        worker.stage_timeout, 0.75 * worker.scheduler_remaining_seconds_at_dispatch
    )
    assert math.isclose(
        worker.no_write_rescue_timeout,
        0.25 * worker.scheduler_remaining_seconds_at_dispatch,
    )
    assert worker.stage_timeout + worker.no_write_rescue_timeout <= (
        worker.scheduler_remaining_seconds_at_dispatch + 1e-6
    )

    evaluator = patched[EVALUATOR].decode()
    execute = ast.parse(evaluator)
    execute_node = next(
        node for node in execute.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute_task_solver"
    )
    parameter_names = {arg.arg for arg in execute_node.args.args + execute_node.args.kwonlyargs}
    assert {"timeout_s", "deadline_unix"} <= parameter_names
    assert evaluator.count('deadline_unix=getattr(args, "stop_at_unix", None)') == 7
