import json
from pathlib import Path
import subprocess

import pytest

from scripts import run_arc_shadow_screen_queue_20260909 as queue
from scripts import prepare_arc_shadow_screen_queue_20260909 as prepare


def _plan(tmp_path):
    return {
        "schema": queue.SCHEMA,
        "status": "prepared",
        "run_id": "fixture-shadow-screen",
        "output": str(tmp_path / "queue"),
        "hardware": "GH200",
        "concurrency": 15,
        "model": queue.MODEL_ID,
        "screen_config_count": 2,
        "panel_sha256": prepare.PANEL_SHA,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "solver_code_executed": False,
        "official_score_claimed": False,
        "predecessor": {
            "path": "/lambda/nfs/east-3/arc2026-drm/runs/prior",
            "summary_path": "/lambda/nfs/east-3/arc2026-drm/runs/prior/COMPLETED",
            "terminal_marker": "TERMINAL",
            "success_marker": "COMPLETED",
        },
        "remote": {
            "host": queue.EXPECTED_REMOTE_HOST,
            "ssh_key": queue.EXPECTED_REMOTE_KEY,
            "model_port": queue.EXPECTED_PORT,
            "tunnel_local_port": queue.EXPECTED_PORT,
            "checks_and_docker_remote": True,
        },
        "runner": {"path": str(Path(__file__).parents[1] / "scripts/run_arc_shadow_screen_20260909.py"),
                   "sha256": queue.sha256_file(Path(__file__).parents[1] / "scripts/run_arc_shadow_screen_20260909.py")},
        "source_plan": {"path": str(prepare.DEFAULT_SOURCE_PLAN),
                        "sha256": queue.sha256_file(prepare.DEFAULT_SOURCE_PLAN)},
        "screen_configs": [],
        "server": {
            "source_container": "qwen38-source",
            "container_name": "owned-shadow-screen",
            "model_id": queue.MODEL_ID,
            "model_port": queue.EXPECTED_PORT,
            "expected_server_argv": ["vllm", "serve", "--model", "/models/Qwen3.8-27B-NVFP4"],
            "expected_server_argv_sha256": queue.sha256_bytes(
                json.dumps(["vllm", "serve", "--model", "/models/Qwen3.8-27B-NVFP4"], sort_keys=True, separators=(",", ":")).encode()
            ),
        },
    }


def _owned_state(run_id="fixture-shadow-screen", stage="qwen38"):
    return {"Config": {"Labels": {
        "arc.shadow_screen.schema": queue.SCHEMA,
        "arc.shadow_screen.run_id": run_id,
        "arc.shadow_screen.stage": stage,
    }}}


def test_remote_target_is_explicit_and_no_local_docker_default(tmp_path):
    plan = _plan(tmp_path)
    command = queue._ssh_base(plan)
    assert command[0] == "ssh"
    assert queue.EXPECTED_REMOTE_HOST in command
    assert queue.EXPECTED_REMOTE_KEY in command
    assert "docker" not in command


def test_owned_cleanup_requires_labels_and_uses_exact_remote_commands():
    plan = _plan(Path("/media/jcole75/8T"))
    calls = []
    state = _owned_state()

    def inspect(_container):
        return state

    def remote_run(argv):
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    queue._cleanup_owned(plan, "owned-shadow-screen", inspect, remote_run)
    assert calls == [
        ["sudo", "docker", "stop", "--time", "30", "owned-shadow-screen"],
        ["sudo", "docker", "rm", "owned-shadow-screen"],
    ]


def test_owned_cleanup_refuses_unowned_container():
    plan = _plan(Path("/media/jcole75/8T"))
    calls = []
    with pytest.raises(queue.QueueError, match="unowned"):
        queue._cleanup_owned(
            plan,
            "someone-elses-container",
            lambda _: _owned_state(run_id="other-run"),
            lambda argv: calls.append(argv),
        )
    assert calls == []


def test_predecessor_gate_requires_remote_terminal_and_success():
    plan = _plan(Path("/media/jcole75/8T"))
    output = Path("/tmp/arc-shadow-screen-queue-test")
    output.mkdir(exist_ok=True)
    seen = {"/lambda/nfs/east-3/arc2026-drm/runs/prior/TERMINAL": True,
            "/lambda/nfs/east-3/arc2026-drm/runs/prior/COMPLETED": True,
            "/lambda/nfs/east-3/arc2026-drm/runs/prior/FAILED": False}
    queue._wait_predecessor(plan, output, remote_file=lambda path: seen[path], sleep=lambda _: None)
    status = json.loads((output / "QUEUE_STATUS.json").read_text())
    assert status["state"] == "predecessor_succeeded"
    assert status["checks_remote"] is True


def test_predecessor_failure_is_blocked_even_with_terminal():
    plan = _plan(Path("/media/jcole75/8T"))
    output = Path("/tmp/arc-shadow-screen-queue-test-failed")
    output.mkdir(exist_ok=True)
    seen = {"/lambda/nfs/east-3/arc2026-drm/runs/prior/TERMINAL": True,
            "/lambda/nfs/east-3/arc2026-drm/runs/prior/COMPLETED": False,
            "/lambda/nfs/east-3/arc2026-drm/runs/prior/FAILED": True}
    with pytest.raises(queue.QueueError, match="without a successful"):
        queue._wait_predecessor(plan, output, remote_file=lambda path: seen[path], sleep=lambda _: None)


def test_target_argv_hash_does_not_duplicate_vllm_prefix():
    source_stage = {
        "expected_server_argv": ["vllm", "serve", "--model", "/models/Qwen3.8-27B-NVFP4", "--port", "8006"]
    }
    argv = prepare._target_server_argv(source_stage, 18040)
    assert argv[:2] == ["vllm", "serve"]
    assert argv.count("vllm") == 1
    assert prepare.canonical_sha(argv) == prepare.canonical_sha(["vllm", "serve", "--model", "/models/Qwen3.8-27B-NVFP4", "--port", "18040"])


def test_create_command_forwards_only_safe_env_and_readonly_mounts(tmp_path):
    plan = _plan(tmp_path)
    identity = {
        "image_id": "sha256:" + "a" * 64,
        "mounts": [{"source": "/models/qwen", "destination": "/models", "read_only": True}],
        "forwarded_env": ["VLLM_USE_V1=1", "HF_HUB_OFFLINE=1"],
        "server_command_args": ["--model", "/models/Qwen3.8-27B-NVFP4", "--port", "18040"],
    }
    command = queue._create_command(plan, identity)
    assert "-v" in command and "/models/qwen:/models:ro" in command
    assert "VLLM_USE_V1=1" in command and "HF_HUB_OFFLINE=1" in command
    assert all("SHOULD_NOT_FORWARD" not in item for item in command)
    assert command[-4:] == ["--model", "/models/Qwen3.8-27B-NVFP4", "--port", "18040"]


def test_validate_requires_explicit_remote_inspector(monkeypatch, tmp_path):
    plan = _plan(Path("/media/jcole75/8T"))
    path = tmp_path / "PLAN.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(queue, "_config_entry_paths", lambda _: [{}, {}])
    with pytest.raises(queue.QueueError, match="explicit remote inspector"):
        queue.validate_plan(path, check_source=True)
