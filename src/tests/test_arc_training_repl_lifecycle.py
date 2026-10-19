"""CPU checks for the persistent training REPL stage handoff."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
REPL = ROOT / "scripts" / "arc_training_repl.py"


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "arc_data.json").write_text(
        json.dumps({"train": [{"input": [[1]], "output": [[1]]}]}),
        encoding="utf-8",
    )
    (workspace / "arc_training_repl.py").write_bytes(REPL.read_bytes())
    (workspace / "arc_rlm_support.py").write_bytes(
        (ROOT / "scripts" / "arc_rlm_support.py").read_bytes()
    )
    (workspace / "rlm_config.json").write_text(
        json.dumps(
            {
                "base_url": "http://127.0.0.1:1",
                "model_id": "fake",
                "deadline_unix": None,
                "helper_wall_seconds": None,
            }
        ),
        encoding="utf-8",
    )
    return workspace


def _cell(workspace: Path, code: str) -> dict:
    result = subprocess.run(
        [sys.executable, "arc_training_repl.py"],
        cwd=workspace,
        input=code,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


def _server_pid(workspace: Path) -> int:
    return int((workspace / ".training-repl.pid").read_text().strip())


def test_server_survives_stage_process_group_cleanup(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    # Start the first cell *inside* the stage process group.  The old client
    # inherited that group, so stage cleanup killed the REPL and discarded the
    # namespace; the detached client must preserve it across the same cleanup.
    stage = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os, signal, subprocess, sys; "
            "subprocess.run([sys.executable, 'arc_training_repl.py'], "
            "input=\"marker = 'kept-across-stage'\\nprint(marker)\", "
            "text=True, check=True); "
            "os.killpg(os.getpgrp(), signal.SIGTERM)",
        ],
        cwd=workspace,
        start_new_session=True,
    )
    stage.wait(timeout=5)
    assert stage.returncode < 0
    server_pid = _server_pid(workspace)
    assert Path(f"/proc/{server_pid}").exists()

    second = _cell(workspace, "print(marker)")
    assert second["stdout"].strip() == "kept-across-stage"
    os.kill(server_pid, signal.SIGTERM)


def test_empty_stale_socket_is_restarted(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    first = _cell(workspace, "print('before-restart')")
    assert first["stdout"].strip() == "before-restart"
    server_pid = _server_pid(workspace)
    os.kill(server_pid, signal.SIGTERM)
    # The pathname can survive briefly after the stage owner dies.  The
    # health handshake must distinguish that stale endpoint from a live one.
    second = _cell(workspace, "print('after-restart')")
    assert second["stdout"].strip() == "after-restart"
    assert second["namespace_restored"] is False
    assert "fresh namespace" in second["namespace_warning"]
    replacement_pid = _server_pid(workspace)
    assert replacement_pid != server_pid
    os.kill(replacement_pid, signal.SIGTERM)


def test_response_loss_replays_receipt_without_duplicate_side_effect(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    spec = importlib.util.spec_from_file_location("arc_training_repl_under_test", REPL)
    assert spec and spec.loader
    repl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repl)
    original_request = repl._request
    dropped = {"value": False}

    def lose_first_receipt(path, payload, timeout):
        result = original_request(path, payload, timeout)
        if payload.get("request_id") and not dropped["value"]:
            dropped["value"] = True
            raise ConnectionError("simulated response loss after server execution")
        return result

    repl._request = lose_first_receipt
    old_cwd = Path.cwd()
    os.chdir(workspace)
    try:
        result = repl.client(
            workspace,
            "p = 'side-effect-count.txt'\n"
            "with open(p, 'a+') as f:\n"
            "    f.seek(0)\n"
            "    count = int(f.read() or 0)\n"
            "    f.seek(0); f.truncate(); f.write(str(count + 1))\n"
            "print(count + 1)",
        )
    finally:
        os.chdir(old_cwd)
    assert result["error"] is None
    assert result["stdout"].strip() == "1"
    assert result["replayed_from_journal"] is False
    assert result["namespace_restored"] is True
    # The first request was executed, its response was deliberately dropped,
    # the server restarted, and the same request ID returned the journaled
    # result.  A duplicate execution would leave this at 2.
    assert (workspace / "side-effect-count.txt").read_text() == "1"
    os.kill(_server_pid(workspace), signal.SIGTERM)


def _module():
    spec = importlib.util.spec_from_file_location("arc_training_repl_cleanup_test", REPL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cleanup_keeps_a_replacement_socket(tmp_path, monkeypatch):
    repl = _module()
    path = tmp_path / repl.SOCKET_NAME
    with socket.socket(socket.AF_UNIX) as original, socket.socket(socket.AF_UNIX) as replacement:
        original.bind(str(path))

        def replace_socket(_workspace):
            path.unlink()
            replacement.bind(str(path))

        monkeypatch.setattr(repl, "_terminate_server", replace_socket)
        repl.cleanup_server(tmp_path)
        assert path.is_socket()


def test_cleanup_does_not_interrupt_a_client_holding_the_lock(tmp_path, monkeypatch):
    repl = _module()
    calls = []
    monkeypatch.setattr(repl, "_terminate_server", lambda workspace: calls.append(workspace))
    with (tmp_path / repl.LOCK_NAME).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        repl.cleanup_server(tmp_path)
    assert calls == []


def test_response_loss_after_server_restart_replays_without_duplicate(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    spec = importlib.util.spec_from_file_location("arc_training_repl_restart", REPL)
    assert spec and spec.loader
    repl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repl)
    original_request = repl._request
    original_health = repl._server_health
    state = {"dropped": False, "force_restart": False, "health_hidden": False}

    def lose_and_force_restart(path, payload, timeout):
        result = original_request(path, payload, timeout)
        if payload.get("request_id") and not state["dropped"]:
            state["dropped"] = True
            state["force_restart"] = True
            raise ConnectionError("simulated response loss after server execution")
        return result

    def hide_live_server(path, timeout=1.0):
        if state["force_restart"] and not state["health_hidden"]:
            state["health_hidden"] = True
            raise ConnectionError("simulated stage teardown")
        return original_health(path, timeout)

    repl._request = lose_and_force_restart
    repl._server_health = hide_live_server
    old_cwd = Path.cwd()
    os.chdir(workspace)
    try:
        result = repl.client(
            workspace,
            "p = 'restart-side-effect-count.txt'\n"
            "with open(p, 'a+') as f:\n"
            "    f.seek(0)\n"
            "    count = int(f.read() or 0)\n"
            "    f.seek(0); f.truncate(); f.write(str(count + 1))\n"
            "print(count + 1)",
        )
    finally:
        os.chdir(old_cwd)
    assert result["error"] is None
    assert result["stdout"].strip() == "1"
    assert result["replayed_from_journal"] is True
    assert result["namespace_restored"] is False
    assert (workspace / "restart-side-effect-count.txt").read_text() == "1"
    os.kill(_server_pid(workspace), signal.SIGTERM)
