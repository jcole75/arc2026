"""CPU regression tests for the frozen v12 REPL deadline repair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import time

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from arcsmith_repl_deadline_20260926 import (
    FROZEN_V12_REPL_SHA256,
    PATCHED_V12_REPL_SHA256,
    patch_repl_idle_timeout,
)


ROOT = Path(__file__).resolve().parents[1]
V12_ARCHIVE = (
    ROOT
    / "work/arcsmith_score625_audit_20260925/execution_v12_output"
    / "nvarc_opencode_l4_readable_20260922/submission_artifacts.tar.gz"
)
V12_MEMBER = "./bundle/scripts/arc_training_repl.py"


@pytest.fixture(scope="module")
def frozen_v12_source() -> str:
    assert V12_ARCHIVE.is_file(), f"missing audited v12 archive: {V12_ARCHIVE}"
    with tarfile.open(V12_ARCHIVE) as archive:
        member = archive.getmember(V12_MEMBER)
        source = archive.extractfile(member).read().decode("utf-8")
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == FROZEN_V12_REPL_SHA256
    return source


def _scaled_source(frozen_source: str, *, repaired: bool = True) -> str:
    repaired_source = patch_repl_idle_timeout(frozen_source) if repaired else frozen_source
    # Scale only the historical fallback so the real socket server can run
    # the idle/deadline race in a bounded CPU test. The finite branch still
    # uses the actual remaining task deadline produced by the callback.
    scaled = repaired_source.replace("SERVER_IDLE_SECONDS = 1200", "SERVER_IDLE_SECONDS = 0.20", 1)
    assert scaled != repaired
    compile(scaled, "arc_training_repl.py", "exec")
    return scaled


def _start_server(tmp_path: Path, source: str, *, deadline: float | None):
    (tmp_path / "arc_training_repl.py").write_text(source, encoding="utf-8")
    (tmp_path / "arc_data.json").write_text(
        json.dumps({"train": [{"input": [[1]], "output": [[1]]}]}),
        encoding="utf-8",
    )
    # The frozen namespace imports this helper whenever rlm_config.json is
    # present. The stub keeps the test training-only and CPU-only.
    (tmp_path / "arc_rlm_support.py").write_text(
        "def make_helper(workspace):\n    return lambda *args, **kwargs: None\n",
        encoding="utf-8",
    )
    config = {"deadline_unix": deadline}
    (tmp_path / "rlm_config.json").write_text(json.dumps(config), encoding="utf-8")
    log = (tmp_path / "server.log").open("w", encoding="utf-8")
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, str(tmp_path / "arc_training_repl.py"), "--server"],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    socket_path = tmp_path / ".training-repl.sock"
    for _ in range(200):
        if socket_path.exists():
            log.close()
            return process, socket_path, started
        if process.poll() is not None:
            log.close()
            detail = (tmp_path / "server.log").read_text(encoding="utf-8")
            raise AssertionError(f"REPL server exited during startup: {detail}")
        time.sleep(0.01)
    process.terminate()
    process.wait(timeout=1)
    log.close()
    raise AssertionError("REPL server did not create its socket")


def _request(socket_path: Path, code: str, timeout: float = 1.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(socket_path))
        connection.sendall(json.dumps({"code": code}).encode() + b"\n")
        chunks = []
        while True:
            chunk = connection.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return json.loads(b"".join(chunks))


def _cleanup(process: subprocess.Popen, tmp_path: Path) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)


def test_patch_accepts_only_frozen_v12_and_keeps_unlimited_fallback(frozen_v12_source):
    repaired = patch_repl_idle_timeout(frozen_v12_source)
    assert hashlib.sha256(repaired.encode("utf-8")).hexdigest() == PATCHED_V12_REPL_SHA256
    assert "server_idle_timeout = max(0.1, task_deadline - time.time())" in repaired
    assert "server.settimeout(max(0.1, remaining))" in repaired
    assert "server_idle_timeout = SERVER_IDLE_SECONDS" in repaired
    assert patch_repl_idle_timeout(repaired) == repaired
    with pytest.raises(ValueError, match="frozen v12 REPL hash mismatch"):
        patch_repl_idle_timeout(repaired.replace("SERVER_IDLE_SECONDS", "OTHER_IDLE", 1))


def test_frozen_v12_finite_deadline_retires_at_scaled_idle_before_fix(
    frozen_v12_source, tmp_path
):
    # This is the concrete v12 regression: its finite branch also used the
    # 0.20-second fallback, so a model gap past that threshold killed the
    # namespace even though the effective task deadline was still live.
    source = _scaled_source(frozen_v12_source, repaired=False)
    effective_deadline = time.time() + 1.0
    config_deadline = effective_deadline - 10.0
    process, socket_path, _ = _start_server(
        tmp_path, source, deadline=config_deadline
    )
    try:
        first = _request(socket_path, "marker = 17; marker")
        assert first["stdout"].strip() == "17"
        time.sleep(0.35)  # > scaled v12 fallback, < finite deadline
        with pytest.raises((OSError, ConnectionError, TimeoutError, json.JSONDecodeError)):
            _request(socket_path, "marker += 5; marker", timeout=0.5)
        assert process.wait(timeout=1.0) == 0
    finally:
        _cleanup(process, tmp_path)


def test_finite_deadline_keeps_marker_past_scaled_idle_and_exits_at_deadline(
    frozen_v12_source, tmp_path
):
    source = _scaled_source(frozen_v12_source)
    # serve() intentionally adds its historical ten-second shutdown margin;
    # choose the config value so the effective finite deadline is ~1 second.
    effective_deadline = time.time() + 1.0
    config_deadline = effective_deadline - 10.0
    process, socket_path, started = _start_server(
        tmp_path, source, deadline=config_deadline
    )
    try:
        first = _request(socket_path, "marker = 17; marker")
        assert first["stdout"].strip() == "17"
        time.sleep(0.35)  # > scaled 0.20s fallback, < finite deadline
        second = _request(socket_path, "marker += 5; marker")
        assert second["stdout"].strip() == "22"
        assert process.wait(timeout=1.5) == 0
        # The process survived the shorter idle threshold and retired on the
        # finite deadline, rather than immediately after the first cell.
        assert time.monotonic() - started >= 0.75
    finally:
        _cleanup(process, tmp_path)


def test_unlimited_task_retains_scaled_idle_fallback(frozen_v12_source, tmp_path):
    source = _scaled_source(frozen_v12_source)
    process, socket_path, _ = _start_server(tmp_path, source, deadline=None)
    try:
        first = _request(socket_path, "marker = 17; marker")
        assert first["stdout"].strip() == "17"
        time.sleep(0.35)  # The unlimited task still uses SERVER_IDLE_SECONDS.
        with pytest.raises((OSError, ConnectionError, TimeoutError, json.JSONDecodeError)):
            _request(socket_path, "marker += 5; marker", timeout=0.5)
        assert process.wait(timeout=1.0) == 0
    finally:
        _cleanup(process, tmp_path)
