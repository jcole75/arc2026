from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modules import opencode_arc_runner as harness  # noqa: E402


def _unix_request(path: Path, payload: object) -> dict[str, object]:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(path))
    client.sendall(json.dumps(payload).encode() + b"\n")
    chunks: list[bytes] = []
    while chunk := client.recv(1024 * 1024):
        chunks.append(chunk)
    client.close()
    return json.loads(b"".join(chunks))


def test_seed_atomic_commit_tool_denies_generic_mutation(tmp_path: Path) -> None:
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    harness.seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:8000",
        model_id="test-model",
        include_test_inputs=False,
    )

    tool_path = harness.seed_atomic_commit_tool(tmp_path)

    assert tool_path == tmp_path / ".opencode/tools/commit_solver.ts"
    source = tool_path.read_text()
    assert "createConnection({ path: SOCKET_PATH })" in source
    assert 'rename(pending, "/workspace/solver.py")' in source
    config = json.loads((tmp_path / "opencode.json").read_text())
    permissions = config["permission"]
    for name in ("bash", "write", "edit", "patch", "apply_patch"):
        assert permissions[name] == "deny"
    assert permissions["commit_solver"] == "allow"
    assert "test_inputs" not in json.loads((tmp_path / "arc_data.json").read_text())
    xdg_runtime = tmp_path / ".config/opencode"
    assert (xdg_runtime / "node_modules").is_symlink()
    assert (xdg_runtime / "package.json").is_file()
    assert (xdg_runtime / "package-lock.json").is_file()


def test_atomic_commit_relay_hash_binds_source() -> None:
    received: list[bytes] = []

    def handler(source: bytes) -> dict[str, object]:
        received.append(source)
        return {
            "status": "IMPROVED",
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "training_only": True,
        }

    with harness.LocalModelRelay(
        "http://127.0.0.1:9",
        atomic_commit_handler=handler,
    ) as relay:
        assert relay.commit_socket_path is not None
        response = _unix_request(
            relay.commit_socket_path,
            {"source": "def transform(grid):\n    return grid\n"},
        )

    assert received == [b"def transform(grid):\n    return grid\n"]
    assert response["status"] == "IMPROVED"
    assert response["training_only"] is True
    assert response["source_sha256"] == hashlib.sha256(received[0]).hexdigest()


def test_atomic_commit_relay_rejects_missing_source() -> None:
    with harness.LocalModelRelay(
        "http://127.0.0.1:9",
        atomic_commit_handler=lambda source: {"source": source.decode()},
    ) as relay:
        assert relay.commit_socket_path is not None
        response = _unix_request(relay.commit_socket_path, {"not_source": "x"})

    assert response["status"] == "VERIFIER_ERROR"
    assert "non-empty source" in str(response["error"])


def test_atomic_commit_requires_isolated_sandbox(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="atomic commit requires the isolated model relay"):
        harness.run_opencode_agent(
            tmp_path,
            base_url="http://127.0.0.1:8000",
            model="llama.cpp/test",
            timeout_s=1,
            opencode_bin="/nonexistent",
            sandbox=False,
            bwrap_bin="/usr/bin/bwrap",
            prompt="test",
            atomic_commit_handler=lambda source: {"source": source.decode()},
        )
