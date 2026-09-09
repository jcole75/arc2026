#!/usr/bin/env python3
"""Exercise OpenCode native read/edit/bash with PRoot v5.3.0.

The Vast L4 container exposes a reproducible PRoot quirk: a directory bind can
open files by pathname, but ``stat`` and directory metadata return ENOENT. Bun's
native OpenCode read/edit tools use that metadata path. This model-free probe
uses a temporary fake OpenAI-compatible endpoint and, by default, copies the
fixture into the private PRoot rootfs. The optional exact-file-bind mode is
available for comparison. Neither mode consumes a GPU or uses ARC evaluation
labels.

The fake model asks OpenCode to read an existing solver, edit it, and run a
training-only verifier with bash. A receipt records the exact tool sequence,
before/after hashes, and verifier output. It is intentionally independent of
the production evaluator and must not be treated as a public ARC score.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import pwd
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
from typing import Any


EXPECTED_SOLVER = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
BEFORE_SOLVER = "def transform(grid):\n    return grid\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sse_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "individual-bind-probe",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "probe-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return ("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode()


def _tool_call(name: str, call_id: str, arguments: dict[str, Any]) -> bytes:
    return (
        _sse_chunk(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            }
        )
        + _sse_chunk({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )


def _final_text(text: str) -> bytes:
    return _sse_chunk({"role": "assistant", "content": text}) + _sse_chunk({}, "stop") + b"data: [DONE]\n\n"


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []


class _Handler(http.server.BaseHTTPRequestHandler):
    state: _State

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400, "invalid JSON")
            return
        with self.state.lock:
            self.state.requests.append(payload)
            number = len(self.state.requests)
        if number == 1:
            body = _tool_call("read", "probe-read", {"filePath": "solver.py"})
        elif number == 2:
            body = _tool_call(
                "edit",
                "probe-edit",
                {
                    "filePath": "solver.py",
                    "oldString": "return grid",
                    "newString": "return [row[::-1] for row in grid]",
                },
            )
        elif number == 3:
            body = _tool_call("bash", "probe-bash", {"command": "python3 tests.py"})
        else:
            body = _final_text("probe complete")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _server(state: _State) -> tuple[socketserver.ThreadingTCPServer, threading.Thread]:
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    class Handler(_Handler):
        pass

    Handler.state = state
    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _prepare_root(root: Path) -> None:
    for relative in ("usr", "etc", "dev", "proc", "tmp", "opt", "workspace"):
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o755)
    for link, target in (("bin", "usr/bin"), ("lib", "usr/lib"), ("lib64", "usr/lib64"), ("sbin", "usr/sbin")):
        (root / link).symlink_to(target)
    for name in ("null", "urandom", "random"):
        (root / "dev" / name).touch()
    for relative in (".home", ".config", ".cache", ".local/share", ".tmp"):
        directory = root / "workspace" / relative
        directory.mkdir(parents=True)
        directory.chmod(0o777)


def _command(
    *,
    root: Path,
    workspace: Path,
    opencode: Path,
    proot: Path,
    port: int,
    bind_workspace_files: bool,
    statx_shim: Path | None,
) -> list[str]:
    binds: list[tuple[Path, str]] = [
        (Path("/usr"), "/usr"),
        (Path("/dev/null"), "/dev/null"),
        (Path("/dev/urandom"), "/dev/urandom"),
        (Path("/dev/random"), "/dev/random"),
        (Path("/etc/hosts"), "/etc/hosts"),
        (Path("/etc/nsswitch.conf"), "/etc/nsswitch.conf"),
        (Path("/etc/resolv.conf"), "/etc/resolv.conf"),
        (Path("/etc/passwd"), "/etc/passwd"),
        (Path("/etc/group"), "/etc/group"),
        (Path("/etc/localtime"), "/etc/localtime"),
        (Path("/etc/ld.so.cache"), "/etc/ld.so.cache"),
        (Path("/proc"), "/proc"),
        (opencode, "/opt/opencode"),
    ]
    if bind_workspace_files:
        # This optional path exercises exact file binds. The default probe
        # copies the workspace into the private rootfs instead, which avoids
        # both the PRoot directory-bind metadata defect and Bun's native stat
        # path.
        for name in ("solver.py", "tests.py", "README.md", "arc_data.json", "opencode.json"):
            binds.append((workspace / name, f"/workspace/{name}"))
    if statx_shim is not None:
        binds.append((statx_shim, "/opt/libproot-statx-fallback.so"))
    command = ["/usr/bin/setpriv", "--reuid", "65534", "--regid", "65534", "--clear-groups", "--no-new-privs", str(proot), "-v", "-1", "-r", str(root)]
    for source, guest in binds:
        target = root / guest.lstrip("/")
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
        command.extend(["-b", f"{source}:{guest}"])
    command.extend(
        [
            "-w",
            "/workspace",
            "/usr/bin/env",
            "-i",
            "HOME=/workspace/.home",
            "XDG_CONFIG_HOME=/workspace/.config",
            "XDG_DATA_HOME=/workspace/.local/share",
            "XDG_CACHE_HOME=/workspace/.cache",
            "TMPDIR=/workspace/.tmp",
            "TMP=/workspace/.tmp",
            "TEMP=/workspace/.tmp",
            "PATH=/usr/bin:/bin:/opt",
            *( ["LD_PRELOAD=/opt/libproot-statx-fallback.so"] if statx_shim is not None else [] ),
            "LANG=C.UTF-8",
            "PYTHONNOUSERSITE=1",
            "PYTHONDONTWRITEBYTECODE=1",
            "NO_PROXY=127.0.0.1,localhost,::1",
            "HTTP_PROXY=",
            "HTTPS_PROXY=",
            "ALL_PROXY=",
            "/opt/opencode",
            "run",
            "--pure",
            "--dir",
            "/workspace",
            "--model",
            "probe/test",
            "--variant",
            "xhigh",
            "--auto",
            "--format",
            "json",
            "--title",
            "proot-individual-binds",
            "Use the native read tool to inspect solver.py, the native edit tool to reverse each row, and then use bash to run python3 tests.py.",
        ]
    )
    return command


def run_probe(*, opencode: Path, proot: Path, timeout_s: float, statx_shim: Path | None) -> dict[str, Any]:
    state = _State()
    server, _thread = _server(state)
    parent = Path(tempfile.mkdtemp(prefix="opencode-proot-individual-binds-"))
    workspace = parent / "workspace"
    root = parent / "root"
    workspace.mkdir()
    root.mkdir()
    # The real PRoot launcher checks this parent traversal before dropping to
    # nobody; tempfile.mkdtemp defaults to mode 0700.
    parent.chmod(0o755)
    workspace.chmod(0o755)
    root.chmod(0o755)
    _prepare_root(root)
    (workspace / "solver.py").write_text(BEFORE_SOLVER, encoding="utf-8")
    (workspace / "README.md").write_text("individual bind probe\n", encoding="utf-8")
    (workspace / "arc_data.json").write_text(json.dumps({"train": [{"input": [[1, 2]], "output": [[2, 1]]}]}), encoding="utf-8")
    (workspace / "tests.py").write_text(
        "import json\nfrom solver import transform\nassert transform([[1, 2]]) == [[2, 1]]\nprint('TRAINING_VERIFIER_OK')\n",
        encoding="utf-8",
    )
    port = int(server.server_address[1])
    (workspace / "opencode.json").write_text(
        json.dumps(
            {
                "model": "probe/test",
                "provider": {
                    "probe": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "offline individual bind probe",
                        "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
                        "models": {"test": {"name": "probe", "limit": {"context": 8192, "output": 2048}}},
                    }
                },
                "permission": {
                    "*": "allow",
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "write": "allow",
                    "external_directory": "deny",
                    "webfetch": "deny",
                    "websearch": "deny",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    nobody = pwd.getpwnam("nobody")
    for path in workspace.iterdir():
        if path.is_file():
            os.chown(path, nobody.pw_uid, nobody.pw_gid)
            shutil.copy2(path, root / "workspace" / path.name)
            os.chown(root / "workspace" / path.name, nobody.pw_uid, nobody.pw_gid)
    before_hash = sha256_file(workspace / "solver.py")
    command = _command(
        root=root,
        workspace=workspace,
        opencode=opencode,
        proot=proot,
        port=port,
        bind_workspace_files=False,
        statx_shim=statx_shim,
    )
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=workspace,
            env={"PATH": "/usr/bin:/bin", "PROOT_NO_SECCOMP": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        completed = subprocess.CompletedProcess(command, 124, exc.stdout or "", exc.stderr or "")
        timed_out = True
    elapsed = time.monotonic() - started
    server.shutdown()
    raw = completed.stdout
    events: list[dict[str, Any]] = []
    for line in raw.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    tool_events = [event for event in events if event.get("type") == "tool_use"]
    tool_sequence = [str(event.get("part", {}).get("tool")) for event in tool_events]
    bash_output = "\n".join(
        str(event.get("part", {}).get("state", {}).get("output", ""))
        for event in tool_events
        if event.get("part", {}).get("tool") == "bash"
    )
    root_solver = root / "workspace" / "solver.py"
    after = root_solver.read_text(encoding="utf-8")
    shutil.copy2(root_solver, workspace / "solver.py")
    tool_state = {
        str(event.get("part", {}).get("tool")): event.get("part", {}).get("state", {})
        for event in tool_events
    }
    read_state = tool_state.get("read", {})
    edit_state = tool_state.get("edit", {})
    bash_state = tool_state.get("bash", {})
    return {
        "schema": "opencode_proot_individual_binds_probe.v1",
        "created_unix": time.time(),
        "model_server": "local fake OpenAI-compatible SSE endpoint; no real model",
        "artifacts": {
            "opencode": {"path": str(opencode), "sha256": sha256_file(opencode)},
            "proot": {"path": str(proot), "sha256": sha256_file(proot)},
        },
        "probe": {
            "sandbox": "PRoot",
            "workspace_bind_policy": "private_rootfs_copy_no_workspace_bind",
            "statx_shim": str(statx_shim) if statx_shim is not None else None,
            "command": command,
            "returncode": completed.returncode,
            "timed_out": timed_out,
            "elapsed_seconds": elapsed,
            "fake_model_requests": len(state.requests),
            "tool_sequence": tool_sequence,
            "bash_output": bash_output,
            "stdout_tail": raw[-8000:],
            "stderr_tail": completed.stderr[-4000:],
            "solver_before_sha256": before_hash,
            "solver_after_sha256": sha256_file(workspace / "solver.py"),
            "solver_after": after,
            "validation": {
                "native_read_completed": (
                    tool_sequence[:1] == ["read"]
                    and read_state.get("status") == "completed"
                    and "return grid" in str(read_state.get("output", ""))
                ),
                "native_edit_completed": (
                    tool_sequence[:2] == ["read", "edit"]
                    and edit_state.get("status") == "completed"
                    and after == EXPECTED_SOLVER
                ),
                "bash_completed": (
                    tool_sequence[:3] == ["read", "edit", "bash"]
                    and bash_state.get("status") == "completed"
                    and bash_state.get("metadata", {}).get("exit") == 0
                    and "TRAINING_VERIFIER_OK" in bash_output
                ),
                "training_verifier_ok": (
                    bash_state.get("metadata", {}).get("exit") == 0
                    and "TRAINING_VERIFIER_OK" in bash_output
                ),
                "exact_required_sequence": tool_sequence[:3] == ["read", "edit", "bash"],
                "source_changed": before_hash != sha256_file(workspace / "solver.py"),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode", type=Path, required=True)
    parser.add_argument("--proot", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--statx-shim", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_probe(opencode=args.opencode, proot=args.proot, timeout_s=args.timeout, statx_shim=args.statx_shim)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt["probe"]["validation"], sort_keys=True))
    return 0 if all(receipt["probe"]["validation"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
