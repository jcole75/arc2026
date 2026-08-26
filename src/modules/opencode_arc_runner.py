"""Small standalone OpenCode ARC workspace and sandbox runner.

This module intentionally excludes evaluation labels and the older native-tool
agent implementation.  It contains only what the NVARC fallback needs inside
an offline Kaggle notebook.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import pwd
import select
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[2]

_ACTIVE_OPENCODE_PROCESS_GROUPS: set[int] = set()
_ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK = threading.Lock()
_OPENCODE_SHUTDOWN = threading.Event()


def terminate_active_opencode_process_groups(
    sig: signal.Signals = signal.SIGTERM,
) -> list[int]:
    """Stop every detached OpenCode stage owned by this evaluator process."""
    _OPENCODE_SHUTDOWN.set()
    with _ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
        process_groups = sorted(_ACTIVE_OPENCODE_PROCESS_GROUPS)
    for process_group in process_groups:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process_group, sig)
    return process_groups


SOLVER_STUB = '''"""Implement the ARC transform for this task."""


def transform(grid):
    """Return the output grid for a single input grid (list of list of ints)."""
    raise NotImplementedError("implement transform(grid)")
'''

TESTS_TEMPLATE = r'''"""Verify solver.transform only on supplied training pairs.

This checker is deliberately standard-library-only.  The agent sandbox does not
need access to the notebook's Python environment or third-party packages.
"""
import json
from pathlib import Path

from solver import transform


def normalize_grid(value):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"grid must be a list/tuple, got {type(value).__name__}")
    return [list(row) for row in value]


data = json.loads(Path("arc_data.json").read_text())
failures = []
for pair_index, pair in enumerate(data["train"]):
    original = [list(row) for row in pair["input"]]
    supplied = [list(row) for row in original]
    try:
        actual = normalize_grid(transform(supplied))
    except Exception as exc:
        failures.append(f"training pair {pair_index}: ERROR {exc}")
        continue
    if supplied != original:
        failures.append(f"training pair {pair_index}: transform mutated its input")
    if actual != pair["output"]:
        failures.append(f"training pair {pair_index}: MISMATCH")

if failures:
    print("FAILED on training pairs:")
    print("\n".join(failures))
    raise SystemExit("training verification failed")
print(f"ALL {len(data['train'])} training pairs: PASSED")
print("TRAINING_ONLY_VERIFICATION=true")
print("No test input was executed.")
'''


def grid_shape(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid:
        return None
    if not isinstance(grid[0], list) or not grid[0]:
        return [len(grid), 0]
    return [len(grid), len(grid[0])]


def format_grid_compact(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def build_user_prompt(task: dict[str, Any], test_index: int) -> str:
    parts = ["Training examples (compact digit format):"]
    for index, pair in enumerate(task.get("train", []), start=1):
        input_grid = pair["input"]
        output_grid = pair["output"]
        parts.extend(
            [
                f"\nExample {index} input (shape {len(input_grid)}x{len(input_grid[0])}):",
                format_grid_compact(input_grid),
                f"Example {index} output (shape {len(output_grid)}x{len(output_grid[0])}):",
                format_grid_compact(output_grid),
            ]
        )
    test_input = task["test"][test_index]["input"]
    parts.extend(
        [
            f"\nTest input (shape {len(test_input)}x{len(test_input[0])}):",
            format_grid_compact(test_input),
            "\nTest output:",
        ]
    )
    return "\n".join(parts)


def build_task_user_prompt(task: dict[str, Any]) -> str:
    """Describe one ARC task with every test input kept in the same context."""
    parts = ["Training examples (compact digit format):"]
    for index, pair in enumerate(task.get("train", []), start=1):
        input_grid = pair["input"]
        output_grid = pair["output"]
        parts.extend(
            [
                f"\nExample {index} input (shape {len(input_grid)}x{len(input_grid[0])}):",
                format_grid_compact(input_grid),
                f"Example {index} output (shape {len(output_grid)}x{len(output_grid[0])}):",
                format_grid_compact(output_grid),
            ]
        )
    for test_index, test_pair in enumerate(task.get("test", [])):
        test_input = test_pair["input"]
        parts.extend(
            [
                f"\nTest input {test_index} (shape {len(test_input)}x{len(test_input[0])}):",
                format_grid_compact(test_input),
                f"Test output {test_index}:",
            ]
        )
    return "\n".join(parts)


def seed_code_workspace(
    task: dict[str, Any],
    test_index: int,
    scratch_dir: Path,
    *,
    base_url: str,
    model_id: str,
) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "train": [
            {"input": pair.get("input"), "output": pair.get("output")}
            for pair in task.get("train", [])
        ],
        "test_input": task["test"][test_index].get("input"),
    }
    (scratch_dir / "arc_data.json").write_text(json.dumps(data), encoding="utf-8")
    (scratch_dir / "README.md").write_text(
        "# ARC workspace\n\n"
        "Reason from the examples and implement `transform(grid)` in `solver.py`.\n\n"
        + build_user_prompt(task, test_index)
        + "\n",
        encoding="utf-8",
    )
    (scratch_dir / "solver.py").write_text(SOLVER_STUB, encoding="utf-8")
    (scratch_dir / "tests.py").write_text(
        TESTS_TEMPLATE.replace("__ARC_ROOT__", str(ROOT)), encoding="utf-8"
    )
    (scratch_dir / "opencode.json").write_text(
        json.dumps(
            {
                "model": f"llama.cpp/{model_id}",
                "provider": {
                    "llama.cpp": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "local OpenAI-compatible ARC model",
                        "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                        "models": {
                            model_id: {
                                "name": "Qwen3.8-27B ARC fallback",
                                "limit": {"context": 65536, "output": 32768},
                            }
                        },
                    }
                },
                "permission": {
                    "*": "allow",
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


def seed_task_code_workspace(
    task: dict[str, Any],
    scratch_dir: Path,
    *,
    base_url: str,
    model_id: str,
) -> None:
    """Seed one workspace for a task, never one workspace per test query."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "train": [
            {"input": pair.get("input"), "output": pair.get("output")}
            for pair in task.get("train", [])
        ],
        "test_inputs": [pair.get("input") for pair in task.get("test", [])],
    }
    (scratch_dir / "arc_data.json").write_text(json.dumps(data), encoding="utf-8")
    (scratch_dir / "README.md").write_text(
        "# ARC task workspace\n\n"
        "Infer one shared transformation and implement `transform(grid)` in `solver.py`. "
        "The same function must be applied independently to every test input.\n\n"
        + build_task_user_prompt(task)
        + "\n",
        encoding="utf-8",
    )
    (scratch_dir / "solver.py").write_text(SOLVER_STUB, encoding="utf-8")
    (scratch_dir / "tests.py").write_text(
        TESTS_TEMPLATE.replace("__ARC_ROOT__", str(ROOT)), encoding="utf-8"
    )
    (scratch_dir / "opencode.json").write_text(
        json.dumps(
            {
                "model": f"llama.cpp/{model_id}",
                "provider": {
                    "llama.cpp": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "local OpenAI-compatible ARC model",
                        "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                        "models": {
                            model_id: {
                                "name": "Qwen3.8-27B ARC fallback",
                                "limit": {"context": 65536, "output": 32768},
                            }
                        },
                    }
                },
                "permission": {
                    "*": "allow",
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


def load_solver_source(scratch_dir: Path) -> str | None:
    path = scratch_dir / "solver.py"
    if not path.is_file():
        return None
    source = path.read_text(encoding="utf-8")
    return source if "def transform" in source else None


def solver_source_is_stub(source: str | None) -> bool:
    return source is None or "NotImplementedError" in source


def extract_opencode_text(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        for key in ("type", "part", "message", "text", "delta"):
            value = event.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value)
            elif isinstance(value, dict):
                text = value.get("text") or value.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
    return "\n".join(parts)


def extract_opencode_tool_trace(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        part = event.get("part") if isinstance(event.get("part"), dict) else event
        if not isinstance(part, dict) or part.get("type") != "tool":
            continue
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        trace.append(
            {
                "name": part.get("tool") or part.get("name") or "unknown",
                "arguments": state.get("input") or {},
                "output": state.get("output") or "",
                "status": state.get("status"),
                "call_id": part.get("callID") or part.get("call_id"),
            }
        )
    return trace


def extract_opencode_usage(events: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate per-turn token accounting emitted by OpenCode step_finish events."""
    totals = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    steps = 0
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "step_finish":
            continue
        part = event.get("part") or {}
        tokens = part.get("tokens") or {} if isinstance(part, dict) else {}
        if not isinstance(tokens, dict):
            continue
        totals["input_tokens"] += int(tokens.get("input") or 0)
        totals["output_tokens"] += int(tokens.get("output") or 0)
        totals["reasoning_tokens"] += int(tokens.get("reasoning") or 0)
        steps += 1
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    totals["steps"] = steps
    return totals


SANDBOX_PROXY_SCRIPT = r'''#!/usr/bin/env python3
import argparse
import select
import socket
import subprocess
import threading


def relay(left, right):
    sockets = (left, right)
    try:
        while True:
            readable, _, _ = select.select(sockets, [], [], 30.0)
            for source in readable:
                data = source.recv(1024 * 1024)
                if not data:
                    return
                (right if source is left else left).sendall(data)
    finally:
        left.close()
        right.close()


def serve(listener, unix_path):
    while True:
        client, _ = listener.accept()
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        upstream.connect(unix_path)
        threading.Thread(target=relay, args=(client, upstream), daemon=True).start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unix-path", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", args.port))
    listener.listen(128)
    threading.Thread(target=serve, args=(listener, args.unix_path), daemon=True).start()
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''

LANDLOCK_LAUNCHER_SCRIPT = r'''#!/usr/bin/env python3
"""Apply unprivileged Landlock filesystem/network rules, then exec a command."""
import argparse
import ctypes
import errno
import os
from pathlib import Path
import sys

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
LANDLOCK_RULE_NET_PORT = 2
PR_SET_NO_NEW_PRIVS = 38

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13
FS_TRUNCATE = 1 << 14
FS_IOCTL_DEV = 1 << 15
NET_BIND_TCP = 1 << 0
NET_CONNECT_TCP = 1 << 1


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class NetPortAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


def syscall(libc, number, *args):
    value = libc.syscall(number, *args)
    if value < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="append", default=[])
    parser.add_argument("--read", action="append", default=[])
    parser.add_argument("--allow-connect-port", action="append", type=int, default=[])
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("missing command")
    if os.uname().machine not in {"x86_64", "amd64"}:
        raise SystemExit("Landlock launcher currently supports x86_64 only")

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = syscall(libc, SYS_LANDLOCK_CREATE_RULESET, 0, 0, LANDLOCK_CREATE_RULESET_VERSION)
    if abi < 1:
        raise SystemExit("Landlock is unavailable")
    handled_fs = (1 << 13) - 1
    if abi >= 2:
        handled_fs |= FS_REFER
    if abi >= 3:
        handled_fs |= FS_TRUNCATE
    if abi >= 5:
        handled_fs |= FS_IOCTL_DEV
    handled_net = NET_BIND_TCP | NET_CONNECT_TCP if abi >= 4 else 0
    attr = RulesetAttr(handled_fs, handled_net)
    size = ctypes.sizeof(RulesetAttr) if abi >= 4 else ctypes.sizeof(ctypes.c_uint64)
    ruleset_fd = syscall(libc, SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), size, 0)

    read_dir = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
    read_file = FS_EXECUTE | FS_READ_FILE
    write_dir = handled_fs
    write_file = FS_EXECUTE | FS_READ_FILE | FS_WRITE_FILE
    if abi >= 3:
        write_file |= FS_TRUNCATE
    if abi >= 5:
        write_file |= FS_IOCTL_DEV

    def add_path(raw_path, writable):
        path = Path(raw_path).resolve()
        if not path.exists():
            return
        flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_CLOEXEC
        parent_fd = os.open(path, flags)
        try:
            allowed = (write_dir if path.is_dir() else write_file) if writable else (
                read_dir if path.is_dir() else read_file
            )
            rule = PathBeneathAttr(allowed, parent_fd)
            syscall(libc, SYS_LANDLOCK_ADD_RULE, ruleset_fd, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0)
        finally:
            os.close(parent_fd)

    for path in args.read:
        add_path(path, False)
    for path in args.write:
        add_path(path, True)
    if abi >= 4:
        for port in args.allow_connect_port:
            rule = NetPortAttr(NET_CONNECT_TCP, int(port))
            syscall(libc, SYS_LANDLOCK_ADD_RULE, ruleset_fd, LANDLOCK_RULE_NET_PORT, ctypes.byref(rule), 0)

    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    syscall(libc, SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0)
    os.close(ruleset_fd)
    env = os.environ.copy()
    for item in args.env:
        key, value = item.split("=", 1)
        env[key] = value
    os.chdir(args.write[0])
    os.execve(command[0], command, env)


if __name__ == "__main__":
    main()
'''


def landlock_abi_version() -> int:
    """Return the host Landlock ABI version, or zero when unavailable."""
    if os.uname().machine not in {"x86_64", "amd64"}:
        return 0
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    value = libc.syscall(444, 0, 0, 1)
    return int(value) if value >= 0 else 0


def build_landlock_sandbox_command(
    *,
    scratch_dir: Path,
    command: list[str],
    allow_connect_ports: tuple[int, ...] = (),
    extra_read_only: tuple[Path, ...] = (),
    env: dict[str, str] | None = None,
) -> list[str]:
    """Build a no-namespace sandbox that hides all non-whitelisted host paths."""
    if landlock_abi_version() < 1:
        raise RuntimeError("Landlock filesystem isolation is unavailable")
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    launcher = sandbox_dir / "landlock_launcher.py"
    launcher.write_text(LANDLOCK_LAUNCHER_SCRIPT, encoding="utf-8")
    result = [
        "/usr/bin/python3", str(launcher),
        "--write", str(scratch_dir.resolve()),
        "--write", "/dev/null",
        "--read", "/usr",
        "--read", "/etc",
        "--read", "/proc/self",
        "--read", "/dev/urandom",
        "--read", "/dev/random",
    ]
    for path in extra_read_only:
        result.extend(["--read", str(path.resolve())])
    for port in allow_connect_ports:
        result.extend(["--allow-connect-port", str(int(port))])
    for key, value in (env or {}).items():
        result.extend(["--env", f"{key}={value}"])
    result.extend(["--", *command])
    return result


class LocalModelRelay:
    """Relay a sandbox-visible Unix socket to a host loopback endpoint."""

    def __init__(self, base_url: str):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"sandbox requires a loopback HTTP endpoint, got {base_url!r}")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.directory: Path | None = None
        self.socket_path: Path | None = None
        self.listener: socket.socket | None = None
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []

    @staticmethod
    def _relay(left: socket.socket, right: socket.socket) -> None:
        sockets = (left, right)
        try:
            while True:
                readable, _, _ = select.select(sockets, [], [], 30.0)
                if not readable:
                    continue
                for source in readable:
                    data = source.recv(1024 * 1024)
                    if not data:
                        return
                    (right if source is left else left).sendall(data)
        finally:
            for sock in sockets:
                with contextlib.suppress(OSError):
                    sock.close()

    def _accept(self) -> None:
        assert self.listener is not None
        while not self.stop.is_set():
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            try:
                upstream = socket.create_connection((self.host, self.port), timeout=30.0)
            except OSError:
                client.close()
                continue
            thread = threading.Thread(target=self._relay, args=(client, upstream), daemon=True)
            thread.start()
            self.threads.append(thread)

    def __enter__(self) -> LocalModelRelay:
        self.directory = Path(tempfile.mkdtemp(prefix="arc-model-relay-", dir="/tmp"))
        self.socket_path = self.directory / "model.sock"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self.listener.listen(128)
        thread = threading.Thread(target=self._accept, daemon=True)
        thread.start()
        self.threads.append(thread)
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop.set()
        if self.listener is not None:
            with contextlib.suppress(OSError):
                self.listener.close()
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


def build_opencode_sandbox_command(
    *,
    scratch_dir: Path,
    relay_dir: Path | None,
    model: str,
    port: int,
    opencode_bin: str,
    bwrap_bin: str,
    prompt: str,
    variant: str = "xhigh",
    session_id: str | None = None,
    network_mode: str = "isolated",
) -> list[str]:
    if network_mode not in {"isolated", "host"}:
        raise ValueError(f"unsupported sandbox network mode: {network_mode!r}")
    if not Path(bwrap_bin).is_file() and shutil.which(bwrap_bin) is None:
        raise FileNotFoundError(f"bubblewrap not found: {bwrap_bin}")
    if not Path(opencode_bin).is_file():
        raise FileNotFoundError(f"OpenCode binary not found: {opencode_bin}")
    variant = str(variant).strip()
    if not variant:
        raise ValueError("OpenCode variant must be non-empty")
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    for relative in (".home", ".cache", ".local/share", ".config/opencode"):
        (scratch_dir / relative).mkdir(parents=True, exist_ok=True)
    if network_mode == "isolated":
        if relay_dir is None:
            raise ValueError("isolated sandbox mode requires a relay directory")
        proxy_path = sandbox_dir / "loopback_proxy.py"
        proxy_path.write_text(SANDBOX_PROXY_SCRIPT, encoding="utf-8")
    command = [
        "/opt/opencode", "run", "--pure", "--dir", "/workspace", "--model", model,
        "--variant", variant, "--auto", "--format", "json", "--title",
        f"arc-{scratch_dir.name}",
    ]
    if session_id:
        command.extend(["--session", session_id])
    command.append(prompt)
    sandbox_command = [
        bwrap_bin, "--die-with-parent", "--new-session", "--unshare-user",
    ]
    if network_mode == "isolated":
        sandbox_command.append("--unshare-net")
    sandbox_command.extend([
        "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/sbin", "/sbin", "--ro-bind", "/etc", "/etc",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/opt",
        "--ro-bind", str(Path(opencode_bin).resolve()), "/opt/opencode",
        "--dir", "/workspace",
        "--bind", str(scratch_dir.resolve()), "/workspace", "--clearenv", "--setenv", "HOME",
        "/workspace/.home", "--setenv", "XDG_CONFIG_HOME", "/workspace/.config",
        "--setenv", "XDG_DATA_HOME", "/workspace/.local/share", "--setenv",
        "XDG_CACHE_HOME", "/workspace/.cache", "--setenv", "PATH", "/usr/bin:/bin:/opt", "--setenv",
        "LANG", "C.UTF-8", "--setenv", "NO_PROXY", "127.0.0.1,localhost",
        "--chdir", "/workspace",
    ])
    if network_mode == "isolated":
        assert relay_dir is not None
        bridge_position = sandbox_command.index("--clearenv")
        sandbox_command[bridge_position:bridge_position] = [
            "--dir", "/bridge", "--bind", str(relay_dir.resolve()), "/bridge",
        ]
        sandbox_command.extend([
            "/usr/bin/python3", "/workspace/.sandbox/loopback_proxy.py",
            "--unix-path", "/bridge/model.sock", "--port", str(port), "--", *command,
        ])
    else:
        # Kaggle's outer runtime is offline. Sharing its network namespace lets
        # the filesystem sandbox reach only the notebook's localhost model
        # server even when AppArmor rejects creation of a private loopback.
        sandbox_command.extend(command)
    return sandbox_command


PROOT_NETWORK_POLICY = "outer-offline-loopback-only"
PROOT_RUNTIME_WRITE_DENIED_MARKER = "PROOT_PYTHON_RUNTIME_WRITE_DENIED=true"
PROOT_TRUSTED_PYTHON_GUEST_BIN = "/opt/arc-python/bin/python3"
PROOT_TOOL_NOTICE = """

Kaggle PRoot safety note: arbitrary shell commands are unavailable in this phase.
Use the read, edit, and write tools to inspect and update workspace files. The host
evaluator will run tests.py and solver.py afterward in a separate proc-free sandbox;
any error will be returned in a repair turn. When your implementation is ready, write
the requested completion artifact without claiming that you executed the tests here.
""".strip()

PROOT_HARDENED_SHELL_TOOL_NOTICE = """

Kaggle PRoot hardened-shell note: this stage's shell permission is preserved only
because the notebook startup hardening probe verified that the bundled PRoot blocks
foreign `/proc/<pid>` access and the outer runtime is offline. Use shell, read, edit,
and write tools only within the current workspace. The process starts there; prefer
relative workspace paths if a tool reports an impossible miss for an absolute
`/workspace/...` path. The `python3` command is the verified read-only interpreter.
The host evaluator will still rerun tests.py and solver.py
independently in a proc-free sandbox and return any error in a repair turn.
""".strip()


def proot_tool_notice(*, shell_allowed: bool) -> str:
    """Describe the effective tool policy without overstating the opt-in."""
    return PROOT_HARDENED_SHELL_TOOL_NOTICE if shell_allowed else PROOT_TOOL_NOTICE


def _prepare_proot_root(scratch_dir: Path) -> Path:
    """Create a fresh minimal root outside the guest-visible workspace.

    Keeping this root beside (rather than inside) ``scratch_dir`` prevents an
    agent from changing mount points used by a later stage.  The digest also
    gives concurrent task workspaces disjoint roots.
    """
    scratch = scratch_dir.resolve()
    if scratch in {Path("/"), Path.home().resolve()}:
        raise ValueError(f"refusing broad PRoot workspace: {scratch}")
    digest = hashlib.sha256(str(scratch).encode("utf-8")).hexdigest()[:20]
    root = scratch.parent / ".arc-proot-roots" / digest
    if root.exists():
        shutil.rmtree(root)
    for relative in ("usr", "etc", "dev", "proc", "tmp", "opt", "workspace"):
        (root / relative).mkdir(parents=True, exist_ok=True)
        (root / relative).chmod(0o755)
    root.parent.chmod(0o755)
    root.chmod(0o755)
    for link, target in (
        ("bin", "usr/bin"),
        ("lib", "usr/lib"),
        ("lib64", "usr/lib64"),
        ("sbin", "usr/sbin"),
    ):
        (root / link).symlink_to(target)
    for device in ("null", "urandom", "random"):
        (root / "dev" / device).touch()
    return root


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _identity_can_write(path: Path, *, uid: int, gids: set[int]) -> bool:
    """Check mode-bit write access for the real identity used by PRoot."""
    info = path.stat()
    if uid == info.st_uid:
        return bool(info.st_mode & stat.S_IWUSR)
    if info.st_gid in gids:
        return bool(info.st_mode & stat.S_IWGRP)
    return bool(info.st_mode & stat.S_IWOTH)


def _identity_can_execute(path: Path, *, uid: int, gids: set[int]) -> bool:
    info = path.stat()
    if uid == info.st_uid:
        return bool(info.st_mode & stat.S_IXUSR)
    if info.st_gid in gids:
        return bool(info.st_mode & stat.S_IXGRP)
    return bool(info.st_mode & stat.S_IXOTH)


_VERIFIED_PROOT_RUNTIME_TREES: set[tuple[str, int, tuple[int, ...]]] = set()


def _verify_runtime_tree_read_only(prefix: Path, *, uid: int, gids: set[int]) -> None:
    """Fail closed unless a trusted runtime tree is immutable to the tracee.

    PRoot bind mounts are writable passthroughs; they do not have a read-only
    flag.  Real Unix permissions therefore have to enforce this boundary.
    Symlinks escaping the explicit prefix are rejected as well, even when their
    current target happens to be read-only.
    """
    cache_key = (str(prefix), uid, tuple(sorted(gids)))
    if cache_key in _VERIFIED_PROOT_RUNTIME_TREES:
        return
    for directory, names, filenames in os.walk(prefix, followlinks=False):
        directory_path = Path(directory)
        if directory_path.stat().st_uid == uid:
            raise PermissionError(
                f"PRoot Python runtime directory is owned by sandbox identity: {directory_path}"
            )
        if _identity_can_write(directory_path, uid=uid, gids=gids):
            raise PermissionError(
                f"PRoot Python runtime directory is writable by sandbox identity: {directory_path}"
            )
        for name in [*names, *filenames]:
            candidate = directory_path / name
            if candidate.is_symlink():
                try:
                    target = candidate.resolve(strict=True)
                except OSError as exc:
                    raise RuntimeError(
                        f"PRoot Python runtime contains an unresolved symlink: {candidate}"
                    ) from exc
                if not _path_is_within(target, prefix):
                    raise ValueError(
                        f"PRoot Python runtime symlink escapes its prefix: {candidate} -> {target}"
                    )
                continue
            if candidate.stat().st_uid == uid:
                raise PermissionError(
                    f"PRoot Python runtime path is owned by sandbox identity: {candidate}"
                )
            if _identity_can_write(candidate, uid=uid, gids=gids):
                raise PermissionError(
                    f"PRoot Python runtime path is writable by sandbox identity: {candidate}"
                )
    _VERIFIED_PROOT_RUNTIME_TREES.add(cache_key)


def _trusted_python_runtime(
    python_bin: str | Path | None,
    python_prefix: str | Path | None,
) -> tuple[Path, Path | None] | None:
    if python_bin is None and python_prefix is None:
        return None
    if python_bin is None:
        raise ValueError("PRoot trusted Python prefix requires an explicit binary")
    executable = Path(python_bin).resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise PermissionError(f"PRoot trusted Python binary is not executable: {executable}")
    usr = Path("/usr")
    if _path_is_within(executable, usr):
        if python_prefix is not None and Path(python_prefix).resolve() != usr:
            raise ValueError("a Python binary below /usr must not request an extra runtime bind")
        return executable, None
    if python_prefix is None:
        raise ValueError("Python outside /usr requires an explicit trusted runtime prefix")
    raw_prefix = Path(python_prefix)
    if not raw_prefix.is_absolute():
        raise ValueError("PRoot trusted Python prefix must be absolute")
    prefix = raw_prefix.resolve()
    if prefix in {Path("/"), Path("/opt"), Path("/usr"), Path("/kaggle")}:
        raise ValueError(f"refusing broad PRoot trusted Python prefix: {prefix}")
    if not prefix.is_dir() or not str(prefix).startswith("/opt/"):
        raise ValueError(f"PRoot trusted Python prefix must be an existing /opt subtree: {prefix}")
    if not executable.is_file() or not _path_is_within(executable, prefix):
        raise ValueError(
            f"PRoot trusted Python binary must resolve inside its prefix: {executable}"
        )
    return executable, prefix


def _prepare_workspace_for_dropped_identity(scratch: Path, *, uid: int, gid: int) -> None:
    """Give the real unprivileged tracee access only to its task workspace."""
    for directory, names, filenames in os.walk(scratch, topdown=False, followlinks=False):
        for name in [*names, *filenames]:
            os.chown(Path(directory) / name, uid, gid, follow_symlinks=False)
        os.chown(directory, uid, gid)
    # PRoot and the dropped tracee must be able to traverse every parent, but
    # broadening a host parent here would expand authority.  Refuse instead.
    current = scratch.parent
    while current != current.parent:
        if not _identity_can_execute(current, uid=uid, gids={gid}):
            raise PermissionError(
                f"dropped PRoot identity cannot traverse workspace parent: {current}"
            )
        current = current.parent


def _proot_launcher_prefix(scratch: Path) -> tuple[list[str], int, set[int]]:
    """Return a real privilege-drop prefix and the resulting tracee identity."""
    if os.geteuid() != 0:
        return [], os.geteuid(), set(os.getgroups()) | {os.getegid()}
    try:
        nobody = pwd.getpwnam("nobody")
    except KeyError as exc:
        raise RuntimeError("root PRoot launch requires an unprivileged nobody account") from exc
    if nobody.pw_uid == 0 or nobody.pw_gid == 0:
        raise RuntimeError("root PRoot launch resolved nobody to a privileged identity")
    candidates = (Path("/usr/bin/setpriv"), Path("/bin/setpriv"))
    setpriv = next((path.resolve() for path in candidates if path.is_file()), None)
    if setpriv is None:
        raise RuntimeError("root PRoot launch requires the trusted /usr/bin/setpriv binary")
    setpriv_info = setpriv.stat()
    if setpriv_info.st_uid != 0 or setpriv_info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise RuntimeError(f"refusing untrusted setpriv binary: {setpriv}")
    _prepare_workspace_for_dropped_identity(
        scratch,
        uid=nobody.pw_uid,
        gid=nobody.pw_gid,
    )
    return (
        [
            str(setpriv),
            "--reuid", str(nobody.pw_uid),
            "--regid", str(nobody.pw_gid),
            "--clear-groups",
            "--no-new-privs",
        ],
        nobody.pw_uid,
        {nobody.pw_gid},
    )


def _ensure_proot_guest_target(root: Path, source: Path, guest: str) -> None:
    if not guest.startswith("/") or guest == "/":
        raise ValueError(f"invalid PRoot guest bind target: {guest!r}")
    target = root / guest.lstrip("/")
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=True)


def build_proot_sandbox_command(  # noqa: PLR0912
    *,
    scratch_dir: Path,
    command: list[str],
    proot_bin: str,
    extra_binds: tuple[tuple[Path, str], ...] = (),
    env: dict[str, str] | None = None,
    network_policy: str = PROOT_NETWORK_POLICY,
    expose_host_proc_to_trusted_command: bool = False,
    trusted_python_bin: str | Path | None = None,
    trusted_python_prefix: str | Path | None = None,
) -> list[str]:
    """Build a Kaggle-compatible minimal-root PRoot command.

    PRoot provides path translation without user namespaces, which works in
    Kaggle containers where bubblewrap and Landlock may be unavailable.  It
    cannot create a network namespace, so this mode deliberately accepts only
    the explicit ``outer-offline-loopback-only`` policy.  Callers must also
    validate that the model endpoint is loopback and that the Kaggle kernel has
    internet disabled.  Root callers are always dropped to the real ``nobody``
    UID/GID before PRoot starts.  An explicit Python below ``/usr`` reuses the
    already-bound system tree; Python elsewhere requires a narrow, recursively
    non-writable ``/opt`` prefix bind.  In both cases the verified executable
    is also bound at ``/opt/arc-python/bin/python3`` and that directory leads
    ``PATH``.  This avoids distro ``python3`` symlinks whose targets live in an
    intentionally unbound broad host directory such as ``/etc/alternatives``.
    """
    if network_policy != PROOT_NETWORK_POLICY:
        raise ValueError(f"unsupported PRoot network policy: {network_policy!r}")
    python_runtime = _trusted_python_runtime(trusted_python_bin, trusted_python_prefix)
    resolved_proot = Path(proot_bin).resolve() if Path(proot_bin).is_file() else None
    if resolved_proot is None:
        located = shutil.which(proot_bin)
        if located is None:
            raise FileNotFoundError(f"PRoot binary not found: {proot_bin}")
        resolved_proot = Path(located).resolve()
    if not command or not command[0].startswith("/"):
        raise ValueError("PRoot command must use an absolute guest executable path")
    scratch = scratch_dir.resolve()
    if not scratch.is_dir():
        raise FileNotFoundError(f"PRoot workspace not found: {scratch}")
    guest_tmp = scratch / ".tmp"
    if guest_tmp.is_symlink() or (guest_tmp.exists() and not guest_tmp.is_dir()):
        raise RuntimeError(f"refusing unsafe PRoot workspace temp path: {guest_tmp}")
    guest_tmp.mkdir(exist_ok=True)
    root = _prepare_proot_root(scratch)
    launcher_prefix, tracee_uid, tracee_gids = _proot_launcher_prefix(scratch)
    binds: list[tuple[Path, str]] = [
        (Path("/usr"), "/usr"),
        (Path("/dev/null"), "/dev/null"),
        (Path("/dev/urandom"), "/dev/urandom"),
        (Path("/dev/random"), "/dev/random"),
        (scratch, "/workspace"),
    ]
    supplied_env = dict(env or {})
    requested_path = supplied_env.pop("PATH", None)
    python_path = requested_path or "/usr/bin:/bin:/opt"
    if python_runtime is not None:
        python_executable, python_prefix = python_runtime
        if python_executable.stat().st_uid == tracee_uid:
            raise PermissionError(
                f"PRoot Python executable is owned by sandbox identity: {python_executable}"
            )
        if _identity_can_write(python_executable, uid=tracee_uid, gids=tracee_gids):
            raise PermissionError(
                f"PRoot Python executable is writable by sandbox identity: {python_executable}"
            )
        if python_prefix is not None:
            _verify_runtime_tree_read_only(
                python_prefix,
                uid=tracee_uid,
                gids=tracee_gids,
            )
            binds.append((python_prefix, str(python_prefix)))
        # Expose one verified executable at a stable guest-only path.  Do not
        # bind broad host configuration just to satisfy /usr/bin/python3's
        # distro alternatives symlink.
        binds.append((python_executable, PROOT_TRUSTED_PYTHON_GUEST_BIN))
        path_tail = requested_path or "/usr/bin:/bin:/opt"
        path_parts = [
            str(Path(PROOT_TRUSTED_PYTHON_GUEST_BIN).parent),
            *path_tail.split(":"),
        ]
        python_path = ":".join(dict.fromkeys(part for part in path_parts if part))
    # Bind only libc identity/name-resolution files required by local tools,
    # never the whole host /etc tree.
    for system_file in (
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/resolv.conf",
        "/etc/passwd",
        "/etc/group",
        "/etc/localtime",
        "/etc/ld.so.cache",
    ):
        path = Path(system_file)
        if path.is_file():
            binds.append((path, system_file))
    if expose_host_proc_to_trusted_command:
        # Bun/OpenCode aborts without /proc/self/maps.  PRoot cannot mount a
        # private procfs, so the default model policy denies arbitrary shell.
        # A caller may preserve a stage's explicit bash policy only after its
        # startup hardening probe proves foreign proc trees are inaccessible.
        binds.append((Path("/proc"), "/proc"))
    for source, guest in extra_binds:
        resolved_source = source.resolve()
        if not resolved_source.is_file():
            raise ValueError(f"PRoot extra bind must be one exact file: {resolved_source}")
        if not guest.startswith("/opt/"):
            raise ValueError(f"PRoot extra bind target must be below /opt: {guest!r}")
        binds.append((resolved_source, guest))
    result = [*launcher_prefix, str(resolved_proot), "-v", "-1", "-r", str(root)]
    for source, guest in binds:
        source = source.resolve()
        if not source.exists():
            raise FileNotFoundError(f"PRoot bind source not found: {source}")
        _ensure_proot_guest_target(root, source, guest)
        result.extend(["-b", f"{source}:{guest}"])
    guest_env = {
        "HOME": "/workspace/.home",
        "XDG_CONFIG_HOME": "/workspace/.config",
        "XDG_DATA_HOME": "/workspace/.local/share",
        "XDG_CACHE_HOME": "/workspace/.cache",
        "TMPDIR": "/workspace/.tmp",
        "TMP": "/workspace/.tmp",
        "TEMP": "/workspace/.tmp",
        **supplied_env,
        "PATH": python_path,
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "HTTP_PROXY": "",
        "HTTPS_PROXY": "",
        "ALL_PROXY": "",
    }
    result.extend(["-w", "/workspace", "/usr/bin/env", "-i"])
    result.extend(f"{key}={value}" for key, value in guest_env.items())
    result.extend(command)
    return result


def build_proot_python_runtime_probe_command(
    *,
    scratch_dir: Path,
    proot_bin: str,
    trusted_python_bin: str | Path,
    trusted_python_prefix: str | Path | None = None,
    proot_exposes_host_proc: bool = False,
) -> list[str]:
    """Build a startup probe proving Python works and its host tree is read-only.

    The check is deliberately executed by the same real tracee identity and in
    the same minimal root as the agent.  Opening the interpreter for write is a
    non-mutating permission test: no bytes are ever written even on failure.
    """
    runtime = _trusted_python_runtime(trusted_python_bin, trusted_python_prefix)
    assert runtime is not None
    executable, prefix = runtime
    protected_root = prefix if prefix is not None else Path("/usr")
    source = (
        "import os\n"
        "from pathlib import Path\n"
        "assert os.geteuid() != 0, 'PRoot tracee retained root privileges'\n"
        f"runtime_root=Path({str(protected_root)!r})\n"
        f"python_bin=Path({str(executable)!r})\n"
        f"guest_python_bin=Path({PROOT_TRUSTED_PYTHON_GUEST_BIN!r})\n"
        "assert python_bin.is_file(), python_bin\n"
        "assert guest_python_bin.is_file(), guest_python_bin\n"
        "assert not os.access(runtime_root, os.W_OK), runtime_root\n"
        "assert not os.access(python_bin, os.W_OK), python_bin\n"
        "assert not os.access(guest_python_bin, os.W_OK), guest_python_bin\n"
        "try:\n"
        " fd=os.open(python_bin, os.O_WRONLY)\n"
        "except PermissionError:\n"
        " pass\n"
        "else:\n"
        " os.close(fd)\n"
        " raise AssertionError('trusted Python binary opened for write')\n"
        "try:\n"
        " fd=os.open(guest_python_bin, os.O_WRONLY)\n"
        "except PermissionError:\n"
        " pass\n"
        "else:\n"
        " os.close(fd)\n"
        " raise AssertionError('guest Python alias opened for write')\n"
        f"print({PROOT_RUNTIME_WRITE_DENIED_MARKER!r})\n"
    )
    return build_proot_sandbox_command(
        scratch_dir=scratch_dir,
        command=[PROOT_TRUSTED_PYTHON_GUEST_BIN, "-I", "-c", source],
        proot_bin=proot_bin,
        network_policy=PROOT_NETWORK_POLICY,
        expose_host_proc_to_trusted_command=proot_exposes_host_proc,
        trusted_python_bin=executable,
        trusted_python_prefix=prefix,
    )


def proot_launcher_env(proot_lib_dir: str | Path | None = None) -> dict[str, str]:
    """Return the minimal host environment needed to start a staged PRoot."""
    result = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        # PRoot's seccomp acceleration is unreliable in Kaggle's outer
        # container; ptrace mode is slower but deterministic.
        "PROOT_NO_SECCOMP": "1",
    }
    if proot_lib_dir is not None:
        library_dir = Path(proot_lib_dir).resolve()
        if not library_dir.is_dir():
            raise FileNotFoundError(f"PRoot library directory not found: {library_dir}")
        result["LD_LIBRARY_PATH"] = str(library_dir)
    return result


def enforce_proot_agent_permissions(
    scratch_dir: Path,
    *,
    allow_hardened_shell: bool = False,
) -> bool:
    """Protect OpenCode before exposing procfs and report stage shell access.

    OpenCode/Bun requires host procfs to start under PRoot.  PRoot does not
    provide a PID namespace.  The default therefore denies arbitrary shell
    execution.  ``allow_hardened_shell=True`` only preserves an explicit stage
    ``bash`` policy; it never elevates a denied stage.  The caller may opt in
    only after its startup hardening probe proves that the bundled PRoot rejects
    foreign ``/proc/<pid>`` trees and the outer runtime is offline.  Read/edit
    remain available; external-directory and web tools are always denied.
    """
    config_path = scratch_dir / "opencode.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("PRoot mode requires a valid workspace opencode.json") from exc
    permission = config.get("permission")
    if not isinstance(permission, dict):
        raise RuntimeError("PRoot mode requires an explicit OpenCode permission map")
    if not allow_hardened_shell:
        permission["bash"] = "deny"
    elif permission.get("bash") not in {"allow", "deny"}:
        raise RuntimeError("hardened PRoot shell mode requires an explicit stage bash policy")
    permission["external_directory"] = "deny"
    permission["webfetch"] = "deny"
    permission["websearch"] = "deny"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return permission.get("bash") == "allow"


def run_opencode_agent(  # noqa: PLR0912, PLR0913, PLR0915
    scratch_dir: Path,
    *,
    base_url: str,
    model: str,
    timeout_s: float,
    opencode_bin: str,
    sandbox: bool,
    bwrap_bin: str,
    prompt: str,
    variant: str = "xhigh",
    session_id: str | None = None,
    stop_path: Path | None = None,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    proot_allow_bash: bool = False,
    proot_python_bin: str | Path | None = None,
    proot_python_prefix: str | Path | None = None,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    if _OPENCODE_SHUTDOWN.is_set():
        raise RuntimeError("OpenCode evaluator is shutting down")
    variant = str(variant).strip()
    if not variant:
        raise ValueError("OpenCode variant must be non-empty")
    relay_context: Any = contextlib.nullcontext(None)
    if sandbox_network_mode not in {"isolated", "host", "landlock", "proot"}:
        raise ValueError(f"unsupported sandbox network mode: {sandbox_network_mode!r}")
    if sandbox and sandbox_network_mode == "proot":
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                "PRoot shares the outer offline network and requires a loopback HTTP model endpoint"
            )
    if sandbox and sandbox_network_mode == "isolated":
        parsed = urlparse(base_url)
        port = parsed.port or 80
        relay_context = LocalModelRelay(base_url)
    elif not sandbox:
        command = [
            opencode_bin, "run", "--pure", "--dir", str(scratch_dir), "--model", model,
            "--variant", variant, "--auto", "--format", "json", "--title",
            f"arc-{scratch_dir.name}",
        ]
        if session_id:
            command.extend(["--session", session_id])
        command.append(prompt)
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    raw_stdout = sandbox_dir / "opencode.raw.stdout"
    raw_stderr = sandbox_dir / "opencode.raw.stderr"
    stopped_after_artifact = False
    timed_out = False
    proot_stage_bash_allowed = False
    with relay_context as relay:
        if sandbox:
            parsed = urlparse(base_url)
            port = parsed.port or 80
            if sandbox_network_mode == "landlock":
                agent_command = [
                    str(Path(opencode_bin).resolve()), "run", "--pure", "--dir", str(scratch_dir),
                    "--model", model, "--variant", variant, "--auto", "--format", "json",
                    "--title", f"arc-{scratch_dir.name}",
                ]
                if session_id:
                    agent_command.extend(["--session", session_id])
                agent_command.append(prompt)
                command = build_landlock_sandbox_command(
                    scratch_dir=scratch_dir,
                    command=agent_command,
                    allow_connect_ports=(port,),
                    extra_read_only=(Path(opencode_bin),),
                    env={
                        "HOME": str(scratch_dir / ".home"),
                        "XDG_CONFIG_HOME": str(scratch_dir / ".config"),
                        "XDG_DATA_HOME": str(scratch_dir / ".local/share"),
                        "XDG_CACHE_HOME": str(scratch_dir / ".cache"),
                        "NO_PROXY": "127.0.0.1,localhost",
                        "HTTP_PROXY": "",
                        "HTTPS_PROXY": "",
                        "ALL_PROXY": "",
                    },
                )
            elif sandbox_network_mode == "proot":
                proot_stage_bash_allowed = enforce_proot_agent_permissions(
                    scratch_dir,
                    allow_hardened_shell=proot_allow_bash,
                )
                for relative in (".home", ".cache", ".local/share", ".config/opencode"):
                    (scratch_dir / relative).mkdir(parents=True, exist_ok=True)
                agent_command = [
                    "/opt/opencode", "run", "--pure", "--dir", "/workspace",
                    "--model", model, "--variant", variant, "--auto", "--format", "json",
                    "--title", f"arc-{scratch_dir.name}",
                ]
                if session_id:
                    agent_command.extend(["--session", session_id])
                agent_command.append(
                    prompt + "\n\n" + proot_tool_notice(shell_allowed=proot_stage_bash_allowed)
                )
                command = build_proot_sandbox_command(
                    scratch_dir=scratch_dir,
                    command=agent_command,
                    proot_bin=proot_bin,
                    extra_binds=((Path(opencode_bin), "/opt/opencode"),),
                    network_policy=PROOT_NETWORK_POLICY,
                    expose_host_proc_to_trusted_command=True,
                    trusted_python_bin=proot_python_bin,
                    trusted_python_prefix=proot_python_prefix,
                )
            else:
                relay_dir = None
                if sandbox_network_mode == "isolated":
                    assert relay is not None and relay.directory is not None
                    relay_dir = relay.directory
                command = build_opencode_sandbox_command(
                    scratch_dir=scratch_dir,
                    relay_dir=relay_dir,
                    model=model,
                    port=port,
                    opencode_bin=opencode_bin,
                    bwrap_bin=bwrap_bin,
                    prompt=prompt,
                    variant=variant,
                    session_id=session_id,
                    network_mode=sandbox_network_mode,
                )
        with raw_stdout.open("w") as stdout_handle, raw_stderr.open("w") as stderr_handle:
            process_env = None if not sandbox else {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
            if sandbox and sandbox_network_mode == "proot":
                process_env = proot_launcher_env(proot_lib_dir)
            process = subprocess.Popen(
                command,
                cwd=str(scratch_dir),
                stdout=stdout_handle,
                stderr=stderr_handle,
                text=True,
                env=process_env,
                start_new_session=True,
            )
            with _ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
                _ACTIVE_OPENCODE_PROCESS_GROUPS.add(process.pid)
            try:
                deadline = time.monotonic() + timeout_s
                artifact_state: tuple[int, int] | None = None
                artifact_stable_since: float | None = None
                while process.poll() is None:
                    now = time.monotonic()
                    if _OPENCODE_SHUTDOWN.is_set():
                        os.killpg(process.pid, signal.SIGTERM)
                        break
                    if stop_path is not None and stop_path.is_file():
                        stat = stop_path.stat()
                        current_state = (stat.st_size, stat.st_mtime_ns)
                        if stat.st_size > 2 and current_state == artifact_state:
                            artifact_stable_since = artifact_stable_since or now
                        else:
                            artifact_state = current_state
                            artifact_stable_since = now
                        if artifact_stable_since is not None and now - artifact_stable_since >= 0.75:
                            stopped_after_artifact = True
                            os.killpg(process.pid, signal.SIGTERM)
                            break
                    if now >= deadline:
                        timed_out = True
                        os.killpg(process.pid, signal.SIGTERM)
                        break
                    time.sleep(0.25)
                try:
                    returncode = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    returncode = process.wait(timeout=15)
            finally:
                with _ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
                    _ACTIVE_OPENCODE_PROCESS_GROUPS.discard(process.pid)
    stdout = raw_stdout.read_text(encoding="utf-8", errors="replace")
    stderr = raw_stderr.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        stderr += f"\nopencode timed out after {timeout_s}s"
        returncode = -1
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            event = json.loads(line)
            if isinstance(event, dict):
                events.append(event)
    trace = extract_opencode_tool_trace(events)
    event_log = sandbox_dir / "opencode.events.jsonl"
    stderr_log = sandbox_dir / "opencode.stderr.log"
    event_log.write_text(stdout, encoding="utf-8")
    stderr_log.write_text(stderr, encoding="utf-8")
    content = extract_opencode_text(events) or stdout or stderr
    usage = extract_opencode_usage(events)
    stage_error = None
    if timed_out:
        stage_error = f"opencode timed out after {timeout_s}s"
    elif returncode != 0 and not stopped_after_artifact:
        stage_error = stderr[-4000:] or f"opencode exited with status {returncode}"
    return (
        {
            "backend": "opencode",
            "opencode_variant": variant,
            "returncode": returncode,
            "stderr": stderr[-4000:],
            "events": len(events),
            "sandboxed": sandbox,
            "sandbox_network_mode": sandbox_network_mode if sandbox else "none",
            "sandbox_network_policy": (
                PROOT_NETWORK_POLICY if sandbox and sandbox_network_mode == "proot" else None
            ),
            "sandbox_arbitrary_shell_allowed": (
                proot_stage_bash_allowed
                if sandbox and sandbox_network_mode == "proot"
                else True
            ),
            "stopped_after_artifact": stopped_after_artifact,
            "timed_out": timed_out,
            "event_log": str(event_log),
            "stderr_log": str(stderr_log),
            "usage": usage,
            "error": stage_error,
        },
        content,
        trace or [
            {
                "name": "opencode_harness",
                # The launcher command contains trusted host asset paths.  It
                # is harness provenance, not a model tool request, so never
                # feed it to the forbidden-path audit as though the model had
                # attempted those paths.
                "arguments": {
                    "sandboxed": sandbox,
                    "sandbox_network_mode": sandbox_network_mode if sandbox else "none",
                },
                "output": content[-14000:],
                "status": "error" if stage_error else "completed",
            }
        ],
    )
