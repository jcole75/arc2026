"""Small standalone OpenCode ARC workspace and sandbox runner.

This module intentionally excludes evaluation labels and the older native-tool
agent implementation.  It contains only what the NVARC fallback needs inside
an offline Kaggle notebook.
"""

from __future__ import annotations

from collections.abc import Callable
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


ATOMIC_COMMIT_TOOL_SOURCE = r"""import { tool } from "@opencode-ai/plugin/tool"
import { createConnection } from "node:net"
import { createHash } from "node:crypto"
import { rename, writeFile } from "node:fs/promises"

const SOCKET_PATH = "/bridge/commit.sock"
const MAX_SOURCE_CHARS = 200_000

async function requestVerification(source: string): Promise<Record<string, unknown>> {
  return await new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    const socket = createConnection({ path: SOCKET_PATH })
    socket.setTimeout(30_000)
    socket.on("connect", () => socket.write(JSON.stringify({ source }) + "\n"))
    socket.on("data", (chunk) => chunks.push(Buffer.from(chunk)))
    socket.on("timeout", () => socket.destroy(new Error("commit verifier timed out")))
    socket.on("error", reject)
    socket.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")))
      } catch (error) {
        reject(error)
      }
    })
  })
}

export default tool({
  description:
    "Atomically replace solver.py, compile it, and run the immutable training-only ARC verifier. " +
    "Returns bounded structured progress and preserves the best solver host-side. Test inputs are never executed.",
  args: {
    source: tool.schema
      .string()
      .describe("Complete Python source defining one synchronous transform(grid) function"),
  },
  async execute(args) {
    const source = String(args.source ?? "")
    if (!source.includes("def transform")) {
      return JSON.stringify({ status: "REJECTED", error: "source must define transform(grid)" })
    }
    if (source.length > MAX_SOURCE_CHARS) {
      return JSON.stringify({ status: "REJECTED", error: "source exceeds 200000 characters" })
    }
    const report = await requestVerification(source)
    const sourceSha256 = createHash("sha256").update(source, "utf8").digest("hex")
    if (report.source_sha256 !== sourceSha256) {
      throw new Error("host verifier source hash mismatch")
    }
    const pending = `/workspace/.solver.py.atomic-${process.pid}`
    await writeFile(pending, source, { encoding: "utf8", mode: 0o600 })
    await rename(pending, "/workspace/solver.py")
    return JSON.stringify(report)
  },
})
"""


def seed_atomic_commit_tool(
    scratch_dir: Path,
    *,
    runtime_node_modules: Path | None = None,
) -> Path:
    """Install the one mutation-capable custom tool into an ARC workspace."""
    tool_dir = scratch_dir / ".opencode" / "tools"
    tool_dir.mkdir(parents=True, exist_ok=True)
    tool_path = tool_dir / "commit_solver.ts"
    tool_path.write_text(ATOMIC_COMMIT_TOOL_SOURCE, encoding="utf-8")
    config_path = scratch_dir / "opencode.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    permission = config.setdefault("permission", {})
    for tool_name in ("bash", "write", "edit", "patch", "apply_patch"):
        permission[tool_name] = "deny"
    permission["commit_solver"] = "allow"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if runtime_node_modules is None:
        configured_runtime = os.environ.get("OPENCODE_ATOMIC_TOOL_RUNTIME")
        runtime_node_modules = (
            Path(configured_runtime) if configured_runtime else Path.home() / ".config" / "opencode" / "node_modules"
        )
    source_modules = runtime_node_modules.resolve()
    runtime_dir = tool_dir.parent / "node_modules"
    required = (source_modules / "@opencode-ai" / "plugin", source_modules / "zod")
    for source in required:
        if not source.is_dir():
            raise FileNotFoundError(f"atomic tool runtime package is missing: {source}")
    # OpenCode resolves custom tools through Bun and may validate/install the
    # entire lockfile dependency graph before loading even a single tool.  A
    # plugin+zod subset works with network access but hangs in the isolated
    # production sandbox while Bun tries to fetch the remaining packages.
    # Freeze the already-installed runtime tree so custom-tool discovery is
    # fully offline and reproducible.
    shutil.copytree(source_modules, runtime_dir, dirs_exist_ok=True)
    for metadata_name in ("package.json", "package-lock.json"):
        metadata_source = source_modules.parent / metadata_name
        if not metadata_source.is_file():
            raise FileNotFoundError(f"atomic tool runtime metadata is missing: {metadata_source}")
        shutil.copy2(metadata_source, tool_dir.parent / metadata_name)
    # OpenCode performs its dependency-ready check against XDG_CONFIG_HOME,
    # even for tools discovered in the project-local .opencode directory.
    # Point that exact sandbox-visible location at the frozen project runtime;
    # otherwise startup attempts registry.npmjs.org forever in --unshare-net.
    xdg_runtime = scratch_dir / ".config" / "opencode"
    xdg_runtime.mkdir(parents=True, exist_ok=True)
    xdg_modules = xdg_runtime / "node_modules"
    if xdg_modules.exists() or xdg_modules.is_symlink():
        if not xdg_modules.is_symlink() or os.readlink(xdg_modules) != "../../.opencode/node_modules":
            raise FileExistsError(f"unexpected existing XDG atomic runtime: {xdg_modules}")
    else:
        xdg_modules.symlink_to("../../.opencode/node_modules")
    for metadata_name in ("package.json", "package-lock.json"):
        shutil.copy2(source_modules.parent / metadata_name, xdg_runtime / metadata_name)
    return tool_path


def grid_shape(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid:
        return None
    if not isinstance(grid[0], list) or not grid[0]:
        return [len(grid), 0]
    return [len(grid), len(grid[0])]


BOARD_ENCODING_ALPHABETS = {
    "digits": "0123456789",
    "lowercase": "abcdefghij",
    "uppercase": "ABCDEFGHIJ",
    "border_case": "abcdefghij",
    "punctuation": ".,:;!?@#$%",
}


def board_encoding_legend(encoding: str) -> str:
    alphabet = BOARD_ENCODING_ALPHABETS[encoding]
    if encoding == "border_case":
        return "Board encoding: " + ", ".join(f"{symbol}/{symbol.upper()}={color}" for color, symbol in enumerate(alphabet)) + ". Uppercase marks the outermost rows and columns; lowercase marks interior cells. Case does not change color."
    if encoding == "punctuation":
        return "Board encoding: " + ", ".join(f"'{symbol}'={color}" for color, symbol in enumerate(alphabet)) + ". Every punctuation character is one cell, including commas and periods; only newlines separate rows."
    return "Board encoding: " + ", ".join(f"{symbol}={color}" for color, symbol in enumerate(alphabet)) + "."


def board_prompt_header(encoding: str) -> list[str]:
    if encoding == "digits":
        return ["Training examples (compact digit format):"]
    return [
        "Training examples (one character per cell):",
        board_encoding_legend(encoding),
        ("Symbols" if encoding == "punctuation" else "Letters") + " represent colors only. Python input/output grids and verification use integers 0-9.",
    ]


def format_grid_compact(grid: list[list[int]], *, encoding: str = "digits") -> str:
    alphabet = BOARD_ENCODING_ALPHABETS[encoding]
    if encoding == "border_case":
        return "\n".join("".join(alphabet[int(cell)].upper() if y in (0, len(grid)-1) or x in (0, len(row)-1) else alphabet[int(cell)] for x, cell in enumerate(row)) for y, row in enumerate(grid))
    return "\n".join("".join(alphabet[int(cell)] for cell in row) for row in grid)


def build_user_prompt(task: dict[str, Any], test_index: int, *, board_encoding: str = "digits") -> str:
    parts = board_prompt_header(board_encoding)
    for index, pair in enumerate(task.get("train", []), start=1):
        input_grid = pair["input"]
        output_grid = pair["output"]
        parts.extend(
            [
                f"\nExample {index} input (shape {len(input_grid)}x{len(input_grid[0])}):",
                format_grid_compact(input_grid, encoding=board_encoding),
                f"Example {index} output (shape {len(output_grid)}x{len(output_grid[0])}):",
                format_grid_compact(output_grid, encoding=board_encoding),
            ]
        )
    test_input = task["test"][test_index]["input"]
    parts.extend(
        [
            f"\nTest input (shape {len(test_input)}x{len(test_input[0])}):",
            format_grid_compact(test_input, encoding=board_encoding),
            "\nTest output:",
        ]
    )
    return "\n".join(parts)


def build_training_user_prompt(task: dict[str, Any], *, board_encoding: str = "digits") -> str:
    """Describe only the supplied training pairs for an ARC task."""
    parts = board_prompt_header(board_encoding)
    for index, pair in enumerate(task.get("train", []), start=1):
        input_grid = pair["input"]
        output_grid = pair["output"]
        parts.extend(
            [
                f"\nExample {index} input (shape {len(input_grid)}x{len(input_grid[0])}):",
                format_grid_compact(input_grid, encoding=board_encoding),
                f"Example {index} output (shape {len(output_grid)}x{len(output_grid[0])}):",
                format_grid_compact(output_grid, encoding=board_encoding),
            ]
        )
    return "\n".join(parts)


def build_task_user_prompt(task: dict[str, Any], *, board_encoding: str = "digits") -> str:
    """Describe one ARC task with every test input kept in the same context."""
    parts = [build_training_user_prompt(task, board_encoding=board_encoding)]
    for test_index, test_pair in enumerate(task.get("test", [])):
        test_input = test_pair["input"]
        parts.extend(
            [
                f"\nTest input {test_index} (shape {len(test_input)}x{len(test_input[0])}):",
                format_grid_compact(test_input, encoding=board_encoding),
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
        "train": [{"input": pair.get("input"), "output": pair.get("output")} for pair in task.get("train", [])],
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
    (scratch_dir / "tests.py").write_text(TESTS_TEMPLATE.replace("__ARC_ROOT__", str(ROOT)), encoding="utf-8")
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
    include_test_inputs: bool = True,
    board_encoding: str = "digits",
) -> None:
    """Seed one workspace for a task, never one workspace per test query."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "train": [{"input": pair.get("input"), "output": pair.get("output")} for pair in task.get("train", [])],
    }
    if include_test_inputs:
        data["test_inputs"] = [pair.get("input") for pair in task.get("test", [])]
    (scratch_dir / "arc_data.json").write_text(json.dumps(data), encoding="utf-8")
    (scratch_dir / "README.md").write_text(
        "# ARC task workspace\n\n"
        "Infer one shared transformation and implement `transform(grid)` in `solver.py`. "
        "The same function must be applied independently to every test input.\n\n"
        + (
            build_task_user_prompt(task, board_encoding=board_encoding)
            if include_test_inputs
            else build_training_user_prompt(task, board_encoding=board_encoding) + "\n\nTest inputs are supplied only in the initial model message. "
            "They are deliberately absent from executable workspace files. "
            "Do not copy or execute them; the host applies the final solver after you stop."
        )
        + "\n",
        encoding="utf-8",
    )
    (scratch_dir / "solver.py").write_text(SOLVER_STUB, encoding="utf-8")
    (scratch_dir / "tests.py").write_text(TESTS_TEMPLATE.replace("__ARC_ROOT__", str(ROOT)), encoding="utf-8")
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


def read_new_opencode_step_finishes(
    path: Path,
    *,
    offset: int,
    fragment: bytes = b"",
) -> tuple[int, int, bytes]:
    """Count newly completed OpenCode turns without rereading the event stream.

    OpenCode writes one JSON object per line.  ``offset`` tracks bytes already
    read from the file while ``fragment`` retains an incomplete final line.
    Malformed/non-JSON lines are deliberately ignored because the wall-clock
    timeout remains the fail-safe bound.
    """
    if not path.is_file():
        return 0, offset, fragment
    with path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read()
        new_offset = handle.tell()
    if not chunk:
        return 0, new_offset, fragment
    lines = (fragment + chunk).split(b"\n")
    trailing = lines.pop()
    steps = 0
    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line.startswith(b"{"):
            continue
        with contextlib.suppress(json.JSONDecodeError, UnicodeDecodeError):
            event = json.loads(raw_line.decode("utf-8"))
            if isinstance(event, dict) and event.get("type") == "step_finish":
                steps += 1
    return steps, new_offset, trailing


SANDBOX_PROXY_SCRIPT = r"""#!/usr/bin/env python3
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
"""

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
        "/usr/bin/python3",
        str(launcher),
        "--write",
        str(scratch_dir.resolve()),
        "--write",
        "/dev/null",
        "--read",
        "/usr",
        "--read",
        "/etc",
        "--read",
        "/proc/self",
        "--read",
        "/dev/urandom",
        "--read",
        "/dev/random",
    ]
    for path in extra_read_only:
        result.extend(["--read", str(path.resolve())])
    for port in allow_connect_ports:
        result.extend(["--allow-connect-port", str(int(port))])
    for key, value in (env or {}).items():
        result.extend(["--env", f"{key}={value}"])
    result.extend(["--", *command])
    return result


def _compact_message_size(message: dict[str, Any]) -> int:
    return len(json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def compact_chat_messages(  # noqa: PLR0912
    messages: list[dict[str, Any]],
    *,
    threshold_chars: int,
    tail_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep immutable instructions and complete recent tool-call rounds.

    Character budgets are deliberately deterministic and tokenizer-free so the
    isolated relay can use the same policy in every runtime.  The audit calls
    them characters, never model tokens.  Any unfamiliar linkage fails open.
    """
    if threshold_chars <= 0 or tail_chars <= 0:
        raise ValueError("compaction threshold and tail must be positive")
    if tail_chars >= threshold_chars:
        raise ValueError("compaction tail must be smaller than threshold")
    if not messages or any(not isinstance(message, dict) for message in messages):
        return messages, {"compacted": False, "reason": "invalid_messages"}
    original_chars = sum(_compact_message_size(message) for message in messages)
    if original_chars <= threshold_chars:
        return messages, {
            "compacted": False,
            "reason": "below_threshold",
            "original_message_count": len(messages),
            "retained_message_count": len(messages),
            "original_message_chars": original_chars,
            "retained_message_chars": original_chars,
            "dropped_indices": [],
        }

    mandatory = {
        index
        for index, message in enumerate(messages)
        if str(message.get("role", "")) in {"system", "developer", "user"}
    }
    units: list[list[int]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role = str(message.get("role", ""))
        if role == "tool":
            return messages, {
                "compacted": False,
                "reason": "orphan_tool_message",
                "original_message_count": len(messages),
                "original_message_chars": original_chars,
            }
        unit = [index]
        tool_calls = message.get("tool_calls") if role == "assistant" else None
        if tool_calls is not None:
            if not isinstance(tool_calls, list) or not tool_calls:
                return messages, {
                    "compacted": False,
                    "reason": "invalid_tool_calls",
                    "original_message_count": len(messages),
                    "original_message_chars": original_chars,
                }
            call_ids = {
                str(call.get("id")) for call in tool_calls if isinstance(call, dict) and call.get("id") is not None
            }
            if len(call_ids) != len(tool_calls):
                return messages, {
                    "compacted": False,
                    "reason": "invalid_tool_call_ids",
                    "original_message_count": len(messages),
                    "original_message_chars": original_chars,
                }
            seen_results: set[str] = set()
            cursor = index + 1
            while cursor < len(messages) and str(messages[cursor].get("role", "")) == "tool":
                tool_call_id = messages[cursor].get("tool_call_id")
                if tool_call_id is None or str(tool_call_id) not in call_ids:
                    return messages, {
                        "compacted": False,
                        "reason": "mismatched_tool_result",
                        "original_message_count": len(messages),
                        "original_message_chars": original_chars,
                    }
                if str(tool_call_id) in seen_results:
                    return messages, {
                        "compacted": False,
                        "reason": "duplicate_tool_result",
                        "original_message_count": len(messages),
                        "original_message_chars": original_chars,
                    }
                seen_results.add(str(tool_call_id))
                unit.append(cursor)
                cursor += 1
            if seen_results != call_ids:
                return messages, {
                    "compacted": False,
                    "reason": "incomplete_tool_round",
                    "original_message_count": len(messages),
                    "original_message_chars": original_chars,
                }
            index = cursor
        else:
            index += 1
        units.append(unit)

    retained = set(mandatory)
    tail_used = 0
    for unit in reversed(units):
        remaining = [item for item in unit if item not in mandatory]
        if not remaining:
            continue
        unit_chars = sum(_compact_message_size(messages[item]) for item in remaining)
        retained.update(unit)
        tail_used += unit_chars
        # Keep a contiguous suffix.  The oldest included complete unit may
        # cross the budget; splitting or skipping it would orphan the state
        # needed by a newer assistant message.
        if tail_used >= tail_chars:
            break

    retained_indices = sorted(retained)
    dropped_indices = [item for item in range(len(messages)) if item not in retained]
    if not dropped_indices:
        return messages, {
            "compacted": False,
            "reason": "nothing_safe_to_drop",
            "original_message_count": len(messages),
            "retained_message_count": len(messages),
            "original_message_chars": original_chars,
            "retained_message_chars": original_chars,
            "dropped_indices": [],
        }
    compacted = [messages[item] for item in retained_indices]
    retained_chars = sum(_compact_message_size(message) for message in compacted)
    return compacted, {
        "compacted": True,
        "reason": "prefix_and_recent_tool_rounds",
        "original_message_count": len(messages),
        "retained_message_count": len(compacted),
        "original_message_chars": original_chars,
        "retained_message_chars": retained_chars,
        "dropped_indices": dropped_indices,
        "retained_indices": retained_indices,
        "tail_chars": tail_chars,
        "threshold_chars": threshold_chars,
    }


def rewrite_chat_completions_http_request(
    request: bytes,
    *,
    threshold_chars: int,
    tail_chars: int,
    sampling_seed: int | None = None,
) -> tuple[bytes, dict[str, Any] | None]:
    """Rewrite one framed chat-completions request and force one request/connection."""
    delimiter = b"\r\n\r\n"
    if delimiter not in request:
        return request, None
    raw_headers, body = request.split(delimiter, 1)
    try:
        lines = raw_headers.decode("latin-1").split("\r\n")
        method, path, version = lines[0].split(" ", 2)
    except (ValueError, UnicodeDecodeError):
        return request, None
    if method.upper() != "POST" or not path.rstrip("/").endswith("/chat/completions"):
        return request, None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return request, {
            "compacted": False,
            "reason": "invalid_json",
            "path": path,
            "request_sha256": hashlib.sha256(request).hexdigest(),
        }
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return request, {
            "compacted": False,
            "reason": "missing_messages",
            "path": path,
            "request_sha256": hashlib.sha256(request).hexdigest(),
        }
    if threshold_chars > 0:
        compacted, event = compact_chat_messages(
            messages,
            threshold_chars=threshold_chars,
            tail_chars=tail_chars,
        )
    else:
        compacted, event = messages, {"compacted": False, "reason": "disabled"}
    if event.get("compacted") or sampling_seed is not None:
        payload = dict(payload)
        payload["messages"] = compacted
        if sampling_seed is not None:
            payload["seed"] = sampling_seed
        rewritten_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    else:
        rewritten_body = body
    rewritten_headers = [f"{method} {path} {version}"]
    for line in lines[1:]:
        if ":" not in line:
            continue
        name = line.split(":", 1)[0].strip().lower()
        if name in {"content-length", "connection", "transfer-encoding"}:
            continue
        rewritten_headers.append(line)
    rewritten_headers.extend([f"Content-Length: {len(rewritten_body)}", "Connection: close"])
    rewritten = "\r\n".join(rewritten_headers).encode("latin-1") + delimiter + rewritten_body
    event = dict(event)
    event.update(
        {
            "path": path,
            "sampling_seed": sampling_seed,
            "original_body_sha256": hashlib.sha256(body).hexdigest(),
            "forwarded_body_sha256": hashlib.sha256(rewritten_body).hexdigest(),
            "original_request_bytes": len(request),
            "forwarded_request_bytes": len(rewritten),
        }
    )
    return rewritten, event


class LocalModelRelay:
    """Relay a sandbox-visible Unix socket to a host loopback endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        context_compaction_threshold_chars: int = 0,
        context_compaction_tail_chars: int = 0,
        context_compaction_log: Path | None = None,
        atomic_commit_handler: Callable[[bytes], dict[str, Any]] | None = None,
    ):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"sandbox requires a loopback HTTP endpoint, got {base_url!r}")
        if context_compaction_threshold_chars < 0:
            raise ValueError("context compaction threshold must be non-negative")
        if context_compaction_tail_chars < 0:
            raise ValueError("context compaction tail must be non-negative")
        if bool(context_compaction_threshold_chars) != bool(context_compaction_tail_chars):
            raise ValueError("context compaction threshold and tail must be enabled together")
        if context_compaction_threshold_chars and context_compaction_tail_chars >= context_compaction_threshold_chars:
            raise ValueError("context compaction tail must be smaller than the threshold")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.context_compaction_threshold_chars = int(context_compaction_threshold_chars)
        self.context_compaction_tail_chars = int(context_compaction_tail_chars)
        self.context_compaction_log = context_compaction_log
        self.atomic_commit_handler = atomic_commit_handler
        self._context_compaction_log_lock = threading.Lock()
        self.directory: Path | None = None
        self.socket_path: Path | None = None
        self.listener: socket.socket | None = None
        self.commit_socket_path: Path | None = None
        self.commit_listener: socket.socket | None = None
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

    @staticmethod
    def _read_initial_http_request(client: socket.socket) -> tuple[bytes, bool]:
        """Read one Content-Length request, or return a lossless fail-open prefix."""
        buffer = bytearray()
        delimiter = b"\r\n\r\n"
        while delimiter not in buffer and len(buffer) <= 1024 * 1024:
            chunk = client.recv(1024 * 1024)
            if not chunk:
                return bytes(buffer), False
            buffer.extend(chunk)
        if delimiter not in buffer:
            return bytes(buffer), False
        raw_headers, body_prefix = bytes(buffer).split(delimiter, 1)
        try:
            header_lines = raw_headers.decode("latin-1").split("\r\n")
            headers = {}
            for line in header_lines[1:]:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
            if "chunked" in headers.get("transfer-encoding", "").lower():
                return bytes(buffer), False
            content_length = int(headers.get("content-length", ""))
        except (ValueError, UnicodeDecodeError):
            return bytes(buffer), False
        if content_length < 0 or content_length > 256 * 1024 * 1024:
            return bytes(buffer), False
        while len(body_prefix) < content_length:
            chunk = client.recv(min(1024 * 1024, content_length - len(body_prefix)))
            if not chunk:
                return raw_headers + delimiter + body_prefix, False
            body_prefix += chunk
        if len(body_prefix) != content_length:
            # Pipelined bytes are deliberately left untouched.  The relay will
            # not risk rewriting a request it cannot frame exactly.
            return raw_headers + delimiter + body_prefix, False
        return raw_headers + delimiter + body_prefix, True

    def _write_context_compaction_event(self, event: dict[str, Any]) -> None:
        if self.context_compaction_log is None:
            return
        line = json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
        with self._context_compaction_log_lock:
            self.context_compaction_log.parent.mkdir(parents=True, exist_ok=True)
            with self.context_compaction_log.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _handle(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            client.settimeout(30.0)
            request, complete = self._read_initial_http_request(client)
            client.settimeout(None)
            forwarded = request
            event: dict[str, Any] | None = None
            configured_seed = os.environ.get("ARC_OPENCODE_SAMPLING_SEED")
            if complete and (self.context_compaction_threshold_chars or configured_seed is not None):
                forwarded, event = rewrite_chat_completions_http_request(
                    request,
                    threshold_chars=self.context_compaction_threshold_chars,
                    tail_chars=self.context_compaction_tail_chars,
                    sampling_seed=int(configured_seed) if configured_seed is not None else None,
                )
            upstream = socket.create_connection((self.host, self.port), timeout=30.0)
            upstream.settimeout(None)
            upstream.sendall(forwarded)
            if event is not None:
                self._write_context_compaction_event(event)
            self._relay(client, upstream)
            upstream = None
        except OSError:
            with contextlib.suppress(OSError):
                client.close()
        finally:
            if upstream is not None:
                with contextlib.suppress(OSError):
                    upstream.close()

    def _accept(self) -> None:
        assert self.listener is not None
        while not self.stop.is_set():
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            thread = threading.Thread(target=self._handle, args=(client,), daemon=True)
            thread.start()
            self.threads.append(thread)

    def _handle_commit(self, client: socket.socket) -> None:
        response: dict[str, Any]
        try:
            client.settimeout(30.0)
            body = bytearray()
            while b"\n" not in body:
                chunk = client.recv(1024 * 1024)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > 1024 * 1024:
                    raise ValueError("atomic commit request exceeds one MiB")
            if b"\n" not in body:
                raise ValueError("atomic commit request lacks newline terminator")
            raw_request, trailing = bytes(body).split(b"\n", 1)
            if trailing:
                raise ValueError("atomic commit request has trailing bytes")
            payload = json.loads(raw_request)
            source = payload.get("source") if isinstance(payload, dict) else None
            if not isinstance(source, str) or not source:
                raise ValueError("atomic commit request lacks non-empty source")
            if self.atomic_commit_handler is None:
                raise RuntimeError("atomic commit handler is unavailable")
            response = self.atomic_commit_handler(source.encode("utf-8"))
            if not isinstance(response, dict):
                raise TypeError("atomic commit handler returned a non-object")
        except Exception as exc:  # return a bounded tool error, never kill the model relay
            response = {
                "status": "VERIFIER_ERROR",
                "error": f"{type(exc).__name__}: {exc}"[:2000],
            }
        with contextlib.suppress(OSError):
            client.sendall(json.dumps(response, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        with contextlib.suppress(OSError):
            client.close()

    def _accept_commit(self) -> None:
        assert self.commit_listener is not None
        while not self.stop.is_set():
            try:
                client, _ = self.commit_listener.accept()
            except OSError:
                return
            thread = threading.Thread(target=self._handle_commit, args=(client,), daemon=True)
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
        if self.atomic_commit_handler is not None:
            self.commit_socket_path = self.directory / "commit.sock"
            self.commit_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.commit_listener.bind(str(self.commit_socket_path))
            os.chmod(self.commit_socket_path, 0o600)
            self.commit_listener.listen(32)
            commit_thread = threading.Thread(target=self._accept_commit, daemon=True)
            commit_thread.start()
            self.threads.append(commit_thread)
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop.set()
        if self.listener is not None:
            with contextlib.suppress(OSError):
                self.listener.close()
        if self.commit_listener is not None:
            with contextlib.suppress(OSError):
                self.commit_listener.close()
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
        "/opt/opencode",
        "run",
        "--pure",
        "--dir",
        "/workspace",
        "--model",
        model,
        "--variant",
        variant,
        "--auto",
        "--format",
        "json",
        "--title",
        f"arc-{scratch_dir.name}",
    ]
    if session_id:
        command.extend(["--session", session_id])
    command.append(prompt)
    sandbox_command = [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
    ]
    if network_mode == "isolated":
        sandbox_command.append("--unshare-net")
    sandbox_command.extend(
        [
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--symlink",
            "usr/sbin",
            "/sbin",
            "--ro-bind",
            "/etc",
            "/etc",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/opt",
            "--ro-bind",
            str(Path(opencode_bin).resolve()),
            "/opt/opencode",
            "--dir",
            "/workspace",
            "--bind",
            str(scratch_dir.resolve()),
            "/workspace",
            "--clearenv",
            "--setenv",
            "HOME",
            "/workspace/.home",
            "--setenv",
            "XDG_CONFIG_HOME",
            "/workspace/.config",
            "--setenv",
            "XDG_DATA_HOME",
            "/workspace/.local/share",
            "--setenv",
            "XDG_CACHE_HOME",
            "/workspace/.cache",
            "--setenv",
            "PATH",
            "/usr/bin:/bin:/opt",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "NO_PROXY",
            "127.0.0.1,localhost",
            "--chdir",
            "/workspace",
        ]
    )
    if network_mode == "isolated":
        assert relay_dir is not None
        bridge_position = sandbox_command.index("--clearenv")
        sandbox_command[bridge_position:bridge_position] = [
            "--dir",
            "/bridge",
            "--bind",
            str(relay_dir.resolve()),
            "/bridge",
        ]
        sandbox_command.extend(
            [
                "/usr/bin/python3",
                "/workspace/.sandbox/loopback_proxy.py",
                "--unix-path",
                "/bridge/model.sock",
                "--port",
                str(port),
                "--",
                *command,
            ]
        )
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
            raise PermissionError(f"PRoot Python runtime directory is owned by sandbox identity: {directory_path}")
        if _identity_can_write(directory_path, uid=uid, gids=gids):
            raise PermissionError(f"PRoot Python runtime directory is writable by sandbox identity: {directory_path}")
        for name in [*names, *filenames]:
            candidate = directory_path / name
            if candidate.is_symlink():
                try:
                    target = candidate.resolve(strict=True)
                except OSError as exc:
                    raise RuntimeError(f"PRoot Python runtime contains an unresolved symlink: {candidate}") from exc
                if not _path_is_within(target, prefix):
                    raise ValueError(f"PRoot Python runtime symlink escapes its prefix: {candidate} -> {target}")
                continue
            if candidate.stat().st_uid == uid:
                raise PermissionError(f"PRoot Python runtime path is owned by sandbox identity: {candidate}")
            if _identity_can_write(candidate, uid=uid, gids=gids):
                raise PermissionError(f"PRoot Python runtime path is writable by sandbox identity: {candidate}")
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
        raise ValueError(f"PRoot trusted Python binary must resolve inside its prefix: {executable}")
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
            raise PermissionError(f"dropped PRoot identity cannot traverse workspace parent: {current}")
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
            "--reuid",
            str(nobody.pw_uid),
            "--regid",
            str(nobody.pw_gid),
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
            raise PermissionError(f"PRoot Python executable is owned by sandbox identity: {python_executable}")
        if _identity_can_write(python_executable, uid=tracee_uid, gids=tracee_gids):
            raise PermissionError(f"PRoot Python executable is writable by sandbox identity: {python_executable}")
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
    stop_watch_path: Path | None = None,
    stop_validator: Callable[[bytes], bool] | None = None,
    max_steps: int | None = None,
    max_unmodified_steps: int | None = None,
    unmodified_watch_sha256: str | None = None,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    proot_allow_bash: bool = False,
    proot_python_bin: str | Path | None = None,
    proot_python_prefix: str | Path | None = None,
    context_compaction_threshold_chars: int = 0,
    context_compaction_tail_chars: int = 0,
    atomic_commit_handler: Callable[[bytes], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    if _OPENCODE_SHUTDOWN.is_set():
        raise RuntimeError("OpenCode evaluator is shutting down")
    variant = str(variant).strip()
    if not variant:
        raise ValueError("OpenCode variant must be non-empty")
    if max_steps is not None and int(max_steps) <= 0:
        raise ValueError("max_steps must be a positive integer when supplied")
    if max_unmodified_steps is not None and int(max_unmodified_steps) <= 0:
        raise ValueError("max_unmodified_steps must be a positive integer when supplied")
    if max_unmodified_steps is not None and stop_watch_path is None:
        raise ValueError("max_unmodified_steps requires a stop_watch_path")
    if unmodified_watch_sha256 is not None and max_unmodified_steps is None:
        raise ValueError("unmodified_watch_sha256 requires max_unmodified_steps")
    if context_compaction_threshold_chars < 0 or context_compaction_tail_chars < 0:
        raise ValueError("context compaction budgets must be non-negative")
    if bool(context_compaction_threshold_chars) != bool(context_compaction_tail_chars):
        raise ValueError("context compaction threshold and tail must be enabled together")
    if context_compaction_threshold_chars and context_compaction_tail_chars >= context_compaction_threshold_chars:
        raise ValueError("context compaction tail must be smaller than the threshold")
    if context_compaction_threshold_chars and (not sandbox or sandbox_network_mode != "isolated"):
        raise ValueError("context compaction requires the isolated model relay")
    if atomic_commit_handler is not None and (not sandbox or sandbox_network_mode != "isolated"):
        raise ValueError("atomic commit requires the isolated model relay")
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    context_compaction_log = sandbox_dir / "context_compaction.jsonl"
    relay_context: Any = contextlib.nullcontext(None)
    if sandbox_network_mode not in {"isolated", "host", "landlock", "proot"}:
        raise ValueError(f"unsupported sandbox network mode: {sandbox_network_mode!r}")
    if sandbox and sandbox_network_mode == "proot":
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("PRoot shares the outer offline network and requires a loopback HTTP model endpoint")
    if sandbox and sandbox_network_mode == "isolated":
        parsed = urlparse(base_url)
        port = parsed.port or 80
        relay_context = LocalModelRelay(
            base_url,
            context_compaction_threshold_chars=context_compaction_threshold_chars,
            context_compaction_tail_chars=context_compaction_tail_chars,
            context_compaction_log=(context_compaction_log if context_compaction_threshold_chars else None),
            atomic_commit_handler=atomic_commit_handler,
        )
    elif not sandbox:
        command = [
            opencode_bin,
            "run",
            "--pure",
            "--dir",
            str(scratch_dir),
            "--model",
            model,
            "--variant",
            variant,
            "--auto",
            "--format",
            "json",
            "--title",
            f"arc-{scratch_dir.name}",
        ]
        if session_id:
            command.extend(["--session", session_id])
        command.append(prompt)
    raw_stdout = sandbox_dir / "opencode.raw.stdout"
    raw_stderr = sandbox_dir / "opencode.raw.stderr"
    stopped_after_artifact = False
    stopped_after_step_cap = False
    stopped_after_unmodified_step_cap = False
    stop_reason: str | None = None
    timed_out = False
    observed_steps = 0
    initial_watch_sha256 = unmodified_watch_sha256
    if (
        max_unmodified_steps is not None
        and initial_watch_sha256 is None
        and stop_watch_path is not None
        and stop_watch_path.is_file()
    ):
        initial_watch_sha256 = hashlib.sha256(stop_watch_path.read_bytes()).hexdigest()
    proot_stage_bash_allowed = False
    with relay_context as relay:
        if sandbox:
            parsed = urlparse(base_url)
            port = parsed.port or 80
            if sandbox_network_mode == "landlock":
                for relative in (".home", ".cache", ".local/share", ".config", ".tmp"):
                    (scratch_dir / relative).mkdir(parents=True, exist_ok=True)
                agent_command = [
                    str(Path(opencode_bin).resolve()),
                    "run",
                    "--pure",
                    "--dir",
                    str(scratch_dir),
                    "--model",
                    model,
                    "--variant",
                    variant,
                    "--auto",
                    "--format",
                    "json",
                    "--title",
                    f"arc-{scratch_dir.name}",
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
                        # Use only interpreters admitted by the Landlock read
                        # policy. Host Conda paths may lead PATH but remain
                        # intentionally unreadable inside the sandbox.
                        "PATH": "/usr/bin:/bin",
                        "HOME": str(scratch_dir / ".home"),
                        "XDG_CONFIG_HOME": str(scratch_dir / ".config"),
                        "XDG_DATA_HOME": str(scratch_dir / ".local/share"),
                        "XDG_CACHE_HOME": str(scratch_dir / ".cache"),
                        "TMPDIR": str(scratch_dir / ".tmp"),
                        "TMP": str(scratch_dir / ".tmp"),
                        "TEMP": str(scratch_dir / ".tmp"),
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
                    "/opt/opencode",
                    "run",
                    "--pure",
                    "--dir",
                    "/workspace",
                    "--model",
                    model,
                    "--variant",
                    variant,
                    "--auto",
                    "--format",
                    "json",
                    "--title",
                    f"arc-{scratch_dir.name}",
                ]
                if session_id:
                    agent_command.extend(["--session", session_id])
                agent_command.append(prompt + "\n\n" + proot_tool_notice(shell_allowed=proot_stage_bash_allowed))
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
                watched_state: tuple[int, int] | None = None
                watched_stable_since: float | None = None
                last_validated_sha256: str | None = None
                event_scan_offset = 0
                event_scan_fragment = b""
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
                            stop_reason = "artifact"
                            os.killpg(process.pid, signal.SIGTERM)
                            break
                    if stop_watch_path is not None and stop_validator is not None and stop_watch_path.is_file():
                        watched_stat = stop_watch_path.stat()
                        current_watched_state = (
                            watched_stat.st_size,
                            watched_stat.st_mtime_ns,
                        )
                        if watched_stat.st_size > 2 and current_watched_state == watched_state:
                            watched_stable_since = watched_stable_since or now
                        else:
                            watched_state = current_watched_state
                            watched_stable_since = now
                        if watched_stable_since is not None and now - watched_stable_since >= 0.75:
                            source = stop_watch_path.read_bytes()
                            source_sha256 = hashlib.sha256(source).hexdigest()
                            if source_sha256 != last_validated_sha256:
                                last_validated_sha256 = source_sha256
                                try:
                                    validator_passed = stop_validator(source)
                                except Exception:  # fail open; the stage timeout remains authoritative
                                    validator_passed = False
                                if validator_passed:
                                    stopped_after_artifact = True
                                    stop_reason = "validated_watch"
                                    os.killpg(process.pid, signal.SIGTERM)
                                    break
                    if max_steps is not None or max_unmodified_steps is not None:
                        (
                            new_steps,
                            event_scan_offset,
                            event_scan_fragment,
                        ) = read_new_opencode_step_finishes(
                            raw_stdout,
                            offset=event_scan_offset,
                            fragment=event_scan_fragment,
                        )
                        observed_steps += new_steps
                        if (
                            new_steps > 0
                            and max_unmodified_steps is not None
                            and observed_steps >= int(max_unmodified_steps)
                            and stop_watch_path is not None
                            and stop_watch_path.is_file()
                        ):
                            with contextlib.suppress(OSError):
                                current_sha256 = hashlib.sha256(stop_watch_path.read_bytes()).hexdigest()
                                if initial_watch_sha256 is not None and current_sha256 == initial_watch_sha256:
                                    stopped_after_unmodified_step_cap = True
                                    stop_reason = "unmodified_step_cap"
                                    os.killpg(process.pid, signal.SIGTERM)
                                    break
                        if max_steps is not None and observed_steps >= int(max_steps):
                            stopped_after_step_cap = True
                            stop_reason = "step_cap"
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
    elif returncode != 0 and not (
        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap
    ):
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
            "sandbox_network_policy": (PROOT_NETWORK_POLICY if sandbox and sandbox_network_mode == "proot" else None),
            "sandbox_arbitrary_shell_allowed": (
                proot_stage_bash_allowed if sandbox and sandbox_network_mode == "proot" else True
            ),
            "stopped_after_artifact": stopped_after_artifact,
            "stopped_after_step_cap": stopped_after_step_cap,
            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,
            "stop_reason": stop_reason,
            "max_steps": int(max_steps) if max_steps is not None else None,
            "max_unmodified_steps": (int(max_unmodified_steps) if max_unmodified_steps is not None else None),
            "unmodified_watch_sha256": initial_watch_sha256,
            "observed_steps_at_stop": observed_steps,
            "timed_out": timed_out,
            "event_log": str(event_log),
            "stderr_log": str(stderr_log),
            "context_compaction": {
                "enabled": bool(context_compaction_threshold_chars),
                "threshold_chars": int(context_compaction_threshold_chars),
                "tail_chars": int(context_compaction_tail_chars),
                "log": (str(context_compaction_log) if context_compaction_threshold_chars else None),
            },
            "usage": usage,
            "error": stage_error,
        },
        content,
        trace
        or [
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
