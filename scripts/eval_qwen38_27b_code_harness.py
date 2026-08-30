#!/usr/bin/env python3
"""OpenCode-style file/test harness for Qwen3.8-27B ARC evaluation.

Gives the model a seeded workspace (solver.py, tests.py, README) and coding-agent
tools (read/write/edit/bash/python). After the session, the host executes
solver.transform and commit_candidate so a passing program is scored even if the
model never pasted a JSON grid.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_scripts_dir = str(ROOT / "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

import eval_qwen38_27b_arc15_hard10_inspect_fast as base  # noqa: E402
from qwen38_arc_session_report import write_report  # noqa: E402
from src.modules.arc_tools import GEOM_TRANSFORMS  # noqa: E402

HARD10_TASK_IDS = list(base.HARD10_TASK_IDS)
HARD11_TASK_IDS = [
    "task_8",
    "task_15",
    "task_17",
    "task_27",
    "task_28",
    "task_32",
    "task_35",
    "task_37",
    "task_38",
    "task_41",
    "task_49",
]
HOLDOUT_FAST10_TASK_IDS = [
    "16de56c4",
    "53fb4810",
    "dd6b8c4b",
    "d35bdbdc",
    "8f215267",
    "abc82100",
    "221dfab4",
    "b6f77b65",
    "247ef758",
    "581f7754",
]
HOLDOUT_CHALLENGES = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
HOLDOUT_SOLUTIONS = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
LOCAL_MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"
_BASE_EXECUTE_TOOL_CALL = base.execute_tool_call

SYSTEM_PROMPT = """You are a coding agent solving an ARC-AGI grid puzzle in a local workspace.
Each color is an integer 0-9. The same transform maps every training input to its output.

The training examples and test input are in the user message and in README.md.

The only scored submission is `def transform(grid)` written to solver.py.
A function that exists only in the Python REPL is not a submission, even if every
training pair matches there. After a REPL match, write the function to solver.py
and run `python3 tests.py`.

Workspace files:
- README.md / arc_data.json: task data
- solver.py: implement `def transform(grid) -> list[list[int]]` here
- tests.py: `python3 tests.py` checks every training pair

Tools: read_file, write_file, edit_file, bash (prefer `python3 tests.py`),
and run_python (persistent REPL with TRAIN, TEST_INPUT, verify_rule).

Evaluation isolation rules:
- Use only files inside the provided workspace.
- Do not search for task IDs, evaluation data, checkpoints, prior runs, or solutions.
- Do not use the internet or any external service. The model endpoint is local.

Solving loop:
1. Inspect the training pairs (already below; README.md is the same data).
2. Write transform() in solver.py.
3. Run `python3 tests.py` and repair from the mismatch report.
4. Run `python3 tests.py`. If it fails, repair. If it passes, try one simpler
   alternative that also fits every training pair; keep the simpler one.
5. Stop after that check. Do not paste large grids into chat.
"""

USER_PROMPT = (
    "Solve the ARC task below. Write transform(grid) to solver.py and iterate "
    "with `python3 tests.py` until every training pair matches. Do not leave the "
    "answer only in the Python REPL. Use only the supplied workspace; do not search "
    "outside it or use the internet. After a few inspections, write a candidate to "
    "solver.py and run python3 tests.py; do not inspect for a long time without a file."
)

MATCH_NUDGE_PROMPT = (
    "Training pairs matched in the REPL, but solver.py is still unimplemented. "
    "Write the working transform to solver.py now and run python3 tests.py. "
    "Do not keep iterating only in run_python."
)

INSPECT_NUDGE_PROMPT = (
    "You have been inspecting in run_python without writing solver.py. "
    "Define def transform(grid) in solver.py now and run python3 tests.py. "
    "A helper like transform_object is not scored unless transform(grid) uses it."
)

FAIL_NUDGE_PROMPT = (
    "python3 tests.py failed. Edit solver.py from the mismatch report and run "
    "python3 tests.py again. Do not keep debugging only in run_python."
)

PASS_NUDGE_PROMPT = (
    "Training pairs passed, but an overfit rule can still miss the test. "
    "Search for one simpler alternative transform that also fits every training "
    "pair. If you find one, write it to solver.py and run python3 tests.py. "
    "If the current rule is already the simplest, stop."
)

SOLVER_STUB = '''"""Implement the ARC transform for this task."""


def transform(grid):
    """Return the output grid for a single input grid (list of list of ints)."""
    raise NotImplementedError("implement transform(grid)")
'''

TESTS_TEMPLATE = r'''"""Training-pair tests for solver.transform. Gold test output is not available."""
import json
import os
import sys
from pathlib import Path

ARC_ROOT = Path(os.environ.get("ARC_RUNTIME_ROOT", r"__ARC_ROOT__"))
sys.path.insert(0, str(ARC_ROOT))
from src.modules.arc_tools import airv_predict, to_list, verify_rule
from solver import transform

data = json.loads(Path("arc_data.json").read_text())
TRAIN = data["train"]
TEST_INPUT = data["test_input"]
ok, report = verify_rule(transform, TRAIN, check_geom=True)
print(report)
if not ok:
    raise SystemExit("training verification failed")
direct = to_list(transform(TEST_INPUT))
airv = airv_predict(transform, TEST_INPUT, TRAIN)
print("CANDIDATE_BASE_OK=true")
print("CANDIDATE_NAME=solver.py")
print("CANDIDATE_PRED=" + json.dumps(direct, separators=(",", ":")))
print("CANDIDATE_ATTEMPT_1=" + json.dumps(airv.get("attempt_1") or direct, separators=(",", ":")))
print("CANDIDATE_ATTEMPT_2=" + json.dumps(airv.get("attempt_2") or airv.get("attempt_1") or direct, separators=(",", ":")))
'''


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


HARNESS_TOOLS = [
    _tool("read_file", "Read a workspace file.", {"path": {"type": "string"}}, ["path"]),
    _tool(
        "write_file",
        "Write a workspace file. Creates parent directories.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    _tool(
        "edit_file",
        "Replace the first occurrence of old_string with new_string in a workspace file.",
        {
            "path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
        },
        ["path", "old_string", "new_string"],
    ),
    _tool(
        "bash",
        "Run a shell command in the workspace. Prefer `python3 tests.py`.",
        {"command": {"type": "string"}},
        ["command"],
    ),
    base.RUN_PYTHON_TOOL,
]


def resolve_workspace_path(scratch_dir: Path, raw_path: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path is required")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = scratch_dir / candidate
    resolved = candidate.resolve()
    root = scratch_dir.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"path escapes workspace: {raw_path}")
    return resolved


def seed_code_workspace(
    task: dict[str, Any],
    test_index: int,
    scratch_dir: Path,
    *,
    base_url: str,
    model_id: str,
) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    base.setup_tool_environment(task, test_index, scratch_dir)
    (scratch_dir / "README.md").write_text(
        "# ARC workspace\n\n"
        "Implement `transform(grid)` in `solver.py` and run `python3 tests.py`.\n\n"
        + base.build_user_prompt(task, test_index)
        + "\n"
    )
    solver_path = scratch_dir / "solver.py"
    if not solver_path.exists():
        solver_path.write_text(SOLVER_STUB)
    (scratch_dir / "tests.py").write_text(TESTS_TEMPLATE.replace("__ARC_ROOT__", str(ROOT)))
    (scratch_dir / "opencode.json").write_text(
        json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "model": f"llama.cpp/{model_id}",
                "provider": {
                    "llama.cpp": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "llama-server (local)",
                        "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                        "models": {
                            model_id: {
                                "name": "Qwen3.8-27B UD-Q4_K_XL",
                                "limit": {"context": 49152, "output": 24576},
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
        + "\n"
    )


def execute_file_tool(name: str, args: dict[str, Any], scratch_dir: Path) -> str:
    path = resolve_workspace_path(scratch_dir, str(args.get("path") or ""))
    if name == "read_file":
        if not path.is_file():
            return f"File not found: {path.relative_to(scratch_dir.resolve())}"
        return path.read_text()
    if name == "write_file":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(args.get("content") or ""))
        return f"wrote {path.relative_to(scratch_dir.resolve())}"
    if name == "edit_file":
        old = str(args.get("old_string") or "")
        new = str(args.get("new_string") or "")
        if not path.is_file():
            return f"File not found: {path.relative_to(scratch_dir.resolve())}"
        text = path.read_text()
        if old not in text:
            return "edit failed: old_string not found"
        path.write_text(text.replace(old, new, 1))
        return f"edited {path.relative_to(scratch_dir.resolve())}"
    return f"Unknown file tool '{name}'"


def execute_bash(command: str, scratch_dir: Path, timeout_s: float = 30.0) -> str:
    if not isinstance(command, str) or not command.strip():
        return "Missing command"
    if command.strip().startswith("python ") or command.strip() == "python":
        command = "python3" + command.strip()[6:]
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(scratch_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "PYTHONPATH": str(ROOT), "ARC_ROOT": str(ROOT)},
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout_s}s"
    out = (completed.stdout or "").strip()
    err = (completed.stderr or "").strip()
    if completed.returncode != 0:
        return base._cap_tool_output(
            f"exit={completed.returncode}\n{out}\n{err}".strip()
        )
    return base._cap_tool_output(out or err or "(no output)")


def execute_harness_tool(
    call: dict[str, Any],
    scratch_dir: Path,
    root_path: Path,
    session: base.PersistentPythonSession | None = None,
) -> str:
    func = call.get("function") or {}
    name = func.get("name")
    args_str = func.get("arguments") or "{}"
    try:
        args = json.loads(args_str) if isinstance(args_str, str) else args_str
    except Exception as exc:  # noqa: BLE001
        return f"Invalid JSON arguments: {exc}"
    if not isinstance(args, dict):
        args = {}
    if name in {"read_file", "write_file", "edit_file"}:
        try:
            return execute_file_tool(name, args, scratch_dir)
        except Exception as exc:  # noqa: BLE001
            return f"{name} error: {exc}"
    if name == "bash":
        return execute_bash(str(args.get("command") or ""), scratch_dir)
    return _BASE_EXECUTE_TOOL_CALL(call, scratch_dir, root_path, session=session)


def load_solver_source(scratch_dir: Path) -> str | None:
    path = scratch_dir / "solver.py"
    if not path.is_file():
        return None
    text = path.read_text()
    if "def transform" not in text:
        return None
    return text


def solver_source_is_stub(source: str | None) -> bool:
    if source is None:
        return True
    return "NotImplementedError" in source


def auto_submit_solver(session: base.PersistentPythonSession, scratch_dir: Path) -> str:
    live = session.run(
        "try:\n"
        "    _fn = transform\n"
        "except NameError:\n"
        "    print('CANDIDATE_BASE_OK=false')\n"
        "    print('CANDIDATE_ERROR=no transform in session')\n"
        "else:\n"
        "    commit_candidate(_fn, name='session')\n"
    )
    if "CANDIDATE_BASE_OK=true" in live:
        return "AUTO_SUBMIT=true\nAUTO_SUBMIT_SOURCE=session\n" + live
    source = load_solver_source(scratch_dir)
    if solver_source_is_stub(source):
        return (
            "AUTO_SUBMIT=true\nAUTO_SUBMIT_SOURCE=none\n"
            + live
            + "\nAUTO_SUBMIT_ERROR=no live or file transform"
        )
    output = session.run(str(source) + "\ncommit_candidate(transform, name='solver.py')\n")
    return "AUTO_SUBMIT=true\nAUTO_SUBMIT_SOURCE=solver.py\n" + output


def build_harness_user_prompt(task: dict[str, Any], test_index: int) -> str:
    return USER_PROMPT + "\n\n" + base.build_user_prompt(task, test_index)


def run_native_agent(
    base_url: str,
    scratch_dir: Path,
    root_path: Path,
    session: base.PersistentPythonSession,
    *,
    task_id_info: str,
    user_prompt: str,
    max_tokens: int,
    timeout_s: float,
    reasoning_effort: str,
    intermediate_budget: int,
    max_tool_rounds: int,
    seed: int | None = None,
) -> tuple[dict[str, Any], str, str, dict[str, Any], list[dict[str, Any]]]:
    original = base.execute_tool_call
    base.execute_tool_call = execute_harness_tool
    try:
        return base.run_chat_with_tools(
            base_url,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            scratch_dir,
            root_path,
            task_id_info=task_id_info,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            reasoning_effort=reasoning_effort,
            intermediate_budget=intermediate_budget,
            final_budget=0,
            seed=seed,
            tools=HARNESS_TOOLS,
            max_tool_rounds=max_tool_rounds,
            session=session,
            force_tool_on_empty_turn=True,
            empty_turn_prompt=base.DEFAULT_EMPTY_TURN_PROMPT,
            match_nudge_prompt=MATCH_NUDGE_PROMPT,
            inspect_nudge_prompt=INSPECT_NUDGE_PROMPT,
            fail_nudge_prompt=FAIL_NUDGE_PROMPT,
            pass_nudge_prompt=PASS_NUDGE_PROMPT,
        )
    finally:
        base.execute_tool_call = original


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


SANDBOX_PROXY_SCRIPT = r'''#!/usr/bin/env python3
"""Expose one host-provided Unix socket as loopback TCP inside a net namespace."""
import argparse
import select
import socket
import subprocess
import sys
import threading


def relay(left, right):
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
            try:
                sock.close()
            except OSError:
                pass


def serve(listener, unix_path):
    while True:
        client, _ = listener.accept()
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            upstream.connect(unix_path)
        except Exception:
            client.close()
            upstream.close()
            continue
        threading.Thread(target=relay, args=(client, upstream), daemon=True).start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unix-path", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("missing command")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", args.port))
    listener.listen(128)
    threading.Thread(target=serve, args=(listener, args.unix_path), daemon=True).start()
    completed = subprocess.run(command)
    listener.close()
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


class LocalModelRelay:
    """Relay one sandbox-visible Unix socket to a fixed loopback HTTP endpoint."""

    def __init__(self, base_url: str):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"sandbox requires a loopback HTTP model endpoint, got {base_url!r}")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.directory: Path | None = None
        self.socket_path: Path | None = None
        self._listener: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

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
        assert self._listener is not None
        while not self._stop.is_set():
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            try:
                upstream = socket.create_connection((self.host, self.port), timeout=30.0)
            except OSError:
                client.close()
                continue
            thread = threading.Thread(target=self._relay, args=(client, upstream), daemon=True)
            thread.start()
            self._threads.append(thread)

    def __enter__(self) -> "LocalModelRelay":
        self.directory = Path(tempfile.mkdtemp(prefix="arc-model-relay-", dir="/tmp"))
        self.socket_path = self.directory / "model.sock"
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self._listener.listen(128)
        thread = threading.Thread(target=self._accept, daemon=True)
        thread.start()
        self._threads.append(thread)
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._listener is not None:
            with contextlib.suppress(OSError):
                self._listener.close()
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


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


def build_opencode_sandbox_command(
    *,
    scratch_dir: Path,
    relay_dir: Path,
    model: str,
    port: int,
    opencode_bin: str,
    bwrap_bin: str,
    prompt: str = USER_PROMPT,
    session_id: str | None = None,
) -> list[str]:
    runtime_tool = ROOT / "src/modules/arc_tools.py"
    config_dir = Path.home() / ".config/opencode"
    if not Path(bwrap_bin).is_file() and shutil.which(bwrap_bin) is None:
        raise FileNotFoundError(f"bubblewrap not found: {bwrap_bin}")
    if not Path(opencode_bin).is_file():
        raise FileNotFoundError(f"OpenCode binary not found: {opencode_bin}")
    if not runtime_tool.is_file():
        raise FileNotFoundError(f"ARC runtime helper not found: {runtime_tool}")
    if not config_dir.is_dir():
        raise FileNotFoundError(f"OpenCode runtime config not found: {config_dir}")

    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    (scratch_dir / ".home").mkdir(exist_ok=True)
    (scratch_dir / ".cache").mkdir(exist_ok=True)
    (scratch_dir / ".local/share").mkdir(parents=True, exist_ok=True)
    proxy_path = sandbox_dir / "loopback_proxy.py"
    proxy_path.write_text(SANDBOX_PROXY_SCRIPT)

    opencode_cmd = [
        "/opt/opencode",
        "run",
        "--dir",
        "/workspace",
        "--model",
        model,
        "--variant",
        "xhigh",
        "--auto",
        "--format",
        "json",
        "--title",
        f"arc-{scratch_dir.name}",
    ]
    if session_id:
        opencode_cmd.extend(["--session", session_id])
    opencode_cmd.append(prompt)
    return [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-net",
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
        "/opt/arc-runtime",
        "--dir",
        "/opt/arc-runtime/src",
        "--dir",
        "/opt/arc-runtime/src/modules",
        "--ro-bind",
        str(runtime_tool.resolve()),
        "/opt/arc-runtime/src/modules/arc_tools.py",
        "--dir",
        "/sandbox-config",
        "--ro-bind",
        str(config_dir.resolve()),
        "/sandbox-config/opencode",
        "--dir",
        "/workspace",
        "--bind",
        str(scratch_dir.resolve()),
        "/workspace",
        "--dir",
        "/bridge",
        "--bind",
        str(relay_dir.resolve()),
        "/bridge",
        "--clearenv",
        "--setenv",
        "HOME",
        "/workspace/.home",
        "--setenv",
        "XDG_CONFIG_HOME",
        "/sandbox-config",
        "--setenv",
        "XDG_DATA_HOME",
        "/workspace/.local/share",
        "--setenv",
        "XDG_CACHE_HOME",
        "/workspace/.cache",
        "--setenv",
        "ARC_RUNTIME_ROOT",
        "/opt/arc-runtime",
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
        "/usr/bin/python3",
        "/workspace/.sandbox/loopback_proxy.py",
        "--unix-path",
        "/bridge/model.sock",
        "--port",
        str(port),
        "--",
        *opencode_cmd,
    ]


def run_opencode_agent(
    scratch_dir: Path,
    *,
    base_url: str,
    model: str,
    timeout_s: float,
    opencode_bin: str,
    sandbox: bool,
    bwrap_bin: str,
    prompt: str = USER_PROMPT,
    session_id: str | None = None,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    relay_context: Any = contextlib.nullcontext(None)
    if sandbox:
        parsed = urlparse(base_url)
        port = parsed.port or 80
        relay_context = LocalModelRelay(base_url)
    else:
        cmd = [
            opencode_bin,
            "run",
            "--dir",
            str(scratch_dir),
            "--model",
            model,
            "--variant",
            "xhigh",
            "--auto",
            "--format",
            "json",
            "--title",
            f"arc-{scratch_dir.name}",
        ]
        if session_id:
            cmd.extend(["--session", session_id])
        cmd.append(prompt)
    try:
        with relay_context as relay:
            if sandbox:
                assert relay is not None and relay.directory is not None
                cmd = build_opencode_sandbox_command(
                    scratch_dir=scratch_dir,
                    relay_dir=relay.directory,
                    model=model,
                    port=port,
                    opencode_bin=opencode_bin,
                    bwrap_bin=bwrap_bin,
                    prompt=prompt,
                    session_id=session_id,
                )
            completed = subprocess.run(
                cmd,
                cwd=str(scratch_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=None if not sandbox else {"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        returncode = completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        stderr = (stderr or "") + f"\nopencode timed out after {timeout_s}s"
        returncode = -1
    events: list[dict[str, Any]] = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    audit_trace = extract_opencode_tool_trace(events)
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    event_log = sandbox_dir / "opencode.events.jsonl"
    stderr_log = sandbox_dir / "opencode.stderr.log"
    event_log.write_text(stdout or "")
    stderr_log.write_text(stderr or "")
    content = extract_opencode_text(events) or (stdout or "")
    if returncode != 0 and not content:
        content = stderr or f"opencode exited {returncode}"
    return (
        {
            "backend": "opencode",
            "returncode": returncode,
            "stderr": (stderr or "")[-4000:],
            "events": len(events),
            "sandboxed": sandbox,
            "event_log": str(event_log),
            "stderr_log": str(stderr_log),
        },
        content,
        audit_trace
        or [{"name": "opencode", "arguments": json.dumps(cmd), "output": (content or stderr)[-14000:]}],
    )


def score_attempts(
    attempt_1: Any,
    attempt_2: Any,
    gold: Any,
) -> tuple[bool, bool, Any]:
    hit_top1 = base.grids_equal(attempt_1, gold)
    hit_top2 = hit_top1 or base.grids_equal(attempt_2, gold)
    best = attempt_1 if hit_top1 else (attempt_2 if base.grids_equal(attempt_2, gold) else attempt_1)
    return hit_top1, hit_top2, best


def evaluate_query(
    task_id: str,
    task: dict[str, Any],
    test_index: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scratch_dir = Path(args.scratch_root) / f"scratch_{task_id}_{test_index}"
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    seed_code_workspace(
        task,
        test_index,
        scratch_dir,
        base_url=args.base_url,
        model_id=args.model_id,
    )
    root_path = Path(args.root_path)
    session = base.PersistentPythonSession(scratch_dir, root_path)
    t0 = time.time()
    query_error = None
    content = ""
    reasoning = ""
    usage: dict[str, Any] = {}
    tool_trace: list[dict[str, Any]] = []
    model_result: dict[str, Any] = {}
    auto_output = ""
    user_prompt = build_harness_user_prompt(task, test_index)
    try:
        if args.backend == "opencode":
            model_result, content, tool_trace = run_opencode_agent(
                scratch_dir,
                base_url=args.base_url,
                model=f"llama.cpp/{args.model_id}",
                timeout_s=args.timeout_s,
                opencode_bin=args.opencode_bin,
                sandbox=args.opencode_sandbox,
                bwrap_bin=args.bwrap_bin,
            )
        else:
            model_result, content, reasoning, usage, tool_trace = run_native_agent(
                args.base_url,
                scratch_dir,
                root_path,
                session,
                task_id_info=f"{task_id}:{test_index}",
                user_prompt=user_prompt,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                reasoning_effort=args.reasoning_effort,
                intermediate_budget=args.intermediate_budget,
                max_tool_rounds=args.max_tool_rounds,
                seed=args.seed,
            )
        auto_output = auto_submit_solver(session, scratch_dir)
        tool_trace.append({"name": "auto_submit_solver", "arguments": "solver.py", "output": auto_output})
    except Exception as exc:  # noqa: BLE001
        query_error = str(exc)
    finally:
        session.close()

    attempt_1, attempt_2 = base.parse_committed_candidates(tool_trace)
    committed = attempt_1 is not None
    if attempt_1 is None:
        attempt_1, attempt_2 = base.parse_attempts_from_text(content)
    if attempt_1 is None and not query_error:
        query_error = "no solver.py candidate or final JSON grid"
    elapsed = time.time() - t0
    print(
        f"{task_id}[{test_index}] COMPLETE (backend={args.backend}, "
        f"sandbox={'yes' if args.opencode_sandbox and args.backend == 'opencode' else 'no'}) "
        f"{elapsed:.1f}s tools={len(tool_trace)} auto={'ok' if 'CANDIDATE_BASE_OK=true' in auto_output else 'no'}",
        flush=True,
    )
    return {
        "task_id": task_id,
        "test_index": test_index,
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "pred": attempt_1,
        "pred_shape": base.grid_shape(attempt_1),
        "seconds": round(elapsed, 2),
        "error": query_error,
        "committed_candidate": committed,
        "auto_submit": "CANDIDATE_BASE_OK=true" in auto_output,
        "backend": args.backend,
        "usage": usage,
        "content": content,
        "reasoning": reasoning,
        "prompt": user_prompt,
        "tool_trace": tool_trace,
        "workspace": str(scratch_dir),
        "model_result": {k: v for k, v in model_result.items() if k != "choices"},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument("--model-label", default="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL")
    parser.add_argument("--model-id", default=LOCAL_MODEL_ID)
    parser.add_argument("--backend", choices=("native", "opencode"), default="native")
    parser.add_argument("--opencode-bin", default="opencode")
    parser.add_argument(
        "--opencode-sandbox",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run OpenCode in a minimal bubblewrap filesystem and isolated network namespace.",
    )
    parser.add_argument("--bwrap-bin", default="bwrap")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--challenges",
        default=str(ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_challenges.json"),
    )
    parser.add_argument(
        "--solutions",
        default=str(ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_solutions.json"),
    )
    parser.add_argument(
        "--split",
        choices=("hard10", "hard11", "holdout_fast10"),
        default=None,
        help="Named suite; sets task IDs and, for holdout_fast10, ARC-2 challenge files.",
    )
    parser.add_argument("--task-ids", default=",".join(HARD10_TASK_IDS))
    parser.add_argument(
        "--output",
        default="/media/jcole75/8T/arc2026-models/qwen38/eval/arc15_hard10_qwen38_27b_code_harness.json",
    )
    parser.add_argument("--scratch-root", default="/tmp/qwen38-code-harness")
    parser.add_argument("--root-path", default=str(ROOT))
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--wait-s", type=float, default=180)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--intermediate-budget", type=int, default=24576)
    parser.add_argument("--max-tool-rounds", type=int, default=16)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--airv-views", default="identity,rot90,rot180,rot270")
    return parser.parse_args()


def write_summary(records: list[dict[str, Any]], task_ids: list[str], args: argparse.Namespace, started: float) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_task.setdefault(rec["task_id"], []).append(rec)
    task_top2 = sum(1 for qs in by_task.values() if all(q.get("top2_correct") for q in qs))
    task_top1 = sum(1 for qs in by_task.values() if all(q.get("top1_correct") for q in qs))
    task_macro_top2 = sum(
        sum(bool(q.get("top2_correct")) for q in qs) / len(qs) for qs in by_task.values() if qs
    ) / max(len(task_ids), 1)
    task_macro_top1 = sum(
        sum(bool(q.get("top1_correct")) for q in qs) / len(qs) for qs in by_task.values() if qs
    ) / max(len(task_ids), 1)
    return {
        "model": args.model_label,
        "split": f"arc_{args.split or 'custom'}_code_harness",
        "mode": f"code_harness_{args.backend}",
        "task_ids": task_ids,
        "tasks": len(task_ids),
        "task_exact": task_top2,
        "task_exact_top1": task_top1,
        "queries": len(records),
        "query_exact": sum(1 for rec in records if rec.get("top2_correct")),
        "query_exact_top1": sum(1 for rec in records if rec.get("top1_correct")),
        "task_macro_top2": task_macro_top2,
        "task_macro_top1": task_macro_top1,
        "auto_submit_ok": sum(1 for rec in records if rec.get("auto_submit")),
        "elapsed_s": round(time.time() - started, 2),
        "backend": args.backend,
        "reasoning_effort": args.reasoning_effort,
        "intermediate_budget": args.intermediate_budget,
        "max_tokens": args.max_tokens,
        "max_tool_rounds": args.max_tool_rounds,
        "airv_views": [v.strip() for v in args.airv_views.split(",") if v.strip()],
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "opencode_sandbox": bool(args.opencode_sandbox and args.backend == "opencode"),
    }


SCORING_FIELDS = {
    "correct",
    "top1_correct",
    "top2_correct",
    "gold",
    "gold_shape",
}


def strip_scoring_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in SCORING_FIELDS}


def score_generated_record(record: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    scored = dict(record)
    gold = solutions[record["task_id"]][record["test_index"]]
    hit_top1, hit_top2, best = score_attempts(record.get("attempt_1"), record.get("attempt_2"), gold)
    scored.update(
        {
            "correct": hit_top2,
            "top1_correct": hit_top1,
            "top2_correct": hit_top2,
            "pred": best or record.get("attempt_1"),
            "gold": gold,
            "gold_shape": [len(gold), len(gold[0]) if gold else 0],
            "pred_shape": base.grid_shape(best or record.get("attempt_1")),
        }
    )
    return scored


def write_generation_checkpoint(path: Path, records: list[dict[str, Any]]) -> None:
    payload = {"records": [strip_scoring_fields(record) for record in records]}
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_path, path)


def apply_runtime_env(args: argparse.Namespace) -> None:
    if args.model_id:
        os.environ["QWEN_CHAT_MODEL"] = str(args.model_id)


def apply_named_split(args: argparse.Namespace) -> argparse.Namespace:
    if args.split == "hard11":
        args.task_ids = ",".join(HARD11_TASK_IDS)
    elif args.split == "hard10":
        args.task_ids = ",".join(HARD10_TASK_IDS)
    elif args.split == "holdout_fast10":
        args.task_ids = ",".join(HOLDOUT_FAST10_TASK_IDS)
        args.challenges = str(HOLDOUT_CHALLENGES)
        args.solutions = str(HOLDOUT_SOLUTIONS)
    return args


def main() -> int:
    args = apply_named_split(parse_args())
    apply_runtime_env(args)
    airv_views = [view.strip() for view in args.airv_views.split(",") if view.strip()]
    invalid = [view for view in airv_views if view not in GEOM_TRANSFORMS]
    if not airv_views or invalid:
        raise SystemExit(f"Invalid --airv-views={args.airv_views!r}")
    os.environ["QWEN_AIRV_VIEWS"] = ",".join(airv_views)
    if args.backend != "opencode":
        base.wait_for_server(args.base_url, args.wait_s)

    challenges = json.loads(Path(args.challenges).read_text())
    solutions = json.loads(Path(args.solutions).read_text())
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    task_ids = (
        list(challenges)
        if args.task_ids.strip().lower() == "all"
        else [item.strip() for item in args.task_ids.split(",") if item.strip()]
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".checkpoint.json")
    records: list[dict[str, Any]] = []
    done: set[tuple[str, int]] = set()
    if ckpt_path.exists():
        try:
            loaded = json.loads(ckpt_path.read_text()).get("records", [])
            records = [strip_scoring_fields(record) for record in loaded]
            done = {(rec["task_id"], rec["test_index"]) for rec in records}
            print(f"Resuming {len(records)} checkpointed queries")
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: checkpoint load failed: {exc}")

    print(
        f"Starting code-harness backend={args.backend} concurrency={args.concurrency} "
        f"sandbox={args.opencode_sandbox and args.backend == 'opencode'} on {task_ids}",
        flush=True,
    )
    started = time.time()
    jobs: list[tuple[str, dict[str, Any], int]] = []
    for tid in task_ids:
        task = challenges[tid]
        for test_idx, _gold in enumerate(solutions[tid]):
            if (tid, test_idx) in done:
                print(f"  [{tid}:{test_idx}] skipped (checkpoint)")
                continue
            jobs.append((tid, task, test_idx))

    if args.concurrency == 1:
        for tid, task, test_idx in jobs:
            records.append(evaluate_query(tid, task, test_idx, args))
            write_generation_checkpoint(ckpt_path, records)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(evaluate_query, tid, task, test_idx, args): (tid, test_idx)
                for tid, task, test_idx in jobs
            }
            for future in concurrent.futures.as_completed(futures):
                tid, test_idx = futures[future]
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"{tid}[{test_idx}] WORKER_ERROR {exc}", flush=True)
                    record = {
                        "task_id": tid,
                        "test_index": test_idx,
                        "attempt_1": None,
                        "attempt_2": None,
                        "pred": None,
                        "pred_shape": None,
                        "seconds": 0.0,
                        "error": f"worker failure: {exc}",
                        "committed_candidate": False,
                        "auto_submit": False,
                        "backend": args.backend,
                        "usage": {},
                        "content": "",
                        "reasoning": "",
                        "prompt": "",
                        "tool_trace": [],
                        "workspace": "",
                        "model_result": {},
                    }
                records.append(record)
                write_generation_checkpoint(ckpt_path, records)

    order = {
        (tid, test_idx): position
        for position, (tid, test_idx) in enumerate(
            (item for tid in task_ids for item in ((tid, i) for i in range(len(solutions[tid]))))
        )
    }
    records.sort(key=lambda rec: order[(rec["task_id"], rec["test_index"])])
    scored_records = [score_generated_record(record, solutions) for record in records]

    summary_dict = write_summary(scored_records, task_ids, args, started)
    payload = {"summary": summary_dict, "records": scored_records}
    out_path.write_text(json.dumps(payload, indent=2))
    report_paths = write_report(
        payload,
        challenges=challenges,
        solutions=solutions,
        output_json=out_path,
        source=str(out_path),
    )
    print(json.dumps(summary_dict, indent=2))
    print(f"wrote {out_path}")
    for key, path in report_paths.items():
        print(f"wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
