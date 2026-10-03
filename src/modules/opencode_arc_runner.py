"""Small standalone OpenCode ARC workspace and sandbox runner.

This module intentionally excludes evaluation labels and the older native-tool
agent implementation.  It contains only what the NVARC fallback needs inside
an offline Kaggle notebook.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import select
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlparse
from src.modules.opencode_arc_efficiency import RepeatedObservationGuard


ROOT = Path(__file__).resolve().parents[2]

# Native OpenCode compaction is normally run with ``--pure``.  This exact
# project-local hook is the only supported exception.  Keep the path and
# digest contract here, at the runner boundary, so a caller cannot accidentally
# enable a different local/global plugin while trying this treatment.
NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE = ".opencode/plugins/arc-compaction-continue.js"
NATIVE_COMPACTION_CONTINUE_PLUGIN_SCOPE = "Exact marked synthetic continuation only; no query labels"


def _native_compaction_plugin_path(scratch_dir: Path) -> Path:
    """Return the exact project plugin path without traversing symlinked parents."""
    scratch = Path(scratch_dir)
    if scratch.is_symlink() or not scratch.is_dir():
        raise ValueError(f"native compaction plugin requires a regular workspace: {scratch}")
    current = scratch
    relative = Path(NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE)
    for component in relative.parts[:-1]:
        current = current / component
        if current.is_symlink():
            raise ValueError(f"native compaction plugin has an unsafe symlinked parent: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"native compaction plugin parent is not a directory: {current}")
    return scratch / relative


def _validate_native_compaction_continue_plugin(
    scratch_dir: Path,
    expected_sha256: str | None,
    *,
    sandbox: bool = True,
    sandbox_network_mode: str = "isolated",
) -> str | None:  # noqa: PLR0912
    """Validate the one opt-in plugin and its isolated OpenCode configuration.

    OpenCode's ``--pure`` flag disables project plugins, so this treatment is
    deliberately explicit.  It is only safe in the bubblewrap isolated mode,
    where the command builder can mount the validated file read-only and clear
    all ambient global configuration.  Every other mode fails closed instead
    of silently ignoring the requested treatment.
    """
    if expected_sha256 is None:
        return None
    if isinstance(expected_sha256, bool) or not isinstance(expected_sha256, str):
        raise ValueError("native compaction plugin SHA-256 must be a 64-character hexadecimal string")
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("native compaction plugin SHA-256 must be a 64-character hexadecimal string")
    if not sandbox or sandbox_network_mode != "isolated":
        raise ValueError(
            "native compaction continuation requires sandbox=True and sandbox_network_mode='isolated'"
        )

    scratch = Path(scratch_dir)
    plugin_path = _native_compaction_plugin_path(scratch)
    plugin_dir = plugin_path.parent
    if plugin_dir.is_symlink() or not plugin_dir.is_dir():
        raise ValueError(f"native compaction plugin directory is missing or unsafe: {plugin_dir}")
    entries = sorted(plugin_dir.iterdir(), key=lambda path: path.name)
    unexpected = [entry for entry in entries if entry.name != plugin_path.name]
    if unexpected:
        raise ValueError(
            "native compaction continuation rejects extra project plugins: "
            + ", ".join(str(path) for path in unexpected)
        )
    if plugin_path.is_symlink() or not plugin_path.is_file():
        raise ValueError(f"native compaction plugin must be one regular file: {plugin_path}")
    observed = hashlib.sha256(plugin_path.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError(
            f"native compaction plugin SHA-256 mismatch: expected {expected}, observed {observed}"
        )

    # A project config-level plugin entry could load a second plugin even when
    # the directory itself is clean.  Reject the entry rather than attempting
    # to interpret OpenCode's evolving plugin configuration syntax.
    config_path = scratch / "opencode.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("native compaction continuation requires a regular project opencode.json")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("native compaction continuation requires valid project opencode.json") from exc
    if not isinstance(config, dict):
        raise ValueError("native compaction continuation requires an object project opencode.json")
    if "plugin" in config or "plugins" in config:
        raise ValueError("native compaction continuation rejects project config plugin entries")

    # The bubblewrap command sets these paths inside the workspace and clears
    # the inherited environment.  Reject symlink escapes and global plugin
    # files/config entries staged in those isolated roots.  Dependency files
    # under node_modules are allowed; they are not OpenCode plugin discovery
    # paths and are needed by the separately audited custom tools.
    for relative in (".home", ".config", ".cache", ".local", ".tmp"):
        root = scratch / relative
        if root.is_symlink():
            raise ValueError(f"native compaction continuation rejects symlinked isolated global root: {root}")
        if root.exists() and not root.is_dir():
            raise ValueError(f"native compaction continuation requires isolated global directory: {root}")
    for global_root in (scratch / ".home", scratch / ".config", scratch / ".local", scratch / ".cache"):
        if not global_root.is_dir():
            continue
        for candidate in global_root.rglob("*"):
            if candidate.is_symlink():
                # The atomic-tool runtime uses one known relative node_modules
                # link.  It is dependency data, not global plugin discovery.
                if candidate == scratch / ".config/opencode/node_modules":
                    if os.readlink(candidate) != "../../.opencode/node_modules":
                        raise ValueError(
                            "native compaction continuation rejects unsafe global runtime link: "
                            f"{candidate}"
                        )
                    continue
                raise ValueError(f"native compaction continuation rejects global symlink: {candidate}")
            if "node_modules" in candidate.parts:
                continue
            if candidate.is_dir() and candidate.name == "plugins":
                if any(candidate.iterdir()):
                    raise ValueError(f"native compaction continuation rejects global plugins: {candidate}")
                continue
            if candidate.is_file() and candidate.suffix in {".js", ".ts"}:
                raise ValueError(f"native compaction continuation rejects global plugin file: {candidate}")
            if candidate.is_file() and candidate.suffix == ".json":
                try:
                    global_config = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        "native compaction continuation rejects invalid global config: "
                        f"{candidate}"
                    ) from exc
                if isinstance(global_config, dict) and (
                    "plugin" in global_config or "plugins" in global_config
                ):
                    raise ValueError(f"native compaction continuation rejects global config plugin entry: {candidate}")
    return observed


def recover_opencode_reasoning(scratch_dir: Path, session_ids: set[str]) -> dict[str, Any]:
    """Read persisted reasoning omitted by OpenCode's JSON event stream.

    Restrict to sessions observed in this invocation; never substitute another
    session's analysis. SQLite reads the WAL as well as the main database.
    """
    result: dict[str, Any] = {"status": "unavailable", "text": "", "characters": 0}
    database = scratch_dir / ".local/share/opencode/opencode.db"
    if not session_ids or not database.is_file():
        return result
    try:
        with contextlib.closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as connection:
            connection.execute("PRAGMA query_only=ON")
            placeholders = ",".join("?" for _ in session_ids)
            rows = connection.execute(
                f"SELECT data FROM part WHERE session_id IN ({placeholders}) ORDER BY time_created, id",
                sorted(session_ids),
            )
            texts = []
            for (raw,) in rows:
                part = json.loads(raw)
                if part.get("type") == "reasoning" and isinstance(part.get("text"), str) and part["text"]:
                    texts.append(part["text"])
            text = "\n\n".join(texts)
        result.update(status="recovered" if text else "no_persisted_reasoning", text=text,
                      characters=sum(map(len, texts)), source="opencode_sqlite_with_wal",
                      token_count=None, partial_last_turn_possible=True)
    except (OSError, sqlite3.Error, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


_ACTIVE_OPENCODE_PROCESS_GROUPS: set[int] = set()
_ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK = threading.Lock()
_OPENCODE_SHUTDOWN = threading.Event()


def _signal_opencode_process_group(process_group: int, sig: signal.Signals) -> bool:
    """Send a signal to an owned stage, tolerating an already-exited group.

    The evaluator polls ``Popen`` and then signals a detached process group when
    an artifact, validator, or budget condition fires.  The child can exit in
    the small interval between those operations, in which case ``killpg``
    raises ``ProcessLookupError`` even though the requested stop succeeded.
    Treat that race as a no-op so a successful stage is not reported as a
    harness failure.
    """
    try:
        os.killpg(process_group, sig)
    except ProcessLookupError:
        return False
    return True


def terminate_active_opencode_process_groups(
    sig: signal.Signals = signal.SIGTERM,
) -> list[int]:
    """Stop every detached OpenCode stage owned by this evaluator process."""
    _OPENCODE_SHUTDOWN.set()
    with _ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
        process_groups = sorted(_ACTIVE_OPENCODE_PROCESS_GROUPS)
    for process_group in process_groups:
        _signal_opencode_process_group(process_group, sig)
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
        trace_entry = {
            "name": part.get("tool") or part.get("name") or "unknown",
            "arguments": state.get("input") or {},
            "output": state.get("output") or "",
            "status": state.get("status"),
            "call_id": part.get("callID") or part.get("call_id"),
        }
        # Preserve the native diagnostic when the provider emits one, while
        # keeping the historical success schema byte-for-byte equivalent.
        if "error" in state and state["error"] is not None:
            trace_entry["error"] = state["error"]
        trace.append(trace_entry)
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


def extract_native_compaction_continue_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Count distinct native synthetic continuation parts in a JSON stream.

    OpenCode can re-emit the same persisted part at more than one event or
    follow-up request.  Prefer the native part ID as the identity and use a
    stable event fingerprint only for older streams that omitted the ID.  This
    telemetry is intentionally independent of wrapper compaction accounting.
    """
    seen: set[str] = set()
    part_ids: list[str] = []
    duplicate_events = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        part = event.get("part") if isinstance(event.get("part"), dict) else event
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        metadata = part.get("metadata")
        if (
            part.get("synthetic") is not True
            or not isinstance(metadata, dict)
            or metadata.get("compaction_continue") is not True
        ):
            continue
        part_id = part.get("id") or part.get("partID") or part.get("part_id")
        if isinstance(part_id, str) and part_id:
            identity = f"part:{part_id}"
        else:
            identity_payload = {
                "message_id": event.get("messageID") or event.get("message_id"),
                "text": part.get("text"),
                "metadata": metadata,
            }
            identity = "anonymous:" + hashlib.sha256(
                json.dumps(identity_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        if identity in seen:
            duplicate_events += 1
            continue
        seen.add(identity)
        if isinstance(part_id, str) and part_id:
            part_ids.append(part_id)
    return {
        "count": len(seen),
        "distinct_part_ids": part_ids,
        "duplicate_events_ignored": duplicate_events,
        "source": "opencode.events.jsonl.part.synthetic.metadata.compaction_continue",
    }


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


def resolve_landlock_ripgrep() -> Path | None:
    """Resolve the native glob backend before entering the Landlock sandbox."""
    candidate = shutil.which("rg")
    if not candidate:
        return None
    path = Path(candidate).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    return path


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
    prompt_image_context: dict[str, Any] | None = None,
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
    image_count = 0
    if prompt_image_context:
        marker = prompt_image_context["marker"]
        compacted = list(compacted)
        image_owner = None
        fallback_owner = None
        for index, message in enumerate(compacted):
            if message.get("role") != "user":
                continue
            if fallback_owner is None:
                fallback_owner = index
            content = message.get("content")
            parts = ([{"type": "text", "text": content}] if isinstance(content, str)
                     else content if isinstance(content, list) else [])
            if any(
                isinstance(part, dict) and part.get("type") == "text"
                and marker in str(part.get("text", "")) for part in parts
            ):
                image_owner = index
                break
        restored_after_summary = image_owner is None and fallback_owner is not None
        if restored_after_summary:
            # Native OpenCode compaction replaces the original user prompt.
            # Restore the same immutable supplied boards on the surviving
            # root user message; never silently switch a visual arm to text.
            image_owner = fallback_owner
        if image_owner is not None:
            message = compacted[image_owner]
            content = message.get("content")
            parts = ([{"type": "text", "text": content}] if isinstance(content, str)
                     else list(content) if isinstance(content, list) else [])
            if restored_after_summary:
                parts.append({"type": "text", "text": marker +
                    "\nThe same supplied training boards and query-input boards remain attached. "
                    "Image labels identify the example and input/output role."})
            compacted[image_owner] = {**message, "content": parts + prompt_image_context["parts"]}
            image_count = len(prompt_image_context["sha256"])
        event = {**event, "root_images_attached": image_count,
                 "root_images_restored_after_summary": restored_after_summary,
                 "root_image_sha256": prompt_image_context["sha256"] if image_count else []}
    if event.get("compacted") or sampling_seed is not None or image_count:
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
        rlm_budget_path: Path | None = None,
        rlm_deadline_unix: float = 0,
        prompt_image_context: dict[str, Any] | None = None,
        helper_base_url: str | None = None,
        helper_model_id: str | None = None,
    ):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"sandbox requires a loopback HTTP endpoint, got {base_url!r}")
        if (helper_base_url is None) != (helper_model_id is None):
            raise ValueError("helper_base_url and helper_model_id must be provided together")
        helper_parsed = None
        if helper_base_url is not None:
            helper_parsed = urlparse(helper_base_url)
            if helper_parsed.scheme != "http" or helper_parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError(f"helper endpoint must be a loopback HTTP endpoint, got {helper_base_url!r}")
            if not isinstance(helper_model_id, str) or not helper_model_id.strip():
                raise ValueError("helper_model_id must be a non-empty string")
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
        self.rlm_budget_path = rlm_budget_path
        self.rlm_deadline_unix = rlm_deadline_unix
        self.prompt_image_context = prompt_image_context
        self.helper_base_url = helper_base_url
        self.helper_model_id = helper_model_id.strip() if isinstance(helper_model_id, str) else None
        self.helper_host = helper_parsed.hostname if helper_parsed is not None else None
        self.helper_port = (helper_parsed.port or 80) if helper_parsed is not None else None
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
        body_prefix = bytearray(body_prefix)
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
                return raw_headers + delimiter + bytes(body_prefix), False
            body_prefix.extend(chunk)
        if len(body_prefix) != content_length:
            # Pipelined bytes are deliberately left untouched.  The relay will
            # not risk rewriting a request it cannot frame exactly.
            return raw_headers + delimiter + bytes(body_prefix), False
        return raw_headers + delimiter + bytes(body_prefix), True

    @staticmethod
    def _force_request_model(request: bytes, model_id: str) -> bytes:
        """Set the helper model after the agent request reaches the host relay.

        The helper endpoint is host-selected from the request path.  Replacing
        the payload model here prevents a mounted agent from selecting the root
        model (or another served model) while still using the helper route.
        """
        delimiter = b"\r\n\r\n"
        if delimiter not in request:
            raise ValueError("helper request is missing HTTP headers")
        raw_headers, body = request.split(delimiter, 1)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("helper request has invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("helper request JSON must be an object")
        payload["model"] = model_id
        rewritten_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        try:
            header_lines = raw_headers.decode("latin-1").split("\r\n")
        except UnicodeDecodeError as exc:  # pragma: no cover - latin-1 accepts all bytes
            raise ValueError("helper request has invalid HTTP headers") from exc
        content_length_replaced = False
        for index, line in enumerate(header_lines):
            if ":" not in line:
                continue
            name, _value = line.split(":", 1)
            if name.strip().lower() == "content-length":
                header_lines[index] = f"{name}: {len(rewritten_body)}"
                content_length_replaced = True
                break
        if not content_length_replaced:
            header_lines.append(f"Content-Length: {len(rewritten_body)}")
        return "\r\n".join(header_lines).encode("latin-1") + delimiter + rewritten_body

    @staticmethod
    def _send_helper_request_error(client: socket.socket, message: str) -> None:
        body = json.dumps({"error": message}, separators=(",", ":")).encode("utf-8")
        client.sendall(
            b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )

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
            helper_request = request.startswith(b'POST /v1/arc-rlm/chat/completions ')
            if helper_request:
                allowed = False
                if complete and self.rlm_budget_path is not None and time.time() < self.rlm_deadline_unix:
                    # Host-owned counter is outside every mounted agent
                    # workspace and survives native session continuations.
                    self.rlm_budget_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.rlm_budget_path.open('a+') as budget:
                        fcntl.flock(budget, fcntl.LOCK_EX)
                        budget.seek(0)
                        try:
                            count = int(budget.read() or '0')
                        except ValueError:
                            count = 2
                        if 0 <= count < 2:
                            budget.seek(0); budget.truncate(); budget.write(str(count+1)); budget.flush()
                            allowed = True
                if not allowed:
                    body = b'{"error":"RLM helper budget or deadline exhausted"}'
                    client.sendall(b'HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\nContent-Type: application/json\r\n'
                                   + f'Content-Length: {len(body)}\r\n\r\n'.encode() + body)
                    client.close()
                    return
                forwarded = request.replace(b'POST /v1/arc-rlm/chat/completions ', b'POST /v1/chat/completions ', 1)
            target_host = self.host
            target_port = self.port
            if helper_request and self.helper_base_url is not None:
                try:
                    assert self.helper_host is not None and self.helper_port is not None
                    forwarded = self._force_request_model(forwarded, self.helper_model_id or "")
                except (AssertionError, ValueError) as exc:
                    self._send_helper_request_error(client, str(exc))
                    client.close()
                    return
                target_host = self.helper_host
                target_port = self.helper_port
            event: dict[str, Any] | None = None
            configured_seed = os.environ.get("ARC_OPENCODE_SAMPLING_SEED")
            if complete and (self.context_compaction_threshold_chars or configured_seed is not None
                             or self.prompt_image_context):
                forwarded, event = rewrite_chat_completions_http_request(
                    forwarded,
                    threshold_chars=self.context_compaction_threshold_chars,
                    tail_chars=self.context_compaction_tail_chars,
                    sampling_seed=int(configured_seed) if configured_seed is not None else None,
                    prompt_image_context=None if helper_request else self.prompt_image_context,
                )
            upstream = socket.create_connection((target_host, target_port), timeout=30.0)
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


def native_bash_timeout_env(timeout_ms: int | None) -> dict[str, str]:
    """Expose only an explicit host-owned timeout, never ambient settings.

    This changes the native tool's default, not a timeout explicitly requested
    by the model or any outer task/stage deadline. None preserves OpenCode's
    existing default. Reserve the native tool's 100 ms termination margin
    within the JavaScript timer range.
    """
    if timeout_ms is None:
        return {}
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 0 < timeout_ms <= 2_147_483_547:
        raise ValueError("native Bash timeout must be a positive integer in milliseconds within the JavaScript timer range")
    return {"OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS": str(timeout_ms)}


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
    bash_default_timeout_ms: int | None = None,
    native_compaction_continue_plugin_sha256: str | None = None,
) -> list[str]:
    native_env = native_bash_timeout_env(bash_default_timeout_ms)
    if network_mode not in {"isolated", "host"}:
        raise ValueError(f"unsupported sandbox network mode: {network_mode!r}")
    if not Path(bwrap_bin).is_file() and shutil.which(bwrap_bin) is None:
        raise FileNotFoundError(f"bubblewrap not found: {bwrap_bin}")
    if not Path(opencode_bin).is_file():
        raise FileNotFoundError(f"OpenCode binary not found: {opencode_bin}")
    variant = str(variant).strip()
    if not variant:
        raise ValueError("OpenCode variant must be non-empty")
    native_plugin_sha256 = _validate_native_compaction_continue_plugin(
        scratch_dir,
        native_compaction_continue_plugin_sha256,
        sandbox=True,
        sandbox_network_mode=network_mode,
    )
    native_plugin_path = (
        _native_compaction_plugin_path(scratch_dir)
        if native_plugin_sha256 is not None
        else None
    )
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    for relative in (".home", ".cache", ".local/share", ".config/opencode", ".tmp"):
        (scratch_dir / relative).mkdir(parents=True, exist_ok=True)
    if network_mode == "isolated":
        if relay_dir is None:
            raise ValueError("isolated sandbox mode requires a relay directory")
        proxy_path = sandbox_dir / "loopback_proxy.py"
        proxy_path.write_text(SANDBOX_PROXY_SCRIPT, encoding="utf-8")
    command = [
        "/opt/opencode",
        "run",
        *([] if native_plugin_sha256 is not None else ["--pure"]),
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
            *(
                [
                    "--ro-bind",
                    str(native_plugin_path.resolve()),
                    f"/workspace/{NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE}",
                ]
                if native_plugin_path is not None
                else []
            ),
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
            "TMPDIR",
            "/workspace/.tmp",
            "--setenv",
            "TMP",
            "/workspace/.tmp",
            "--setenv",
            "TEMP",
            "/workspace/.tmp",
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
    for key, value in native_env.items():
        sandbox_command.extend(["--setenv", key, value])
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
# PRoot 5.1.0's translated statx path can return ENOENT for bind-mounted
# directories/files even when open(2), newfstatat(2), and relative lookup all
# succeed.  Bun/OpenCode uses statx for native tools, so load the narrowly
# scoped fallback only inside the PRoot guest.
PROOT_STATX_SHIM_GUEST = "/opt/libproot-statx-fallback.so"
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
foreign `/proc/<pid>` access and the outer runtime is offline. Native read is
disabled because Bun's file-stat path cannot reliably see existing bind-mounted
workspace files in this runtime. Use shell to read workspace files and native write
or the atomic commit tool to mutate them, only within the current workspace. Avoid
the native edit tool for this path-compatibility reason. This is a diagnostic
workaround rather than a security boundary; external-directory and web tools remain
denied. The process starts there; prefer relative workspace paths. The `python3`
command is the verified read-only interpreter. The host evaluator will still rerun
tests.py and solver.py independently in a proc-free sandbox and return any error in
a repair turn.
""".strip()


PROOT_NATIVE_TOOLS_VERIFIED_NOTICE = """
PRoot native-tools note: the bundled PRoot startup hardening probe and the
native read/write/bash smoke test both passed for this stage. Use the native
read and write tools for the current workspace, and use bash only for
small workspace-local checks. External-directory and web tools remain denied.
The host evaluator will rerun tests.py and solver.py independently in a
proc-free sandbox and return any training-only error in a repair turn. The
process starts in the current workspace; prefer relative workspace paths.
""".strip()


def proot_tool_notice(*, shell_allowed: bool, native_tools_verified: bool = False) -> str:
    """Describe the effective tool policy without overstating the opt-in."""
    if native_tools_verified and shell_allowed:
        return PROOT_NATIVE_TOOLS_VERIFIED_NOTICE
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


def _resolve_proot_statx_shim(path: str | Path | None) -> Path | None:
    """Validate the one-file statx compatibility shim before binding it.

    The shim is an exact, host-provided shared object.  It is deliberately
    kept separate from ``extra_binds`` so callers cannot accidentally preload
    an arbitrary guest path or a directory.  ``resolve`` follows an optional
    staging symlink once, matching the runtime-asset validation used for the
    other exact-file binds.
    """
    if path is None:
        # The frozen Kaggle notebook sets this once, after compiling the
        # audited shim, before it runs either the native-tools probe or the
        # evaluator.  Keep the explicit argument authoritative while making
        # every PRoot call in that notebook inherit the same fix.
        path = os.environ.get("ARC_PROOT_STATX_SHIM") or None
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"PRoot statx shim must be one exact regular file: {resolved}")
    if not os.access(resolved, os.R_OK):
        raise PermissionError(f"PRoot statx shim is not readable: {resolved}")
    return resolved


def build_proot_sandbox_command(  # noqa: PLR0912
    *,
    scratch_dir: Path,
    command: list[str],
    proot_bin: str,
    extra_binds: tuple[tuple[Path, str], ...] = (),
    proot_statx_shim: str | Path | None = None,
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
    statx_shim = _resolve_proot_statx_shim(proot_statx_shim)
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
    if statx_shim is not None:
        binds.append((statx_shim, PROOT_STATX_SHIM_GUEST))
    for source, guest in extra_binds:
        resolved_source = source.resolve()
        if not resolved_source.is_file():
            raise ValueError(f"PRoot extra bind must be one exact file: {resolved_source}")
        if not guest.startswith("/opt/"):
            raise ValueError(f"PRoot extra bind target must be below /opt: {guest!r}")
        binds.append((resolved_source, guest))
    if statx_shim is not None:
        existing_preload = supplied_env.get("LD_PRELOAD", "")
        supplied_env["LD_PRELOAD"] = PROOT_STATX_SHIM_GUEST + (
            f":{existing_preload}" if existing_preload else ""
        )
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
    proot_statx_shim: str | Path | None = None,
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
        proot_statx_shim=proot_statx_shim,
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
    proot_native_tools_verified: bool = False,
) -> bool:
    """Protect OpenCode before exposing procfs and report stage shell access.

    OpenCode/Bun requires host procfs to start under PRoot.  PRoot does not
    provide a PID namespace. The default therefore denies arbitrary shell
    execution. The hardened-shell opt-in only preserves an explicit stage bash
    policy; it never elevates a denied stage. The additional native-tools-
    verified opt-in is required before preserving native read in a hardened-
    shell stage; its independent native-tools smoke must have passed for the
    exact runtime first. Without that opt-in, the historical hardened-shell
    workaround denies native read and directs the model to use bash for
    reading. This is a path-compatibility workaround, not a security boundary.
    External-directory and web tools are always denied.
    """
    if proot_native_tools_verified and not allow_hardened_shell:
        raise ValueError("proot_native_tools_verified requires allow_hardened_shell")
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
    elif permission.get("bash") == "allow" and not proot_native_tools_verified:
        # PRoot's path bind is visible to bash and to native writes, but Bun's
        # stat path used by native read reports existing bind-mounted files as
        # missing. Keep this fallback scoped to the already opt-in hardened
        # shell mode; retain edit because OpenCode gates native write under that
        # permission. The prompt steers the model away from native edit.
        permission["read"] = "deny"
    permission["external_directory"] = "deny"
    permission["webfetch"] = "deny"
    permission["websearch"] = "deny"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return permission.get("bash") == "allow"


@contextlib.contextmanager
def _temporary_landlock_relay_configs(scratch_dir: Path, relay_url: str):
    """Point the child model and RLM configs at a temporary bridge endpoint.

    Landlock admits only the bridge port.  Restore the exact original bytes on
    exit so host fixture hashes and later stages retain their configured model
    endpoint.  The relay itself remains host-owned; only URL configuration is
    projected into the child workspace.
    """
    backups: dict[Path, tuple[bytes, os.stat_result]] = {}
    expected: dict[Path, bytes] = {}
    temporary_stats: dict[Path, os.stat_result] = {}
    audit_path = scratch_dir / ".sandbox" / "landlock_config_audit.json"

    def lstat(path: Path) -> os.stat_result | None:
        with contextlib.suppress(FileNotFoundError):
            return os.lstat(path)
        return None

    def write_exact(path: Path, content: bytes, mode: int) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, mode)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(path)
            raise

    def preserve_evidence(path: Path, content: bytes | None, metadata: dict[str, Any]) -> str:
        evidence = audit_path.with_name(f"landlock_config_mutation.{path.name}.bin")
        if content is not None:
            write_exact(evidence, content, 0o600)
        else:
            evidence = evidence.with_suffix(".json")
            write_exact(evidence, json.dumps(metadata, sort_keys=True).encode() + b"\n", 0o600)
        return str(evidence)

    try:
        opencode_path = scratch_dir / "opencode.json"
        if not opencode_path.is_file() or opencode_path.is_symlink():
            raise RuntimeError("Landlock RLM bridge requires a regular opencode.json")
        opencode_stat = lstat(opencode_path)
        assert opencode_stat is not None and stat.S_ISREG(opencode_stat.st_mode)
        original = opencode_path.read_bytes()
        config = json.loads(original)
        provider_root = config.get("provider")
        if not isinstance(provider_root, dict):
            raise RuntimeError("Landlock RLM bridge requires a provider object")
        provider = provider_root.get("llama.cpp", {})
        if not isinstance(provider, dict):
            raise RuntimeError("Landlock RLM bridge requires a llama.cpp provider")
        options = provider.get("options", {})
        if not isinstance(options, dict):
            raise RuntimeError("Landlock RLM bridge requires llama.cpp provider options")
        options["baseURL"] = relay_url.rstrip("/") + "/v1"
        provider["options"] = options
        provider_root["llama.cpp"] = provider
        backups[opencode_path] = (original, opencode_stat)
        opencode_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        expected[opencode_path] = opencode_path.read_bytes()
        temporary_stat = lstat(opencode_path)
        assert temporary_stat is not None
        temporary_stats[opencode_path] = temporary_stat

        rlm_path = scratch_dir / "rlm_config.json"
        if rlm_path.is_file():
            if rlm_path.is_symlink():
                raise RuntimeError("Landlock RLM bridge requires a regular rlm_config.json")
            rlm_stat = lstat(rlm_path)
            assert rlm_stat is not None and stat.S_ISREG(rlm_stat.st_mode)
            original = rlm_path.read_bytes()
            rlm_config = json.loads(original)
            if not isinstance(rlm_config, dict):
                raise RuntimeError("Landlock RLM bridge requires an object rlm_config.json")
            rlm_config["base_url"] = relay_url
            backups[rlm_path] = (original, rlm_stat)
            rlm_path.write_text(json.dumps(rlm_config, indent=2) + "\n", encoding="utf-8")
            expected[rlm_path] = rlm_path.read_bytes()
            temporary_stat = lstat(rlm_path)
            assert temporary_stat is not None
            temporary_stats[rlm_path] = temporary_stat
        yield relay_url
    finally:
        entries: list[dict[str, Any]] = []
        violations: list[str] = []
        restore_errors: list[str] = []
        for path, (original, original_stat) in backups.items():
            current_stat = lstat(path)
            current_bytes: bytes | None = None
            if current_stat is not None and stat.S_ISREG(current_stat.st_mode):
                try:
                    current_bytes = path.read_bytes()
                except OSError:
                    current_bytes = None
            temporary_stat = temporary_stats.get(path)
            unchanged = bool(
                current_stat is not None
                and stat.S_ISREG(current_stat.st_mode)
                and temporary_stat is not None
                and temporary_stat.st_dev == current_stat.st_dev
                and temporary_stat.st_ino == current_stat.st_ino
                and current_bytes == expected.get(path)
            )
            entry: dict[str, Any] = {
                "path": str(path),
                "unchanged": unchanged,
                "temporary_inode": temporary_stat.st_ino if temporary_stat is not None else None,
                "current_inode": current_stat.st_ino if current_stat is not None else None,
                "current_is_regular": bool(current_stat is not None and stat.S_ISREG(current_stat.st_mode)),
            }
            if not unchanged:
                violations.append(str(path))
                entry["evidence_path"] = preserve_evidence(
                    path,
                    current_bytes,
                    {"path": str(path), "current_stat": repr(current_stat), "reason": "replacement_or_symlink"},
                )
            entries.append(entry)
            try:
                if current_stat is not None:
                    os.unlink(path)
                write_exact(path, original, stat.S_IMODE(original_stat.st_mode))
            except OSError as exc:
                restore_errors.append(f"{path}: {type(exc).__name__}: {exc}")
        audit = {
            "schema": "landlock-rlm-config-audit-v1",
            "status": "clean" if not violations and not restore_errors else "violation",
            "files": entries,
            "violations": violations,
            "restore_errors": restore_errors,
        }
        try:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = audit_path.with_suffix(".tmp")
            temp_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temp_path, audit_path)
        except OSError as exc:
            restore_errors.append(f"audit: {type(exc).__name__}: {exc}")
        if violations or restore_errors:
            raise RuntimeError(
                "Landlock protected configuration mutation or restore failure: "
                + "; ".join(violations + restore_errors)
            )


def _landlock_rlm_bridge(socket_path: Path):
    """Load the opt-in bridge lazily so old non-RLM bundles stay compatible."""
    try:
        from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge
    except ImportError as exc:  # pragma: no cover - only stale remote bundles hit this
        raise RuntimeError("Landlock RLM bridge module is not staged") from exc
    return LandlockRLMRelayBridge(socket_path)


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
    repeated_observation_guard: bool = False,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    proot_statx_shim: str | Path | None = None,
    proot_allow_bash: bool = False,
    proot_native_tools_verified: bool = False,
    proot_python_bin: str | Path | None = None,
    proot_python_prefix: str | Path | None = None,
    landlock_rlm_bridge: bool = False,
    context_compaction_threshold_chars: int = 0,
    context_compaction_tail_chars: int = 0,
    atomic_commit_handler: Callable[[bytes], dict[str, Any]] | None = None,
    rlm_budget_path: Path | None = None,
    rlm_deadline_unix: float = 0,
    prompt_image_context: dict[str, Any] | None = None,
    rlm_helper_base_url: str | None = None,
    rlm_helper_model_id: str | None = None,
    bash_default_timeout_ms: int | None = None,
    native_compaction_continue_plugin_sha256: str | None = None,
    completed_candidate_sink: Callable[[bytes, dict[str, Any]], object] | None = None,
    completed_candidate_cutoff_unix: float | None = None,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    native_env = native_bash_timeout_env(bash_default_timeout_ms)
    candidate_observer = None
    candidate_observer_errors: list[str] = []
    if completed_candidate_sink is not None:
        from src.modules.opencode_reasoning_candidates import CompletedCandidateObserver
        if completed_candidate_cutoff_unix is None:
            raise ValueError("completed candidate capture requires the actual run cutoff")
        candidate_observer = CompletedCandidateObserver(
            scratch_dir / ".local/share/opencode/opencode.db", completed_candidate_sink,
            cutoff_unix=completed_candidate_cutoff_unix,
        )

    def poll_completed_candidates(path: Path, *, returned: bool = False) -> None:
        if candidate_observer is None:
            return
        try:
            candidate_observer.poll(path, stage_returned_at_observation=returned)
        except (OSError, ValueError, sqlite3.Error) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if error not in candidate_observer_errors:
                candidate_observer_errors.append(error)
    if _OPENCODE_SHUTDOWN.is_set():
        raise RuntimeError("OpenCode evaluator is shutting down")
    variant = str(variant).strip()
    if not variant:
        raise ValueError("OpenCode variant must be non-empty")
    if sandbox_network_mode not in {"isolated", "host", "landlock", "proot"}:
        raise ValueError(f"unsupported sandbox network mode: {sandbox_network_mode!r}")
    native_plugin_sha256 = _validate_native_compaction_continue_plugin(
        scratch_dir,
        native_compaction_continue_plugin_sha256,
        sandbox=sandbox,
        sandbox_network_mode=sandbox_network_mode,
    )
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
    if landlock_rlm_bridge and (not sandbox or sandbox_network_mode != "landlock"):
        raise ValueError("Landlock RLM bridge requires sandbox_network_mode='landlock'")
    if landlock_rlm_bridge and landlock_abi_version() < 4:
        raise RuntimeError("Landlock RLM bridge requires Landlock ABI 4 TCP destination rules")
    relay_available = sandbox and (
        sandbox_network_mode == "isolated" or (sandbox_network_mode == "landlock" and landlock_rlm_bridge)
    )
    # A helper route is meaningful only through the host-owned relay.  Reject
    # direct/host-network calls instead of silently accepting parameters that
    # no LocalModelRelay instance could enforce.  Pair validation is repeated
    # after the protected RLM config is loaded because one field may be
    # supplied by the caller and the other by that config.
    if (rlm_helper_base_url is not None or rlm_helper_model_id is not None) and (
        not relay_available or rlm_budget_path is None
    ):
        raise ValueError(
            "helper route requires the isolated model relay and an RLM host budget"
        )
    if context_compaction_threshold_chars and not relay_available:
        raise ValueError("context compaction requires the isolated model relay or opt-in Landlock bridge")
    if atomic_commit_handler is not None and (not sandbox or sandbox_network_mode != "isolated"):
        raise ValueError("atomic commit requires the isolated model relay")
    if prompt_image_context and not relay_available:
        raise ValueError("Root board images require the isolated model relay or opt-in Landlock bridge")
    # The evaluator may pass these explicitly, but reading the protected RLM
    # config here keeps the agent-facing endpoint as the relay URL.  The
    # helper upstream is selected by the host relay; the sandbox receives no
    # network permission for that endpoint.
    native_repl_tool_enabled = False
    rlm_config_path = scratch_dir / "rlm_config.json"
    if rlm_budget_path is not None and rlm_config_path.is_file():
        try:
            rlm_config = json.loads(rlm_config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid rlm_config.json") from exc
        if isinstance(rlm_config, dict):
            native_repl_tool_enabled = rlm_config.get("native_repl_tool") is True
            if rlm_helper_base_url is None:
                rlm_helper_base_url = rlm_config.get("helper_base_url")
            if rlm_helper_model_id is None:
                rlm_helper_model_id = rlm_config.get("helper_model_id")
    if (rlm_helper_base_url is None) != (rlm_helper_model_id is None):
        raise ValueError("rlm helper route fields must be provided together")
    if (rlm_helper_base_url is not None or rlm_helper_model_id is not None) and (
        not relay_available or rlm_budget_path is None
    ):
        raise ValueError(
            "helper route requires the isolated model relay and an RLM host budget"
        )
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
            context_compaction_log=(context_compaction_log if context_compaction_threshold_chars or prompt_image_context else None),
            atomic_commit_handler=atomic_commit_handler,
            rlm_budget_path=rlm_budget_path,
            rlm_deadline_unix=rlm_deadline_unix,
            prompt_image_context=prompt_image_context,
            helper_base_url=rlm_helper_base_url,
            helper_model_id=rlm_helper_model_id,
        )
    elif sandbox and sandbox_network_mode == "landlock" and landlock_rlm_bridge:
        relay_context = LocalModelRelay(
            base_url,
            context_compaction_threshold_chars=context_compaction_threshold_chars,
            context_compaction_tail_chars=context_compaction_tail_chars,
            context_compaction_log=(context_compaction_log if context_compaction_threshold_chars or prompt_image_context else None),
            rlm_budget_path=rlm_budget_path,
            rlm_deadline_unix=rlm_deadline_unix,
            prompt_image_context=prompt_image_context,
            helper_base_url=rlm_helper_base_url,
            helper_model_id=rlm_helper_model_id,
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
    repetition_guard = RepeatedObservationGuard(scratch_dir) if repeated_observation_guard else None
    repetition_receipt = None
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
    landlock_bridge_port: int | None = None
    landlock_ripgrep_path: Path | None = None
    with contextlib.ExitStack() as relay_stack:
        relay = relay_stack.enter_context(relay_context)
        if sandbox and sandbox_network_mode == "landlock" and landlock_rlm_bridge:
            if relay is None or relay.socket_path is None:
                raise RuntimeError("Landlock RLM bridge requires a running LocalModelRelay")
            bridge = relay_stack.enter_context(_landlock_rlm_bridge(relay.socket_path))
            landlock_bridge_port = bridge.port
            relay_stack.enter_context(_temporary_landlock_relay_configs(scratch_dir, bridge.relay_url))
        if sandbox:
            parsed = urlparse(base_url)
            port = landlock_bridge_port or parsed.port or 80
            if sandbox_network_mode == "landlock":
                landlock_ripgrep_path = resolve_landlock_ripgrep()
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
                    extra_read_only=tuple(
                        path for path in (Path(opencode_bin), landlock_ripgrep_path) if path is not None
                    ),
                    env={
                        # Use only interpreters and native tools admitted by
                        # the Landlock read policy. Host paths may lead PATH
                        # but remain intentionally unreadable inside the
                        # sandbox unless explicitly whitelisted above.
                        "PATH": ":".join(
                            dict.fromkeys(
                                ([str(landlock_ripgrep_path.parent)] if landlock_ripgrep_path else [])
                                + ["/usr/bin", "/bin"]
                            )
                        ),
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
                        **native_env,
                    },
                )
            elif sandbox_network_mode == "proot":
                proot_stage_bash_allowed = enforce_proot_agent_permissions(
                    scratch_dir,
                    allow_hardened_shell=proot_allow_bash,
                    proot_native_tools_verified=proot_native_tools_verified,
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
                agent_command.append(
                    prompt
                    + "\n\n"
                    + proot_tool_notice(
                        shell_allowed=proot_stage_bash_allowed,
                        native_tools_verified=proot_native_tools_verified,
                    )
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
                    proot_statx_shim=proot_statx_shim,
                    env=native_env,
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
                    bash_default_timeout_ms=bash_default_timeout_ms,
                    native_compaction_continue_plugin_sha256=native_plugin_sha256,
                )
        with raw_stdout.open("w") as stdout_handle, raw_stderr.open("w") as stderr_handle:
            process_env = None if not sandbox else {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
            if sandbox and sandbox_network_mode == "proot":
                process_env = proot_launcher_env(proot_lib_dir)
            if not sandbox and native_env:
                process_env = {**os.environ, **native_env}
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
                        _signal_opencode_process_group(process.pid, signal.SIGTERM)
                        break
                    poll_completed_candidates(raw_stdout)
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
                            _signal_opencode_process_group(process.pid, signal.SIGTERM)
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
                                    _signal_opencode_process_group(process.pid, signal.SIGTERM)
                                    break
                    if repetition_guard is not None:
                        repetition_receipt = repetition_guard.poll(raw_stdout)
                        if repetition_receipt:
                            stop_reason = "repeated_observation"
                            _signal_opencode_process_group(process.pid, signal.SIGTERM)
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
                                    _signal_opencode_process_group(process.pid, signal.SIGTERM)
                                    break
                        if max_steps is not None and observed_steps >= int(max_steps):
                            stopped_after_step_cap = True
                            stop_reason = "step_cap"
                            _signal_opencode_process_group(process.pid, signal.SIGTERM)
                            break
                    if now >= deadline:
                        timed_out = True
                        _signal_opencode_process_group(process.pid, signal.SIGTERM)
                        break
                    time.sleep(0.25)
                try:
                    returncode = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    _signal_opencode_process_group(process.pid, signal.SIGKILL)
                    returncode = process.wait(timeout=15)
            finally:
                if native_repl_tool_enabled:
                    # The task-local REPL inherits this owned stage process
                    # group. Keep its state across calls and native compactions,
                    # then release it even when OpenCode exits naturally.
                    _signal_opencode_process_group(process.pid, signal.SIGTERM)
                with _ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
                    _ACTIVE_OPENCODE_PROCESS_GROUPS.discard(process.pid)
                poll_completed_candidates(raw_stdout, returned=True)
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
    native_compaction_events = extract_native_compaction_continue_events(events)
    event_log = sandbox_dir / "opencode.events.jsonl"
    stderr_log = sandbox_dir / "opencode.stderr.log"
    event_log.write_text(stdout, encoding="utf-8")
    stderr_log.write_text(stderr, encoding="utf-8")
    content = extract_opencode_text(events) or stdout or stderr
    usage = extract_opencode_usage(events)
    reasoning_capture = recover_opencode_reasoning(
        scratch_dir.resolve(), {str(e["sessionID"]) for e in events if e.get("sessionID")}
    )
    stage_error = None
    if timed_out:
        stage_error = f"opencode timed out after {timeout_s}s"
    elif returncode != 0 and not (
        stopped_after_artifact or stopped_after_step_cap or stopped_after_unmodified_step_cap or repetition_receipt
    ):
        stage_error = stderr[-4000:] or f"opencode exited with status {returncode}"
    return (
        {
            "backend": "opencode",
            "opencode_variant": variant,
            "bash_default_timeout_ms": bash_default_timeout_ms,
            "native_compaction_continue_plugin_enabled": native_plugin_sha256 is not None,
            "native_compaction_continue_plugin_sha256": native_plugin_sha256,
            "native_compaction_continue_plugin_path": (
                NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE if native_plugin_sha256 is not None else None
            ),
            "native_compaction_continue_plugin_scope": (
                NATIVE_COMPACTION_CONTINUE_PLUGIN_SCOPE if native_plugin_sha256 is not None else None
            ),
            "native_compaction_continue_plugin_isolated_globals": (
                native_plugin_sha256 is not None and sandbox and sandbox_network_mode == "isolated"
            ),
            "native_compaction_continue_events": native_compaction_events,
            "native_compaction_continue_event_count": native_compaction_events["count"],
            "native_compaction_continue_distinct_part_ids": native_compaction_events["distinct_part_ids"],
            **({"native_repl_stage_cleanup": "owned_process_group_sigterm"}
               if native_repl_tool_enabled else {}),
            "returncode": returncode,
            "stderr": stderr[-4000:],
            "events": len(events),
            "sandboxed": sandbox,
            "sandbox_network_mode": sandbox_network_mode if sandbox else "none",
            "sandbox_network_policy": (PROOT_NETWORK_POLICY if sandbox and sandbox_network_mode == "proot" else None),
            "landlock_rlm_bridge": bool(landlock_rlm_bridge),
            "landlock_relay_port": landlock_bridge_port,
            "landlock_ripgrep_path": (
                str(landlock_ripgrep_path) if landlock_ripgrep_path is not None else None
            ),
            "sandbox_arbitrary_shell_allowed": (
                proot_stage_bash_allowed if sandbox and sandbox_network_mode == "proot" else True
            ),
            "proot_native_tools_verified": bool(
                proot_native_tools_verified if sandbox and sandbox_network_mode == "proot" else False
            ),
            "proot_statx_shim": (
                str(_resolve_proot_statx_shim(proot_statx_shim))
                if sandbox and sandbox_network_mode == "proot" and proot_statx_shim is not None
                else None
            ),
            "stopped_after_artifact": stopped_after_artifact,
            "stopped_after_step_cap": stopped_after_step_cap,
            "stopped_after_unmodified_step_cap": stopped_after_unmodified_step_cap,
            "repeated_observation": repetition_receipt,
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
            "reasoning_capture": reasoning_capture,
            **({"completed_candidate_capture": {
                "enabled": True,
                "cutoff_unix": completed_candidate_cutoff_unix,
                "journal": candidate_observer.journal,
                "errors": candidate_observer_errors,
                "pending_message_ids": sorted(candidate_observer.pending),
                "model_feedback": False,
            }} if candidate_observer is not None else {}),
            "reasoning": reasoning_capture["text"],
            "usage_accounting": {
                "scope": "completed_steps_only",
                "reasoning_tokens_separately_reported": bool(usage.get("reasoning_tokens")),
                "interrupted_generation_tokens_included": False,
            },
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
