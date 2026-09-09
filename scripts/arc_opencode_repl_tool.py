#!/usr/bin/env python3
"""Seed the persistent training-only Python REPL as an OpenCode custom tool.

The OpenCode tool is deliberately a thin adapter around ``arc_training_repl.py``.
Each invocation runs the existing client in the tool's ``context.directory``;
the client therefore reuses the workspace Unix socket and its long-lived server
namespace.  This module does not change the evaluator, sandbox command, or
provider prompt.  It only installs the tool source, grants that one tool, and
freezes the already-installed offline plugin runtime in the workspace.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


TOOL_NAME = "arc_training_repl"
TOOL_SOURCE = r'''import { tool } from "@opencode-ai/plugin/tool"
import { lstat, stat } from "node:fs/promises"
import { spawn } from "node:child_process"
import { resolve } from "node:path"

const TOOL_NAME = "arc_training_repl"
const PYTHON = "/usr/bin/python3"
const REPL_SCRIPT = "arc_training_repl.py"
const MAX_CODE_CHARS = 200_000
// The Python CLI bounds cell stdout at 24,000 characters, but json.dumps uses
// ensure_ascii=True.  Escaped Unicode can therefore exceed 64 KiB on the
// wire.  Keep a generous finite transport bound and reject overflow before
// attempting to parse a partial JSON document.
const MAX_CAPTURE_BYTES = 1024 * 1024

type ProcessResult = {
  code: number | null
  signal: NodeJS.Signals | null
  stdout: string
  stderr: string
  stdoutBytesSeen: number
  stderrBytesSeen: number
  stdoutBytesCaptured: number
  stderrBytesCaptured: number
  stdoutTruncated: boolean
  stderrTruncated: boolean
}

function boundedCapture(maxBytes: number) {
  const chunks: Buffer[] = []
  let size = 0
  let seen = 0
  let truncated = false
  return {
    push(chunk: Buffer | string) {
      const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
      seen += data.length
      if (size >= maxBytes) {
        truncated = true
        return
      }
      const remaining = maxBytes - size
      chunks.push(data.subarray(0, remaining))
      size += Math.min(remaining, data.length)
      if (data.length > remaining) truncated = true
    },
    text() { return Buffer.concat(chunks).toString("utf8") },
    get bytesSeen() { return seen },
    get bytesCaptured() { return size },
    get truncated() { return truncated },
  }
}

async function runClient(
  workspace: string,
  operation: "cell" | "state",
  code: string,
  abort: AbortSignal,
): Promise<ProcessResult> {
  const script = resolve(workspace, REPL_SCRIPT)
  // /usr/bin/python3 is commonly a distro-managed symlink.  Follow that
  // trusted system link, while still rejecting a workspace-provided script
  // symlink below.
  const [pythonInfo, scriptInfo] = await Promise.all([stat(PYTHON), lstat(script)])
  if (!pythonInfo.isFile()) {
    throw new Error("persistent REPL Python executable is unavailable")
  }
  if (!scriptInfo.isFile() || scriptInfo.isSymbolicLink()) {
    throw new Error("persistent REPL script is missing or symlinked")
  }
  if (abort.aborted) throw new Error("persistent REPL tool was aborted")

  const child = spawn(PYTHON, operation === "state" ? [script, "--state"] : [script], {
    cwd: workspace,
    env: {
      ...process.env,
      PYTHONNOUSERSITE: "1",
      PYTHONDONTWRITEBYTECODE: "1",
    },
    stdio: ["pipe", "pipe", "pipe"],
    shell: false,
  })
  const stdout = boundedCapture(MAX_CAPTURE_BYTES)
  const stderr = boundedCapture(MAX_CAPTURE_BYTES)
  child.stdout.on("data", (chunk) => stdout.push(chunk))
  child.stderr.on("data", (chunk) => stderr.push(chunk))
  const onAbort = () => child.kill("SIGTERM")
  abort.addEventListener("abort", onAbort, { once: true })
  try {
    if (operation === "cell") child.stdin.end(code)
    else child.stdin.end()
    const exit = await new Promise<{ code: number | null, signal: NodeJS.Signals | null }>((resolveExit, reject) => {
      child.once("error", reject)
      child.once("close", (code, signal) => resolveExit({ code, signal }))
    })
    return {
      ...exit,
      stdout: stdout.text(),
      stderr: stderr.text(),
      stdoutBytesSeen: stdout.bytesSeen,
      stderrBytesSeen: stderr.bytesSeen,
      stdoutBytesCaptured: stdout.bytesCaptured,
      stderrBytesCaptured: stderr.bytesCaptured,
      stdoutTruncated: stdout.truncated,
      stderrTruncated: stderr.truncated,
    }
  } finally {
    abort.removeEventListener("abort", onAbort)
  }
}

export default tool({
  description:
    "Run one bounded Python cell in the persistent training-only ARC REPL. " +
    "The workspace REPL server preserves state across calls; query inputs and outputs are not available to it.",
  args: {
    code: tool.schema.string().optional().describe("Python training-analysis cell; omit only when operation is state"),
    operation: tool.schema.enum(["cell", "state"]).optional().describe(
      "Execute a cell (default) or request metadata-only state inventory",
    ),
  },
  async execute(args, context) {
    const operation = args.operation ?? "cell"
    const code = args.code ?? ""
    if (operation === "cell" && code.length === 0) {
      return JSON.stringify({ status: "REJECTED", error: "code is required for a cell operation" })
    }
    if (code.length > MAX_CODE_CHARS) {
      return JSON.stringify({ status: "REJECTED", error: `cell exceeds ${MAX_CODE_CHARS} characters` })
    }
    const workspace = resolve(context.directory)
    try {
      const result = await runClient(workspace, operation, code, context.abort)
      let parsed: unknown
      if (result.stdoutTruncated) {
        return JSON.stringify({
          status: "REPL_ERROR",
          error: `persistent REPL stdout exceeded ${MAX_CAPTURE_BYTES} bytes; refusing partial JSON`,
          stdout_bytes_seen: result.stdoutBytesSeen,
          stdout_bytes_captured: result.stdoutBytesCaptured,
          stderr: result.stderr,
          stderr_truncated: result.stderrTruncated,
          returncode: result.code,
          signal: result.signal,
        })
      }
      try {
        parsed = JSON.parse(result.stdout)
      } catch {
        return JSON.stringify({
          status: "REPL_ERROR",
          error: "persistent REPL client returned non-JSON output",
          returncode: result.code,
          signal: result.signal,
          stdout: result.stdout,
          stderr: result.stderr,
          stdout_truncated: result.stdoutTruncated,
          stderr_truncated: result.stderrTruncated,
        })
      }
      if (result.code !== 0 || result.signal !== null) {
        return JSON.stringify({
          status: "REPL_ERROR",
          result: parsed,
          returncode: result.code,
          signal: result.signal,
          stderr: result.stderr,
          stderr_truncated: result.stderrTruncated,
        })
      }
      return JSON.stringify(parsed)
    } catch (error) {
      return JSON.stringify({
        status: "REPL_ERROR",
        error: error instanceof Error ? error.message : String(error),
      })
    }
  },
})
'''

TOOL_INSTRUCTION = (
    "Use the `arc_training_repl` custom tool for persistent Python analysis of "
    "training pairs. Keep cells training-only; never put query inputs, query "
    "outputs, labels, or scores into the REPL. State persists across calls."
)

DIRECT_CELL_PROMPT = '''Use the `arc_training_repl` tool with `operation="cell"` and Python in `code`:
```python
for i, pair in enumerate(train):
    print(i, len(pair["input"]), len(pair["input"][0]),
          len(pair["output"]), len(pair["output"][0]))
```
Use `operation="state"` to inspect the persistent variables and last cell status.
'''


def direct_native_repl_prompt(prompt: str) -> str:
    """Change the cell interface example, preserving reasoning and helper budgets."""
    start = "Run a cell with:\npython3 arc_training_repl.py <<'PY'\n"
    if prompt.count(start) != 1:
        raise ValueError('Expected exactly one legacy REPL cell example')
    before, rest = prompt.split(start, 1)
    if '\nPY\n' not in rest:
        raise ValueError('Missing end of legacy REPL cell example')
    _, after = rest.split('\nPY\n', 1)
    result = before + DIRECT_CELL_PROMPT + after
    return result.replace('`python3 arc_training_repl.py --state`',
                          '`arc_training_repl` with `operation="state"`')

# Relative workspace files whose bytes belong in a trusted fixture snapshot
# after this tool is seeded.  The runtime's node_modules tree and its XDG
# symlink are intentionally excluded; they are dependency material, not ARC
# workspace inputs.
PROTECTED_FILES = (
    "arc_training_repl.py",
    "README.md",
    "opencode.json",
    ".opencode/tools/arc_training_repl.ts",
    ".opencode/package.json",
    ".opencode/package-lock.json",
    ".config/opencode/package.json",
    ".config/opencode/package-lock.json",
    "native-repl-runtime-manifest.json",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_write(path: Path, data: bytes, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _runtime_root(runtime_node_modules: Path | None) -> Path:
    configured = runtime_node_modules
    if configured is None:
        configured_value = os.environ.get("OPENCODE_REPL_TOOL_RUNTIME") or os.environ.get(
            "OPENCODE_ATOMIC_TOOL_RUNTIME"
        )
        configured = (
            Path(configured_value)
            if configured_value
            else Path.home() / ".config" / "opencode" / "node_modules"
        )
    return configured.expanduser().resolve()


def _freeze_plugin_runtime(scratch_dir: Path, runtime_node_modules: Path | None) -> dict[str, Any]:
    source_modules = _runtime_root(runtime_node_modules)
    if not source_modules.is_dir() or source_modules.is_symlink():
        raise FileNotFoundError(f"offline custom-tool runtime is missing or symlinked: {source_modules}")
    required = (source_modules / "@opencode-ai" / "plugin", source_modules / "zod")
    for source in required:
        if not source.is_dir() or source.is_symlink():
            raise FileNotFoundError(f"offline custom-tool runtime package is missing: {source}")

    tool_parent = scratch_dir / ".opencode"
    runtime_dir = tool_parent / "node_modules"
    shutil.copytree(source_modules, runtime_dir, dirs_exist_ok=True)
    copied_metadata: list[str] = []
    for metadata_name in ("package.json", "package-lock.json"):
        metadata_source = source_modules.parent / metadata_name
        if not metadata_source.is_file() or metadata_source.is_symlink():
            raise FileNotFoundError(f"offline custom-tool runtime metadata is missing: {metadata_source}")
        _atomic_write(tool_parent / metadata_name, metadata_source.read_bytes())
        copied_metadata.append(metadata_name)

    xdg_runtime = scratch_dir / ".config" / "opencode"
    xdg_runtime.mkdir(parents=True, exist_ok=True)
    xdg_modules = xdg_runtime / "node_modules"
    expected_target = "../../.opencode/node_modules"
    if xdg_modules.exists() or xdg_modules.is_symlink():
        if not xdg_modules.is_symlink() or os.readlink(xdg_modules) != expected_target:
            raise FileExistsError(f"unexpected existing XDG custom-tool runtime: {xdg_modules}")
    else:
        xdg_modules.symlink_to(expected_target)
    for metadata_name in copied_metadata:
        _atomic_write(xdg_runtime / metadata_name, (source_modules.parent / metadata_name).read_bytes())
    return {
        "source": str(source_modules),
        "workspace_runtime": str(runtime_dir),
        "xdg_runtime": str(xdg_runtime),
        "metadata": copied_metadata,
    }


def seed_native_repl_tool(
    scratch_dir: Path,
    runtime_node_modules: Path | None = None,
) -> dict[str, Any]:
    """Install the persistent REPL tool without changing generic tool policy.

    The returned dictionary is a provenance receipt for the caller.  The
    provider configuration and all existing permission entries are preserved;
    only ``permission.arc_training_repl`` is set to ``allow``.
    """

    scratch_dir = Path(scratch_dir).resolve()
    if not scratch_dir.is_dir() or scratch_dir.is_symlink():
        raise FileNotFoundError(f"REPL tool workspace is missing or symlinked: {scratch_dir}")
    config_path = scratch_dir / "opencode.json"
    if not config_path.is_file() or config_path.is_symlink():
        raise FileNotFoundError(f"OpenCode config is missing or symlinked: {config_path}")
    config_bytes_before = config_path.read_bytes()
    config = json.loads(config_bytes_before)
    if not isinstance(config, dict):
        raise ValueError("OpenCode config must be a JSON object")
    permission = config.get("permission")
    if permission is None:
        permission = {}
        config["permission"] = permission
    if not isinstance(permission, dict):
        raise ValueError("OpenCode permission must be an object")
    permission[TOOL_NAME] = "allow"

    tool_dir = scratch_dir / ".opencode" / "tools"
    tool_path = tool_dir / f"{TOOL_NAME}.ts"
    tool_bytes = TOOL_SOURCE.encode("utf-8")
    # Validate and freeze the offline runtime before publishing either the
    # tool or the permission change.  A missing dependency must not leave a
    # workspace looking partially configured for a later resume.
    runtime = _freeze_plugin_runtime(scratch_dir, runtime_node_modules)
    try:
        from arc_opencode_repl_runtime import runtime_manifest
    except ImportError:
        from scripts.arc_opencode_repl_runtime import runtime_manifest
    workspace_manifest = runtime_manifest(scratch_dir / ".opencode" / "node_modules")
    _atomic_write(scratch_dir / "native-repl-runtime-manifest.json",
                  (json.dumps(workspace_manifest, sort_keys=True) + "\n").encode())
    runtime["workspace_sha256"] = workspace_manifest["sha256"]
    runtime["entry_count"] = workspace_manifest["entry_count"]
    _atomic_write(tool_path, tool_bytes, mode=0o600)
    _atomic_write(config_path, (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return {
        "schema": "opencode-native-repl-tool-seed-v1",
        "tool_name": TOOL_NAME,
        "tool_path": str(tool_path),
        "tool_source_sha256": _sha256_bytes(tool_bytes),
        "config_path": str(config_path),
        "config_sha256_before": _sha256_bytes(config_bytes_before),
        "config_sha256_after": _sha256_bytes(config_path.read_bytes()),
        "permission_change": {TOOL_NAME: "allow"},
        "generic_permissions_unchanged": True,
        "provider_configuration_unchanged": True,
        "instruction_injected": False,
        "protected_files": list(PROTECTED_FILES),
        "runtime": runtime,
        "persistent_server_cli": "arc_training_repl.py client reuses .training-repl.sock",
        "sandbox_policy_changed": False,
    }


def seed_arc_repl_tool(scratch_dir: Path, runtime_node_modules: Path | None = None) -> dict[str, Any]:
    """Compatibility alias for callers that use the shorter ARC name."""

    return seed_native_repl_tool(scratch_dir, runtime_node_modules)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_dir", type=Path)
    parser.add_argument("--runtime-node-modules", type=Path)
    args = parser.parse_args()
    print(json.dumps(seed_native_repl_tool(args.scratch_dir, args.runtime_node_modules), indent=2))
