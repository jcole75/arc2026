#!/usr/bin/env python3
"""Run one label-safe ARC-2 query through Prime Agent in bubblewrap.

The agent sees only a generated task workspace, a minimal Python runtime, and a
loopback relay to the host's local model server.  Gold labels are loaded only
after the sandboxed Prime Agent process exits.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import eval_opencode_precommit_reconcile_arc2 as grouped  # noqa: E402
import eval_qwen38_27b_arc15_hard10_inspect_fast as base  # noqa: E402
import eval_qwen38_27b_code_harness as harness  # noqa: E402
from src.modules.opencode_arc_runner import build_landlock_sandbox_command  # noqa: E402


DEFAULT_CHALLENGES = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
)
DEFAULT_OUTPUT = (
    Path("/media/jcole75/8T/arc2026-models/qwen38/eval")
    / "arc2_holdout30_prime_agent_local3090_pilot.json"
)
DEFAULT_SCRATCH_ROOT = (
    Path("/media/jcole75/8T/arc2026-runs") / "prime-agent-arc2-pilot"
)

PRIME_PROTECTED_FIXTURE_FILES = ("README.md", "arc_data.json", "tests.py")


def prepare_prime_workspace(scratch_dir: Path) -> dict[str, Any]:
    """Remove OpenCode-only residue and fail closed on label/host artifacts."""
    tests_path = scratch_dir / "tests.py"
    tests_text = tests_path.read_text(encoding="utf-8")
    host_root = str(ROOT.resolve())
    occurrences = tests_text.count(host_root)
    if occurrences != 1:
        raise RuntimeError(
            "Prime workspace tests.py changed: expected exactly one host-root fallback, "
            f"found {occurrences}"
        )
    tests_path.write_text(
        tests_text.replace(host_root, "/opt/arc-runtime", 1),
        encoding="utf-8",
    )

    # The shared legacy seeder also writes an OpenCode provider config.  Prime
    # Agent does not use it, and its external schema URL is irrelevant residue.
    opencode_config = scratch_dir / "opencode.json"
    if opencode_config.exists():
        opencode_config.unlink()

    task_payload = json.loads((scratch_dir / "arc_data.json").read_text(encoding="utf-8"))
    if set(task_payload) != {"train", "test_input"}:
        raise RuntimeError(
            "Prime workspace arc_data.json must contain only train and test_input"
        )

    forbidden_fragments = {
        "host_repo": host_root,
        "solution_path": str(DEFAULT_SOLUTIONS.resolve()),
        "checkpoint": ".checkpoint",
        "submission": "submission.json",
        "oracle": "oracle_output",
        "external_http": "http://",
        "external_https": "https://",
    }
    scanned_files: list[str] = []
    for path in sorted(scratch_dir.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Prime workspace must not contain symlinks: {path}")
        if not path.is_file():
            continue
        relative = str(path.relative_to(scratch_dir))
        scanned_files.append(relative)
        text = path.read_text(encoding="utf-8", errors="replace")
        for kind, fragment in forbidden_fragments.items():
            if fragment in text:
                raise RuntimeError(
                    f"Prime workspace contains forbidden {kind} fragment in {relative}"
                )
    return {
        "label_free": True,
        "host_paths_absent": True,
        "external_urls_absent": True,
        "symlinks_absent": True,
        "files": scanned_files,
    }


def create_prime_host_fixture(scratch_dir: Path) -> dict[str, Any]:
    """Snapshot the label-free projection and verifier outside the guest tree."""
    scratch = scratch_dir.resolve()
    digest = hashlib.sha256(str(scratch).encode()).hexdigest()[:20]
    fixture_dir = scratch.parent / ".prime-host-fixtures" / digest
    if fixture_dir.exists():
        if fixture_dir.is_symlink() or not fixture_dir.is_dir():
            raise RuntimeError(f"unsafe Prime fixture destination: {fixture_dir}")
        shutil.rmtree(fixture_dir)
    fixture_dir.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    for name in PRIME_PROTECTED_FIXTURE_FILES:
        source = scratch / name
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"cannot snapshot unsafe Prime fixture: {source}")
        destination = fixture_dir / name
        shutil.copy2(source, destination)
        hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {
        "host_fixture_dir": str(fixture_dir),
        "protected_files": list(PRIME_PROTECTED_FIXTURE_FILES),
        "sha256": hashes,
    }


def _must_exist(path: Path, description: str) -> Path:
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"missing {description}: {resolved}")
    return resolved


def prime_runtime_paths(prime_bin: str) -> dict[str, Path]:
    command = shutil.which(prime_bin) if "/" not in prime_bin else prime_bin
    if not command:
        raise FileNotFoundError(f"Prime Agent executable not found: {prime_bin}")
    launcher = Path(command).resolve()
    # .../node/<version>/lib/node_modules/prime-agent/dist/bundle/cli.js
    node_prefix = launcher.parents[5]
    kernel_venv = _must_exist(
        Path.home() / ".prime/agent/kernel-venv", "Prime Agent kernel venv"
    )
    kernel_python = _must_exist(kernel_venv / "bin/python", "Prime Agent kernel Python")
    python_runtime = kernel_python.resolve().parents[1]
    return {
        "launcher": launcher,
        "node_prefix": _must_exist(node_prefix, "Prime Agent Node prefix"),
        "kernel_venv": kernel_venv,
        "python_runtime": _must_exist(python_runtime, "uv Python runtime"),
    }


def write_prime_config(config_dir: Path, *, port: int, model_id: str) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "providers": {
            "local-llamacpp": {
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "maxTokensField": "max_tokens",
                },
                "models": [
                    {
                        "id": model_id,
                        "name": "Local Qwen3.8-27B Q4_K_XL",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": 49152,
                        "maxTokens": 24576,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }
    (config_dir / "models.json").write_text(json.dumps(payload, indent=2) + "\n")


def build_sandbox_command(
    *,
    scratch_dir: Path,
    relay_dir: Path,
    port: int,
    model_id: str,
    prime_bin: str,
    bwrap_bin: str,
    autonomous_max_turns: int,
    autonomous_max_tokens: int,
    autonomous_timeout_ms: int,
) -> list[str]:
    runtime = prime_runtime_paths(prime_bin)
    runtime_tool = _must_exist(ROOT / "src/modules/arc_tools.py", "ARC runtime helper")
    bwrap = shutil.which(bwrap_bin) if "/" not in bwrap_bin else bwrap_bin
    if not bwrap:
        raise FileNotFoundError(f"bubblewrap not found: {bwrap_bin}")

    scratch_dir = scratch_dir.resolve()
    relay_dir = relay_dir.resolve()
    sandbox_dir = scratch_dir / ".sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = sandbox_dir / "loopback_proxy.py"
    proxy_path.write_text(harness.SANDBOX_PROXY_SCRIPT)
    write_prime_config(scratch_dir / ".prime-agent", port=port, model_id=model_id)
    (scratch_dir / ".cache").mkdir(exist_ok=True)
    (scratch_dir / ".xdg-data").mkdir(exist_ok=True)

    node_prefix = runtime["node_prefix"]
    launcher_inside = node_prefix / "bin/prime-agent"
    kernel_venv = runtime["kernel_venv"]
    python_runtime = runtime["python_runtime"]
    prompt = (
        harness.USER_PROMPT
        + " Use Prime Agent's persistent IPython tool for file operations and tests. "
        + "You may use recursive subagents only if they inspect the supplied workspace; "
        + "all requests share one local model slot, so keep them sequential and minimal."
    )

    return [
        str(bwrap),
        "--die-with-parent",
        "--new-session",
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
        "/home",
        "--dir",
        "/home/jcole75",
        "--dir",
        "/home/jcole75/.nvm",
        "--dir",
        "/home/jcole75/.nvm/versions",
        "--dir",
        "/home/jcole75/.nvm/versions/node",
        "--dir",
        "/home/jcole75/.prime",
        "--dir",
        "/home/jcole75/.prime/agent",
        "--dir",
        "/home/jcole75/.local",
        "--dir",
        "/home/jcole75/.local/share",
        "--dir",
        "/home/jcole75/.local/share/uv",
        "--dir",
        "/home/jcole75/.local/share/uv/python",
        "--dir",
        "/opt",
        "--dir",
        "/opt/arc-runtime",
        "--dir",
        "/opt/arc-runtime/src",
        "--dir",
        "/opt/arc-runtime/src/modules",
        "--ro-bind",
        str(runtime_tool),
        "/opt/arc-runtime/src/modules/arc_tools.py",
        "--dir",
        str(node_prefix.parent),
        "--ro-bind",
        str(node_prefix),
        str(node_prefix),
        "--dir",
        str(kernel_venv.parent),
        "--ro-bind",
        str(kernel_venv),
        str(kernel_venv),
        "--dir",
        str(python_runtime.parent),
        "--ro-bind",
        str(python_runtime),
        str(python_runtime),
        "--dir",
        "/workspace",
        "--bind",
        str(scratch_dir),
        "/workspace",
        "--dir",
        "/bridge",
        "--bind",
        str(relay_dir),
        "/bridge",
        "--clearenv",
        "--setenv",
        "HOME",
        "/home/jcole75",
        "--setenv",
        "PRIME_AGENT_CODING_AGENT_DIR",
        "/workspace/.prime-agent",
        "--setenv",
        "PRIME_AGENT_KERNEL_VENV",
        str(kernel_venv),
        "--setenv",
        "XDG_CACHE_HOME",
        "/workspace/.cache",
        "--setenv",
        "XDG_DATA_HOME",
        "/workspace/.xdg-data",
        "--setenv",
        "ARC_RUNTIME_ROOT",
        "/opt/arc-runtime",
        "--setenv",
        "PATH",
        f"{node_prefix / 'bin'}:/usr/bin:/bin",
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
        str(launcher_inside),
        "--print",
        "--mode",
        "json",
        "--offline",
        "--no-session",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-extensions",
        "--provider",
        "local-llamacpp",
        "--model",
        model_id,
        "--thinking",
        "xhigh",
        "--cwd",
        "/workspace",
        "--append-system-prompt",
        harness.SYSTEM_PROMPT,
        "--autonomous",
        "--autonomous-gate",
        "python3 tests.py",
        "--autonomous-max-turns",
        str(autonomous_max_turns),
        "--autonomous-max-tokens",
        str(autonomous_max_tokens),
        "--autonomous-timeout-ms",
        str(autonomous_timeout_ms),
        "--",
        prompt,
    ]


def build_landlock_prime_command(
    *,
    scratch_dir: Path,
    base_url: str,
    port: int,
    model_id: str,
    prime_bin: str,
    autonomous_max_turns: int,
    autonomous_max_tokens: int,
    autonomous_timeout_ms: int,
) -> list[str]:
    """Run the entire Prime daemon/kernel tree under host-enforced Landlock."""
    parsed_url = urlparse(base_url)
    if (
        parsed_url.scheme != "http"
        or parsed_url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or (parsed_url.port or 80) != port
    ):
        raise ValueError(
            "Prime Landlock sandbox requires the declared loopback HTTP model port"
        )
    runtime = prime_runtime_paths(prime_bin)
    runtime_tool = _must_exist(ROOT / "src/modules/arc_tools.py", "ARC runtime helper")
    scratch_dir = scratch_dir.resolve()
    write_prime_config(scratch_dir / ".prime-agent", port=port, model_id=model_id)
    for relative in (".cache", ".xdg-data", ".tmp", ".home"):
        (scratch_dir / relative).mkdir(exist_ok=True)

    # Keep the trusted verifier helper outside the model-writable workspace.
    # Its /tmp location discloses no repository, dataset, or result path.
    runtime_root = Path("/tmp") / f"arc-prime-runtime-{scratch_dir.name}"
    if runtime_root.exists():
        shutil.rmtree(runtime_root)
    runtime_module_dir = runtime_root / "src/modules"
    runtime_module_dir.mkdir(parents=True)
    shutil.copy2(runtime_tool, runtime_module_dir / "arc_tools.py")

    node_prefix = runtime["node_prefix"]
    launcher = node_prefix / "bin/prime-agent"
    kernel_venv = runtime["kernel_venv"]
    python_runtime = runtime["python_runtime"]
    prompt = (
        harness.USER_PROMPT
        + " Use Prime Agent's persistent IPython tool for file operations and tests. "
        + "Keep all work inside the supplied task workspace. Use no external services."
    )
    agent_command = [
        str(launcher),
        "--print",
        "--mode", "json",
        "--offline",
        "--no-session",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-extensions",
        "--provider", "local-llamacpp",
        "--model", model_id,
        "--thinking", "xhigh",
        "--cwd", str(scratch_dir),
        "--append-system-prompt", harness.SYSTEM_PROMPT,
        "--autonomous",
        "--autonomous-gate", "python3 tests.py",
        "--autonomous-max-turns", str(autonomous_max_turns),
        "--autonomous-max-tokens", str(autonomous_max_tokens),
        "--autonomous-timeout-ms", str(autonomous_timeout_ms),
        "--",
        prompt,
    ]
    return build_landlock_sandbox_command(
        scratch_dir=scratch_dir,
        command=agent_command,
        allow_connect_ports=(port,),
        extra_read_only=(node_prefix, kernel_venv, python_runtime, runtime_root),
        env={
            "HOME": str(scratch_dir / ".home"),
            "PRIME_AGENT_CODING_AGENT_DIR": str(scratch_dir / ".prime-agent"),
            "PRIME_AGENT_KERNEL_VENV": str(kernel_venv),
            "XDG_CACHE_HOME": str(scratch_dir / ".cache"),
            "XDG_DATA_HOME": str(scratch_dir / ".xdg-data"),
            "TMPDIR": str(scratch_dir / ".tmp"),
            "ARC_RUNTIME_ROOT": str(runtime_root),
            "PATH": (
                f"{node_prefix / 'bin'}:{kernel_venv / 'bin'}:"
                f"{python_runtime / 'bin'}:/usr/bin:/bin"
            ),
            "NO_PROXY": "127.0.0.1,localhost",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
        },
    )


def execute_prime_solver_sandboxed(  # noqa: PLR0912
    scratch_dir: Path,
) -> dict[str, Any]:
    """Verify model-generated code without ever executing it on the host directly."""
    scratch = scratch_dir.resolve()
    for relative in (".home", ".tmp"):
        (scratch / relative).mkdir(exist_ok=True)
    venv = _must_exist(ROOT / ".venv", "project verification venv")
    # Preserve the venv entry path rather than resolving its /usr/bin symlink;
    # Python uses that path to discover the venv's numpy/scipy site-packages.
    python_bin = venv / "bin/python"
    if not python_bin.exists():
        raise FileNotFoundError(f"missing project verification Python: {python_bin}")
    runtime_tool = _must_exist(ROOT / "src/modules/arc_tools.py", "ARC runtime helper")
    runtime_evidence = grouped.audit_runtime_tool()

    digest = hashlib.sha256(str(scratch).encode()).hexdigest()[:20]
    runtime_root = Path("/tmp") / f"arc-prime-verifier-{digest}"
    if runtime_root.exists() or runtime_root.is_symlink():
        if runtime_root.is_symlink() or not runtime_root.is_dir():
            raise RuntimeError(f"unsafe Prime verifier runtime path: {runtime_root}")
        shutil.rmtree(runtime_root)
    runtime_module_dir = runtime_root / "src/modules"
    runtime_module_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(runtime_tool, runtime_module_dir / "arc_tools.py")

    env = {
        "HOME": str(scratch / ".home"),
        "TMPDIR": str(scratch / ".tmp"),
        "PATH": f"{venv / 'bin'}:/usr/bin:/bin",
        "PYTHONPATH": str(runtime_root),
        "ARC_RUNTIME_ROOT": str(runtime_root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HTTP_PROXY": "",
        "HTTPS_PROXY": "",
        "ALL_PROXY": "",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    command = build_landlock_sandbox_command(
        scratch_dir=scratch,
        command=[str(python_bin), "tests.py"],
        extra_read_only=(venv, runtime_root),
        env=env,
    )
    try:
        completed = subprocess.run(
            command,
            cwd=scratch,
            capture_output=True,
            text=True,
            timeout=120,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode()
        return {
            "attempt_1": None,
            "attempt_2": None,
            "training_ok": False,
            "returncode": -1,
            "timed_out": True,
            "stdout": stdout,
            "error": (stderr + "\nPrime solver verification timed out after 120s").strip(),
            "runtime_tool": runtime_evidence,
            "network_allowed": False,
        }
    finally:
        if runtime_root.is_dir() and not runtime_root.is_symlink():
            shutil.rmtree(runtime_root)

    attempts: dict[str, Any] = {"attempt_1": None, "attempt_2": None}
    if completed.returncode == 0:
        prefixes = {
            "CANDIDATE_ATTEMPT_1=": "attempt_1",
            "CANDIDATE_ATTEMPT_2=": "attempt_2",
        }
        for line in completed.stdout.splitlines():
            for prefix, key in prefixes.items():
                if not line.startswith(prefix):
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    value = json.loads(line[len(prefix) :])
                    if grouped.valid_grid(value):
                        attempts[key] = value
    error = None
    if completed.returncode != 0 or attempts["attempt_1"] is None:
        error = (completed.stdout + "\n" + completed.stderr).strip()[-6000:]
        if not error:
            error = "Prime solver produced no valid candidate"
    return {
        **attempts,
        "training_ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "timed_out": False,
        "stdout": completed.stdout[-12000:],
        "error": error,
        "runtime_tool": runtime_evidence,
        "network_allowed": False,
    }


def parse_events(stdout: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    events: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    final_text = ""
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)
        if event.get("type") == "tool_execution_start":
            traces.append(
                {
                    "name": event.get("toolName") or "unknown",
                    "arguments": event.get("args") or {},
                    "call_id": event.get("toolCallId"),
                }
            )
        if event.get("type") == "message_end":
            message = event.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                texts = [
                    part.get("text", "")
                    for part in message.get("content", [])
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if texts:
                    final_text = "\n".join(texts)
    return events, traces, final_text


def audit_trace(traces: list[dict[str, Any]], *, sandbox_mode: str) -> dict[str, Any]:
    forbidden = {
        "host_workspace": "/home/jcole75/arc2026",
        "remote_host": "/home/ubuntu",
        "solution_file": "solutions.json",
        "checkpoint": ".checkpoint",
        "external_url": "http://",
        "network_command_curl": "curl ",
        "network_command_wget": "wget ",
        "network_command_ssh": "ssh ",
    }
    attempts: list[dict[str, Any]] = []
    for index, trace in enumerate(traces):
        payload = json.dumps(trace.get("arguments") or {}, sort_keys=True).lower()
        for kind, needle in forbidden.items():
            if needle.lower() in payload:
                attempts.append({"trace_index": index, "kind": kind, "needle": needle})
    return {
        "sandboxed": True,
        "sandbox_mode": sandbox_mode,
        "network_namespace_unshared": sandbox_mode == "bwrap",
        "landlock_filesystem_and_connect_filter": sandbox_mode == "landlock",
        "successful_forbidden_access": False,
        "attempted_forbidden_access": bool(attempts),
        "attempts": attempts,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    challenges = json.loads(Path(args.challenges).read_text())
    if args.task_id not in challenges:
        raise KeyError(f"task not found: {args.task_id}")
    task = challenges[args.task_id]
    if not 0 <= args.test_index < len(task["test"]):
        raise IndexError(f"test index out of range: {args.test_index}")

    scratch_dir = Path(args.scratch_root) / f"scratch_{args.task_id}_{args.test_index}"
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    harness.seed_code_workspace(
        task,
        args.test_index,
        scratch_dir,
        base_url=args.base_url,
        model_id=args.model_id,
    )
    workspace_preflight = prepare_prime_workspace(scratch_dir)
    host_fixture = create_prime_host_fixture(scratch_dir)

    parsed_url = urlparse(args.base_url)
    port = parsed_url.port or 80
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    timed_out = False
    if args.sandbox_mode == "landlock":
        command = build_landlock_prime_command(
            scratch_dir=scratch_dir,
            base_url=args.base_url,
            port=port,
            model_id=args.model_id,
            prime_bin=args.prime_bin,
            autonomous_max_turns=args.autonomous_max_turns,
            autonomous_max_tokens=args.autonomous_max_tokens,
            autonomous_timeout_ms=args.autonomous_timeout_ms,
        )
        relay_context: Any = contextlib.nullcontext()
    else:
        relay_context = harness.LocalModelRelay(args.base_url)
    with relay_context as relay:
        if args.sandbox_mode == "bwrap":
            assert relay is not None and relay.directory is not None
            command = build_sandbox_command(
                scratch_dir=scratch_dir,
                relay_dir=relay.directory,
                port=port,
                model_id=args.model_id,
                prime_bin=args.prime_bin,
                bwrap_bin=args.bwrap_bin,
                autonomous_max_turns=args.autonomous_max_turns,
                autonomous_max_tokens=args.autonomous_max_tokens,
                autonomous_timeout_ms=args.autonomous_timeout_ms,
            )
        try:
            completed = subprocess.run(
                command,
                cwd=scratch_dir,
                capture_output=True,
                text=True,
                timeout=args.timeout_s,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            returncode = completed.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
            stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode()
            stderr += f"\nPrime Agent timed out after {args.timeout_s}s"
            returncode = -1
            timed_out = True

    elapsed = time.monotonic() - t0
    events, traces, final_text = parse_events(stdout)
    sandbox_dir = scratch_dir / ".sandbox"
    event_log = sandbox_dir / "prime.events.jsonl"
    stderr_log = sandbox_dir / "prime.stderr.log"
    event_log.write_text(stdout)
    stderr_log.write_text(stderr)

    # The model process has exited before any gold labels are opened. Restore
    # immutable task/verifier files, then execute solver.py only inside a second
    # no-network Landlock sandbox. Never import model-generated code on the host.
    fixture_mutations = grouped.protected_fixture_mutations(scratch_dir, host_fixture)
    fixture_restore = grouped.restore_host_fixture(scratch_dir, host_fixture)
    solver_result = execute_prime_solver_sandboxed(scratch_dir)
    auto_output = solver_result.get("stdout") or solver_result.get("error") or ""
    traces.append(
        {
            "name": "sandboxed_host_solver_verification",
            "arguments": {"network_allowed": False},
            "output": auto_output,
        }
    )
    attempt_1 = solver_result.get("attempt_1")
    attempt_2 = solver_result.get("attempt_2")
    if attempt_1 is None:
        attempt_1, attempt_2 = base.parse_attempts_from_text(final_text)

    solutions = json.loads(Path(args.solutions).read_text())
    gold = solutions[args.task_id][args.test_index]
    hit_top1, hit_top2, _ = harness.score_attempts(attempt_1, attempt_2, gold)
    sandbox_audit = audit_trace(traces[:-1], sandbox_mode=args.sandbox_mode)
    protocol_clean = not fixture_mutations and not sandbox_audit["attempted_forbidden_access"]
    result = {
        "protocol": "prime-agent-sandboxed-local3090-v1",
        "task_id": args.task_id,
        "test_index": args.test_index,
        "model_id": args.model_id,
        "base_url": args.base_url,
        "started_at": started_at,
        "elapsed_s": elapsed,
        "returncode": returncode,
        "timed_out": timed_out,
        "event_count": len(events),
        "tool_calls": len(traces) - 1,
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "hit_top1": hit_top1,
        "hit_top2": hit_top2,
        "auto_submit_output": auto_output,
        "final_text": final_text,
        "stderr_tail": stderr[-4000:],
        "event_log": str(event_log),
        "stderr_log": str(stderr_log),
        "scratch_dir": str(scratch_dir),
        "workspace_preflight": workspace_preflight,
        "host_fixture": host_fixture,
        "protected_fixture_mutations": fixture_mutations,
        "protected_fixture_restore": fixture_restore,
        "solver_verification": solver_result,
        "protocol_clean": protocol_clean,
        "sandbox_audit": sandbox_audit,
        "settings": {
            "autonomous_max_turns": args.autonomous_max_turns,
            "autonomous_max_tokens": args.autonomous_max_tokens,
            "autonomous_timeout_ms": args.autonomous_timeout_ms,
            "timeout_s": args.timeout_s,
            "context_window": 49152,
            "max_output_tokens": 24576,
            "sandbox_mode": args.sandbox_mode,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument("--model-id", default=harness.LOCAL_MODEL_ID)
    parser.add_argument("--task-id", default="16b78196")
    parser.add_argument("--test-index", type=int, default=0)
    parser.add_argument("--challenges", default=str(DEFAULT_CHALLENGES))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--scratch-root", default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--prime-bin", default="prime-agent")
    parser.add_argument("--bwrap-bin", default="bwrap")
    parser.add_argument("--sandbox-mode", choices=("landlock", "bwrap"), default="landlock")
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--autonomous-max-turns", type=int, default=8)
    parser.add_argument("--autonomous-max-tokens", type=int, default=60000)
    parser.add_argument("--autonomous-timeout-ms", type=int, default=3000000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
