#!/usr/bin/env python3
"""Prepare and locally test a commit-only OpenCode rescue arm.

Preparation copies the frozen first-candidate/thinking-repair control, adds an
opt-in rescue permission context, and does not dispatch or start any workload.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN = "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910"
RUN_ID = "opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910"
SOURCE_BUNDLE = RUNS / f"{SOURCE_RUN}_prepared/bundle"
OUTPUT_ROOT = RUNS / f"{RUN_ID}_prepared"
BUNDLE = OUTPUT_ROOT / "bundle"
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
REMOTE_BUNDLE = f"{REMOTE_OUTPUT}/bundle"
CONTAINER = "arc-rlm27-commit-only-rescue-halfbudget-20260910"
PREDECESSOR = f"{REMOTE_ROOT}/opencode_rlm27_first_candidate_text_only_runtime_v2_halfbudget_random15_20260910"
PANEL_SHA = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
SEED = 20260910
EVAL_PATH = "scripts/eval_opencode_precommit_reconcile_arc2.py"
FALLBACK_PATH = "scripts/run_nvarc_opencode_fallback.py"
RUNNER_PATH = "scripts/run_rlm_vision_pair.py"


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value: Any) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_manifest(bundle: Path) -> dict[str, str]:
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    entries: dict[str, str] = {}
    for row in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if row.strip():
            digest, name = row.split(maxsplit=1)
            name = name.lstrip("*")
            if Path(name).is_absolute() or ".." in Path(name).parts or name in entries:
                raise RuntimeError(f"unsafe manifest entry: {name}")
            entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
            raise RuntimeError(f"unsafe bundle member: {path}")
        rows.append(f"{sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    raw = ("\n".join(rows) + "\n").encode()
    (bundle / "SHA256SUMS").write_bytes(raw)
    return sha_bytes(raw)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID).replace(
            "arc-rlm27-first-candidate-thinking-repair-20260910", CONTAINER
        )
    if isinstance(value, list):
        return [replace_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_identity(item) for key, item in value.items()}
    return value


def arg_value(argv: list[str], flag: str) -> str:
    index = argv.index(flag)
    return argv[index + 1]


def patch_runner(path: Path) -> dict[str, str]:
    before = path.read_text(encoding="utf-8")
    anchor = "            if plan.get('no_write_rescue_disable_thinking') is True:\n                run.append('--no-write-rescue-disable-thinking')\n"
    if before.count(anchor) != 1:
        raise RuntimeError("runner indented anchor mismatch")
    after = before.replace(
        anchor,
        anchor + "            if plan.get('no_write_rescue_commit_only') is True:\n                run.append('--no-write-rescue-commit-only')\n",
        1,
    )
    anchor = "        if plan.get('no_write_rescue_disable_thinking') is True:\n            run.append('--no-write-rescue-disable-thinking')\n"
    if after.count(anchor) != 1:
        raise RuntimeError("runner top-level anchor mismatch")
    after = after.replace(
        anchor,
        anchor + "        if plan.get('no_write_rescue_commit_only') is True:\n            run.append('--no-write-rescue-commit-only')\n",
        1,
    )
    path.write_text(after, encoding="utf-8")
    return {"path": RUNNER_PATH, "before_sha256": sha_bytes(before.encode()), "after_sha256": sha_file(path)}


def patch_fallback(path: Path) -> dict[str, str]:
    before = path.read_text(encoding="utf-8")
    anchor = '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n'
    if before.count(anchor) != 1:
        raise RuntimeError("fallback parser anchor mismatch")
    after = before.replace(
        anchor,
        anchor + """    parser.add_argument(
        "--no-write-rescue-commit-only",
        action="store_true",
        help="Allow native read/write/edit only during no-write rescue; deny bash and the custom REPL route.",
    )
""",
        1,
    )
    anchor = '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    if after.count(anchor) != 1:
        raise RuntimeError("fallback metadata anchor mismatch")
    after = after.replace(anchor, anchor + '            "no_write_rescue_commit_only": bool(getattr(args, "no_write_rescue_commit_only", False)),\n', 1)
    anchor = '        "no_write_rescue_disable_thinking": bool(args.no_write_rescue_disable_thinking),\n'
    if after.count(anchor) != 1:
        raise RuntimeError("fallback identity anchor mismatch")
    after = after.replace(anchor, anchor + '        "no_write_rescue_commit_only": bool(args.no_write_rescue_commit_only),\n', 1)
    path.write_text(after, encoding="utf-8")
    return {"path": FALLBACK_PATH, "before_sha256": sha_bytes(before.encode()), "after_sha256": sha_file(path)}


def patch_evaluator(path: Path) -> dict[str, str]:
    before = path.read_text(encoding="utf-8")
    source = before
    anchor = "def session_id_from_event_log(path: Path) -> str | None:\n"
    if source.count(anchor) != 1:
        raise RuntimeError("evaluator helper anchor mismatch")
    helper = r'''@contextlib.contextmanager
def stage_no_write_rescue_commit_only_permissions(scratch_dir: Path, enabled: bool):
    """Allow native read/write/edit only during one rescue process."""
    path = scratch_dir / "opencode.json"
    receipt: dict[str, Any] = {
        "enabled": bool(enabled),
        "scope": "same-session no_write_rescue process only",
        "config_path": str(path),
        "allowed_native_tools": ["read", "write", "edit"],
        "denied_exploratory_tools": ["bash", "arc_training_repl"],
        "exception_path_tested": False,
        "restoration_exact": None,
    }
    if not enabled:
        yield receipt
        return
    original = path.read_bytes()
    original_sha256 = hashlib.sha256(original).hexdigest()
    config = json.loads(original.decode("utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("permission"), dict):
        raise RuntimeError("commit-only rescue requires a permission object")
    permission = config["permission"]
    keys = (
        "*", "bash", "read", "write", "edit", "arc_training_repl",
        "external_directory", "webfetch", "websearch",
    )
    receipt["original_permissions"] = {key: permission.get(key) for key in keys}
    permission["*"] = "deny"
    for key in ("bash", "arc_training_repl"):
        permission[key] = "deny"
    for key in ("read", "write", "edit"):
        permission[key] = "allow"
    for key in ("external_directory", "webfetch", "websearch"):
        permission[key] = "deny"
    effective = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if effective == original:
        raise RuntimeError("commit-only permission staging produced no delta")
    _atomic_replace_config_bytes(path, effective)
    receipt.update({
        "original_sha256": original_sha256,
        "effective_sha256": hashlib.sha256(effective).hexdigest(),
        "effective_permissions": {key: permission.get(key) for key in keys},
        "original_bytes": len(original),
        "effective_bytes": len(effective),
    })
    try:
        yield receipt
    except BaseException as exc:
        receipt["exception_path_tested"] = True
        receipt["exception_type"] = type(exc).__name__
        raise
    finally:
        _atomic_replace_config_bytes(path, original)
        restored = path.read_bytes()
        receipt["restored_sha256"] = hashlib.sha256(restored).hexdigest()
        receipt["restoration_exact"] = restored == original
        if restored != original:
            raise RuntimeError("commit-only permission restoration was not byte-exact")

'''
    source = source.replace(anchor, helper + anchor, 1)

    anchor = "NO_WRITE_RESCUE_PROMPT = "
    position = source.find(anchor)
    if position < 0:
        raise RuntimeError("rescue prompt anchor mismatch")
    prompt = '''COMMIT_ONLY_RESCUE_PROMPT = """
Commit one executable hypothesis now. Use only native read, write, and edit
tools in the workspace. Do not use bash or a Python/REPL tool, and do not
print XML tool calls. Write a complete solver.py defining transform(grid) and
stop after the write/edit; the host will run the unchanged training-only
verifier and provide repair feedback in the next normal-thinking stage.
""".strip()

'''
    source = source[:position] + prompt + source[position:]

    # Wrap only the existing rescue call. This avoids changing the initial
    # solver or the subsequent same-session repair stage.
    old = """        with stage_no_write_rescue_thinking_override(
            scratch_dir,
            bool(getattr(args, "no_write_rescue_disable_thinking", False)),
        ) as no_write_rescue_thinking_receipt:
            no_write_rescue_stage = run_stage(
"""
    new = """        with stage_no_write_rescue_thinking_override(
            scratch_dir,
            bool(getattr(args, "no_write_rescue_disable_thinking", False)),
        ) as no_write_rescue_thinking_receipt:
            with stage_no_write_rescue_commit_only_permissions(
                scratch_dir,
                bool(getattr(args, "no_write_rescue_commit_only", False)),
            ) as no_write_rescue_permissions_receipt:
                no_write_rescue_stage = run_stage(
"""
    if source.count(old) != 1:
        raise RuntimeError("rescue invocation anchor mismatch")
    source = source.replace(old, new, 1)
    start = source.index("                no_write_rescue_stage = run_stage(\n", source.index("stage_no_write_rescue_commit_only_permissions"))
    end = source.index("        no_write_rescue_stage[\"thinking_override\"]", start)
    block = source[start:end]
    lines = block.splitlines(keepends=True)
    # Keep the assignment line at the new indent and indent the arguments.
    lines = [lines[0]] + [("    " + line if line.strip() else line) for line in lines[1:]]
    source = source[:start] + "".join(lines) + source[end:]
    source = source.replace(
        "            )\n        no_write_rescue_stage[\"thinking_override\"]",
        "                )\n            no_write_rescue_stage[\"commit_only_permissions\"] = no_write_rescue_permissions_receipt\n        no_write_rescue_stage[\"thinking_override\"]",
        1,
    )

    old = 'prompt=(NO_WRITE_RESCUE_PROMPT + ("\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),'
    new = 'prompt=((COMMIT_ONLY_RESCUE_PROMPT if bool(getattr(args, "no_write_rescue_commit_only", False)) else NO_WRITE_RESCUE_PROMPT) + ("\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),'
    if source.count(old) != 1:
        raise RuntimeError("rescue prompt call anchor mismatch")
    source = source.replace(old, new, 1)

    old = '        no_write_rescue_stage["thinking_override"] = no_write_rescue_thinking_receipt\n'
    if source.count(old) != 1:
        raise RuntimeError("rescue receipt anchor mismatch")
    source = source.replace(old, old + '        no_write_rescue_stage["commit_only_permissions"] = no_write_rescue_permissions_receipt\n', 1)

    old = '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    if source.count(old) != 1:
        raise RuntimeError("evaluator metadata anchor mismatch")
    source = source.replace(old, old + '            "no_write_rescue_commit_only": bool(getattr(args, "no_write_rescue_commit_only", False)),\n', 1)
    path.write_text(source, encoding="utf-8")
    compile(source, str(path), "exec")
    return {"path": EVAL_PATH, "before_sha256": sha_bytes(before.encode()), "after_sha256": sha_file(path)}


def local_policy_test(bundle: Path) -> dict[str, Any]:
    module = load_module("commit_only_rescue_eval", bundle / EVAL_PATH)
    original = {
        "$schema": "https://opencode.ai/config.json",
        "permission": {
            "*": "allow", "bash": "allow", "read": "deny", "write": "deny",
            "edit": "deny", "arc_training_repl": "allow", "external_directory": "deny",
        },
    }
    with tempfile.TemporaryDirectory(prefix="commit-only-rescue-policy-") as td:
        workspace = Path(td)
        config = workspace / "opencode.json"
        before = json.dumps(original, indent=2).encode() + b"\n"
        config.write_bytes(before)
        try:
            with module.stage_no_write_rescue_commit_only_permissions(workspace, True) as receipt:
                effective = read_json(config)["permission"]
                assert effective["*"] == "deny"
                assert all(effective[key] == "allow" for key in ("read", "write", "edit"))
                assert all(effective[key] == "deny" for key in ("bash", "arc_training_repl"))
                assert all(effective[key] == "deny" for key in ("external_directory", "webfetch", "websearch"))
                assert receipt["effective_sha256"] != receipt["original_sha256"]
        except Exception:
            raise
        assert config.read_bytes() == before
        assert receipt["restoration_exact"] is True
        try:
            with module.stage_no_write_rescue_commit_only_permissions(workspace, True):
                raise ValueError("synthetic stage failure")
        except ValueError:
            pass
        assert config.read_bytes() == before
        with module.stage_no_write_rescue_commit_only_permissions(workspace, False) as disabled:
            assert config.read_bytes() == before
            assert disabled["enabled"] is False
    return {
        "status": "PASS", "model_calls": 0, "gpu_actions": 0,
        "query_labels_or_solutions_used": False,
        "checks": [
            "native read/write/edit permissions are explicit",
            "bash and the known custom REPL route are denied",
            "config restores after success and exception",
            "disabled context is byte-noop",
        ],
    }


def native_permission_smoke(bundle: Path) -> dict[str, Any]:
    """Exercise the real OpenCode binary against a deterministic fake provider."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import time

    harness = load_module(
        "commit_only_frozen_opencode_harness",
        bundle / "src/modules/opencode_arc_runner.py",
    )
    expected = b"def transform(grid):\n    return grid\n"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def _json(self, value: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _sse(self, chunks: list[dict[str, Any]]) -> None:
            body = b"".join(
                b"data: " + json.dumps(chunk, separators=(",", ":")).encode() + b"\n\n"
                for chunk in chunks
            ) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/models"):
                self._json({"object": "list", "data": [{"id": "synthetic", "object": "model"}]})
            else:
                self._json({"ok": True})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(max(0, length)) or b"{}")
            self.server.requests.append(payload)  # type: ignore[attr-defined]
            tool_names = {
                str(tool.get("function", {}).get("name"))
                for tool in (payload.get("tools") or [])
                if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
            }
            self.server.tool_names.update(tool_names)  # type: ignore[attr-defined]
            messages = payload.get("messages") or []
            tool_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
            if not tool_messages:
                arguments = {
                    "filePath": "/workspace/solver.py",
                    "content": expected.decode(),
                }
                call = {
                    "index": 0,
                    "id": "call_write_solver",
                    "type": "function",
                    "function": {"name": "write", "arguments": json.dumps(arguments, separators=(",", ":"))},
                }
                self._sse([
                    {
                        "id": "synthetic-write",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "synthetic",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]}, "finish_reason": None}],
                    },
                    {
                        "id": "synthetic-write",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "synthetic",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                    },
                ])
                return
            self._sse([
                {
                    "id": "synthetic-final",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "synthetic",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "write complete"}, "finish_reason": None}],
                },
                {
                    "id": "synthetic-final",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "synthetic",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
                },
            ])

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def __init__(self) -> None:
            super().__init__(("127.0.0.1", 0), Handler)
            self.requests: list[dict[str, Any]] = []
            self.tool_names: set[str] = set()
            self.thread = threading.Thread(target=self.serve_forever, daemon=True)

        def __enter__(self):
            self.thread.start()
            return self

        def __exit__(self, *_exc: Any) -> None:
            self.shutdown()
            self.server_close()
            self.thread.join(timeout=5)

    with tempfile.TemporaryDirectory(prefix="commit-only-native-smoke-") as td:
        workspace = Path(td)
        with Server() as server:
            base_url = f"http://127.0.0.1:{server.server_address[1]}"
            config = {
                "$schema": "https://opencode.ai/config.json",
                "model": "llama.cpp/synthetic",
                "provider": {
                    "llama.cpp": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "synthetic provider",
                        "options": {"baseURL": base_url + "/v1"},
                        "models": {"synthetic": {"limit": {"context": 32768, "output": 2048}}},
                    }
                },
                "permission": {
                    "*": "deny", "read": "allow", "write": "allow", "edit": "allow",
                    "bash": "deny", "arc_training_repl": "deny",
                    "external_directory": "deny", "webfetch": "deny", "websearch": "deny",
                },
            }
            (workspace / "opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            (workspace / "README.md").write_text("synthetic native write permission test\n", encoding="utf-8")
            result, _content, trace = harness.run_opencode_agent(
                workspace,
                base_url=base_url,
                model="llama.cpp/synthetic",
                timeout_s=60,
                opencode_bin="/home/jcole75/.opencode/bin/opencode",
                sandbox=True,
                bwrap_bin="/usr/bin/bwrap",
                prompt="Use only the native write tool once, then stop.",
                variant="xhigh",
                sandbox_network_mode="isolated",
            )
            names = [str(row.get("name") or "") for row in trace]
            if "opencode_harness" in names or names != ["write"]:
                raise RuntimeError(f"synthetic native write trace mismatch: {names!r}")
            if not server.tool_names.issubset({"read", "write", "edit"}):
                raise RuntimeError(f"wildcard deny leaked tools: {sorted(server.tool_names)!r}")
            if "write" not in server.tool_names:
                raise RuntimeError(f"native write was not advertised: {sorted(server.tool_names)!r}")
            solver = workspace / "solver.py"
            if not solver.is_file() or solver.read_bytes() != expected:
                raise RuntimeError("synthetic native write did not create exact solver.py")
            return {
                "status": "PASS",
                "external_model_calls": 0,
                "synthetic_provider_requests": len(server.requests),
                "advertised_tools": sorted(server.tool_names),
                "executed_trace": names,
                "solver_sha256": sha_bytes(expected),
                "returncode": result.get("returncode"),
            }


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f"missing frozen source bundle: {SOURCE_BUNDLE}")
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f"refusing to overwrite existing target: {OUTPUT_ROOT}")
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_plan = read_json(SOURCE_BUNDLE / "PLAN.json")
    required = {
        "run_id": SOURCE_RUN, "seed": SEED, "challenge_sha256": PANEL_SHA,
        "task_count": 15, "query_count": 23, "concurrency": 15,
        "external_budget_seconds": 990.0, "root_context_size": 262144,
        "root_output_limit": 32768, "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf", "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True, "first_candidate_thinking_repair": True,
    }
    for key, expected in required.items():
        if source_plan.get(key) != expected:
            raise RuntimeError(f"source plan mismatch {key}: {source_plan.get(key)!r} != {expected!r}")
    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if set(verify_manifest(BUNDLE)) != set(source_entries):
        raise RuntimeError("copied bundle membership differs from source")
    for name in ("PLAN.json", "COMMANDS.json", "SERVER_COMMAND.json", "BUDGET_POLICY.json"):
        write_json(BUNDLE / name, replace_identity(read_json(BUNDLE / name)))
    runner_patch = patch_runner(BUNDLE / RUNNER_PATH)
    fallback_patch = patch_fallback(BUNDLE / FALLBACK_PATH)
    evaluator_patch = patch_evaluator(BUNDLE / EVAL_PATH)
    behavior = local_policy_test(BUNDLE)
    native_smoke = native_permission_smoke(BUNDLE)
    write_json(OUTPUT_ROOT / "COMMIT_ONLY_PERMISSION_BEHAVIOR_TEST.json", behavior)
    write_json(OUTPUT_ROOT / "COMMIT_ONLY_NATIVE_OPENCODE_SMOKE.json", native_smoke)

    plan = read_json(BUNDLE / "PLAN.json")
    plan.update({
        "run_id": RUN_ID, "experiment": RUN_ID, "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT,
        "prepared_artifact_root": str(OUTPUT_ROOT), "dispatch_status": "prepared_not_dispatched",
        "status_at_freeze": "prepared_not_dispatched", "predecessor": PREDECESSOR,
        "predecessor_summary_path": PREDECESSOR + "/TERMINAL",
        "predecessor_terminal_marker": "TERMINAL", "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_assignment": "wait for text-only runtime v2 terminal; independent thereafter",
        "source_run_id": SOURCE_RUN, "no_write_rescue_commit_only": True,
        "no_write_rescue_commit_only_scope": "rescue only; native read/write/edit allowed, bash and custom REPL denied",
        "no_write_rescue_commit_only_wildcard": "deny; only explicit read/write/edit are allowed",
        "no_write_rescue_commit_only_thinking": "inherits explicit nonthinking rescue; exact original config restored before same-session xhigh repair",
        "no_write_rescue_commit_only_prompt": "write one executable solver.py hypothesis using native read/write/edit, then stop for host training-only verification",
        "treatment": "initial six-step reasoning, nonthinking commit-only rescue, same-session xhigh training repair",
        "purpose": "Test whether eliminating exploratory shell/REPL churn while preserving native write improves delivery.",
        "single_factor_treatment": {
            "factor": "no_write_rescue_commit_only_permissions", "control": False, "treatment": True,
            "initial_unchanged_solver_trigger": 6, "prompt_changed": True,
            "model_or_server_settings_changed": False, "solver_abandonment": False,
            "total_reasoning_cap": False, "same_session_thinking_resume": True,
            "full_output_limit_retained": True,
        },
        "comparison_limits": [
            "Only the rescue-stage permission map and rescue prompt change from the frozen control.",
            "Initial solver, first six-step trigger, model/server, panel, seed, concurrency, context/output, and global 990-second budget are preserved.",
            "Rescue keeps explicit enable_thinking=false; original config bytes are restored before ordinary xhigh repair.",
            "Native read/write/edit are allowed; bash and the known custom arc_training_repl route are denied during rescue.",
            "The wildcard permission is deny, so unspecified OpenCode tools are not offered during rescue.",
            "Training-only verification remains host-side; no query labels, solutions, or correctness feedback are used.",
        ],
        "query_labels_deployed": False, "query_solution_file_read": False, "official_score_claimed": False,
    })
    plan["driver_patch"] = {"path": RUNNER_PATH, "changes": ["propagate opt-in --no-write-rescue-commit-only"], "treatment_sha256": sha_file(BUNDLE / RUNNER_PATH)}
    plan["fallback_patch"] = {"path": FALLBACK_PATH, "before_sha256": sha_file(SOURCE_BUNDLE / FALLBACK_PATH), "after_sha256": sha_file(BUNDLE / FALLBACK_PATH), "delta": "opt-in commit-only rescue flag and identity"}
    plan["evaluator_patch"] = {"path": EVAL_PATH, "before_sha256": sha_file(SOURCE_BUNDLE / EVAL_PATH), "after_sha256": sha_file(BUNDLE / EVAL_PATH), "delta": "exception-safe rescue permission context and commit-only prompt"}
    plan["source_overrides"] = {**(plan.get("source_overrides") or {}), "patch_scope": "isolated rescue permission/prompt delta only", "patched_files": {RUNNER_PATH: runner_patch, FALLBACK_PATH: fallback_patch, EVAL_PATH: evaluator_patch}}
    write_json(BUNDLE / "PLAN.json", plan)

    commands = read_json(BUNDLE / "COMMANDS.json")
    commands.update({"run_id": RUN_ID, "predecessor": PREDECESSOR, "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT, "dispatch_status": "prepared_not_dispatched", "no_write_rescue_commit_only": True})
    write_json(BUNDLE / "COMMANDS.json", commands)
    budget = read_json(BUNDLE / "BUDGET_POLICY.json")
    budget.update({"run_id": RUN_ID, "predecessor": PREDECESSOR, "no_write_rescue_commit_only": True, "seed": SEED})
    write_json(BUNDLE / "BUDGET_POLICY.json", budget)
    server = read_json(BUNDLE / "SERVER_COMMAND.json")
    server.update({"run_id": RUN_ID, "container": CONTAINER, "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT, "predecessor": PREDECESSOR, "prepared_not_dispatched": True, "gpu_action": False, "queue_action": False})
    controller = [str(plan["python"]), "-u", f"{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py", "--bundle", REMOTE_BUNDLE]
    server["controller_argv"] = controller + ["--run"]
    server["launch_argv"] = controller + ["--run"]
    server["validate_argv"] = controller
    write_json(BUNDLE / "SERVER_COMMAND.json", server)

    sys.path[:0] = [str(BUNDLE / "scripts"), str(BUNDLE)]
    runner = load_module("commit_only_rescue_runner", BUNDLE / RUNNER_PATH)
    actual = [str(v) for v in runner.generation_command(plan, plan["arms"][0], Path(REMOTE_OUTPUT) / "text", Path(REMOTE_BUNDLE))]
    for flag, expected in {
        "--context-size": "262144", "--output-limit": "32768", "--concurrency": "15",
        "--max-unmodified-solver-steps": "6", "--no-write-rescue-timeout": "inf",
        "--no-write-rescue-max-steps": "0", "--no-write-rescue-variant": "xhigh",
    }.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f"argv mismatch {flag}")
    if "--no-write-rescue-commit-only" not in actual or "--no-write-rescue-disable-thinking" not in actual:
        raise RuntimeError("generated argv lost commit-only or inherited nonthinking rescue flag")
    if actual[2] != f"{REMOTE_BUNDLE}/{FALLBACK_PATH}" or any(SOURCE_RUN in item for item in actual):
        raise RuntimeError("generated argv has stale identity")
    argv_sha = canonical(actual)
    commands = read_json(BUNDLE / "COMMANDS.json")
    commands.update({"actual_argv": actual, "argv": actual, "actual_argv_sha256": argv_sha, "argv_sha256": argv_sha, "generator_argv_sha256": argv_sha, "actual_argv_validation": {"status": "passed", "commit_only_flag": True, "old_source_identity_absent": True}})
    write_json(BUNDLE / "COMMANDS.json", commands)
    plan = read_json(BUNDLE / "PLAN.json")
    plan["generator_argv_sha256"] = argv_sha
    plan["treatment_generator_argv_sha256"] = argv_sha
    write_json(BUNDLE / "PLAN.json", plan)

    old_argv = list(sys.argv)
    try:
        sys.argv = actual[2:]
        fallback = load_module("commit_only_rescue_fallback", BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
    finally:
        sys.argv = old_argv
    if not math.isinf(parsed.no_write_rescue_timeout) or parsed.no_write_rescue_max_steps != 0:
        raise RuntimeError("inherited rescue envelope changed")
    if parsed.no_write_rescue_commit_only is not True or parsed.no_write_rescue_disable_thinking is not True:
        raise RuntimeError("fallback parser lost commit-only treatment")

    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    receipt = {
        "schema": "opencode-rlm27-commit-only-rescue-preparation-v1",
        "status": "prepared_not_dispatched", "run_id": RUN_ID, "source_run_id": SOURCE_RUN,
        "source_control_manifest_sha256": sha_file(SOURCE_BUNDLE / "SHA256SUMS"),
        "bundle": str(BUNDLE), "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR, "panel_sha256": PANEL_SHA, "seed": SEED,
        "task_count": 15, "query_count": 23, "concurrency": 15, "global_budget_seconds": 990.0,
        "initial_max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf",
        "no_write_rescue_disable_thinking": True, "no_write_rescue_commit_only": True,
        "allowed_native_tools": ["read", "write", "edit"],
        "denied_exploratory_tools": ["bash", "arc_training_repl"],
        "runtime_sources_changed": [EVAL_PATH, FALLBACK_PATH, RUNNER_PATH],
        "panel_inputs_unchanged": True, "query_labels_deployed": False, "query_solution_file_read": False,
        "local_policy_test": behavior, "native_opencode_smoke": native_smoke,
        "actual_argv": actual, "actual_argv_sha256": argv_sha,
        "plan_sha256": sha_file(BUNDLE / "PLAN.json"), "bundle_manifest_sha256": manifest_sha,
        "bundle_manifest_file_count": len((BUNDLE / "SHA256SUMS").read_text().splitlines()),
        "controller_validation": "not_run_no_dispatch", "gpu_action": False, "queue_action": False,
    }
    write_json(OUTPUT_ROOT / "PREPARATION_RECEIPT.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
