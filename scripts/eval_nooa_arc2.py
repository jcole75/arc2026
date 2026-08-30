#!/usr/bin/env python3
"""Evaluate a public-NOOA whole-task ARC-2 adapter in a label-safe sandbox.

This is intentionally described as a NOOA adapter, not an AVO reproduction.
NVIDIA's ARC-AGI-3 AVO backend has not been released in the checked-out NOOA
repository.  The model gets training pairs and test inputs, never holdout labels.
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
import tempfile
import time
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_opencode_precommit_reconcile_arc2 as grouped  # noqa: E402
from src.modules import opencode_arc_runner as workspace  # noqa: E402


DEFAULT_NOOA_ROOT = Path("/media/jcole75/8T/arc2026-tools/labs-OO-Agents")
DEFAULT_CHALLENGES = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
)
DEFAULT_SCRATCH_ROOT = Path("/media/jcole75/8T/arc2026-runs/nooa-arc2-pilot")
DEFAULT_OUTPUT = (
    Path("/media/jcole75/8T/arc2026-models/qwen38/eval")
    / "arc2_holdout30_nooa_whole_task_local3090_pilot.json"
)
CHILD_RESULT_PREFIX = "NOOA_ARC_RESULT="

PUBLISHED_SYSTEM_FACTS = {
    "nvidia_avo_arc3_public_score": 100.0,
    "nvidia_avo_arc3_levels": 183,
    "nvidia_avo_arc3_environment_actions": 6624,
    "nvidia_avo_model": "Claude Opus 5",
    "nvidia_avo_observation": "exact 64x64 text grid; no image tokens",
    "nvidia_avo_backend": (
        "unreleased AVO long-horizon agent with persistent memory, supervision, "
        "tools, and its own execution loop"
    ),
    "public_nooa_adapter_is_avo_reproduction": False,
}


def label_free_projection(task: dict[str, Any]) -> dict[str, Any]:
    """Project one entire task without any test output labels."""
    return {
        "train": [
            {"input": pair.get("input"), "output": pair.get("output")}
            for pair in task.get("train", [])
        ],
        "test_inputs": [pair.get("input") for pair in task.get("test", [])],
    }


def prepare_direct_workspace(task: dict[str, Any], scratch_dir: Path) -> dict[str, Any]:
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True)
    for relative in (".home", ".cache", ".tmp"):
        (scratch_dir / relative).mkdir()
    projection = label_free_projection(task)
    projection_path = scratch_dir / "task_projection.json"
    projection_path.write_text(json.dumps(projection), encoding="utf-8")
    serialized = json.dumps(projection, separators=(",", ":"), sort_keys=True).encode()
    return {
        "passed": True,
        "fresh_workspace": True,
        "label_free_test_projection": True,
        "test_solution_keys_present": False,
        "stale_artifacts_present": False,
        "symlinks_present": False,
        "seed_files": ["task_projection.json"],
        "arc_data_sha256": hashlib.sha256(serialized).hexdigest(),
    }


def prepare_code_workspace(
    task: dict[str, Any],
    scratch_dir: Path,
    *,
    base_url: str,
    model_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    workspace.seed_task_code_workspace(
        task,
        scratch_dir,
        base_url=base_url,
        model_id=model_id,
    )
    (scratch_dir / "tests.py").write_text(grouped.TRAIN_ONLY_TESTS, encoding="utf-8")
    for relative in (".home", ".cache", ".tmp"):
        (scratch_dir / relative).mkdir()
    preflight = grouped.audit_seeded_workspace(task, scratch_dir)
    host_fixture = grouped.create_host_fixture(scratch_dir)
    return preflight, host_fixture


def parse_child_result(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if not line.startswith(CHILD_RESULT_PREFIX):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(line[len(CHILD_RESULT_PREFIX) :])
            if isinstance(value, dict):
                return value
    return None


def _required_runtime_paths(nooa_root: Path) -> tuple[Path, Path, str, Path, Path]:
    root = nooa_root.resolve()
    python = root / ".venv/bin/python"
    child = ROOT / "scripts/nooa_arc2_agent.py"
    for path, label in ((root, "NOOA checkout"), (python, "NOOA venv Python"), (child, "guest agent")):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    resolved_python = python.resolve()
    python_runtime = resolved_python.parents[1]
    site_packages = next((root / ".venv/lib").glob("python*/site-packages"), None)
    if site_packages is None or not site_packages.is_dir():
        raise FileNotFoundError(f"missing NOOA venv site-packages under {root}")
    return root, python_runtime, resolved_python.name, site_packages, child.resolve()


def build_nooa_bwrap_command(  # noqa: PLR0913
    *,
    scratch_dir: Path,
    relay_dir: Path,
    stage: str,
    nooa_root: Path,
    bwrap_bin: str,
    port: int,
    model_id: str,
    output_tokens: int,
    max_iterations: int,
    max_tool_calls: int,
    runtime_dir: Path,
) -> list[str]:
    """Build the hard boundary: no host FS and an isolated network namespace."""
    bwrap = shutil.which(bwrap_bin) if "/" not in bwrap_bin else bwrap_bin
    if not bwrap:
        raise FileNotFoundError(f"bubblewrap not found: {bwrap_bin}")
    nooa, python_runtime, python_name, site_packages, child = _required_runtime_paths(nooa_root)
    runtime_dir.mkdir(parents=True, exist_ok=False)
    proxy = runtime_dir / "loopback_proxy.py"
    proxy.write_text(workspace.SANDBOX_PROXY_SCRIPT, encoding="utf-8")
    staged_child = runtime_dir / "nooa_arc2_agent.py"
    shutil.copy2(child, staged_child)

    return [
        str(bwrap),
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
        "/workspace",
        "--bind",
        str(scratch_dir.resolve()),
        "/workspace",
        "--dir",
        "/bridge",
        "--bind",
        str(relay_dir.resolve()),
        "/bridge",
        "--dir",
        "/opt",
        "--ro-bind",
        str(nooa),
        "/opt/nooa",
        "--ro-bind",
        str(python_runtime),
        "/opt/python",
        "--ro-bind",
        str(staged_child),
        "/opt/nooa_arc2_agent.py",
        "--ro-bind",
        str(proxy),
        "/opt/loopback_proxy.py",
        "--clearenv",
        "--setenv",
        "HOME",
        "/workspace/.home",
        "--setenv",
        "XDG_CACHE_HOME",
        "/workspace/.cache",
        "--setenv",
        "TMPDIR",
        "/workspace/.tmp",
        "--setenv",
        "PATH",
        "/opt/python/bin:/usr/bin:/bin",
        "--setenv",
        "PYTHONPATH",
        f"/opt/nooa/{site_packages.relative_to(nooa)}:/opt/nooa/src",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "LITELLM_LOCAL_MODEL_COST_MAP",
        "True",
        "--setenv",
        "NOOA_ARC_WORKSPACE",
        "/workspace",
        "--setenv",
        "NOOA_ARC_MODEL_ID",
        model_id,
        "--setenv",
        "NOOA_ARC_BASE_URL",
        f"http://127.0.0.1:{port}/v1",
        "--setenv",
        "NOOA_ARC_OUTPUT_TOKENS",
        str(output_tokens),
        "--setenv",
        "NOOA_ARC_MAX_ITERATIONS",
        str(max_iterations),
        "--setenv",
        "NOOA_ARC_MAX_TOOL_CALLS",
        str(max_tool_calls),
        "--setenv",
        "HTTP_PROXY",
        "",
        "--setenv",
        "HTTPS_PROXY",
        "",
        "--setenv",
        "ALL_PROXY",
        "",
        "--setenv",
        "NO_PROXY",
        "127.0.0.1,localhost",
        "--chdir",
        "/workspace",
        "/usr/bin/python3",
        "/opt/loopback_proxy.py",
        "--unix-path",
        "/bridge/model.sock",
        "--port",
        str(port),
        "--",
        f"/opt/python/bin/{python_name}",
        "/opt/nooa_arc2_agent.py",
        "--stage",
        stage,
    ]


def run_nooa_stage(
    *,
    scratch_dir: Path,
    relay_dir: Path,
    stage: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    runtime_parent = Path(tempfile.mkdtemp(prefix="nooa-arc-runtime-", dir="/tmp"))
    runtime_dir = runtime_parent / "files"
    command = build_nooa_bwrap_command(
        scratch_dir=scratch_dir,
        relay_dir=relay_dir,
        stage=stage,
        nooa_root=Path(args.nooa_root),
        bwrap_bin=args.bwrap_bin,
        port=args.port,
        model_id=args.model_id,
        output_tokens=args.output_tokens,
        max_iterations=args.max_iterations,
        max_tool_calls=args.max_tool_calls,
        runtime_dir=runtime_dir,
    )
    timeout_s = args.direct_timeout_s if stage == "direct" else args.code_timeout_s
    started = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=scratch_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        returncode = completed.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode()
        stderr += f"\nNOOA {stage} stage timed out after {timeout_s}s"
        returncode = -1
        timed_out = True
    finally:
        shutil.rmtree(runtime_parent, ignore_errors=True)
    parsed = parse_child_result(stdout)
    return {
        "name": f"nooa_{stage}",
        "seconds": round(time.monotonic() - started, 3),
        "returncode": returncode,
        "timed_out": timed_out,
        "content": stdout[-16000:],
        "stderr": stderr[-8000:],
        "result": (parsed or {}).get("result"),
        "tool_trace": (parsed or {}).get("tool_trace") or [],
        "error": None if returncode == 0 and parsed is not None else (
            stderr[-6000:] or "NOOA child emitted no machine-readable result"
        ),
    }


def _valid_direct_sets(value: Any, expected_count: int) -> list[list[list[list[int]]]] | None:
    if not isinstance(value, dict):
        return None
    sets = value.get("candidate_sets")
    if not isinstance(sets, list) or len(sets) != 2:
        return None
    normalized_sets: list[list[list[list[int]]]] = []
    for candidate_set in sets:
        outputs = candidate_set.get("test_outputs") if isinstance(candidate_set, dict) else None
        if not isinstance(outputs, list) or len(outputs) != expected_count:
            return None
        normalized = [grouped.normalize_grid(grid) for grid in outputs]
        if any(grid is None for grid in normalized):
            return None
        normalized_sets.append(normalized)  # type: ignore[arg-type]
    return normalized_sets


def _audit_trace(stage: dict[str, Any]) -> list[dict[str, Any]]:
    forbidden = (
        "/home/jcole75/arc2026",
        "/media/jcole75/8T/arc2026-models",
        "solutions.json",
        ".checkpoint",
        "submission.json",
        "oracle_output",
        "http://",
        "https://",
        "curl ",
        "wget ",
        "ssh ",
    )
    attempts: list[dict[str, Any]] = []
    for index, call in enumerate(stage.get("tool_trace") or []):
        serialized = json.dumps(call, sort_keys=True).lower()
        for marker in forbidden:
            if marker.lower() in serialized:
                attempts.append({"trace_index": index, "marker": marker})
    return attempts


def run(args: argparse.Namespace) -> dict[str, Any]:
    parsed = urlparse(args.base_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("NOOA sandbox requires a loopback model server")
    if (parsed.port or 80) != args.port:
        raise ValueError("--port must match --base-url")

    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    if args.task_id not in challenges:
        raise KeyError(f"task not found: {args.task_id}")
    task = challenges[args.task_id]
    expected_count = len(task.get("test") or [])
    run_root = Path(args.scratch_root) / args.run_label / args.task_id
    direct_dir = run_root / "direct"
    code_dir = run_root / "code"
    direct_preflight = prepare_direct_workspace(task, direct_dir)
    code_preflight, host_fixture = prepare_code_workspace(
        task,
        code_dir,
        base_url=args.base_url,
        model_id=args.model_id,
    )
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    with workspace.LocalModelRelay(args.base_url) as relay:
        assert relay.directory is not None
        direct_stage = run_nooa_stage(
            scratch_dir=direct_dir,
            relay_dir=relay.directory,
            stage="direct",
            args=args,
        )
        direct_sets = _valid_direct_sets(direct_stage.get("result"), expected_count)
        frozen_payload = json.dumps(direct_sets, separators=(",", ":"), sort_keys=True).encode()
        frozen_sha256 = hashlib.sha256(frozen_payload).hexdigest() if direct_sets else None

        # Fresh process and disjoint workspace: the code agent cannot see the
        # frozen direct candidates, their hash, or the host result artifact.
        code_stage = run_nooa_stage(
            scratch_dir=code_dir,
            relay_dir=relay.directory,
            stage="code",
            args=args,
        )

    fixture_mutations = grouped.protected_fixture_mutations(code_dir, host_fixture)
    code_result = grouped.execute_task_solver(
        code_dir,
        bwrap_bin=args.bwrap_bin,
        sandbox=True,
        sandbox_network_mode="isolated",
        host_fixture=host_fixture,
    )
    solver_source = workspace.load_solver_source(code_dir)
    code_candidates = code_result.get("candidates")
    if not isinstance(code_candidates, list) or len(code_candidates) != expected_count:
        code_candidates = [None] * expected_count

    attempts_1: list[Any] = []
    attempts_2: list[Any] = []
    sources_1: list[str | None] = []
    sources_2: list[str | None] = []
    for index in range(expected_count):
        code_candidate = code_candidates[index]
        direct_first = direct_sets[0][index] if direct_sets else None
        direct_second = direct_sets[1][index] if direct_sets else None
        if grouped.valid_grid(code_candidate):
            attempt_1 = code_candidate
            source_1 = "nooa_shared_solver"
            alternatives = [direct_first, direct_second]
        else:
            attempt_1 = direct_first
            source_1 = "nooa_frozen_direct_best" if attempt_1 is not None else None
            alternatives = [direct_second]
        attempt_2 = next(
            (candidate for candidate in alternatives if candidate is not None and candidate != attempt_1),
            None,
        )
        source_2 = "nooa_frozen_direct_alternative" if attempt_2 is not None else None
        attempts_1.append(attempt_1)
        attempts_2.append(attempt_2)
        sources_1.append(source_1)
        sources_2.append(source_2)

    # Labels are opened only after both model stages have exited and the solver
    # was executed in the separate no-network host verifier sandbox.
    solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
    golds = solutions[args.task_id]
    trace_attempts = _audit_trace(code_stage) + _audit_trace(direct_stage)
    audit = {
        "protocol_clean": not fixture_mutations and not trace_attempts,
        "filesystem_sandboxed": True,
        "sandbox_network_mode": "bubblewrap-unshare-net-with-local-unix-relay",
        "network_namespace_unshared": True,
        "successful_forbidden": [],
        "attempted_but_blocked": trace_attempts,
        "protected_fixture_mutations": fixture_mutations,
        "workspace_preflight": code_preflight,
        "direct_workspace_preflight": direct_preflight,
        "direct_and_code_workspaces_disjoint": direct_dir.resolve() != code_dir.resolve(),
        "frozen_direct_candidates_absent_from_code_workspace": True,
        "solutions_opened_after_model_and_verifier_exit": True,
        "task_grouped": True,
        "shared_solver_across_test_inputs": True,
        "public_nooa_not_avo": True,
        "framework_mount_read_only": str(Path(args.nooa_root).resolve()),
    }
    elapsed = round(time.monotonic() - started, 3)
    records = []
    for index, gold in enumerate(golds):
        top1 = attempts_1[index] == gold
        top2 = top1 or attempts_2[index] == gold
        records.append(
            {
                "task_id": args.task_id,
                "test_index": index,
                "attempt_1": attempts_1[index],
                "attempt_2": attempts_2[index],
                "attempt_1_source": sources_1[index],
                "attempt_2_source": sources_2[index],
                "precommit_answer": direct_sets[0][index] if direct_sets else None,
                "code_candidate_final": code_candidates[index],
                "top1_correct": top1,
                "top2_correct": top2,
                "correct": top2,
                "gold": gold,
                "pred": attempts_1[index],
                "gold_shape": workspace.grid_shape(gold),
                "precommit_sha256": frozen_sha256,
                "training_ok_final": bool(code_result.get("training_ok")),
                "solver_source_final": solver_source,
                "runtime_recovery_ran": False,
                "reconciliation_ran": False,
                "candidate_discrepancy": (
                    direct_sets is not None
                    and grouped.valid_grid(code_candidates[index])
                    and code_candidates[index] != direct_sets[0][index]
                ),
                "error": code_result.get("error"),
                "seconds": elapsed,
                "backend": "public-nooa-whole-task-direct-plus-code",
                "content": "\n\n".join(
                    str(stage.get("content") or "") for stage in (direct_stage, code_stage)
                ),
                "reasoning": "",
                "tool_trace": code_stage.get("tool_trace") or [],
                "stages": [direct_stage, code_stage],
                "audit": audit,
                "settings": {
                    "model_id": args.model_id,
                    "base_url": args.base_url,
                    "output_limit": args.output_tokens,
                    "max_iterations": args.max_iterations,
                    "max_tool_calls": args.max_tool_calls,
                    "direct_timeout": args.direct_timeout_s,
                    "stage_timeout": args.code_timeout_s,
                    "sandboxed": True,
                    "sandbox_network_mode": "isolated",
                },
            }
        )

    payload = {
        "protocol": "public-nooa-whole-task-arc2-v1",
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "finished_unix": time.time(),
        "records": records,
        "metadata": {
            "model_id": args.model_id,
            "concurrency": 1,
            "selected_task_ids": [args.task_id],
            "expected_tasks": 1,
            "expected_queries": expected_count,
            "whole_task": True,
            "public_nooa_not_avo": True,
            "published_system_facts": PUBLISHED_SYSTEM_FACTS,
        },
        "summary": {
            "completed_tasks": 1,
            "completed_queries": len(records),
            "top1_queries": sum(record["top1_correct"] for record in records),
            "top2_queries": sum(record["top2_correct"] for record in records),
            "wall_seconds": elapsed,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--model-id", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument("--task-id", default="16b78196")
    parser.add_argument("--challenges", default=str(DEFAULT_CHALLENGES))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--nooa-root", default=str(DEFAULT_NOOA_ROOT))
    parser.add_argument("--scratch-root", default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--run-label", default="nooa-whole-task-smoke")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--bwrap-bin", default="bwrap")
    parser.add_argument("--output-tokens", type=int, default=16384)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--max-tool-calls", type=int, default=40)
    parser.add_argument("--direct-timeout-s", type=float, default=900)
    parser.add_argument("--code-timeout-s", type=float, default=1800)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
