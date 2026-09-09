#!/usr/bin/env python3
"""Run one label-safe RLM pseudocode teacher task.

This is a bounded adapter around the existing OpenCode evaluator runtime.  It
seeds the normal training-only workspace, installs the existing REPL/helper
files, and calls the frozen ``run_stage`` machinery with an explicit
teacher endpoint.  The model may use Python, the persistent REPL, and helper
calls; it is not forced into mental-only reasoning.  The only artifact this
adapter accepts as the teacher handoff is ``pseudocode.txt``.

The adapter intentionally does not run a solver on test inputs, feed source
code to a handoff, or stop on ``solver_done.json``/training-pass artifacts.
There is no root task wall cutoff: ``run_stage`` receives an infinite stage
budget, while individual REPL/helper limits remain those of the existing
runtime.  Partial OpenCode and helper journals are retained on failure.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit


if __package__:
    from scripts.opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
    )
else:
    from opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
    )


SCHEMA = "opencode-rlm-pseudocode-teacher-task-v1"
CONTEXT_SIZE = 65_536
OUTPUT_LIMIT = 32_768
HELPER_MAX_CALLS = 2
HELPER_MAX_TOKENS = 8_192
HELPER_TIMEOUT_SECONDS = 90
RUNTIME_HELPER_FILES = ("arc_training_repl.py", "arc_rlm_support.py")

TEACHER_PROMPT = """You are the ARC transformation analysis phase.

Infer one general transformation from the supplied training pairs and the
query inputs.  Use native OpenCode workspace tools, Python, the persistent
training-only REPL, and the bounded helper model whenever useful.  Do not
execute a solver on a query input, generate query outputs, use labels, or
search for an answer.

Do not implement solver.py or return executable source.  Your required handoff
is a concise, general pseudocode description in `pseudocode.txt`, with enough
detail for a separate coder to implement the rule.  It may use ordinary
algorithmic notation and may preserve uncertainty, but must not include
rendered query answers, scores, task-specific lookup tables, or Python source.
Write the final text to `pseudocode.txt` with a native workspace write/edit
tool before ending.

Do not wait for a training-pass marker.  This phase ends only when you
naturally stop or the transport/process fails.

The workspace README below contains the exact training-only REPL and helper
instructions.  It is the authoritative way to inspect training pairs.

TRAINING-ONLY REPL README:
{rlm_readme}

TEACHER-STAGE DELIVERABLE:
Use the REPL for training analysis. Write the general transformation as
pseudocode to `pseudocode.txt`; do not write or verify `solver.py`.

QUERY INPUTS (query outputs are intentionally absent):
{query_inputs}
"""

TEACHER_README_APPENDIX = """

## Teacher-stage adaptation

This is the analysis stage. Query inputs are visible only in the initial model
message and are absent from `arc_data.json`, REPL state, and helper context.
Do not implement `solver.py`, run a query solver, or publish query outputs.
Write the final handoff as general pseudocode to `pseudocode.txt`; the host
freezes only that text for the separate coder stage.
"""


def _sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _json_safe(value: Any) -> Any:
    """Make a run receipt strict-JSON while retaining all finite evidence."""

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(_json_safe(dict(value)), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _arg(args: argparse.Namespace, name: str, default: Any) -> Any:
    return getattr(args, name, default)


def load_protocol(runtime: str | Path):
    """Load exactly one evaluator runtime directory, avoiding ambient imports."""

    runtime_path = Path(runtime).resolve()
    script = runtime_path / "scripts" / "eval_opencode_precommit_reconcile_arc2.py"
    if not script.is_file() or script.is_symlink():
        raise ValueError(f"runtime evaluator is missing or symlinked: {script}")
    module_name = f"opencode_teacher_protocol_{hashlib.sha256(str(runtime_path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load evaluator runtime: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve().parent != runtime_path / "scripts":
        raise ValueError("loaded evaluator is outside the requested runtime")
    for dependency_name in ("arc_eval_parse", "src.modules.opencode_arc_runner"):
        dependency = sys.modules.get(dependency_name)
        dependency_path = Path(str(getattr(dependency, "__file__", ""))).resolve()
        try:
            dependency_path.relative_to(runtime_path)
        except ValueError as exc:
            raise ValueError(
                f"evaluator dependency {dependency_name} resolved outside requested runtime: {dependency_path}"
            ) from exc
    for filename in RUNTIME_HELPER_FILES:
        helper = runtime_path / "scripts" / filename
        if not helper.is_file() or helper.is_symlink():
            raise ValueError(f"runtime helper is missing or symlinked: {helper}")
    return module


def _checked_task(task_id: str, task: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(task, Mapping):
        raise HandoffError(f"task {task_id} is not an object")
    return _checked_panel({task_id: dict(task)})[task_id]


def _runtime_rlm_readme(protocol) -> str:
    """Load the RLM instructions from the exact runtime, never ambient files."""

    helper_path = Path(protocol.__file__).resolve().parent / "arc_rlm_support.py"
    if not helper_path.is_file() or helper_path.is_symlink():
        raise HandoffError(f"runtime RLM helper is missing or symlinked: {helper_path}")
    module_name = f"opencode_teacher_rlm_{hashlib.sha256(str(helper_path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load runtime RLM helper: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != helper_path:
        raise ValueError("loaded RLM helper is outside the requested runtime")
    readme_factory = getattr(module, "external_context_readme", None)
    if not callable(readme_factory):
        raise HandoffError("runtime RLM helper does not expose external_context_readme")
    readme = readme_factory()
    if not isinstance(readme, str) or not readme.strip():
        raise HandoffError("runtime RLM README is empty")
    return readme


def build_teacher_prompt(task: Mapping[str, Any], protocol, *, board_encoding: str = "digits") -> str:
    """Build a prompt with training labels and query inputs, without query outputs."""

    checked = _checked_task("task", task)
    query_parts: list[str] = []
    for index, query in enumerate(checked["test"]):
        grid = query["input"]
        query_parts.append(
            f"\nQuery input {index} (shape {len(grid)}x{len(grid[0])}):\n"
            + protocol.harness.format_grid_compact(grid, encoding=board_encoding)
        )
    query_parts.append(
        "\nQuery inputs are shown only so the rule can be checked conceptually. "
        "There are no query outputs or scores in this prompt."
    )
    return TEACHER_PROMPT.format(
        rlm_readme=_runtime_rlm_readme(protocol),
        query_inputs="\n".join(query_parts),
    )


def _normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    normalized = copy.copy(args)
    defaults = {
        "context_size": CONTEXT_SIZE,
        "output_limit": OUTPUT_LIMIT,
        "opencode_variant": "xhigh",
        "variant": "xhigh",
        "opencode_sandbox": True,
        "sandbox_network_mode": "isolated",
        "landlock_rlm_bridge": False,
        "bwrap_bin": "/usr/bin/bwrap",
        "opencode_bin": "/opt/opencode",
        "proot_bin": "/usr/bin/proot",
        "proot_lib_dir": None,
        "proot_allow_bash": False,
        "proot_native_tools_verified": False,
        "sandbox_python_bin": None,
        "sandbox_python_prefix": None,
        "context_compaction_threshold_chars": 0,
        "context_compaction_tail_chars": 0,
        "atomic_commit_tool": False,
        "native_mutation_auto_verify": False,
        "raw_tool_recovery_rounds": 4,
        "max_agent_steps": 0,
        "max_unmodified_solver_steps": 0,
        "rlm_training_context": True,
        "stage_timeout": None,
    }
    for name, default in defaults.items():
        if not hasattr(normalized, name):
            setattr(normalized, name, default)
    normalized.rlm_training_context = True
    return normalized


def _validate_runtime_policy(args: argparse.Namespace) -> None:
    """Reject teacher launches that would silently change the frozen policy."""

    if not bool(args.opencode_sandbox):
        raise ValueError("pseudocode teacher requires the OpenCode sandbox")
    mode = str(getattr(args, "sandbox_network_mode", "isolated"))
    bridge = bool(getattr(args, "landlock_rlm_bridge", False))
    if mode == "isolated":
        if bridge:
            raise ValueError("Landlock RLM bridge is only valid with sandbox_network_mode='landlock'")
    elif mode == "landlock" and bridge:
        pass
    else:
        raise ValueError(
            "pseudocode teacher requires isolated networking or an explicit Landlock RLM bridge"
        )
    endpoint = urlsplit(str(args.base_url))
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("pseudocode teacher requires a loopback HTTP model endpoint")
    if int(args.context_size) != CONTEXT_SIZE or int(args.output_limit) != OUTPUT_LIMIT:
        raise ValueError(
            f"pseudocode teacher requires context_size={CONTEXT_SIZE} and output_limit={OUTPUT_LIMIT}"
        )
    if getattr(args, "stage_timeout", None) not in (None, 0):
        raise ValueError("pseudocode teacher does not accept a root/stage wall cutoff")
    if not bool(getattr(args, "rlm_training_context", True)):
        raise ValueError("pseudocode teacher requires training-only RLM context")


def _stage_failure(stage: Any) -> str | None:
    """Return a durable failure reason for a non-natural OpenCode stage."""

    if not isinstance(stage, Mapping):
        return "stage result is not an object"
    model_result = stage.get("model_result")
    if not isinstance(model_result, Mapping):
        return "stage model_result is missing"
    if model_result.get("error"):
        return f"model stage error: {model_result['error']}"
    if bool(model_result.get("timed_out")):
        return "model stage timed out"
    returncode = model_result.get("returncode")
    if returncode != 0:
        return f"model stage return code was {returncode!r}"
    if model_result.get("stop_reason") is not None:
        return f"model stage stopped early: {model_result['stop_reason']}"
    for key in ("stopped_after_artifact", "stopped_after_step_cap", "stopped_after_unmodified_step_cap"):
        if bool(model_result.get(key)):
            return f"model stage stopped early: {key}"
    return None


def _artifact_record(path: Path, *, validated: bool, validation_error: str | None = None) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    record = {
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
        "handoff_source": "pseudocode.txt_only",
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "validated": validated,
    }
    if validation_error is not None:
        record["validation_error"] = validation_error
    return record


def _audit_teacher_stage(stage: Mapping[str, Any], scratch: Path, args, protocol) -> dict[str, Any]:
    """Run the existing trace audit under its solver-stage projection.

    The audit has intentionally strict checks keyed to the normal ``solver``
    stage name.  The teacher keeps its real name in the returned receipt, while
    the projected copy ensures those checks cannot be skipped merely because
    this adapter uses a new phase name.
    """

    projected = dict(stage)
    projected["name"] = "solver"
    projected["teacher_stage_name"] = stage.get("name")
    audit = protocol.audit_precommit_protocol(
        [projected],
        allowed_workspace=scratch,
        filesystem_sandboxed=bool(args.opencode_sandbox),
        network_isolated=(
            bool(args.opencode_sandbox)
            and str(getattr(args, "sandbox_network_mode", "isolated")) in {"isolated", "landlock"}
        ),
    )
    if not isinstance(audit, Mapping):
        raise HandoffError("teacher protocol audit did not return an object")
    return dict(audit)


def prepare_teacher_workspace(task_id: str, task: Mapping[str, Any], root: Path, args, protocol):
    """Seed and protect the training-only workspace before model execution."""

    checked = _checked_task(task_id, task)
    protocol.harness.seed_task_code_workspace(
        checked,
        root,
        base_url=args.base_url,
        model_id=args.model_id,
        include_test_inputs=False,
        board_encoding=_arg(args, "board_encoding", "digits"),
    )
    preflight = protocol.audit_seeded_workspace(checked, root, prompt_only_test_inputs=True)
    protocol.set_workspace_phase(
        root,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=int(args.context_size),
        output_limit=int(args.output_limit),
        model_id=args.model_id,
    )
    runtime_scripts = Path(protocol.__file__).resolve().parent
    runtime_hashes: dict[str, str] = {
        "evaluator_sha256": _sha256_file(Path(protocol.__file__).resolve()),
        "harness_sha256": _sha256_file(Path(protocol.harness.__file__).resolve()),
    }
    for filename in RUNTIME_HELPER_FILES:
        source = runtime_scripts / filename
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"teacher runtime helper is missing or symlinked: {source}")
        destination = root / filename
        destination.write_bytes(source.read_bytes())
        runtime_hashes[filename + "_sha256"] = _sha256_file(destination)
    readme = _runtime_rlm_readme(protocol) + TEACHER_README_APPENDIX
    (root / "README.md").write_text(readme, encoding="utf-8")
    rlm_config = {
        "base_url": args.base_url,
        "model_id": args.model_id,
        "deadline_unix": None,
        "seed": int(_arg(args, "seed", 20260909)),
        "root_deadline_mode": "none",
        "helper_max_calls": HELPER_MAX_CALLS,
        "helper_max_tokens": HELPER_MAX_TOKENS,
        "helper_timeout_seconds": HELPER_TIMEOUT_SECONDS,
    }
    (root / "rlm_config.json").write_text(json.dumps(rlm_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    runtime_hashes["rlm_config_sha256"] = _sha256_file(root / "rlm_config.json")
    runtime_hashes["readme_sha256"] = _sha256_file(root / "README.md")
    if (
        str(getattr(args, "sandbox_network_mode", "isolated")) == "landlock"
        and bool(getattr(args, "landlock_rlm_bridge", False))
    ):
        config_path = root / "opencode.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.setdefault("$schema", "https://opencode.ai/config.json")
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    runtime_hashes["tests_sha256"] = _sha256_file(root / "tests.py")
    runtime_hashes["opencode_config_sha256"] = _sha256_file(root / "opencode.json")
    host_fixture = protocol.create_agent_stage_host_fixture(root, args)
    return {
        "checked_task": checked,
        "workspace_preflight": preflight,
        "runtime_hashes": runtime_hashes,
        "host_fixture": host_fixture,
        "rlm_config": rlm_config,
    }


def run_teacher_task(  # noqa: PLR0912
    task_id: str,
    task: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    protocol=None,
) -> dict[str, Any]:
    """Run one teacher task and preserve its natural/partial result."""

    args = _normalize_args(args)
    _validate_runtime_policy(args)
    if protocol is None:
        protocol = load_protocol(args.runtime)
    checked = _checked_task(task_id, task)
    output_root = Path(args.output)
    task_root = output_root / task_id
    task_root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    prompt = build_teacher_prompt(checked, protocol, board_encoding=_arg(args, "board_encoding", "digits"))
    prompt_path = task_root / "teacher.prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    settings = {
        "schema": SCHEMA,
        "task_id": task_id,
        "started_unix": started,
        "root_deadline_mode": "none",
        "root_task_deadline_seconds": None,
        "run_deadline_seconds": None,
        "stage_timeout_seconds": None,
        "context_size": int(args.context_size),
        "output_limit": int(args.output_limit),
        "model_id": args.model_id,
        "base_url": args.base_url,
        "variant": _arg(args, "variant", _arg(args, "opencode_variant", "xhigh")),
        "seed": int(_arg(args, "seed", 20260909)),
        "helper_max_calls": HELPER_MAX_CALLS,
        "helper_max_tokens": HELPER_MAX_TOKENS,
        "helper_timeout_seconds": HELPER_TIMEOUT_SECONDS,
        "query_inputs_visible_to_teacher": True,
        "query_inputs_in_workspace": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_execution_by_adapter": False,
        "prompt_sha256": _sha256_file(prompt_path),
        "task_sha256": sha256_bytes(canonical_json(checked)),
    }
    _atomic_json(task_root / "settings.json", settings)
    scratch = task_root / "workspace"
    preparation: dict[str, Any] | None = None
    stage: dict[str, Any] | None = None
    protocol_audit: dict[str, Any] | None = None
    error: str | None = None
    artifact: dict[str, Any] | None = None
    partial_artifact: dict[str, Any] | None = None
    try:
        preparation = prepare_teacher_workspace(task_id, checked, scratch, args, protocol)
        settings["runtime_hashes"] = preparation["runtime_hashes"]
        settings["host_fixture_sha256"] = preparation["host_fixture"].get("sha256")
        _atomic_json(task_root / "settings.json", settings)
        stage = protocol.run_stage(
            scratch,
            name="pseudocode_teacher",
            prompt=prompt,
            session_id=None,
            stop_path=None,
            args=args,
            timeout_s=math.inf,
            host_fixture=preparation["host_fixture"],
            stop_on_training_pass=False,
            variant=_arg(args, "variant", _arg(args, "opencode_variant", "xhigh")),
        )
        _atomic_json(task_root / "stage.json", stage)
        stage_failure = _stage_failure(stage)
        if stage_failure is not None:
            raise HandoffError(stage_failure)
        protocol_audit = _audit_teacher_stage(stage, scratch, args, protocol)
        if not bool(protocol_audit.get("protocol_clean")):
            raise HandoffError("teacher protocol audit was not clean")
        pseudocode_path = scratch / "pseudocode.txt"
        if not pseudocode_path.is_file() or pseudocode_path.is_symlink():
            raise HandoffError("teacher did not publish regular pseudocode.txt")
        pseudocode = pseudocode_path.read_text(encoding="utf-8")
        validate_pseudocode_text(pseudocode)
        artifact = _artifact_record(pseudocode_path, validated=True)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        partial_artifact = _artifact_record(
            scratch / "pseudocode.txt",
            validated=False,
            validation_error=error,
        )
    finished = time.time()
    protected_mutations = None
    if preparation is not None:
        try:
            protected_mutations = protocol.protected_fixture_mutations(scratch, preparation["host_fixture"])
        except Exception as exc:
            if error is None:
                error = f"{type(exc).__name__}: protected fixture audit failed: {exc}"
            else:
                error += f"; protected fixture audit failed: {type(exc).__name__}: {exc}"
            if artifact is not None:
                audit_error = "protected fixture audit failed"
                partial_artifact = {**artifact, "validated": False, "validation_error": audit_error}
                artifact = None
        if protected_mutations:
            mutation_error = f"protected fixture mutation detected: {protected_mutations!r}"
            if error is None:
                error = mutation_error
            else:
                error += f"; {mutation_error}"
            if artifact is not None:
                partial_artifact = {**artifact, "validated": False, "validation_error": mutation_error}
                artifact = None
    result = {
        "schema": SCHEMA,
        "task_id": task_id,
        "started_unix": started,
        "finished_unix": finished,
        "seconds": finished - started,
        "status": "complete" if artifact is not None and error is None else "failed",
        "error": error,
        "teacher_artifact": artifact,
        "partial_teacher_artifact": partial_artifact,
        "stage": stage,
        "protocol_audit": protocol_audit,
        "workspace": str(scratch),
        "workspace_preflight": (preparation or {}).get("workspace_preflight"),
        "runtime_hashes": (preparation or {}).get("runtime_hashes"),
        "host_fixture": (preparation or {}).get("host_fixture"),
        "protected_fixture_mutations": protected_mutations,
        "query_inputs_visible_to_teacher": True,
        "query_inputs_in_workspace": False,
        "query_execution_by_adapter": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "source_code_in_handoff": False,
    }
    _atomic_json(task_root / "result.json", result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--opencode-bin", default="/opt/opencode")
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--sandbox-network-mode", choices=("isolated", "landlock", "proot", "host"), default="isolated")
    parser.add_argument("--landlock-rlm-bridge", action="store_true")
    parser.add_argument("--no-opencode-sandbox", dest="opencode_sandbox", action="store_false")
    parser.set_defaults(opencode_sandbox=True)
    parser.add_argument("--proot-bin", default="/usr/bin/proot")
    parser.add_argument("--proot-lib-dir")
    parser.add_argument("--proot-allow-bash", action="store_true")
    parser.add_argument("--proot-native-tools-verified", action="store_true")
    parser.add_argument("--sandbox-python-bin")
    parser.add_argument("--sandbox-python-prefix")
    parser.add_argument("--board-encoding", default="digits")
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--variant", default="xhigh")
    parser.add_argument("--context-size", type=int, default=CONTEXT_SIZE)
    parser.add_argument("--output-limit", type=int, default=OUTPUT_LIMIT)
    return parser


def main() -> None:
    args = _parser().parse_args()
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    if args.task_id not in challenges:
        raise SystemExit(f"unknown task ID: {args.task_id}")
    protocol = load_protocol(args.runtime)
    result = run_teacher_task(args.task_id, challenges[args.task_id], args, protocol=protocol)
    print(json.dumps(_json_safe(result), sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
