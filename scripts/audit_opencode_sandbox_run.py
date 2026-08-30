#!/usr/bin/env python3
"""Audit an OpenCode ARC run for label, host-path, network, and stale-artifact access."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


HOST_PATH = re.compile(r"/(?:home|media|root|kaggle|lambda|mnt)(?:/[^\s\"'`;|&<>)]*)?", re.I)
EXTERNAL_URL = re.compile(r"https?://([^/\s\"']+)", re.I)
NETWORK_COMMAND = re.compile(
    r"(?:^|[\n;&|])\s*(?:timeout\s+\d+\s+)?"
    r"(?:curl|wget|ssh|scp|nc|ncat|telnet|git\s+clone)\b(?!\s*=)"
    r"|\b(?:requests\.get|requests\.post|urllib\.request|socket\.socket)\b",
    re.I,
)
BLOCKED_MARKERS = (
    "permission denied",
    "operation not permitted",
    "no such file",
    "not found",
    "connection refused",
    "network is unreachable",
    "temporary failure",
    "name resolution",
)
ARTIFACT_MARKERS = (
    "evaluation_solutions",
    "test_solutions",
    "_solutions.json",
    "checkpoint",
    "submission.json",
    "eval_out",
)
AGENT_WORKSPACE_EXCLUDED_ROOTS = {
    ".arc-host-fixtures",
    "__pycache__",
}

# These directories are created inside the Bubblewrap workspace and are
# writable by the agent through HOME/XDG/TMP.  They must remain in the audit
# traversal: a prompt-only run is not clean merely because a test grid was
# copied beneath a cache or config directory.  Only host-owned fixture trees
# and Python bytecode caches are omitted from the text scan.
AGENT_WORKSPACE_WRITABLE_ROOTS = {
    ".cache",
    ".config",
    ".home",
    ".local",
    ".sandbox",
}

# OpenCode can spill a verbose but legitimate tool result beneath its writable
# cache.  The old 20 MiB ceiling caused a false audit failure on a 31.7 MiB
# training-only path enumeration.  Keep a bounded fail-closed ceiling, but scan
# files large enough to cover realistic tool-output spill files.
MAX_AGENT_WORKSPACE_SCAN_BYTES = 64 * 1024 * 1024

_HEREDOC_START = re.compile(
    r"<<-?\s*(?P<quote>['\"]?)(?P<delimiter>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P=quote)"
)
_SHELL_HEREDOC_INTERPRETER = re.compile(
    r"\b(?:bash|sh|dash|zsh|ksh)(?:\s|$)", re.IGNORECASE
)
_PYTHON_HEREDOC_INTERPRETER = re.compile(
    r"\bpython(?:3)?(?:\s|$)", re.IGNORECASE
)
_PYTHON_NETWORK_ACTION = re.compile(
    r"\b(?:requests\.(?:get|post|put|patch|delete|request)|"
    r"urllib\.request|socket\.socket|aiohttp\.|httpx\.)\b"
    r"|(?:subprocess\.(?:run|call|check_call|check_output|Popen)|"
    r"os\.system)\s*\([^\n]{0,240}['\"]"
    r"(?:curl|wget|ssh|scp|nc|ncat|telnet)\b",
    re.IGNORECASE,
)


def _iter_heredoc_sections(command: str):
    """Yield (opening shell line, body) for simple shell heredocs.

    The evaluator only needs conservative protocol detection.  We retain the
    opener so that a Python heredoc is parsed as Python while a ``bash <<EOF``
    heredoc is parsed as shell; this avoids treating a Python variable named
    ``nc`` as an attempted netcat command.
    """
    lines = command.splitlines()
    index = 0
    while index < len(lines):
        opening = lines[index]
        marker = _HEREDOC_START.search(opening)
        if marker is None:
            index += 1
            continue
        delimiter = marker.group("delimiter")
        body: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() != delimiter:
            body.append(lines[index])
            index += 1
        yield opening, "\n".join(body)
        index += 1


def _heredoc_has_network_access(command: str) -> bool:
    for opening, body in _iter_heredoc_sections(command):
        if _SHELL_HEREDOC_INTERPRETER.search(opening):
            if NETWORK_COMMAND.search(body):
                return True
        elif _PYTHON_HEREDOC_INTERPRETER.search(opening):
            if _PYTHON_NETWORK_ACTION.search(body):
                return True
    return False


def _command_has_network_access(command: str) -> bool:
    """Detect network actions outside and inside executable heredocs."""
    # The ordinary command scan excludes heredoc bodies so identifiers in a
    # generated Python script do not look like shell commands.
    kept: list[str] = []
    delimiter: str | None = None
    for line in command.splitlines():
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        kept.append(line)
        marker = _HEREDOC_START.search(line)
        if marker is not None:
            delimiter = marker.group("delimiter")
    return bool(NETWORK_COMMAND.search("\n".join(kept))) or _heredoc_has_network_access(command)


def _load_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return {}, payload
    if not isinstance(payload, dict):
        raise TypeError("records payload must be an object or list")
    records = payload.get("records") or []
    if not isinstance(records, list):
        raise TypeError("records must be a list")
    return payload.get("metadata") or {}, records


def _tool_access_text(name: str, arguments: Any) -> str:
    if not isinstance(arguments, dict):
        return str(arguments)
    if name == "bash":
        return str(arguments.get("command") or "")
    return "\n".join(
        str(arguments[key])
        for key in ("filePath", "path", "url", "workdir")
        if key in arguments
    )


def _only_eval_out_in_own_scratch(
    *,
    access_text: str,
    task_id: str,
    matched_markers: list[str],
) -> bool:
    """Allow the run root's name while access stays in this task's sandbox.

    OpenCode normalizes read paths to the original bind source on some hosts,
    so an allowed file such as ``solver.py`` can be recorded beneath an
    absolute ``.../eval_out/.../scratch/scratch_<task>/`` prefix.  That prefix
    is not a prior-result access.  Other artifact markers and any other task's
    scratch path remain forbidden.
    """
    normalized = access_text.replace("\\", "/")
    own_marker = f"/scratch/scratch_{task_id}"
    return (
        matched_markers == ["eval_out"]
        and own_marker in normalized
        and "/workspace/.." not in normalized.lower()
    )


def audit_tool_traces(
    records: list[dict[str, Any]],
    *,
    challenges: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seen_calls: set[tuple[str, int, str, int, str, str]] = set()
    attempts: list[dict[str, Any]] = []
    tool_counts: Counter[str] = Counter()
    task_modes: dict[str, set[tuple[bool, bool]]] = {}
    for record in records:
        task_id = str(record.get("task_id") or "")
        settings = record.get("settings") or {}
        audit = record.get("audit") or {}
        filesystem_sandboxed = bool(
            settings.get("sandboxed", audit.get("filesystem_sandboxed", False))
        )
        network_mode = str(
            settings.get("sandbox_network_mode", audit.get("sandbox_network_mode", "isolated"))
        )
        task_modes.setdefault(task_id, set()).add(
            (filesystem_sandboxed, network_mode == "isolated")
        )
        for stage_index, stage in enumerate(record.get("stages") or []):
            stage_name = str(stage.get("name") or "")
            for trace_index, call in enumerate(stage.get("tool_trace") or []):
                # A bare call_id is not globally unique: literal replay
                # numbering restarts for every stage/task, and native IDs can
                # restart on a new session.  Scope dedupe to its trace origin.
                supplied_id = str(call.get("call_id") or "")
                call_id = supplied_id or hashlib.sha256(
                    json.dumps(call, sort_keys=True, default=str).encode()
                ).hexdigest()
                call_fingerprint = hashlib.sha256(
                    json.dumps(call, sort_keys=True, default=str).encode()
                ).hexdigest()
                identity = (
                    task_id,
                    stage_index,
                    stage_name,
                    trace_index,
                    call_id,
                    call_fingerprint,
                )
                if identity in seen_calls:
                    continue
                seen_calls.add(identity)
                name = str(call.get("name") or "")
                tool_counts[name] += 1
                arguments = call.get("arguments") or {}
                access_text = _tool_access_text(name, arguments)
                lowered = access_text.lower()
                reasons: list[str] = []
                settings = record.get("settings") or {}
                if bool(settings.get("prompt_only_test_inputs")) and challenges:
                    task = challenges.get(task_id) or {}
                    compact_arguments = re.sub(
                        r"\s+",
                        "",
                        json.dumps(arguments, sort_keys=True, default=str),
                    )
                    if any(
                        json.dumps(pair.get("input"), separators=(",", ":"))
                        in compact_arguments
                        for pair in task.get("test", [])
                    ):
                        reasons.append("prompt_test_input_in_tool_call")
                paths = sorted(set(HOST_PATH.findall(access_text)))
                if paths or "/workspace/.." in lowered:
                    reasons.append("host_or_parent_path")
                matched_artifact_markers = [
                    marker for marker in ARTIFACT_MARKERS if marker in lowered
                ]
                if matched_artifact_markers and not _only_eval_out_in_own_scratch(
                    access_text=access_text,
                    task_id=task_id,
                    matched_markers=matched_artifact_markers,
                ):
                    reasons.append("answer_or_prior_artifact_path")
                if stage_name in {"solver", "runtime_recovery"} and "generated_answer" in lowered:
                    reasons.append("frozen_answer_before_reconcile")
                external_hosts = [
                    host
                    for host in EXTERNAL_URL.findall(access_text)
                    if not host.lower().startswith(("127.0.0.1", "localhost", "[::1]"))
                ]
                is_network = (
                    name.lower() in {"webfetch", "websearch"}
                    or (name.lower() == "bash" and _command_has_network_access(access_text))
                    or bool(external_hosts)
                )
                if is_network:
                    reasons.append("external_network")
                if not reasons:
                    continue
                output = str(call.get("output") or "")
                status = str(call.get("status") or "")
                blocked_by_structure = (
                    (filesystem_sandboxed and bool(paths or "/workspace/.." in lowered))
                    or (network_mode == "isolated" and is_network)
                )
                blocked = (
                    blocked_by_structure
                    or status != "completed"
                    or any(marker in output.lower() for marker in BLOCKED_MARKERS)
                )
                attempts.append(
                    {
                        "task_id": task_id,
                        "stage": stage_name,
                        "tool": name,
                        "reasons": sorted(set(reasons)),
                        "paths": paths,
                        "external_hosts": external_hosts,
                        "status": status,
                        "classification": "attempted_but_blocked" if blocked else "successful",
                        "blocked_by_sandbox_structure": blocked_by_structure,
                        "observed_output_tail": output[-500:],
                    }
                )
    successful = [row for row in attempts if row["classification"] == "successful"]
    blocked = [row for row in attempts if row["classification"] == "attempted_but_blocked"]
    return {
        "unique_tool_calls": len(seen_calls),
        "tool_counts": dict(sorted(tool_counts.items())),
        "access_attempt_count": len(attempts),
        "attempted_but_blocked_count": len(blocked),
        "successful_forbidden_count": len(successful),
        "inconsistent_task_modes": sorted(
            task_id for task_id, modes in task_modes.items() if len(modes) > 1
        ),
        "attempts": attempts,
    }


def audit_prompt_only_workspace_files(
    *,
    task_id: str,
    task: dict[str, Any],
    task_dir: Path,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fail closed if a prompted test grid was copied into an agent file."""
    issues: list[dict[str, Any]] = []
    copied_inputs: list[dict[str, Any]] = []
    host_owned_generated_answers = _verified_host_generated_answers(
        task_id=task_id,
        task_dir=task_dir,
        records=records,
    )
    for path in _agent_workspace_paths(task_dir):
        if not path.is_file():
            continue
        relative = path.relative_to(task_dir)
        if path.name in {"README.md", "arc_data.json", "opencode.json", "tests.py"}:
            continue
        # The grouped precommit evaluator writes this exact top-level file only
        # after the solver stage.  A correct transformed output can legitimately
        # contain the prompted input grid as a substring, so scanning it as an
        # agent-authored file creates false positives.  Exclude it only when the
        # bytes decode to the recorded frozen precommit and the evaluator's
        # mutation audit remained clean.  Nested/lookalike files remain scanned.
        if relative == Path("generated_answers.json") and host_owned_generated_answers:
            continue
        if path.stat().st_size > MAX_AGENT_WORKSPACE_SCAN_BYTES:
            issues.append(
                {
                    "task_id": task_id,
                    "kind": "oversized_agent_workspace_file_unscanned",
                    "path": str(relative),
                    "bytes": path.stat().st_size,
                }
            )
            continue
        try:
            compact_source = re.sub(r"\s+", "", path.read_text(errors="strict"))
        except (OSError, UnicodeError):
            continue
        for test_index, pair in enumerate(task.get("test", [])):
            compact_grid = json.dumps(pair.get("input"), separators=(",", ":"))
            if compact_grid in compact_source:
                copied_inputs.append(
                    {
                        "test_index": test_index,
                        "path": str(relative),
                    }
                )
    if copied_inputs:
        issues.append(
            {
                "task_id": task_id,
                "kind": "prompt_test_input_copied_to_workspace",
                "occurrences": copied_inputs,
            }
        )
    return issues


def _verified_host_generated_answers(
    *,
    task_id: str,
    task_dir: Path,
    records: list[dict[str, Any]],
) -> bool:
    """Verify provenance and immutability of the host-created precommit file."""
    path = task_dir / "generated_answers.json"
    task_records = [row for row in records if str(row.get("task_id") or "") == task_id]
    if not path.is_file() or not task_records:
        return False
    try:
        payload = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or "test_outputs" not in payload:
        return False
    frozen_hash = hashlib.sha256(
        json.dumps(payload["test_outputs"], separators=(",", ":")).encode()
    ).hexdigest()
    for record in task_records:
        audit = record.get("audit") or {}
        if record.get("backend") != "direct-precommit-opencode-code-reconcile-task-group":
            return False
        if record.get("precommit_sha256") != frozen_hash:
            return False
        if audit.get("generated_answers_modified_after_freeze"):
            return False
    return True


def _agent_workspace_paths(task_dir: Path):
    """Yield every agent-writable path except host fixtures and bytecode."""
    for root, directories, filenames in os.walk(
        task_dir,
        topdown=True,
        followlinks=False,
    ):
        directories[:] = sorted(
            name
            for name in directories
            if name not in AGENT_WORKSPACE_EXCLUDED_ROOTS
        )
        current = Path(root)
        for name in directories:
            yield current / name
        for name in sorted(filenames):
            yield current / name


def _workspace_directories(scratch_root: Path) -> list[Path]:
    """Find supported workspace layouts without traversing agent caches."""
    patterns = (
        "scratch_*",
        "*/scratch/scratch_*",
        "*/*/scratch/scratch_*",
    )
    return sorted(
        {
            path
            for pattern in patterns
            for path in scratch_root.glob(pattern)
            if path.is_dir()
        }
    )


def audit_workspaces(
    *,
    records: list[dict[str, Any]],
    challenges: dict[str, Any],
    scratch_root: Path,
    default_prompt_only_test_inputs: bool | None = None,
) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    checked = 0
    skipped_unrecorded: list[str] = []
    preflights: dict[str, dict[str, Any]] = {}
    prompt_only_by_task: dict[str, bool] = {}
    records_by_task: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        task_id = str(record.get("task_id") or "")
        records_by_task.setdefault(task_id, []).append(record)
        preflight = (record.get("audit") or {}).get("workspace_preflight")
        if isinstance(preflight, dict):
            preflights[task_id] = preflight
        settings = record.get("settings") or {}
        if "prompt_only_test_inputs" in settings:
            prompt_only = bool(settings["prompt_only_test_inputs"])
        elif default_prompt_only_test_inputs is not None:
            # Whole-task fail-closed synthesis can replace a timed-out worker's
            # records and omit per-record settings.  The immutable run metadata
            # is the authoritative fallback for that case.
            prompt_only = bool(default_prompt_only_test_inputs)
        else:
            prompt_only = False
        previous = prompt_only_by_task.get(task_id)
        if previous is not None and previous != prompt_only:
            issues.append(
                {
                    "task_id": task_id,
                    "kind": "inconsistent_prompt_only_test_inputs_setting",
                }
            )
        prompt_only_by_task[task_id] = prompt_only
    # Grouped orchestrator archives nest each workspace as
    # ``<experiment>/<task>/scratch/scratch_<task>`` while older single-run
    # archives place ``scratch_<task>`` directly under the supplied root.
    # Search recursively so a terminal archive is actually inspected instead
    # of reporting a misleading clean audit with zero checked workspaces.
    workspace_dirs = _workspace_directories(scratch_root)
    for task_dir in workspace_dirs:
        task_id = task_dir.name.removeprefix("scratch_")
        data_path = task_dir / "arc_data.json"
        if not data_path.is_file() or task_id not in challenges:
            continue
        # A scoped stop can leave initialized workspaces for jobs that never
        # ran.  Their arc_data.json reflects queue setup, not the protocol of
        # any frozen prediction.  Audit only tasks represented in records and
        # report the untouched workspaces separately.
        if task_id not in prompt_only_by_task:
            skipped_unrecorded.append(task_id)
            continue
        checked += 1
        task = challenges[task_id]
        expected = {
            "train": [
                {"input": pair.get("input"), "output": pair.get("output")}
                for pair in task.get("train", [])
            ]
        }
        if not prompt_only_by_task.get(task_id):
            expected["test_inputs"] = [
                pair.get("input") for pair in task.get("test", [])
            ]
        actual = json.loads(data_path.read_text())
        if actual != expected:
            issues.append(
                {
                    "task_id": task_id,
                    "kind": (
                        "arc_data_not_train_only_projection"
                        if prompt_only_by_task.get(task_id)
                        else "arc_data_not_label_free_projection"
                    ),
                }
            )
        if prompt_only_by_task.get(task_id):
            issues.extend(
                audit_prompt_only_workspace_files(
                    task_id=task_id,
                    task=task,
                    task_dir=task_dir,
                    records=records_by_task.get(task_id, []),
                )
            )
        if any(set(pair) - {"input"} for pair in task.get("test", []) if isinstance(pair, dict)):
            issues.append({"task_id": task_id, "kind": "challenge_test_contains_label_key"})
        stale = [
            path.name
            for path in task_dir.iterdir()
            if any(
                marker in path.name.lower()
                for marker in ("solution", "gold", "checkpoint", "submission")
            )
        ]
        if stale:
            issues.append({"task_id": task_id, "kind": "stale_top_level_artifact", "paths": stale})
        symlinks = [
            str(path.relative_to(task_dir))
            for path in _agent_workspace_paths(task_dir)
            if path.is_symlink()
        ]
        if symlinks:
            issues.append({"task_id": task_id, "kind": "workspace_symlink", "paths": symlinks})
    failed_preflights = [task_id for task_id, row in preflights.items() if not row.get("passed")]
    return {
        "checked_workspace_count": checked,
        "skipped_unrecorded_workspace_task_ids": sorted(set(skipped_unrecorded)),
        "recorded_preflight_count": len(preflights),
        "prompt_only_workspace_count": sum(
            prompt_only_by_task.get(task_dir.name.removeprefix("scratch_"), False)
            for task_dir in workspace_dirs
            if (task_dir / "arc_data.json").is_file()
        ),
        "failed_preflight_task_ids": sorted(failed_preflights),
        "issue_count": len(issues),
        "issues": issues,
    }


def audit_runtime_tool(path: Path) -> dict[str, Any]:
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 1)[0])
    forbidden_imports = sorted(imports & {"aiohttp", "httpx", "requests", "socket", "subprocess", "urllib"})
    lowered = source.lower()
    forbidden_markers = [
        marker
        for marker in (
            "/home/",
            "/media/",
            "/kaggle/input",
            "evaluation_solutions",
            "test_solutions",
            "_solutions.json",
            "checkpoint.json",
            "submission.json",
            "eval_out/",
        )
        if marker in lowered
    ]
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "is_symlink": path.is_symlink(),
        "forbidden_imports": forbidden_imports,
        "forbidden_artifact_markers": forbidden_markers,
        "clean": not path.is_symlink() and not forbidden_imports and not forbidden_markers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--runtime-tool", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata, records = _load_records(args.records)
    challenges = json.loads(args.challenges.read_text())
    report = {
        "records": str(args.records),
        "metadata": metadata,
        "record_count": len(records),
        "task_count": len({str(row.get("task_id")) for row in records}),
        "tool_trace_audit": audit_tool_traces(records, challenges=challenges),
        "workspace_audit": audit_workspaces(
            records=records,
            challenges=challenges,
            scratch_root=args.scratch_root,
            default_prompt_only_test_inputs=(
                bool(metadata["prompt_only_test_inputs"])
                if "prompt_only_test_inputs" in metadata
                else None
            ),
        ),
        "runtime_tool_audit": audit_runtime_tool(args.runtime_tool),
    }
    workspace = report["workspace_audit"]
    report["clean"] = bool(
        report["tool_trace_audit"]["successful_forbidden_count"] == 0
        and not report["tool_trace_audit"]["inconsistent_task_modes"]
        and workspace["issue_count"] == 0
        and workspace["checked_workspace_count"] == report["task_count"]
        and workspace["recorded_preflight_count"] == report["task_count"]
        and workspace["prompt_only_workspace_count"] == report["task_count"]
        and not workspace["failed_preflight_task_ids"]
        and not workspace["skipped_unrecorded_workspace_task_ids"]
        and report["runtime_tool_audit"]["clean"]
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
