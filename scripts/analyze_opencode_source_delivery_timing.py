#!/usr/bin/env python3
"""Build a label-safe timing ledger from captured OpenCode event streams.

The analyzer records event types, timestamps, tool names, hashes, and narrow
file-write/verifier classifications.  It never emits tool commands, text
parts, tool output, prompts, grids, solver source, or query results.  Native
write/edit tool paths are counted as write attempts; shell-command path
matches are retained only as possible-write/source-reference candidates and
never count as durable writes.  A repeated text payload is reported only as a
continuation-marker *candidate*; it is not treated as proof of a compaction
boundary or a causal delay.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = ROOT / "docs/experiments/opencode_rlm_nonthinking_tail_2d0172a1_audit_20260908.json"
SCHEMA = "opencode-source-delivery-timing-ledger-v1"

_PYTHON_PATH = re.compile(r"(?<![A-Za-z0-9_])(?:/|\.?/)?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.py\b")
_WRITE_PRIMITIVE = re.compile(
    r"(?:>>?|\b(?:tee|write_text|write_bytes|open|sed\s+-i|perl\s+-i|mv|cp)\b)",
    re.IGNORECASE,
)
_TRAINING_COMMAND = re.compile(
    r"(?:TRAINING_ONLY_VERIFICATION=true|"
    r"(?:python(?:3)?|pytest|uv\s+run)[^\n]{0,240}\btests?\.py\b|"
    r"\btraining[_ -]?(?:verif|test)|\bverify[_ -]?training)",
    re.IGNORECASE,
)
_REPL_COMMAND = re.compile(r"(?:arc_training_repl\.py|training_repl)", re.IGNORECASE)
_FAILED_STATUSES = frozenset(
    {"error", "failed", "failure", "cancelled", "canceled", "aborted", "timeout"}
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_timestamp_ms(value: Any) -> int | None:
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    if timestamp != timestamp or timestamp in {float("inf"), float("-inf")}:
        return None
    # OpenCode event timestamps are Unix milliseconds.  Refuse implausibly
    # small values rather than silently treating seconds as milliseconds.
    if timestamp < 100_000_000_000:
        return None
    return int(timestamp)


def _event_timestamp_ms(event: dict[str, Any]) -> int | None:
    part = event.get("part") if isinstance(event.get("part"), dict) else {}
    state = part.get("state") if isinstance(part.get("state"), dict) else {}
    # Match build_opencode_state_action_journal.py: completed tool timing is
    # more useful than the event emission timestamp when both are present.
    for owner in (state, part):
        timing = owner.get("time") if isinstance(owner.get("time"), dict) else {}
        for key in ("end", "start"):
            timestamp = _finite_timestamp_ms(timing.get(key))
            if timestamp is not None:
                return timestamp
    timestamp = _finite_timestamp_ms(event.get("timestamp"))
    if timestamp is not None:
        return timestamp
    return None


def _read_events(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for ordinal, line in enumerate(handle, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError(f"event {ordinal} in {path} is not an object")
            yield ordinal, event


def _state(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part = event.get("part") if isinstance(event.get("part"), dict) else {}
    state = part.get("state") if isinstance(part.get("state"), dict) else {}
    return part, state


def _target_basename(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    normalized = value.replace("\\", "/").rstrip("/")
    name = normalized.rsplit("/", 1)[-1]
    if not name.endswith(".py"):
        return None
    return name


def _path_targets_from_bash(command: str) -> list[str]:
    if not _WRITE_PRIMITIVE.search(command):
        return []
    targets: list[str] = []
    for match in _PYTHON_PATH.finditer(command):
        name = _target_basename(match.group(0))
        if name is not None and name not in targets:
            targets.append(name)
    return targets


def _direct_write_target(tool: str, state: dict[str, Any]) -> str | None:
    if tool not in {"write", "edit", "patch", "apply_patch"}:
        return None
    arguments = state.get("input") if isinstance(state.get("input"), dict) else {}
    for key in ("filePath", "path", "file_path"):
        target = _target_basename(arguments.get(key))
        if target is not None:
            return target
    return None


def _classify_target(target: str) -> str:
    return "solver_write" if target == "solver.py" else "other_python_write"


def _command_sha256(command: str) -> str:
    return sha256_bytes(command.encode("utf-8", "replace"))


def _training_signals(tool: str, state: dict[str, Any]) -> tuple[list[str], str | None]:
    signals: list[str] = []
    command_hash: str | None = None
    if tool == "bash":
        arguments = state.get("input") if isinstance(state.get("input"), dict) else {}
        command = arguments.get("command")
        if isinstance(command, str):
            if _TRAINING_COMMAND.search(command):
                signals.append("training_verifier")
            if _REPL_COMMAND.search(command):
                signals.append("persistent_repl")
            command_hash = _command_sha256(command)
    output = state.get("output")
    if isinstance(output, str) and "TRAINING_ONLY_VERIFICATION=true" in output:
        signals.append("training_verifier_output_marker")
    return signals, command_hash


def _safe_status(state: dict[str, Any]) -> str | None:
    value = state.get("status")
    return str(value) if value is not None else None


def _write_outcome(status: str | None) -> str:
    """Return a conservative outcome for a write *attempt*.

    A native write tool can be recorded even when its execution failed.  The
    ledger therefore reports attempts separately from completed writes; an
    absent status remains unknown rather than being treated as success.
    """

    if status is None:
        return "unknown"
    normalized = status.strip().lower()
    if normalized in _FAILED_STATUSES:
        return "failed"
    if normalized in {"completed", "complete", "success", "succeeded", "ok"}:
        return "completed"
    return "unknown"


def _event_kind(event: dict[str, Any]) -> str:
    value = event.get("type")
    return str(value) if value is not None else "unknown"


def _marker_candidates(
    text_metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter((row["text_bytes"], row["text_sha256"]) for row in text_metadata)
    output: list[dict[str, Any]] = []
    for row in text_metadata:
        key = (row["text_bytes"], row["text_sha256"])
        duplicate_count = counts[key]
        if duplicate_count < 2 or row["text_bytes"] > 512:
            continue
        output.append(
            {
                "ordinal": row["ordinal"],
                "kind": "continuation_marker_candidate",
                "timestamp_ms": row["timestamp_ms"],
                "elapsed_seconds": row["elapsed_seconds"],
                "payload_bytes": row["text_bytes"],
                "payload_sha256": row["text_sha256"],
                "duplicate_count": duplicate_count,
                "evidence": "repeated_text_payload",
                "confidence": "candidate_only",
            }
        )
    return output


def _duration_between(first: int | None, second: int | None) -> float | None:
    if first is None or second is None or second < first:
        return None
    return round((second - first) / 1000.0, 3)


def analyze_event_file(path: Path, *, task_id: str | None = None) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    """Analyze one captured stream while retaining no raw event content."""

    path = path.resolve()
    if not path.is_file():
        return {
            "task_id": task_id or path.stem,
            "source_path": str(path),
            "source_status": "missing",
            "events": [],
            "summary": {"event_count": 0},
        }
    source_sha256 = sha256_file(path)
    raw_events: list[tuple[int, dict[str, Any]]] = []
    try:
        raw_events = list(_read_events(path))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return {
            "task_id": task_id or path.stem,
            "source_path": str(path),
            "source_status": "invalid",
            "source_sha256": source_sha256,
            "error_type": type(exc).__name__,
            "events": [],
            "summary": {"event_count": 0},
        }

    timestamps = [ts for _, event in raw_events if (ts := _event_timestamp_ms(event)) is not None]
    first_ms = min(timestamps) if timestamps else None
    last_ms = max(timestamps) if timestamps else None
    event_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    text_metadata: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    first_by_kind: dict[str, int | None] = defaultdict(lambda: None)
    write_counts: Counter[str] = Counter()
    write_outcome_counts: Counter[str] = Counter()
    possible_shell_candidate_event_count = 0
    possible_shell_path_candidate_count = 0
    possible_shell_solver_path_candidate_count = 0
    verifier_calls = 0
    repl_calls = 0
    training_markers = 0

    for ordinal, event in raw_events:
        event_kind = _event_kind(event)
        event_counts[event_kind] += 1
        timestamp_ms = _event_timestamp_ms(event)
        if timestamp_ms is not None:
            elapsed = None if first_ms is None else round((timestamp_ms - first_ms) / 1000.0, 3)
        else:
            elapsed = None
        part, state = _state(event)
        tool = str(part.get("tool") or "")
        if tool:
            tool_counts[tool] += 1
        if event_kind == "text":
            text = part.get("text")
            if isinstance(text, str):
                encoded = text.encode("utf-8", "replace")
                text_metadata.append(
                    {
                        "ordinal": ordinal,
                        "timestamp_ms": timestamp_ms,
                        "elapsed_seconds": elapsed,
                        "text_bytes": len(encoded),
                        "text_sha256": sha256_bytes(encoded),
                    }
                )
            metadata = part.get("metadata")
            if isinstance(metadata, dict) and "compaction_continue" in metadata:
                rows.append(
                    {
                        "ordinal": ordinal,
                        "kind": "compaction_continue_marker",
                        "timestamp_ms": timestamp_ms,
                        "elapsed_seconds": elapsed,
                        "synthetic": bool(part.get("synthetic")),
                        "marker": "compaction_continue",
                        "evidence": "part_metadata_key",
                    }
                )
                if first_by_kind["first_compaction_continue_marker_ms"] is None:
                    first_by_kind["first_compaction_continue_marker_ms"] = timestamp_ms
        if event_kind == "tool_use":
            signals, command_hash = _training_signals(tool, state)
            if "training_verifier" in signals:
                verifier_calls += 1
                first_by_kind.setdefault("first_training_verifier_ms", timestamp_ms)
                if first_by_kind["first_training_verifier_ms"] is None:
                    first_by_kind["first_training_verifier_ms"] = timestamp_ms
            if "persistent_repl" in signals:
                repl_calls += 1
                if first_by_kind["first_repl_ms"] is None:
                    first_by_kind["first_repl_ms"] = timestamp_ms
            if "training_verifier_output_marker" in signals:
                training_markers += 1
            if signals:
                rows.append(
                    {
                        "ordinal": ordinal,
                        "kind": (
                            "training_or_repl_call"
                            if {"training_verifier", "persistent_repl"}.intersection(signals)
                            else "training_verifier_marker"
                        ),
                        "timestamp_ms": timestamp_ms,
                        "elapsed_seconds": elapsed,
                        "tool": tool,
                        "status": _safe_status(state),
                        "signals": signals,
                        "command_sha256": command_hash,
                    }
                )

            direct_target = _direct_write_target(tool, state)
            if direct_target is not None:
                kind = _classify_target(direct_target)
                write_counts[kind] += 1
                outcome = _write_outcome(_safe_status(state))
                write_outcome_counts[f"{kind}_{outcome}_count"] += 1
                key = "first_solver_write_ms" if kind == "solver_write" else "first_other_python_write_ms"
                if first_by_kind[key] is None:
                    first_by_kind[key] = timestamp_ms
                rows.append(
                    {
                        "ordinal": ordinal,
                        "kind": kind,
                        "timestamp_ms": timestamp_ms,
                        "elapsed_seconds": elapsed,
                        "tool": tool,
                        "status": _safe_status(state),
                        "outcome": outcome,
                        "target_basename": direct_target,
                        "evidence": "native_file_path",
                        "command_sha256": None,
                    }
                )

            if tool == "bash":
                arguments = state.get("input") if isinstance(state.get("input"), dict) else {}
                command = arguments.get("command")
                if isinstance(command, str):
                    candidate_targets = _path_targets_from_bash(command)
                    if candidate_targets:
                        possible_shell_candidate_event_count += 1
                        possible_shell_path_candidate_count += len(candidate_targets)
                        possible_shell_solver_path_candidate_count += sum(
                            target == "solver.py" for target in candidate_targets
                        )
                        rows.append(
                            {
                                "ordinal": ordinal,
                                "kind": "possible_shell_write_or_source_reference",
                                "timestamp_ms": timestamp_ms,
                                "elapsed_seconds": elapsed,
                                "tool": tool,
                                "status": _safe_status(state),
                                "candidate_target_basenames": candidate_targets,
                                "evidence": "bash_path_heuristic",
                                "confidence": "candidate_only",
                                "command_sha256": command_hash,
                            }
                        )

    rows.extend(_marker_candidates(text_metadata))
    rows.sort(key=lambda row: (row["timestamp_ms"] is None, row["timestamp_ms"] or 0, row["ordinal"]))
    first_solver = first_by_kind["first_solver_write_ms"]
    first_verifier = first_by_kind["first_training_verifier_ms"]
    first_marker = next(
        (
            row["timestamp_ms"]
            for row in rows
            if row["kind"] == "continuation_marker_candidate" and row["timestamp_ms"] is not None
        ),
        None,
    )
    return {
        "task_id": task_id or path.stem,
        "source_path": str(path),
        "source_status": "available",
        "source_sha256": source_sha256,
        "source_bytes": path.stat().st_size,
        "events": rows,
        "summary": {
            "event_count": len(raw_events),
            "timestamped_event_count": len(timestamps),
            "first_event_timestamp_ms": first_ms,
            "last_event_timestamp_ms": last_ms,
            "event_span_seconds": _duration_between(first_ms, last_ms),
            "event_type_counts": dict(event_counts),
            "tool_counts": dict(tool_counts),
            "solver_write_count": write_counts["solver_write"],
            "other_python_write_count": write_counts["other_python_write"],
            "solver_write_completed_count": write_outcome_counts["solver_write_completed_count"],
            "solver_write_failed_count": write_outcome_counts["solver_write_failed_count"],
            "solver_write_unknown_count": write_outcome_counts["solver_write_unknown_count"],
            "other_python_write_completed_count": write_outcome_counts["other_python_write_completed_count"],
            "other_python_write_failed_count": write_outcome_counts["other_python_write_failed_count"],
            "other_python_write_unknown_count": write_outcome_counts["other_python_write_unknown_count"],
            "possible_shell_candidate_event_count": possible_shell_candidate_event_count,
            "possible_shell_path_candidate_count": possible_shell_path_candidate_count,
            "possible_shell_solver_path_candidate_count": possible_shell_solver_path_candidate_count,
            "training_verifier_call_count": verifier_calls,
            "persistent_repl_call_count": repl_calls,
            "training_marker_count": training_markers,
            "continuation_marker_candidate_count": sum(
                row["kind"] == "continuation_marker_candidate" for row in rows
            ),
            "compaction_continue_marker_count": sum(
                row["kind"] == "compaction_continue_marker" for row in rows
            ),
            "first_solver_write_ms": first_solver,
            "first_other_python_write_ms": first_by_kind["first_other_python_write_ms"],
            "first_possible_shell_solver_path_ms": next(
                (
                    row["timestamp_ms"]
                    for row in rows
                    if row["kind"] == "possible_shell_write_or_source_reference"
                    and "solver.py" in row["candidate_target_basenames"]
                    and row["timestamp_ms"] is not None
                ),
                None,
            ),
            "first_training_verifier_ms": first_verifier,
            "first_repl_ms": first_by_kind["first_repl_ms"],
            "first_continuation_marker_candidate_ms": first_marker,
            "first_compaction_continue_marker_ms": first_by_kind["first_compaction_continue_marker_ms"],
            "seconds_solver_write_to_first_training_verifier": _duration_between(first_solver, first_verifier),
            "seconds_first_marker_to_first_solver_write": _duration_between(first_marker, first_solver),
            "seconds_first_solver_write_to_last_event": _duration_between(first_solver, last_ms),
        },
    }


def _audit_scope(audit: dict[str, Any]) -> dict[str, Any]:
    scope = audit.get("scope") if isinstance(audit.get("scope"), dict) else {}
    return {
        "training_only": bool(scope.get("training_only", True)),
        "query_inputs_read": bool(scope.get("query_inputs_read", False)),
        "query_outputs_read": bool(scope.get("query_outputs_read", False)),
        "host_scores_read": bool(scope.get("host_scores_read", False)),
        "raw_reasoning_reproduced_in_report": False,
        "event_payloads_emitted": False,
    }


def build_ledger(
    audit_path: Path = DEFAULT_AUDIT,
    event_paths: Iterable[tuple[str, Path]] | None = None,
) -> dict[str, Any]:
    audit_path = audit_path.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict):
        raise ValueError("audit must be a JSON object")
    requested = list(event_paths or [])
    if not requested:
        sources = audit.get("sources") if isinstance(audit.get("sources"), dict) else {}
        raw_paths = []
        current = sources.get("current_task_raw")
        if isinstance(current, str):
            raw_paths.append((str(audit.get("current_tail", {}).get("task_id") or "current"), Path(current)))
        for item in sources.get("completed_task_raw", []) or []:
            if isinstance(item, str):
                match = re.search(r"scratch_([A-Za-z0-9]+)", item)
                raw_paths.append((match.group(1) if match else Path(item).stem, Path(item)))
        requested = raw_paths
    tasks = [analyze_event_file(path, task_id=task_id) for task_id, path in requested]
    summary = {
        "task_count": len(tasks),
        "available_task_count": sum(task.get("source_status") == "available" for task in tasks),
        "missing_task_count": sum(task.get("source_status") == "missing" for task in tasks),
        "invalid_task_count": sum(task.get("source_status") == "invalid" for task in tasks),
        "solver_write_count": sum(task.get("summary", {}).get("solver_write_count", 0) for task in tasks),
        "other_python_write_count": sum(task.get("summary", {}).get("other_python_write_count", 0) for task in tasks),
        "solver_write_completed_count": sum(
            task.get("summary", {}).get("solver_write_completed_count", 0) for task in tasks
        ),
        "solver_write_failed_count": sum(
            task.get("summary", {}).get("solver_write_failed_count", 0) for task in tasks
        ),
        "other_python_write_completed_count": sum(
            task.get("summary", {}).get("other_python_write_completed_count", 0) for task in tasks
        ),
        "other_python_write_failed_count": sum(
            task.get("summary", {}).get("other_python_write_failed_count", 0) for task in tasks
        ),
        "possible_shell_candidate_event_count": sum(
            task.get("summary", {}).get("possible_shell_candidate_event_count", 0) for task in tasks
        ),
        "possible_shell_path_candidate_count": sum(
            task.get("summary", {}).get("possible_shell_path_candidate_count", 0) for task in tasks
        ),
        "possible_shell_solver_path_candidate_count": sum(
            task.get("summary", {}).get("possible_shell_solver_path_candidate_count", 0)
            for task in tasks
        ),
        "training_verifier_call_count": sum(
            task.get("summary", {}).get("training_verifier_call_count", 0) for task in tasks
        ),
        "training_marker_count": sum(
            task.get("summary", {}).get("training_marker_count", 0) for task in tasks
        ),
        "persistent_repl_call_count": sum(
            task.get("summary", {}).get("persistent_repl_call_count", 0) for task in tasks
        ),
        "continuation_marker_candidate_count": sum(
            task.get("summary", {}).get("continuation_marker_candidate_count", 0) for task in tasks
        ),
        "compaction_continue_marker_count": sum(
            task.get("summary", {}).get("compaction_continue_marker_count", 0) for task in tasks
        ),
    }
    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_path": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "run_id": audit.get("run_id"),
        "as_of_utc": audit.get("as_of_utc"),
        "scope": _audit_scope(audit),
        "interpretation_limits": [
            "Write timestamps identify observed tool events, not the exact filesystem commit time.",
            "Only native write/edit tool paths count as write attempts; shell paths are candidate evidence only.",
            "Repeated text payloads are continuation-marker candidates only; no compaction causality is inferred.",
            "Training verifier calls are classified from command/marker metadata; output content is not retained.",
            "No query labels, query outputs, raw reasoning, or solver source are emitted.",
        ],
        "summary": summary,
        "tasks": tasks,
    }


def _parse_event_arg(value: str) -> tuple[str, Path]:
    if "=" in value:
        task_id, raw_path = value.split("=", 1)
        if not task_id or not raw_path:
            raise argparse.ArgumentTypeError("event must be TASK_ID=PATH")
        return task_id, Path(raw_path)
    path = Path(value)
    match = re.search(r"scratch_([A-Za-z0-9]+)", value)
    return (match.group(1) if match else path.stem), path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--event", action="append", type=_parse_event_arg, help="TASK_ID=PATH; repeat per task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    ledger = build_ledger(args.audit, args.event)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(f".{args.output.name}.pending")
    pending.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(args.output)
    print(json.dumps({"output": str(args.output), "summary": ledger["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
