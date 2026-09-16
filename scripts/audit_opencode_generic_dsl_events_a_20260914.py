#!/usr/bin/env python3
"""Bounded sequential audit of Group A local generic-DSL event traces.

This script intentionally reads only the copied scratch event logs and final
solver.py files.  It does not open the HTTP capture or query labels.  Event
files are streamed in bounded chunks; byte-identical aliases are retained in
the inventory and their exact callIDs are linked before behavioral counts are
made.  Calls with different callIDs are never collapsed merely because their
payloads match.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1"
ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs"
) / f"{RUN_ID}_trace_archive/scratch"
TASK_IDS = (
    "135a2760", "136b0064", "247ef758", "269e22fb", "271d71e2",
    "31f7f899", "35ab12c3", "38007db0", "446ef5d2", "45a5af55",
    "4c3d4a41", "53fb4810", "58f5dbd5",
)
OUTPUT = ROOT / "docs/experiments/opencode_generic_dsl_events_a_20260914.coverage.json"
CHUNK_SIZE = 64 * 1024
PREVIEW_INPUT = 360
PREVIEW_OUTPUT = 600
PREVIEW_TEXT = 600


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()


def compact(value: Any, limit: int) -> str:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False)
    value = re.sub(r"\s+", " ", str(value or "")).strip()
    return value[:limit]


def json_text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value or "")


def stream_jsonl(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[dict[str, Any]], int]:
    """Read one event file sequentially with a bounded read buffer."""
    events: list[tuple[int, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []
    line_no = 0
    pending = b""

    def consume(line: bytes) -> None:
        nonlocal line_no
        line_no += 1
        if not line.strip():
            return
        try:
            item = json.loads(line)
        except Exception as exc:  # retain the line number and parser error
            errors.append({"line": line_no, "error": f"{type(exc).__name__}: {exc}"})
            return
        if isinstance(item, dict):
            events.append((line_no, item))
        else:
            errors.append({"line": line_no, "error": "JSON value is not an object"})

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            pending += chunk
            while True:
                split = pending.find(b"\n")
                if split < 0:
                    break
                consume(pending[:split])
                pending = pending[split + 1 :]
        if pending:
            consume(pending)
    return events, errors, line_no


def part(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("part")
    return value if isinstance(value, dict) else {}


def state(event: dict[str, Any]) -> dict[str, Any]:
    value = part(event).get("state")
    return value if isinstance(value, dict) else {}


def event_text(event: dict[str, Any]) -> str:
    current = part(event)
    return str(current.get("text") or current.get("content") or "")


def tool_signature(tool: str, input_value: Any, output_value: Any) -> str:
    payload = tool + "\n" + json_text(input_value) + "\n" + json_text(output_value)
    return sha_text(payload)


def is_tests_execution(tool: str, input_value: Any) -> bool:
    if tool in {"read", "glob", "grep"}:
        return False
    command = (
        str(input_value.get("command"))
        if isinstance(input_value, dict) and input_value.get("command") is not None
        else json_text(input_value)
    )
    # Do not classify `cat tests.py`, `wc tests.py`, or a Python analysis cell
    # that mentions the verifier as an execution.  The trace must contain an
    # executable command whose program is pointed at tests.py.
    return bool(re.search(
        r"(?i)(?:^|[;&|]\s*|\n)\s*(?:python(?:3)?|pytest|pypy(?:3)?)\s+"
        r"(?:[^;&|\n]*?\s+)?(?:[^\s;&|\n]*/)?tests\.py\b",
        command,
    ))


def is_file_write(tool: str, input_value: Any) -> bool:
    if tool in {"write", "edit", "patch", "apply_patch"}:
        return True
    command = json_text(input_value)
    return bool(re.search(
        r"(?is)(?:solver\.py|solver_done\.json|explore\.py).*?(?:"
        r"cat\s*>|tee\s|sed\s+-i|python(?:3)?\s+-c|open\([^)]*[\"'](?:w|a)|"
        r"apply_patch|cp\s+\S+\s+\S+|mv\s+\S+\s+\S+)",
        command,
    ))


def is_solver_write(tool: str, input_value: Any) -> bool:
    if tool in {"write", "edit"}:
        # OpenCode's native tools can target exploratory files too.  Classify
        # the destination path, not incidental mentions in the edit content.
        target = input_value.get("filePath") if isinstance(input_value, dict) else None
        return isinstance(target, str) and Path(target).name == "solver.py"
    text = json_text(input_value)
    if tool in {"patch", "apply_patch"}:
        return bool(re.search(r"(?i)solver(?:_done)?\.py|solver_done\.json", text))
    return bool(re.search(r"(?is)solver\.py.*?(?:cat\s*>|tee\s|sed\s+-i|open\([^)]*[\"'](?:w|a)|apply_patch|cp\s+\S+\s+solver\.py|mv\s+\S+\s+solver\.py)", text))


def verifier_kind(tool: str, output_value: Any) -> str | None:
    if tool in {"read", "glob", "grep"}:
        return None
    text = json_text(output_value)
    if re.search(r"(?m)^ALL\s+\d+\s+training pairs: PASSED$", text) and "TRAINING_ONLY_VERIFICATION=true" in text:
        return "training_pass"
    if re.search(r"(?m)^FAILED on training pairs", text) and "training verification failed" in text:
        return "training_fail"
    return None


def dsl_reference(input_value: Any) -> tuple[bool, bool, bool]:
    text = json_text(input_value)
    quickstart = "arc_dsl_quickstart.md" in text
    source = "dsl.py" in text or "arc_dsl_bridge.py" in text
    imported = bool(re.search(
        r"(?:import\s+dsl|from\s+dsl\s+import|import\s+arc_dsl_bridge|"
        r"from\s+arc_dsl_bridge\s+import|__import__\(['\"](?:dsl|arc_dsl_bridge))",
        text,
    ))
    return quickstart, source, imported


def source_info(path: Path) -> dict[str, Any]:
    raw = path.read_bytes() if path.is_file() else b""
    source = raw.decode("utf-8", "replace")
    syntax = "ok"
    try:
        ast.parse(source)
    except Exception as exc:
        syntax = f"{type(exc).__name__}: {exc}"
    return {
        "path": str(path),
        "available": path.is_file(),
        "bytes": len(raw),
        "sha256": sha_bytes(raw) if path.is_file() else None,
        "lines": source.count("\n") + (1 if source else 0),
        "syntax": syntax,
        "stub_not_implemented": "NotImplementedError" in source,
        "imports_dsl": bool(re.search(
            r"(?m)^\s*(?:from\s+(?:dsl|arc_dsl_bridge)\s+import|import\s+(?:dsl|arc_dsl_bridge))",
            source,
        )),
        "preview": source[:2000],
    }


def bounded_tool_evidence(row: dict[str, Any]) -> dict[str, Any]:
    """Keep evidence references small while retaining exact hashes and location."""
    return {
        key: row.get(key)
        for key in (
            "file", "line", "timestamp", "call_id", "tool", "status",
            "input_sha256", "output_sha256", "call_signature_sha256",
            "input_preview", "output_preview", "tool_elapsed_ms",
            "file_write", "solver_write", "tests_execution", "verifier",
            "dsl_quickstart_reference", "dsl_source_reference", "dsl_import_reference",
        )
    }


def bounded_text_evidence(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row.get(key)
        for key in (
            "file", "line", "timestamp", "chars", "sha256", "synthetic",
            "compaction_continue", "preview",
        )
    }


def file_summary(path: Path) -> tuple[dict[str, Any], list[tuple[int, dict[str, Any]]]]:
    raw = path.read_bytes()
    events, errors, line_count = stream_jsonl(path)
    types = collections.Counter(str(event.get("type")) for _, event in events)
    part_types = collections.Counter(str(part(event).get("type")) for _, event in events)
    starts = [event for _, event in events if event.get("type") == "step_start"]
    finishes = [event for _, event in events if event.get("type") == "step_finish"]
    first_ts = min((event.get("timestamp") for _, event in events if event.get("timestamp") is not None), default=None)
    last_ts = max((event.get("timestamp") for _, event in events if event.get("timestamp") is not None), default=None)
    token_totals = collections.Counter()
    for event in finishes:
        tokens = part(event).get("tokens")
        if isinstance(tokens, dict):
            for key in ("total", "input", "output", "reasoning"):
                if isinstance(tokens.get(key), (int, float)):
                    token_totals[key] += tokens[key]
    tool_names = collections.Counter(
        str(part(event).get("tool"))
        for _, event in events
        if event.get("type") == "tool_use" or part(event).get("type") == "tool"
    )
    return {
        "path": str(path),
        "name": path.name,
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "line_count": line_count,
        "json_events": len(events),
        "parse_errors": errors,
        "event_type_counts": dict(types),
        "part_type_counts": dict(part_types),
        "step_starts": len(starts),
        "step_finishes": len(finishes),
        "unclosed_steps": max(0, len(starts) - len(finishes)),
        "tool_names": dict(tool_names),
        "tokens": dict(token_totals),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "duration_ms": (last_ts - first_ts) if first_ts is not None and last_ts is not None else None,
        "last_event_type": events[-1][1].get("type") if events else None,
    }, events


def audit_task(task_id: str) -> dict[str, Any]:
    directory = ARCHIVE / f"scratch_{task_id}"
    paths = sorted(directory.glob(".sandbox/*.events.jsonl")) if directory.is_dir() else []
    files: list[dict[str, Any]] = []
    events_by_hash: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    aliases: dict[str, list[str]] = collections.defaultdict(list)
    for path in paths:
        summary, events = file_summary(path)
        files.append(summary)
        aliases[summary["sha256"]].append(path.name)
        events_by_hash.setdefault(summary["sha256"], events)
    canonical_files: list[dict[str, Any]] = []
    for summary in sorted(files, key=lambda row: row["name"]):
        digest = summary["sha256"]
        if any(row["sha256"] == digest for row in canonical_files):
            continue
        canonical = dict(summary)
        canonical["aliases"] = sorted(aliases[digest])
        canonical_files.append(canonical)

    # Aggregate event content once per exact file hash.  Tool events are then
    # deduplicated by the exact callID, recording every alias occurrence.
    calls_by_id: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    step_start_count = 0
    step_finish_count = 0
    token_totals = collections.Counter()
    for summary in canonical_files:
        digest = summary["sha256"]
        for line_no, event in events_by_hash[digest]:
            event_type = event.get("type")
            current = part(event)
            if event_type == "step_start":
                step_start_count += 1
            elif event_type == "step_finish":
                step_finish_count += 1
                tokens = current.get("tokens")
                if isinstance(tokens, dict):
                    for key in ("total", "input", "output", "reasoning"):
                        if isinstance(tokens.get(key), (int, float)):
                            token_totals[key] += tokens[key]
            if event_type == "text" or current.get("type") == "text":
                text = event_text(event)
                texts.append({
                    "file": summary["name"],
                    "aliases": summary["aliases"],
                    "line": line_no,
                    "timestamp": event.get("timestamp"),
                    "chars": len(text),
                    "sha256": sha_text(text),
                    "synthetic": bool(current.get("synthetic")),
                    "compaction_continue": bool(
                        isinstance(current.get("metadata"), dict)
                        and current["metadata"].get("compaction_continue")
                    ),
                    "preview": compact(text, PREVIEW_TEXT),
                })
            if event_type != "tool_use" and current.get("type") != "tool":
                continue
            current_state = state(event)
            tool = str(current.get("tool") or "")
            call_id = str(current.get("callID") or current.get("id") or "")
            input_value = current_state.get("input")
            output_value = current_state.get("output")
            quickstart, source_ref, import_ref = dsl_reference(input_value)
            verifier = verifier_kind(tool, output_value)
            row = {
                "file": summary["name"],
                "aliases": summary["aliases"],
                "line": line_no,
                "timestamp": event.get("timestamp"),
                "call_id": call_id or None,
                "tool": tool,
                "status": current_state.get("status"),
                "input_sha256": sha_text(json_text(input_value)),
                "output_sha256": sha_text(json_text(output_value)),
                "call_signature_sha256": tool_signature(tool, input_value, output_value),
                "input_preview": compact(input_value, PREVIEW_INPUT),
                "output_preview": compact(output_value, PREVIEW_OUTPUT),
                "tool_elapsed_ms": (
                    current_state.get("time", {}).get("end") - current_state.get("time", {}).get("start")
                    if isinstance(current_state.get("time"), dict)
                    and isinstance(current_state.get("time", {}).get("start"), (int, float))
                    and isinstance(current_state.get("time", {}).get("end"), (int, float))
                    else None
                ),
                "file_write": is_file_write(tool, input_value),
                "solver_write": is_solver_write(tool, input_value),
                "tests_execution": is_tests_execution(tool, input_value),
                "verifier": verifier,
                "dsl_quickstart_reference": quickstart,
                "dsl_source_reference": source_ref,
                "dsl_import_reference": import_ref,
                "duplicate_occurrences": [],
            }
            if call_id and call_id in calls_by_id:
                calls_by_id[call_id]["duplicate_occurrences"].append({
                    "file": summary["name"], "line": line_no,
                })
                continue
            calls.append(row)
            if call_id:
                calls_by_id[call_id] = row

    calls.sort(key=lambda row: (row["timestamp"] if row["timestamp"] is not None else 0, row["file"], row["line"]))
    texts.sort(key=lambda row: (row["timestamp"] if row["timestamp"] is not None else 0, row["file"], row["line"]))

    repetitions: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in calls:
        sig = row["call_signature_sha256"]
        repetitions[sig].append(row)
    repeated_rows = []
    for sig, rows in repetitions.items():
        if len(rows) < 2:
            continue
        elapsed = [row["tool_elapsed_ms"] for row in rows if isinstance(row["tool_elapsed_ms"], (int, float))]
        repeated_rows.append({
            "signature_sha256": sig,
            "count": len(rows),
            "tool": rows[0]["tool"],
            "input_preview": rows[0]["input_preview"],
            "output_preview": rows[0]["output_preview"],
            "lines": [f"{row['file']}:{row['line']}" for row in rows],
            "call_ids": [row["call_id"] for row in rows],
            "first_timestamp": rows[0]["timestamp"],
            "last_timestamp": rows[-1]["timestamp"],
            "tool_elapsed_ms_sum": sum(elapsed) if elapsed else None,
            "avoidable_tool_elapsed_ms_lower_bound": (sum(elapsed) - elapsed[0]) if elapsed else None,
        })
    for row in repeated_rows:
        refs = row.pop("lines")
        call_ids = row.pop("call_ids")
        row["first_ref"] = refs[0] if refs else None
        row["last_ref"] = refs[-1] if refs else None
        row["sample_refs"] = refs[:8]
        row["sample_call_ids"] = call_ids[:8]
    repeated_rows.sort(key=lambda row: (-row["count"], row["first_timestamp"] or 0))

    writes = [row for row in calls if row["file_write"]]
    solver_writes = [row for row in calls if row["solver_write"]]
    tests = [row for row in calls if row["tests_execution"]]
    verifiers = [row for row in calls if row["verifier"]]
    dsl_calls = [row for row in calls if row["dsl_quickstart_reference"] or row["dsl_source_reference"] or row["dsl_import_reference"]]
    tool_counts = collections.Counter(row["tool"] for row in calls)
    status_counts = collections.Counter(str(row["status"]) for row in calls)
    objective_texts = [row for row in texts if "## Objective" in row["preview"]]
    continue_texts = [row for row in texts if row["preview"].strip().startswith("Continue if")]
    explicit_compaction_texts = [row for row in texts if re.search(r"(?i)compaction|compacted context|context compaction", row["preview"])]
    compaction_continue_texts = [row for row in texts if row["compaction_continue"]]

    solver = source_info(directory / "solver.py")
    first_event = min((row["timestamp"] for row in calls + texts if row["timestamp"] is not None), default=None)
    last_event = max((row["timestamp"] for row in calls + texts if row["timestamp"] is not None), default=None)
    late_cut = None
    if calls:
        late_cut = calls[max(0, int(len(calls) * 0.75))]["timestamp"]
    late_writes = [row for row in solver_writes if late_cut is not None and row["timestamp"] >= late_cut]
    late_tests = [row for row in tests if late_cut is not None and row["timestamp"] >= late_cut]

    return {
        "task_id": task_id,
        "directory": str(directory),
        "directory_present": directory.is_dir(),
        "event_file_occurrences": len(files),
        "unique_event_file_contents": len(canonical_files),
        "alias_occurrences": len(files) - len(canonical_files),
        "file_inventory": files,
        "unique_file_contents": canonical_files,
        "event_coverage": {
            "json_parse_errors": sum(len(row["parse_errors"]) for row in files),
            "step_starts": step_start_count,
            "step_finishes": step_finish_count,
            "unclosed_steps": max(0, step_start_count - step_finish_count),
            "tool_calls_after_exact_callid_dedup": len(calls),
            "tool_calls_duplicate_alias_occurrences": sum(len(row["duplicate_occurrences"]) for row in calls),
            "text_events": len(texts),
            "objective_text_events": len(objective_texts),
            "continue_text_events": len(continue_texts),
            "explicit_compaction_markers": len(explicit_compaction_texts),
            "synthetic_compaction_continue_events": len(compaction_continue_texts),
            "tool_name_counts": dict(tool_counts),
            "tool_status_counts": dict(status_counts),
            "token_totals": dict(token_totals),
            "first_timestamp": first_event,
            "last_timestamp": last_event,
            "duration_ms": (last_event - first_event) if first_event is not None and last_event is not None else None,
            "evidence_status": (
                "empty" if not files or all(row["bytes"] == 0 for row in files)
                else "partial_unclosed_or_parse_error"
                if any(row["parse_errors"] or row["unclosed_steps"] for row in files)
                else "balanced_event_files"
            ),
        },
        "solver": solver,
        "model_text_evidence": [
            bounded_text_evidence(item)
            for item in (
                [text for text in texts if not text["preview"].lstrip().startswith("## Objective")
                 and not text["preview"].lstrip().startswith("Continue if")][:4]
                + texts[-4:]
            )
        ][:8],
        "repeated_exact_tool_signatures": repeated_rows[:8],
        "mechanism_counts": {
            "file_writes": len(writes),
            "solver_writes": len(solver_writes),
            "tests_execution_calls": len(tests),
            "verifier_result_calls": len(verifiers),
            "training_pass_results": sum(row["verifier"] == "training_pass" for row in verifiers),
            "training_fail_results": sum(row["verifier"] == "training_fail" for row in verifiers),
            "dsl_reference_calls": len(dsl_calls),
            "dsl_quickstart_reference_calls": sum(row["dsl_quickstart_reference"] for row in dsl_calls),
            "dsl_source_reference_calls": sum(row["dsl_source_reference"] for row in dsl_calls),
            "dsl_import_reference_calls": sum(row["dsl_import_reference"] for row in dsl_calls),
            "late_solver_writes_after_75pct": len(late_writes),
            "late_tests_after_75pct": len(late_tests),
        },
        "evidence_rows": {
            "writes": [bounded_tool_evidence(item) for item in writes],
            "solver_writes": [bounded_tool_evidence(item) for item in solver_writes],
            "tests": [bounded_tool_evidence(item) for item in tests],
            "verifier_results": [bounded_tool_evidence(item) for item in verifiers],
            "dsl_references": [bounded_tool_evidence(item) for item in dsl_calls],
            "late_solver_writes": [bounded_tool_evidence(item) for item in late_writes],
            "late_tests": [bounded_tool_evidence(item) for item in late_tests],
        },
    }


def main() -> None:
    if not ARCHIVE.is_dir():
        raise SystemExit(f"missing archive: {ARCHIVE}")
    rows = [audit_task(task_id) for task_id in TASK_IDS]
    aggregate = collections.Counter()
    for row in rows:
        aggregate["event_file_occurrences"] += row["event_file_occurrences"]
        aggregate["unique_event_file_contents"] += row["unique_event_file_contents"]
        aggregate["alias_occurrences"] += row["alias_occurrences"]
        for key, value in row["mechanism_counts"].items():
            aggregate[key] += value
        for key, value in row["event_coverage"]["tool_name_counts"].items():
            aggregate[f"tool:{key}"] += value
        aggregate["step_starts"] += row["event_coverage"]["step_starts"]
        aggregate["step_finishes"] += row["event_coverage"]["step_finishes"]
        aggregate["tool_calls_after_exact_callid_dedup"] += row["event_coverage"]["tool_calls_after_exact_callid_dedup"]
        aggregate["text_events"] += row["event_coverage"]["text_events"]
        aggregate["synthetic_compaction_continue_events"] += row["event_coverage"]["synthetic_compaction_continue_events"]
        aggregate["parse_errors"] += row["event_coverage"]["json_parse_errors"]
        aggregate["unclosed_steps"] += row["event_coverage"]["unclosed_steps"]
    result = {
        "schema": "opencode-generic-dsl-events-a-coverage-v1",
        "status": "bounded_local_event_and_solver_audit",
        "run_id": RUN_ID,
        "archive": str(ARCHIVE),
        "task_ids": list(TASK_IDS),
        "read_method": {
            "sequential": True,
            "chunk_size_bytes": CHUNK_SIZE,
            "deduplication": "byte-identical event-file aliases are linked; tool calls are deduplicated only by exact callID; distinct callIDs remain distinct",
        },
        "scope_limits": {
            "http_capture_audited": False,
            "http_capture_status": "not copied into this local archive; no full HTTP request/response audit",
            "query_labels_or_hidden_outputs_used": False,
            "task_labels_or_dashboard_used": False,
            "active_runs_mutated": False,
        },
        "aggregate": dict(aggregate),
        "rows": rows,
        "coverage_interpretation": {
            "missing_file": "No event-file occurrence exists under the requested scratch directory and stage is an evidence gap.",
            "empty_file": "The event file exists but has zero bytes; it is recorded as empty evidence, not as a completed stage.",
            "unclosed_steps": "A stage ended with more step_start than step_finish; model tail may be truncated even when every JSON line parses.",
            "training_verifier": "Verifier outputs are model-facing training-only observations from the local event result; they are not hidden-test score evidence.",
            "avoidable_cost": "Repeated-group cost is a lower bound from saved tool state.time durations only; it excludes model generation, prompt processing, and queue time.",
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(OUTPUT), "aggregate": dict(aggregate)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
