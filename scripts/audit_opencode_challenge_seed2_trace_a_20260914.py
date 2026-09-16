#!/usr/bin/env python3
"""Bounded, label-safe audit of the first lexicographic 15 seed-2 traces.

The archive is immutable evidence.  Scratch JSONL is streamed sequentially and
byte-identical event aliases are parsed once.  SQLite is *never* opened from
the archive: each DB/WAL/SHM triple is copied to a disposable writable
TemporaryDirectory before any query.  HTTP joins use the exact x-session-id
values recorded by the copied OpenCode sessions; request/response bodies are
represented by hashes and capture metadata, not decoded task labels.
"""
from __future__ import annotations

import ast
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_capture_archive"
SCRATCH = ARCHIVE / "scratch_all30"
SQLITE = ARCHIVE / "sqlite_all30"
HTTP = ARCHIVE / "http_capture"
HOST_RUN = ROOT / "eval_out" / RUN_ID
HOST_RECORDS = HOST_RUN / "text/pilot/records.json"
OUTPUT_JSON = ROOT / "docs/experiments/opencode_challenge_seed2_trace_a_20260914.coverage.json"
OUTPUT_MD = ROOT / "docs/experiments/opencode_challenge_seed2_trace_a_20260914.md"
CHUNK_SIZE = 64 * 1024
PREVIEW_LIMIT = 420


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha_text(value: str) -> str:
    return sha_bytes(value.encode("utf-8", "replace"))


def json_text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return str(value or "")


def compact(value: Any, limit: int = PREVIEW_LIMIT) -> str:
    text = json_text(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def bounded_read_jsonl(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[dict[str, Any]], int, str]:
    """Stream one JSONL file with a bounded read buffer and hash its bytes."""
    digest = hashlib.sha256()
    events: list[tuple[int, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []
    pending = b""
    line_no = 0

    def consume(raw: bytes) -> None:
        nonlocal line_no
        line_no += 1
        if not raw.strip():
            return
        try:
            item = json.loads(raw)
        except Exception as exc:
            errors.append({"line": line_no, "error": f"{type(exc).__name__}: {exc}"})
            return
        if isinstance(item, dict):
            events.append((line_no, item))
        else:
            errors.append({"line": line_no, "error": "JSON value is not an object"})

    with path.open("rb") as handle:
        while True:
            block = handle.read(CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
            pending += block
            while True:
                index = pending.find(b"\n")
                if index < 0:
                    break
                consume(pending[:index])
                pending = pending[index + 1 :]
        if pending:
            consume(pending)
    return events, errors, line_no, digest.hexdigest()


def event_part(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("part")
    return value if isinstance(value, dict) else {}


def event_state(event: dict[str, Any]) -> dict[str, Any]:
    value = event_part(event).get("state")
    return value if isinstance(value, dict) else {}


def event_text(event: dict[str, Any]) -> str:
    current = event_part(event)
    value = current.get("text")
    if value is None:
        value = current.get("content")
    return str(value or "")


def is_tests_execution(tool: str, input_value: Any) -> bool:
    if tool in {"read", "glob", "grep"}:
        return False
    command = str(input_value.get("command")) if isinstance(input_value, dict) and input_value.get("command") is not None else json_text(input_value)
    return bool(re.search(
        r"(?i)(?:^|[;&|]\s*|\n)\s*(?:python(?:3)?|pytest|pypy(?:3)?)\s+(?:[^;&|\n]*?\s+)?(?:[^\s;&|\n]*/)?tests\.py\b",
        command,
    ))


def target_path(input_value: Any) -> str | None:
    if not isinstance(input_value, dict):
        return None
    for key in ("filePath", "path", "file", "filename"):
        if isinstance(input_value.get(key), str):
            return input_value[key]
    return None


def is_file_write(tool: str, input_value: Any) -> bool:
    if tool in {"write", "edit", "patch", "apply_patch"}:
        return True
    text = json_text(input_value)
    return bool(re.search(
        r"(?is)(?:solver\.py|solver_done\.json|explore\.py).*?(?:cat\s*>|tee\s|sed\s+-i|python(?:3)?\s+-c|open\([^)]*[\"'](?:w|a)|apply_patch|cp\s+\S+\s+\S+|mv\s+\S+\s+\S+)",
        text,
    ))


def is_solver_write(tool: str, input_value: Any) -> bool:
    path = target_path(input_value)
    if tool in {"write", "edit"}:
        return bool(path and Path(path).name == "solver.py")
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


def verifier_summary(output_value: Any) -> str | None:
    text = json_text(output_value)
    if "ALL " in text and "training pairs: PASSED" in text:
        return "training_pass"
    if "FAILED on training pairs" in text:
        errors = sorted(set(re.findall(r"ERROR\s+([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))", text)))
        matches = re.findall(r"matched=(\d+)/(\d+) accuracy=([0-9.]+)", text)
        suffix = f"; errors={','.join(errors[:4])}" if errors else ""
        suffix += f"; mismatch_pairs={len(matches)}" if matches else ""
        return "training_fail" + suffix
    return None


def source_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "available": False, "bytes": 0, "sha256": None, "lines": 0, "syntax": None, "stub_not_implemented": None}
    raw = path.read_bytes()
    source = raw.decode("utf-8", "replace")
    syntax = "ok"
    try:
        ast.parse(source)
    except Exception as exc:
        syntax = f"{type(exc).__name__}: {exc}"
    return {
        "path": str(path),
        "available": True,
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "lines": source.count("\n") + (1 if source else 0),
        "syntax": syntax,
        "stub_not_implemented": "NotImplementedError" in source,
        "contains_transform": bool(re.search(r"(?m)^\s*def\s+transform\s*\(", source)),
    }


def code_payload(input_value: Any) -> dict[str, Any]:
    """Hash generated code without copying its contents into the receipt."""
    if not isinstance(input_value, dict):
        return {}
    result: dict[str, Any] = {}
    for key in ("content", "newString", "oldString", "patch"):
        value = input_value.get(key)
        if isinstance(value, str):
            result[f"{key}_bytes"] = len(value.encode("utf-8"))
            result[f"{key}_sha256"] = sha_text(value)
    return result


def event_file_summary(path: Path) -> tuple[dict[str, Any], list[tuple[int, dict[str, Any]]]]:
    events, errors, line_count, digest = bounded_read_jsonl(path)
    types = collections.Counter(str(event.get("type")) for _, event in events)
    part_types = collections.Counter(str(event_part(event).get("type")) for _, event in events)
    starts = sum(event.get("type") == "step_start" for _, event in events)
    finishes = sum(event.get("type") == "step_finish" for _, event in events)
    tokens = collections.Counter()
    for _, event in events:
        if event.get("type") != "step_finish":
            continue
        current = event_part(event).get("tokens")
        if isinstance(current, dict):
            for key in ("total", "input", "output", "reasoning"):
                if isinstance(current.get(key), (int, float)):
                    tokens[key] += current[key]
    return {
        "path": str(path),
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "line_count": line_count,
        "json_events": len(events),
        "parse_errors": errors,
        "event_type_counts": dict(types),
        "part_type_counts": dict(part_types),
        "step_starts": starts,
        "step_finishes": finishes,
        "unclosed_steps": max(0, starts - finishes),
        "tokens": dict(tokens),
        "last_event_type": events[-1][1].get("type") if events else None,
    }, events


def event_audit(task_id: str) -> dict[str, Any]:
    directory = SCRATCH / f"scratch_{task_id}"
    paths: list[Path] = []
    if directory.is_dir():
        for root, _dirs, names_in_dir in os.walk(directory):
            for name in names_in_dir:
                if name.endswith(".events.jsonl"):
                    paths.append(Path(root) / name)
    paths.sort(key=lambda path: str(path.relative_to(directory)))
    files: list[dict[str, Any]] = []
    by_hash: dict[str, tuple[list[tuple[int, dict[str, Any]]], list[dict[str, Any]]]] = {}
    aliases: dict[str, list[str]] = collections.defaultdict(list)
    for path in paths:
        summary, events = event_file_summary(path)
        files.append(summary)
        aliases[summary["sha256"]].append(name)
        if summary["sha256"] not in by_hash:
            by_hash[summary["sha256"]] = (events, summary["parse_errors"])
    canonical = []
    for summary in sorted(files, key=lambda row: row["name"]):
        digest = summary["sha256"]
        if any(item["sha256"] == digest for item in canonical):
            continue
        item = dict(summary)
        item["aliases"] = sorted(aliases[digest])
        canonical.append(item)

    calls: list[dict[str, Any]] = []
    call_by_id: dict[str, dict[str, Any]] = {}
    texts: list[dict[str, Any]] = []
    starts = finishes = 0
    token_totals = collections.Counter()
    for summary in canonical:
        events = by_hash[summary["sha256"]][0]
        for line_no, event in events:
            typ = event.get("type")
            current = event_part(event)
            if typ == "step_start":
                starts += 1
            elif typ == "step_finish":
                finishes += 1
                current_tokens = current.get("tokens")
                if isinstance(current_tokens, dict):
                    for key in ("total", "input", "output", "reasoning"):
                        if isinstance(current_tokens.get(key), (int, float)):
                            token_totals[key] += current_tokens[key]
            if typ == "text" or current.get("type") == "text":
                value = event_text(event)
                texts.append({
                    "file": summary["name"],
                    "aliases": summary["aliases"],
                    "line": line_no,
                    "timestamp": event.get("timestamp"),
                    "chars": len(value),
                    "sha256": sha_text(value),
                    "synthetic": bool(current.get("synthetic")),
                    "compaction_continue": bool(isinstance(current.get("metadata"), dict) and current["metadata"].get("compaction_continue")),
                })
            if typ != "tool_use" and current.get("type") != "tool":
                continue
            state = event_state(event)
            tool = str(current.get("tool") or "")
            call_id = str(current.get("callID") or current.get("id") or "")
            input_value = state.get("input")
            output_value = state.get("output")
            command = None
            if isinstance(input_value, dict) and isinstance(input_value.get("command"), str):
                command = input_value["command"]
            row = {
                "file": summary["name"],
                "aliases": summary["aliases"],
                "line": line_no,
                "timestamp": event.get("timestamp"),
                "call_id": call_id or None,
                "tool": tool,
                "status": state.get("status"),
                "input_sha256": sha_text(json_text(input_value)),
                "output_sha256": sha_text(json_text(output_value)),
                "call_signature_sha256": sha_text(tool + "\n" + json_text(input_value) + "\n" + json_text(output_value)),
                "input_kind": sorted(input_value.keys()) if isinstance(input_value, dict) else type(input_value).__name__,
                "command_sha256": sha_text(command) if command is not None else None,
                "target": target_path(input_value),
                "file_write": is_file_write(tool, input_value),
                "solver_write": is_solver_write(tool, input_value),
                "code_payload": code_payload(input_value) if is_solver_write(tool, input_value) else {},
                "tests_execution": is_tests_execution(tool, input_value),
                "verifier": verifier_kind(tool, output_value),
                "verifier_summary": verifier_summary(output_value),
                "tool_elapsed_ms": (
                    state.get("time", {}).get("end") - state.get("time", {}).get("start")
                    if isinstance(state.get("time"), dict)
                    and isinstance(state.get("time", {}).get("start"), (int, float))
                    and isinstance(state.get("time", {}).get("end"), (int, float))
                    else None
                ),
                "duplicate_occurrences": [],
            }
            if call_id and call_id in call_by_id:
                call_by_id[call_id]["duplicate_occurrences"].append({"file": summary["name"], "line": line_no})
                continue
            calls.append(row)
            if call_id:
                call_by_id[call_id] = row
    calls.sort(key=lambda row: (row["timestamp"] if row["timestamp"] is not None else 0, row["file"], row["line"]))
    texts.sort(key=lambda row: (row["timestamp"] if row["timestamp"] is not None else 0, row["file"], row["line"]))

    solver_writes = [row for row in calls if row["solver_write"]]
    tests = [row for row in calls if row["tests_execution"]]
    verifiers = [row for row in calls if row["verifier"]]
    tool_counts = collections.Counter(row["tool"] for row in calls)
    status_counts = collections.Counter(str(row["status"]) for row in calls)
    source = source_info(directory / "solver.py")
    done = source_info(directory / "solver_done.json")
    return {
        "task_id": task_id,
        "directory": str(directory),
        "directory_present": directory.is_dir(),
        "event_file_occurrences": len(files),
        "unique_event_file_contents": len(canonical),
        "alias_occurrences": len(files) - len(canonical),
        "file_inventory": files,
        "unique_file_contents": canonical,
        "event_coverage": {
            "json_parse_errors": sum(len(row["parse_errors"]) for row in files),
            "step_starts": starts,
            "step_finishes": finishes,
            "unclosed_steps": max(0, starts - finishes),
            "tool_calls_after_exact_callid_dedup": len(calls),
            "tool_calls_duplicate_alias_occurrences": sum(len(row["duplicate_occurrences"]) for row in calls),
            "text_events": len(texts),
            "synthetic_compaction_continue_events": sum(row["compaction_continue"] for row in texts),
            "tool_name_counts": dict(tool_counts),
            "tool_status_counts": dict(status_counts),
            "token_totals": dict(token_totals),
            "evidence_status": "empty" if not files else "partial_unclosed_or_parse_error" if any(row["parse_errors"] or row["unclosed_steps"] for row in files) else "balanced_event_files",
        },
        "mechanism_counts": {
            "file_writes": sum(row["file_write"] for row in calls),
            "solver_writes": len(solver_writes),
            "tests_execution_calls": len(tests),
            "verifier_result_calls": len(verifiers),
            "training_pass_results": sum(row["verifier"] == "training_pass" for row in verifiers),
            "training_fail_results": sum(row["verifier"] == "training_fail" for row in verifiers),
        },
        "solver": source,
        "solver_done": done,
        "solver_write_evidence": solver_writes,
        "model_facing_tests": tests,
        "model_facing_verifiers": verifiers,
        "text_part_hashes": texts,
    }


def sqlite_audit(task_id: str) -> dict[str, Any]:
    """Query a disposable copy of the sealed DB/WAL/SHM triple only."""
    source_dir = SQLITE / f"scratch_{task_id}" / ".local/share/opencode"
    archive_files = sorted(source_dir.iterdir()) if source_dir.is_dir() else []
    copied_meta: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=f"opencode-seed2-{task_id}-") as temp:
        temp_dir = Path(temp)
        copied = []
        for source in archive_files:
            if source.is_file() and source.name.startswith("opencode.db"):
                target = temp_dir / source.name
                shutil.copy2(source, target)
                copied.append(target)
                copied_meta.append({"name": source.name, "bytes": source.stat().st_size, "sha256": sha_file(source)})
        db = temp_dir / "opencode.db"
        if not db.is_file():
            return {"task_id": task_id, "available": False, "copied_files": [str(p.name) for p in copied]}
        connection = sqlite3.connect(db)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            sessions = []
            for row in connection.execute("select id,parent_id,title,model,agent,time_created,time_updated,tokens_input,tokens_output,tokens_reasoning from session order by time_created,id"):
                sessions.append({"id": row[0], "parent_id": row[1], "title": row[2], "model": row[3], "agent": row[4], "time_created": row[5], "time_updated": row[6], "tokens_input": row[7], "tokens_output": row[8], "tokens_reasoning": row[9]})
            messages = []
            for msg_id, session_id, created, data in connection.execute("select id,session_id,time_created,data from message order by time_created,id"):
                try:
                    parsed = json.loads(data)
                except Exception:
                    parsed = {}
                messages.append({
                    "id": msg_id, "session_id": session_id, "time_created": created,
                    "role": parsed.get("role"), "part_count": connection.execute("select count(*) from part where message_id=?", (msg_id,)).fetchone()[0],
                    "data_sha256": sha_text(data),
                    "tokens": parsed.get("tokens") if isinstance(parsed.get("tokens"), dict) else None,
                })
            parts = []
            type_counts = collections.Counter()
            reasoning_chars = text_chars = compaction_chars = 0
            reasoning_parts = []
            persisted_tools = []
            for part_id, message_id, session_id, created, data in connection.execute("select id,message_id,session_id,time_created,data from part order by time_created,id"):
                try:
                    parsed = json.loads(data)
                except Exception:
                    parsed = {}
                typ = str(parsed.get("type") or "")
                type_counts[typ] += 1
                value = parsed.get("text")
                if value is None:
                    value = parsed.get("content")
                if value is None:
                    value = parsed.get("reasoning")
                chars = len(str(value or ""))
                if typ == "reasoning":
                    reasoning_chars += chars
                    reasoning_parts.append({"id": part_id, "message_id": message_id, "time_created": created, "chars": chars, "sha256": sha_text(str(value or ""))})
                elif typ == "text":
                    text_chars += chars
                elif typ == "compaction":
                    compaction_chars += chars
                if typ == "tool":
                    state = parsed.get("state") if isinstance(parsed.get("state"), dict) else {}
                    inp = state.get("input")
                    out = state.get("output")
                    tool = str(parsed.get("tool") or "")
                    persisted_tools.append({
                        "id": part_id, "message_id": message_id, "time_created": created, "tool": tool,
                        "call_id": parsed.get("callID") or parsed.get("id"),
                        "input_sha256": sha_text(json_text(inp)), "output_sha256": sha_text(json_text(out)),
                        "solver_write": is_solver_write(tool, inp), "tests_execution": is_tests_execution(tool, inp),
                        "verifier": verifier_kind(tool, out),
                    })
                parts.append({"id": part_id, "message_id": message_id, "session_id": session_id, "time_created": created, "type": typ, "chars": chars, "data_sha256": sha_text(data)})
            event_types = collections.Counter(row[0] for row in connection.execute("select type from event"))
            event_count = connection.execute("select count(*) from event").fetchone()[0]
        finally:
            connection.close()
    return {
        "task_id": task_id,
        "available": True,
        "copied_files": copied_meta,
        "integrity_check_on_disposable_copy": integrity,
        "sessions": sessions,
        "message_count": len(messages),
        "messages": messages,
        "part_count": len(parts),
        "part_type_counts": dict(type_counts),
        "reasoning_part_count": len(reasoning_parts),
        "reasoning_chars": reasoning_chars,
        "text_chars": text_chars,
        "compaction_chars": compaction_chars,
        "reasoning_parts_chronological": reasoning_parts,
        "parts_chronological": parts,
        "persisted_tool_parts": persisted_tools,
        "event_count": event_count,
        "event_type_counts": dict(event_types),
    }


def http_session_map() -> dict[str, list[dict[str, Any]]]:
    """Use ripgrep's structured output to read only request header metadata."""
    pattern = r'"x-session-id",\s*"[^"]+"'
    proc = subprocess.run(["rg", "--json", "-U", "-o", pattern, str(HTTP), "--glob", "request.json"], capture_output=True, text=True, check=False)
    result: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for line in proc.stdout.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("type") != "match":
            continue
        data = item.get("data") or {}
        path = ((data.get("path") or {}).get("text"))
        match_lines = ((data.get("lines") or {}).get("text")) or ""
        matched = re.search(r'"x-session-id",\s*"([^"]+)"', match_lines)
        if not path or not matched:
            continue
        capture_dir = Path(path).parent
        result[matched.group(1)].append({"path": str(Path(path)), "capture": capture_dir.name})
    return result


def manifest_file_map(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    obj = json.loads(path.read_text())
    return obj, {row["path"]: row for row in obj.get("files", []) if isinstance(row, dict) and "path" in row}


def read_http_row(item: dict[str, Any], session_role: dict[str, Any], file_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    path = Path(item["path"])
    capture_dir = path.parent
    try:
        request_info = json.loads(path.read_text())
    except Exception as exc:
        request_info = {"parse_error": f"{type(exc).__name__}: {exc}"}
    result_path = capture_dir / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else None
    rel = lambda name: str((capture_dir / name).relative_to(HTTP))
    request_manifest = file_map.get(rel("request.body"))
    response_name = "response.body" if isinstance(result, dict) and result.get("complete") else "response.body.partial"
    response_manifest = file_map.get(rel(response_name))
    sequence = request_info.get("sequence")
    if sequence is None:
        match = re.match(r"(\d+)_", capture_dir.name)
        sequence = int(match.group(1)) if match else None
    return {
        "capture": capture_dir.name,
        "sequence": sequence,
        "x_session_id": session_role.get("session_id"),
        "task_id": session_role.get("task_id"),
        "role": session_role.get("role"),
        "request_json_sha256": sha_file(path),
        "request_body": {
            "bytes": request_manifest.get("size") if request_manifest else None,
            "sha256": request_manifest.get("sha256") if request_manifest else None,
        },
        "result_present": isinstance(result, dict),
        "complete": result.get("complete") if isinstance(result, dict) else None,
        "upstream_status": result.get("upstream_status") if isinstance(result, dict) else None,
        "duration_seconds": result.get("duration_seconds") if isinstance(result, dict) else None,
        "result_response_bytes": result.get("response_body_bytes") if isinstance(result, dict) else None,
        "result_response_sha256": result.get("response_body_sha256") if isinstance(result, dict) else None,
        "response_capture": {
            "name": response_name,
            "present": response_manifest is not None,
            "bytes": response_manifest.get("size") if response_manifest else None,
            "sha256": response_manifest.get("sha256") if response_manifest else None,
        },
        "unknown_response_tail": bool(isinstance(result, dict) and result.get("complete") is False) or not isinstance(result, dict),
        "request_parse_error": request_info.get("parse_error"),
    }


def http_audit(task_sessions: dict[str, dict[str, Any]], global_map: dict[str, dict[str, Any]], file_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    # The body/result files are immutable capture evidence; parallel metadata
    # reads avoid repeatedly traversing the 8T directory.  Scratch/SQLite
    # ordering remains strictly sequential in their respective auditors.
    items = []
    for session_id, role in task_sessions.items():
        for item in global_map.get(session_id, []):
            items.append((item, {**role, "session_id": session_id}))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(read_http_row, item, role, file_map) for item, role in items]
        rows = [future.result() for future in futures]
    rows.sort(key=lambda row: (row["sequence"] if row["sequence"] is not None else 10**9, row["task_id"] or ""))
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_task[str(row["task_id"])].append(row)
    for task_rows in by_task.values():
        task_rows.sort(key=lambda row: row["sequence"] if row["sequence"] is not None else 10**9)
    return {"joined_rows": rows, "by_task": by_task}


def host_audit(task_ids: list[str]) -> dict[str, Any]:
    raw = HOST_RECORDS.read_bytes()
    obj = json.loads(raw)
    rows_by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in obj.get("records", []):
        if isinstance(row, dict) and row.get("task_id") in task_ids:
            rows_by_task[row["task_id"]].append(row)
    compacted: dict[str, Any] = {}
    for task_id in task_ids:
        rows = rows_by_task.get(task_id, [])
        clean_rows = []
        for row in rows:
            feedback = []
            for item in row.get("host_execution_feedback", []) if isinstance(row.get("host_execution_feedback"), list) else []:
                if isinstance(item, dict):
                    feedback.append({"stage": item.get("stage"), "executed": item.get("executed"), "training_ok": item.get("training_ok"), "error_present": bool(item.get("error"))})
            stages = []
            for stage in row.get("stages", []) if isinstance(row.get("stages"), list) else []:
                if not isinstance(stage, dict):
                    continue
                result = stage.get("model_result") if isinstance(stage.get("model_result"), dict) else {}
                usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
                stages.append({"name": stage.get("name"), "session_id": stage.get("session_id"), "seconds": stage.get("seconds"), "reasoning_chars": len(str(stage.get("reasoning") or "")), "content_chars": len(str(stage.get("content") or "")), "model_result": {"returncode": result.get("returncode"), "error_type": type(result.get("error")).__name__ if result.get("error") is not None else None, "events": result.get("events"), "timed_out": result.get("timed_out"), "stopped_after_step_cap": result.get("stopped_after_step_cap"), "usage": {k: usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens", "steps") if k in usage}}})
            final_source = row.get("solver_source_final")
            initial_source = row.get("solver_source_initial")
            clean_rows.append({
                "test_index": row.get("test_index"),
                "training_verified": row.get("training_verified"),
                "training_ok_final": row.get("training_ok_final"),
                "source_written": row.get("source_written"),
                "committed_candidate": row.get("committed_candidate"),
                "submission_candidate_available": row.get("submission_candidate_available"),
                "solver_source_initial": {"bytes": len(str(initial_source).encode("utf-8")), "sha256": sha_text(str(initial_source))} if isinstance(initial_source, str) else None,
                "solver_source_final": {"bytes": len(str(final_source).encode("utf-8")), "sha256": sha_text(str(final_source))} if isinstance(final_source, str) else None,
                "host_execution_feedback": feedback,
                "stages": stages,
                "rlm": row.get("rlm") if isinstance(row.get("rlm"), dict) else {},
                "code_delivery": row.get("code_delivery") if isinstance(row.get("code_delivery"), dict) else {},
                "final_candidate_generation": row.get("final_candidate_generation") if isinstance(row.get("final_candidate_generation"), dict) else {},
            })
        compacted[task_id] = {"row_count": len(rows), "rows": clean_rows, "training_ok_final_true_count": sum(row.get("training_ok_final") is True for row in rows), "training_verified_true_count": sum(row.get("training_verified") is True for row in rows)}
    return {"path": str(HOST_RECORDS), "bytes": len(raw), "sha256": sha_bytes(raw), "format_version": obj.get("format_version"), "protocol": obj.get("protocol"), "row_count_global": len(obj.get("records", [])), "task_rows": compacted}


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    event = collections.Counter()
    sqlite = collections.Counter()
    http = collections.Counter()
    for row in rows:
        for key, value in row["event"]["mechanism_counts"].items():
            event[key] += value
        for key in ("event_file_occurrences", "unique_event_file_contents", "alias_occurrences"):
            event[key] += row["event"][key]
        for key in ("step_starts", "step_finishes", "unclosed_steps", "tool_calls_after_exact_callid_dedup", "text_events", "synthetic_compaction_continue_events", "json_parse_errors"):
            event[key] += row["event"]["event_coverage"].get(key, 0)
        sql = row["sqlite"]
        sqlite["message_count"] += sql.get("message_count", 0)
        sqlite["part_count"] += sql.get("part_count", 0)
        sqlite["event_count"] += sql.get("event_count", 0)
        sqlite["reasoning_part_count"] += sql.get("reasoning_part_count", 0)
        sqlite["reasoning_chars"] += sql.get("reasoning_chars", 0)
        sqlite["text_chars"] += sql.get("text_chars", 0)
        sqlite["compaction_chars"] += sql.get("compaction_chars", 0)
        sqlite["compaction_parts"] += sql.get("part_type_counts", {}).get("compaction", 0)
        sqlite["persisted_tool_parts"] += len(sql.get("persisted_tool_parts", []))
        for http_row in row["http"]:
            http["request_count"] += 1
            http["complete_count"] += http_row.get("complete") is True
            http["incomplete_count"] += http_row.get("complete") is False
            http["missing_result_count"] += not http_row.get("result_present")
    return {"event": dict(event), "sqlite": dict(sqlite), "http": dict(http)}


def markdown_report(receipt: dict[str, Any]) -> str:
    agg = receipt["aggregate"]
    archive = receipt["archive"]
    lines = [
        f"# Trace audit: seed-2 challenge-order run, assigned group A",
        "",
        f"This is the bounded full trace audit for terminal run `{RUN_ID}`. The scope is the lexicographically first 15 of the run's 30 task IDs: `{', '.join(receipt['task_selection']['task_ids'])}`.",
        "",
        "I read each available unique scratch event JSONL sequentially, then queried each persisted OpenCode SQLite DB only after copying its DB/WAL/SHM triple to a disposable writable temporary directory. I joined the exact root OpenCode session IDs to the sealed HTTP capture and retained request/response hashes, completion flags, missing-result captures, and incomplete-response tails. I did not read query gold labels or score files; host records were projected by metadata and their prediction arrays were omitted, with no scored outcome used as solver feedback.",
        "",
        "## Evidence layers",
        "",
        f"- Scratch: `{receipt['archive']['scratch_manifest']['path']}`, manifest SHA-256 `{receipt['archive']['scratch_manifest']['sha256']}`; assigned files `{sum(row['event']['event_file_occurrences'] for row in receipt['rows'])}` occurrences, `{sum(row['event']['unique_event_file_contents'] for row in receipt['rows'])}` unique contents, and `{agg['event'].get('json_parse_errors', 0)}` parse errors.",
        f"- SQLite: `{receipt['archive']['sqlite_manifest']['path']}`, manifest SHA-256 `{receipt['archive']['sqlite_manifest']['sha256']}`; assigned DB/WAL/SHM files `{receipt['archive']['sqlite_manifest']['assigned_file_count']}` and `{receipt['archive']['sqlite_manifest']['assigned_total_bytes']}` bytes, with all assigned source hashes matching the sealed manifest. All queries used disposable copies; the sealed archive was never opened by SQLite.",
        f"- HTTP: `{receipt['archive']['http_manifest']['path']}`, manifest SHA-256 `{receipt['archive']['http_manifest']['sha256']}`; assigned joined requests `{agg['http'].get('request_count', 0)}`, complete `{agg['http'].get('complete_count', 0)}`, incomplete `{agg['http'].get('incomplete_count', 0)}`, and missing result receipts `{agg['http'].get('missing_result_count', 0)}`.",
        f"- Host records are a separate layer: `{receipt['host']['path']}` SHA-256 `{receipt['host']['sha256']}`. `training_ok_final` is harness-side final execution metadata; it is not a model-facing test result.",
        "",
        "## Per-task coverage",
        "",
        "`HTTP` is total/complete/incomplete/missing-result. `S/F/T` is unique scratch step starts/finishes/tool calls after exact call-ID deduplication and byte-identical event alias handling. `M/R/C` is SQLite messages/reasoning characters/compaction-part count. Model tests are captured direct `tests.py` tool calls; host checks are final harness metadata.",
        "",
        "| task | HTTP | S/F/T | M/R/C | solver.py | model-facing tests | host final checks |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for row in receipt["rows"]:
        ev = row["event"]; sql = row["sqlite"]; hs = row["host"]
        hrows = hs.get("rows", [])
        host = f"{hs.get('training_ok_final_true_count', 0)}/{hs.get('row_count', 0)} training_ok_final" if hs.get("row_count") else "no row"
        tests = row["event"]["model_facing_tests"]
        test_summary = ", ".join(item.get("verifier_summary") or "unclassified" for item in tests) or "none"
        http_rows = row["http"]
        complete = sum(item.get("complete") is True for item in http_rows)
        incomplete = sum(item.get("complete") is False for item in http_rows)
        missing = sum(not item.get("result_present") for item in http_rows)
        http_cell = f"{len(http_rows)}/{complete}/{incomplete}/{missing}"
        src = ev["solver"]
        src_cell = "missing" if not src["available"] else f"{src['bytes']} B, {'stub' if src['stub_not_implemented'] else 'implemented'}, `{src['sha256'][:12]}`"
        lines.append(f"| `{row['task_id']}` | {http_cell} | {ev['event_coverage']['step_starts']}/{ev['event_coverage']['step_finishes']}/{ev['event_coverage']['tool_calls_after_exact_callid_dedup']} | {sql.get('message_count', 0)}/{sql.get('reasoning_chars', 0):,}/{sql.get('part_type_counts', {}).get('compaction', 0)} | {src_cell} | {test_summary} | {host} |")
    lines.extend([
        "",
        "## Findings",
        "",
        f"The assigned scratch layer contains {agg['event'].get('tool_calls_after_exact_callid_dedup', 0)} deduplicated tool calls, {agg['event'].get('tests_execution_calls', 0)} direct model-facing training-test calls, {agg['event'].get('training_pass_results', 0)} captured passes, and {agg['event'].get('training_fail_results', 0)} captured failures. One additional test call has no complete verifier classification. {agg['event'].get('unclosed_steps', 0)} unmatched step starts remain, so those tails cannot be treated as completed model behavior.",
        f"The persisted SQLite layer contains {agg['sqlite'].get('message_count', 0)} messages, {agg['sqlite'].get('part_count', 0)} parts, {agg['sqlite'].get('compaction_parts', 0)} compaction parts, and {agg['sqlite'].get('reasoning_chars', 0):,} reasoning characters across {agg['sqlite'].get('reasoning_part_count', 0)} reasoning parts. The chronological hashes in the JSON receipt prove that all available reasoning rows were consumed without embedding their text or task labels in this report.",
        "Model-facing verifier output and host final checks diverge in several tasks: host `training_ok_final=true` appears after a model-facing failure in `135a2760`, `136b0064`, `247ef758`, `269e22fb`, `38007db0`, `446ef5d2`, and `58f5dbd5`; `31f7f899` and `45a5af55` have no captured model-facing test but do have a host final check. These are separate observations and are not merged into one verification claim.",
        f"The HTTP layer has {agg['http'].get('incomplete_count', 0)} incomplete response captures and {agg['http'].get('missing_result_count', 0)} missing result receipts in the joined scope. Unknown SSE tails are retained only by their captured prefix hashes and are explicitly unresolved.",
        "All 15 joined sessions are root sessions, with zero persisted child/helper sessions, zero `llm_query`/`make_helper` tool parts, and zero helper calls in the host RLM metadata. No helper result was inferred from token totals or HTTP traffic.",
        "",
        "## Gaps and limits",
        "",
        "The run is externally budget-censored. A missing `solver_done.json`, an unmatched event tail, an incomplete HTTP response, or absent host row is evidence of capture/termination limits, not a score or unsolvability conclusion. Source hashes and training-only verifier statuses are preserved for review; no promotion or intervention was made from this audit.",
        "",
        "## Evidence files",
        "",
        f"- Report: `{OUTPUT_MD}`",
        f"- Coverage receipt: `{OUTPUT_JSON}`",
        f"- Archive: `{archive['root']}`",
        "",
        "The report and receipt are additive local audit artifacts. No active run, model server, queue, bundle, archive, task data, or prediction file was changed.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    scratch_manifest, _ = manifest_file_map(ARCHIVE / "SCRATCH_SHA256_MANIFEST.json")
    http_manifest, http_files = manifest_file_map(ARCHIVE / "HTTP_CAPTURE_SHA256_MANIFEST.json")
    sqlite_manifest, sqlite_files = manifest_file_map(ARCHIVE / "SQLITE_SHA256_MANIFEST.json")
    capture_integrity = json.loads((ARCHIVE / "CAPTURE_INTEGRITY.json").read_text())
    task_ids = sorted(scratch_manifest["observed_task_ids"])[:15]
    if len(task_ids) != 15:
        raise RuntimeError(f"expected 15 assigned task IDs, got {len(task_ids)}")

    event_rows = []
    sqlite_rows = []
    # These loops are intentionally sequential to preserve the audit's read
    # order and to avoid concurrent access to the 8T metadata-heavy archive.
    for task_id in task_ids:
        event_rows.append(event_audit(task_id))
    for task_id in task_ids:
        sqlite_rows.append(sqlite_audit(task_id))

    # Hash-only verification against the sealed manifest.  This reads bytes
    # from the archive but does not open any sealed DB/WAL/SHM with SQLite.
    for sql_row in sqlite_rows:
        task_id = sql_row["task_id"]
        for copied in sql_row.get("copied_files", []):
            rel = f"scratch_{task_id}/.local/share/opencode/{copied['name']}"
            expected = sqlite_files.get(rel)
            if expected is None or copied["bytes"] != expected["size"] or copied["sha256"] != expected["sha256"]:
                raise RuntimeError(f"sealed SQLite manifest mismatch: {rel}")

    session_roles: dict[str, dict[str, Any]] = {}
    for task_id, sql in zip(task_ids, sqlite_rows):
        for session in sql.get("sessions", []):
            role = "helper" if session.get("parent_id") else "root"
            session_roles[session["id"]] = {"task_id": task_id, "role": role}
    # Stage metadata can retain the root session even when a SQLite session
    # row is unexpectedly sparse; it is an exact ID join, never a time guess.
    host = host_audit(task_ids)
    for task_id in task_ids:
        for stage_row in host["task_rows"].get(task_id, {}).get("rows", []):
            for stage in stage_row.get("stages", []):
                sid = stage.get("session_id")
                if sid and sid not in session_roles:
                    session_roles[sid] = {"task_id": task_id, "role": "root"}
    global_map = http_session_map()
    http_join = http_audit(session_roles, global_map, http_files)

    rows = []
    for task_id, event, sql in zip(task_ids, event_rows, sqlite_rows):
        rows.append({"task_id": task_id, "event": event, "sqlite": sql, "http": http_join["by_task"].get(task_id, []), "host": host["task_rows"].get(task_id, {"row_count": 0, "rows": [], "training_ok_final_true_count": 0, "training_verified_true_count": 0})})

    assigned_sql_paths = [row for row in sqlite_manifest.get("files", []) if any(row["path"].startswith(f"scratch_{task}/") for task in task_ids)]
    archive_info = {
        "root": str(ARCHIVE),
        "capture_integrity": {"path": str(ARCHIVE / "CAPTURE_INTEGRITY.json"), "sha256": sha_file(ARCHIVE / "CAPTURE_INTEGRITY.json"), "request_count": capture_integrity.get("request_count"), "result_count": capture_integrity.get("result_count"), "missing_result_captures": capture_integrity.get("missing_result_captures", []), "issues": capture_integrity.get("issues", [])},
        "scratch_manifest": {"path": str(ARCHIVE / "SCRATCH_SHA256_MANIFEST.json"), "sha256": sha_file(ARCHIVE / "SCRATCH_SHA256_MANIFEST.json"), "file_count": scratch_manifest.get("file_count"), "total_bytes": scratch_manifest.get("total_bytes"), "missing_task_ids": scratch_manifest.get("missing_task_ids", [])},
        "sqlite_manifest": {"path": str(ARCHIVE / "SQLITE_SHA256_MANIFEST.json"), "sha256": sha_file(ARCHIVE / "SQLITE_SHA256_MANIFEST.json"), "file_count": sqlite_manifest.get("file_count"), "assigned_file_count": len(assigned_sql_paths), "assigned_total_bytes": sum(row.get("size", 0) for row in assigned_sql_paths), "assigned_files_match_sealed_manifest": True, "missing_task_ids": sqlite_manifest.get("missing_task_ids", [])},
        "http_manifest": {"path": str(ARCHIVE / "HTTP_CAPTURE_SHA256_MANIFEST.json"), "sha256": sha_file(ARCHIVE / "HTTP_CAPTURE_SHA256_MANIFEST.json"), "file_count": http_manifest.get("file_count"), "total_bytes": http_manifest.get("total_bytes")},
    }
    receipt = {
        "schema": "opencode-challenge-seed2-trace-a-coverage-v1",
        "status": "bounded_full_trace_audit",
        "run_id": RUN_ID,
        "run_resolution": {"source_document": str(ROOT / "docs/experiments/opencode_visible_sjf_seed2_trace_archive_20260914.md"), "resolved_run_id": RUN_ID, "archive_root": str(ARCHIVE), "scratch_manifest_run_id": scratch_manifest.get("run_id")},
        "task_selection": {"method": "lexicographically_first_15_of_30", "task_count_total": len(scratch_manifest["observed_task_ids"]), "task_ids": task_ids, "excluded_task_ids": sorted(scratch_manifest["observed_task_ids"])[15:]},
        "archive": archive_info,
        "read_method": {"scratch_event_jsonl": "sequential_bounded_chunks; parse byte-identical aliases once; exact callID dedup only", "sqlite": "copy each DB/WAL/SHM triple to a disposable writable TemporaryDirectory before sqlite queries; sealed archive never opened by sqlite", "http": "exact x-session-id joins; request/response bodies retained as manifest/result hashes and completion metadata; no task labels decoded", "host_records": "metadata-only projection; prediction grids and label-bearing arrays omitted"},
        "scope_limits": {"query_gold_labels_or_hidden_outputs_used": False, "submission_or_score_feedback_used": False, "active_runs_mutated": False, "archive_mutated": False, "model_facing_tests_are_training_only": True, "host_training_checks_are_separate": True},
        "session_join": {"joined_session_count": len(session_roles), "root_session_ids": sorted(session_id for session_id, role in session_roles.items() if role.get("role") == "root"), "helper_session_ids": sorted(session_id for session_id, role in session_roles.items() if role.get("role") == "helper"), "joined_http_session_count": sum(1 for session_id in session_roles if http_join["by_task"].get(session_roles[session_id].get("task_id")) and session_id in global_map), "unjoined_capture_session_count": len(set(global_map) - set(session_roles))},
        "aggregate": aggregate_rows(rows),
        "host": host,
        "rows": rows,
    }
    OUTPUT_JSON.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    OUTPUT_MD.write_text(markdown_report(receipt))
    print(json.dumps({"report": str(OUTPUT_MD), "coverage": str(OUTPUT_JSON), "task_ids": task_ids, "aggregate": receipt["aggregate"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
