#!/usr/bin/env python3
"""Build a bounded, label-safe trace audit for the seed-2 challenge tail.

The terminal capture archive is evidence.  In particular, the sealed SQLite
DB/WAL/SHM files are never opened directly: each per-task triple is copied to
a disposable writable directory and only that copy is queried.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path("/home/jcole75/arc2026")
RUN = "opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1"
ARCH = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN}_capture_archive"
PREP = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN}_prepared/bundle/PLAN.json"
HTTP = ARCH / "http_capture"
SCRATCH = ARCH / "scratch_all30"
SQLITE = ARCH / "sqlite_all30"
OUT = ROOT / "docs/experiments"

ASSIGNED = [
    "71e489b6", "7666fa5d", "78332cb0", "7b0280bc", "7b5033c1",
    "80a900e0", "89565ca0", "8b7bacbf", "a395ee82", "c4d067a0",
    "c7f57c3e", "cbebaa4b", "d35bdbdc", "da515329", "f931b4a8",
]
CHUNK_BYTES = 65536


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jload(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def hash_text(value: Any) -> str:
    return sha_bytes(str(value).encode("utf-8", "replace"))


def compact_ranges(values: list[int]) -> list[list[int]]:
    nums = sorted(set(x for x in values if x is not None))
    result: list[list[int]] = []
    for value in nums:
        if result and value == result[-1][-1] + 1:
            result[-1][-1] = value
        else:
            result.append([value])
    return result


def first_lines(value: Any, count: int = 4, limit: int = 1200) -> str:
    text = str(value or "")
    return " ".join(text.strip().splitlines()[:count])[:limit]


def part_test(tool: str, inp: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    command = str(inp.get("command", ""))
    if tool != "bash" or not re.search(r"(?:python3|python)\s+[^\n]*tests\.py", command):
        return None
    output = state.get("output") or state.get("error") or ""
    lower = str(output).lower()
    return {
        "command_sha256": hash_text(command),
        "command_bytes": len(command.encode()),
        "status": state.get("status"),
        "output_sha256": hash_text(output),
        "output_bytes": len(str(output).encode()),
        "output_first_lines": first_lines(output),
        "training_pass_marker": "training verification passed" in lower,
        "training_failure_marker": "failed on training pairs" in lower,
        "error_marker": "error" in lower,
    }


def code_write(tool: str, inp: dict[str, Any], state: dict[str, Any], timestamp: Any = None) -> dict[str, Any] | None:
    if tool not in {"write", "edit"}:
        return None
    path = str(inp.get("filePath", ""))
    content = inp.get("content")
    new_string = inp.get("newString")
    old_string = inp.get("oldString")
    value = content if content is not None else new_string
    row: dict[str, Any] = {
        "tool": tool,
        "path": path,
        "status": state.get("status"),
        "timestamp": timestamp,
        "content_bytes": len(str(value).encode()) if value is not None else None,
        "content_sha256": hash_text(value) if value is not None else None,
        "old_string_sha256": hash_text(old_string) if old_string is not None else None,
        "new_string_sha256": hash_text(new_string) if new_string is not None else None,
    }
    if isinstance(value, str):
        row["function_names"] = re.findall(r"^\s*def\s+([A-Za-z_]\w*)", value, re.M)
    return row


def tool_row(part: dict[str, Any], timestamp: Any = None) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    tool = str(part.get("tool") or "?")
    state = part.get("state") or {}
    inp = state.get("input") or {}
    if not isinstance(inp, dict):
        inp = {}
    output = state.get("output") or state.get("error") or ""
    signature = sha_bytes(canonical([tool, inp, output]).encode())
    summary = {
        "tool": tool,
        "status": state.get("status"),
        "signature_sha256": signature,
        "input_keys": sorted(inp),
        "output_sha256": hash_text(output),
        "output_bytes": len(str(output).encode()),
        "timestamp": timestamp,
    }
    test = part_test(tool, inp, state)
    write = code_write(tool, inp, state, timestamp)
    return summary, test, write


def event_summary(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    bad = 0
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
        except Exception:
            bad += 1
    types = collections.Counter(str(row.get("type")) for row in rows)
    tools = collections.Counter()
    finish = collections.Counter()
    signatures = collections.Counter()
    signature_detail: dict[str, dict[str, Any]] = {}
    writes: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    session_ids = sorted({str(row.get("sessionID")) for row in rows if row.get("sessionID")})
    timestamps = [row.get("timestamp") for row in rows if isinstance(row.get("timestamp"), (int, float))]
    tool_errors = 0
    token_totals = collections.Counter()
    for row in rows:
        part = row.get("part") or {}
        if row.get("type") == "tool_use" or part.get("type") == "tool":
            summary, test, write = tool_row(part, row.get("timestamp"))
            tools[summary["tool"]] += 1
            signatures[summary["signature_sha256"]] += 1
            signature_detail[summary["signature_sha256"]] = summary
            if summary.get("status") == "error":
                tool_errors += 1
            if test is not None:
                tests.append(test)
            if write is not None:
                writes.append(write)
        if row.get("type") == "step_finish" or part.get("type") == "step-finish":
            finish[str(part.get("reason"))] += 1
            tokens = part.get("tokens") or {}
            for key in ("total", "input", "output", "reasoning"):
                token_totals[key] += int(tokens.get(key) or 0)
    repeats = [
        {**signature_detail[key], "count": count}
        for key, count in sorted(signatures.items(), key=lambda item: (-item[1], item[0]))
        if count > 1
    ][:12]
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "lines": len(rows),
        "malformed_lines": bad,
        "event_counts": dict(sorted(types.items())),
        "step_starts": types.get("step_start", 0),
        "step_finishes": types.get("step_finish", 0),
        "unclosed_step_starts": max(0, types.get("step_start", 0) - types.get("step_finish", 0)),
        "tool_counts": dict(sorted(tools.items())),
        "tool_errors": tool_errors,
        "finish_reason_counts": dict(sorted(finish.items())),
        "session_ids": session_ids,
        "timestamps": {"first": min(timestamps) if timestamps else None, "last": max(timestamps) if timestamps else None},
        "tokens": dict(token_totals),
        "writes_or_edits": writes,
        "tests_py": tests,
        "max_exact_tool_signature_repeats": max(signatures.values()) if signatures else 0,
        "dominant_repeats": repeats,
    }


def reasoning_digest(text: str) -> dict[str, Any]:
    raw = text.encode("utf-8", "replace")
    chunks = [sha_bytes(raw[i : i + CHUNK_BYTES]) for i in range(0, len(raw), CHUNK_BYTES)] or [sha_bytes(b"")]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return {
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "chunk_bytes": CHUNK_BYTES,
        "chunk_sha256": chunks,
        "first_lines": lines[:3],
        "last_lines": lines[-3:] if len(lines) > 3 else lines,
    }


def parse_tool_part(data: dict[str, Any], timestamp: Any = None) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    if data.get("type") != "tool":
        return None, None, None
    return tool_row(data, timestamp)


def sqlite_task(task_id: str) -> dict[str, Any]:
    """Query one copied DB/WAL/SHM triple, never the sealed source."""
    source_dir = SQLITE / f"scratch_{task_id}" / ".local/share/opencode"
    source_files = sorted(source_dir.glob("opencode.db*"))
    expected = {"opencode.db", "opencode.db-shm", "opencode.db-wal"}
    names = {path.name for path in source_files}
    if names != expected:
        raise RuntimeError(f"{task_id}: SQLite triple mismatch: {sorted(names)}")
    source_hashes = [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha(path)} for path in source_files]
    with tempfile.TemporaryDirectory(prefix=f"opencode-seed2-{task_id}-") as temp:
        copied = Path(temp)
        for source in source_files:
            target = copied / source.name
            shutil.copy2(source, target)
            target.chmod(0o600)
        db = copied / "opencode.db"
        con = sqlite3.connect(db)
        try:
            integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
            con.execute("PRAGMA query_only=ON")
            sessions = []
            session_ids = set()
            for row in con.execute("SELECT id,parent_id,title,agent,model,time_created,time_updated,tokens_input,tokens_output,tokens_reasoning FROM session ORDER BY time_created,id"):
                session_id, parent_id, title, agent, model, created, updated, tin, tout, treason = row
                session_ids.add(session_id)
                model_info = json.loads(model) if isinstance(model, str) else model
                sessions.append({
                    "id": session_id, "parent_id": parent_id, "title_sha256": hash_text(title),
                    "agent": agent, "model": model_info, "time_created": created, "time_updated": updated,
                    "tokens_input": tin, "tokens_output": tout, "tokens_reasoning": treason,
                    "role": "helper" if parent_id else "root",
                })
            message_counts = collections.Counter()
            message_tokens = collections.Counter()
            message_finish = collections.Counter()
            message_rows = 0
            for mid, sid, created, updated, data_raw in con.execute("SELECT id,session_id,time_created,time_updated,data FROM message ORDER BY time_created,id"):
                data = json.loads(data_raw)
                message_rows += 1
                message_counts[str(data.get("role"))] += 1
                tokens = data.get("tokens") or {}
                for key in ("total", "input", "output", "reasoning"):
                    message_tokens[key] += int(tokens.get(key) or 0)
                if data.get("finish"):
                    message_finish[str(data.get("finish"))] += 1
            part_counts = collections.Counter()
            tools = collections.Counter()
            tool_errors = 0
            tests: list[dict[str, Any]] = []
            writes: list[dict[str, Any]] = []
            reasoning_parts: list[dict[str, Any]] = []
            text_parts = 0
            part_rows = 0
            first_part_time = None
            last_part_time = None
            for pid, mid, sid, created, updated, data_raw in con.execute("SELECT id,message_id,session_id,time_created,time_updated,data FROM part ORDER BY time_created,id"):
                data = json.loads(data_raw)
                part_rows += 1
                kind = str(data.get("type"))
                part_counts[kind] += 1
                first_part_time = created if first_part_time is None else first_part_time
                last_part_time = created
                if kind == "reasoning":
                    reasoning_parts.append({
                        "part_id": pid, "message_id": mid, "session_id": sid, "time_created": created,
                        "digest": reasoning_digest(str(data.get("text") or "")),
                    })
                elif kind == "text":
                    text_parts += 1
                tool, test, write = parse_tool_part(data, created)
                if tool is not None:
                    tools[tool["tool"]] += 1
                    if tool.get("status") == "error":
                        tool_errors += 1
                    if test is not None:
                        tests.append(test)
                    if write is not None:
                        writes.append(write)
            event_counts = collections.Counter()
            for _eid, aggregate, seq, kind, data_raw in con.execute("SELECT id,aggregate_id,seq,type,data FROM event ORDER BY aggregate_id,seq,id"):
                event_counts[str(kind)] += 1
            final_size = None
        finally:
            con.close()
        # The source hash list was collected before opening the copy.  Hashing
        # the copy after SQLite has closed it is diagnostic only and cannot
        # affect the sealed source.
        copied_hashes = [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha(path)} for path in sorted(copied.glob("opencode.db*"))]
        return {
            "integrity_check": integrity,
            "source_files": source_hashes,
            "copied_files_after_query": copied_hashes,
            "sessions": sessions,
            "session_ids": sorted(session_ids),
            "message_rows": message_rows,
            "message_role_counts": dict(sorted(message_counts.items())),
            "message_tokens": dict(message_tokens),
            "message_finish_counts": dict(sorted(message_finish.items())),
            "part_rows": part_rows,
            "part_type_counts": dict(sorted(part_counts.items())),
            "text_parts": text_parts,
            "reasoning_parts": reasoning_parts,
            "tool_counts": dict(sorted(tools.items())),
            "tool_errors": tool_errors,
            "tests_py": tests,
            "writes_or_edits": writes,
            "event_table_counts": dict(sorted(event_counts.items())),
            "part_time": {"first": first_part_time, "last": last_part_time},
            "query_copy_policy": "copied db/wal/shm triple in disposable writable temp dir; sealed source never sqlite-opened",
        }


def http_row(path: Path, session_roles: dict[str, str], session_tasks: dict[str, set[str]]) -> dict[str, Any]:
    request = jload(path / "request.json", {}) or {}
    result = jload(path / "result.json", None)
    request_body_path = path / "request.body"
    forwarded_path = path / "forwarded_request.body"
    body = jload(request_body_path, {}) or {}
    forwarded = jload(forwarded_path, None) or body
    headers = {str(k).lower(): str(v) for k, v in request.get("headers", [])}
    sid = headers.get("x-session-id") or headers.get("x-session-affinity")
    task_ids = sorted(session_tasks.get(sid, set())) if sid else []
    role = session_roles.get(sid, "unmatched") if sid else "unmatched"
    complete = bool(result and result.get("complete"))
    response = path / ("response.body" if complete else "response.body.partial")
    if not response.exists():
        response = path / "response.body"
    response_exists = response.exists()
    response_sha = sha(response) if response_exists else None
    response_bytes = response.stat().st_size if response_exists else None
    finish = collections.Counter()
    response_tools = collections.Counter()
    usage: dict[str, Any] = {}
    if response_exists:
        with response.open("rb") as fh:
            for line in fh:
                text = line.decode("utf-8", "replace")
                if not text.startswith("data: "):
                    continue
                try:
                    item = json.loads(text[6:])
                except Exception:
                    continue
                for choice in item.get("choices", []) or []:
                    if choice.get("finish_reason"):
                        finish[str(choice["finish_reason"])] += 1
                    for call in (choice.get("delta") or {}).get("tool_calls", []) or []:
                        name = (call.get("function") or {}).get("name")
                        if name:
                            response_tools[str(name)] += 1
                if item.get("usage"):
                    usage = item["usage"]

    def message_digests(value: Any) -> tuple[list[int], list[str], list[str], list[str]]:
        chars: list[int] = []
        hashes: list[str] = []
        roles: list[str] = []
        user_hashes: list[str] = []
        for message in value.get("messages", []) if isinstance(value, dict) else []:
            roles.append(str(message.get("role")))
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                user_hashes.append(sha_bytes(message["content"].encode()))
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                text = message["content"]
                chars.append(len(text))
                hashes.append(sha_bytes(text.encode()))
        return chars, hashes, roles, user_hashes

    original_chars, original_system, roles, user_hashes = message_digests(body)
    forwarded_chars, forwarded_system, _, _ = message_digests(forwarded)
    result_present = result is not None
    return {
        "sequence": request.get("sequence") or (result or {}).get("sequence"),
        "capture": path.name,
        "session_id": sid,
        "session_role": role,
        "task_ids": task_ids,
        "request_sha256": request.get("body_sha256"),
        "forwarded_sha256": request.get("forwarded_body_sha256"),
        "request_bytes": request.get("body_bytes"),
        "started_unix": request.get("started_unix"),
        "duration_seconds": (result or {}).get("duration_seconds"),
        "result_present": result_present,
        "complete": (result or {}).get("complete") if result else False,
        "response_bytes": response_bytes,
        "response_sha256": response_sha,
        "prompt_filter": request.get("prompt_filter"),
        "system_chars": original_chars,
        "system_sha256": original_system,
        "forwarded_system_chars": forwarded_chars,
        "forwarded_system_sha256": forwarded_system,
        "user_content_sha256": user_hashes,
        "roles": roles,
        "usage": usage,
        "finish_reasons": dict(finish),
        "response_tool_names": dict(response_tools),
    }


def source_inventory(paths: list[Path]) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    for path in paths:
        if path.is_file():
            inventory[str(path)] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    return inventory


def host_training_checks(records_path: Path, assigned: set[str]) -> dict[str, Any]:
    """Retain only host training booleans and code hashes; skip predictions/labels/feedback."""
    if not records_path.is_file():
        return {"available": False}
    digest = {"path": str(records_path), "bytes": records_path.stat().st_size, "sha256": sha(records_path)}
    data = json.loads(records_path.read_text())
    rows: list[dict[str, Any]] = []
    for rec in data.get("records", []):
        task_id = rec.get("task_id")
        if task_id not in assigned:
            continue
        source = rec.get("solver_source_final")
        rows.append({
            "task_id": task_id,
            "test_index": rec.get("test_index"),
            "training_ok_final": rec.get("training_ok_final"),
            "training_verified": rec.get("training_verified"),
            "seconds": rec.get("seconds"),
            "stages_count": len(rec.get("stages") or []),
            "solver_source_final": {"bytes": len(source.encode()) if isinstance(source, str) else None, "sha256": hash_text(source) if isinstance(source, str) else None},
            "host_execution_feedback_present": bool(rec.get("host_execution_feedback")),
        })
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row)
    return {
        "available": True,
        "source": digest,
        "metadata": {"record_count": len(data.get("records", [])), "protocol": data.get("protocol"), "format_version": data.get("format_version")},
        "assigned_record_count": len(rows),
        "records": rows,
        "by_task": {task: values for task, values in sorted(by_task.items())},
        "scope": "only host final training booleans and generated-code hashes retained; predictions, query scores, labels and verifier feedback bodies were not inspected",
    }


def helper_call_summary(path: Path) -> list[dict[str, Any]]:
    """Read helper lifecycle rows, retaining prompt/reasoning hashes only."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            item = json.loads(line)
        except Exception:
            continue
        prompt = str(item.get("prompt") or "")
        content = str(item.get("content") or "")
        reasoning = str(item.get("reasoning") or "")
        rows.append({
            "name": item.get("name"),
            "depth": item.get("depth"),
            "event": item.get("event"),
            "started_unix": item.get("started_unix"),
            "seconds": item.get("seconds"),
            "prompt_sha256": hash_text(prompt),
            "prompt_bytes": len(prompt.encode()),
            "content_sha256": hash_text(content),
            "content_bytes": len(content.encode()),
            "reasoning_sha256": hash_text(reasoning),
            "reasoning_bytes": len(reasoning.encode()),
            "error": item.get("error"),
            "finish_reason": item.get("finish_reason"),
            "usage": item.get("usage"),
            "usage_incomplete": item.get("usage_incomplete"),
        })
    return rows


def main() -> None:
    plan = jload(PREP, {})
    all_ids = list(plan.get("task_ids", []))
    computed = sorted(all_ids)[-15:]
    if computed != ASSIGNED or len(all_ids) != 30 or len(set(all_ids)) != 30:
        raise RuntimeError({"plan_ids": all_ids, "computed_last15": computed, "assigned": ASSIGNED})
    assigned = set(ASSIGNED)

    source_paths = [
        PREP,
        ROOT / "docs/experiments/opencode_visible_sjf_seed2_trace_archive_20260914.md",
        ARCH / "CAPTURE_INTEGRITY.json",
        ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json",
        ARCH / "SCRATCH_SHA256_MANIFEST.json",
        ARCH / "SQLITE_SHA256_MANIFEST.json",
        ROOT / "eval_out" / RUN / "BUDGET_RESULT.json",
    ]
    source = source_inventory(source_paths)

    # Read every assigned scratch file for the immutable file/hash inventory.
    task_file_inventory: dict[str, list[dict[str, Any]]] = {}
    event_occurrences: list[dict[str, Any]] = []
    unique_events: dict[str, dict[str, Any]] = {}
    task_sessions: dict[str, set[str]] = collections.defaultdict(set)
    journal_summary: dict[str, Any] = {}
    helper_calls_by_task: dict[str, list[dict[str, Any]]] = {}
    helper_prompt_tasks: dict[str, set[str]] = collections.defaultdict(set)
    for task_id in ASSIGNED:
        task_dir = SCRATCH / f"scratch_{task_id}"
        files: list[dict[str, Any]] = []
        if task_dir.is_dir():
            for path in sorted(x for x in task_dir.rglob("*") if x.is_file()):
                rel = str(path.relative_to(task_dir))
                files.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha(path)})
                if path.name.endswith(".events.jsonl"):
                    digest = sha(path)
                    if digest not in unique_events:
                        unique_events[digest] = {"task_id": task_id, "relative_path": rel, "summary": event_summary(path)}
                    for session_id in unique_events[digest]["summary"]["session_ids"]:
                        task_sessions[session_id].add(task_id)
                    event_occurrences.append({"task_id": task_id, "relative_path": rel, "bytes": path.stat().st_size, "sha256": digest, "alias_of": unique_events[digest]["relative_path"] if unique_events[digest]["task_id"] != task_id or unique_events[digest]["relative_path"] != rel else None})
                if rel == "training_repl_journal.jsonl":
                    raw = path.read_bytes()
                    lines = raw.decode("utf-8", "replace").splitlines()
                    journal_summary[task_id] = {"path": rel, "bytes": len(raw), "sha256": sha_bytes(raw), "lines": len(lines), "json_lines": sum(1 for line in lines if line.strip() and _json_ok(line)), "errors": sum(1 for line in lines if '"error"' in line and 'null' not in line)}
                if rel == "rlm_calls.jsonl":
                    helper_calls_by_task[task_id] = helper_call_summary(path)
                    for call in helper_calls_by_task[task_id]:
                        if call.get("event") == "started":
                            helper_prompt_tasks[call["prompt_sha256"]].add(task_id)
        task_file_inventory[task_id] = files

    # Query all persisted SQLite rows in task order.  Each query opens only a
    # copied writable triple, and its row order is recorded in the receipt.
    sqlite_rows: dict[str, dict[str, Any]] = {}
    for task_id in ASSIGNED:
        sqlite_rows[task_id] = sqlite_task(task_id)
        for session in sqlite_rows[task_id]["sessions"]:
            task_sessions[session["id"]].add(task_id)
        for sid in sqlite_rows[task_id]["session_ids"]:
            task_sessions[sid].add(task_id)

    session_roles = {}
    for task_data in sqlite_rows.values():
        for session in task_data["sessions"]:
            session_roles[session["id"]] = session["role"]

    # Read the full HTTP archive sequentially and retain only rows joined to
    # the assigned SQLite/scratch sessions (plus explicit unmatched counts).
    http_rows: list[dict[str, Any]] = []
    for path in sorted(x for x in HTTP.iterdir() if x.is_dir()):
        http_rows.append(http_row(path, session_roles, task_sessions))
    http_rows.sort(key=lambda row: (row["sequence"] is None, row["sequence"] or 0, row["capture"]))
    # Helper requests are separate model-facing turns and may not have a
    # persisted OpenCode child session. Join them by the exact user-prompt
    # hash recorded in the task's rlm_calls.jsonl lifecycle trace.
    for row in http_rows:
        if row.get("task_ids"):
            continue
        helper_tasks = set()
        for prompt_hash in row.get("user_content_sha256", []):
            helper_tasks.update(helper_prompt_tasks.get(prompt_hash, set()))
        if len(helper_tasks) == 1:
            task_id = next(iter(helper_tasks))
            row["task_ids"] = [task_id]
            row["session_role"] = "helper"
            row["helper_prompt_join"] = True
    joined: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    unmatched: list[int] = []
    multi: list[int] = []
    for row in http_rows:
        task_ids = row.get("task_ids") or []
        if len(task_ids) == 1:
            joined[task_ids[0]].append(row)
        elif len(task_ids) > 1:
            multi.append(row.get("sequence"))
        else:
            unmatched.append(row.get("sequence"))

    # Parse each unique event body only once, then aggregate aliases by task.
    unique_summaries = [item["summary"] for item in unique_events.values()]
    task_event_summaries: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for occurrence in event_occurrences:
        summary = unique_events[occurrence["sha256"]]["summary"]
        if summary not in task_event_summaries[occurrence["task_id"]]:
            task_event_summaries[occurrence["task_id"]].append(summary)

    host_path = ROOT / "eval_out" / RUN / "text/pilot/records.json"
    host = host_training_checks(host_path, assigned)
    integrity = jload(ARCH / "CAPTURE_INTEGRITY.json", {}) or {}
    budget = jload(ROOT / "eval_out" / RUN / "BUDGET_RESULT.json", {}) or {}

    scratch_manifest = jload(ARCH / "SCRATCH_SHA256_MANIFEST.json", {}) or {}
    scratch_expected = {row["path"]: (row["size"], row["sha256"]) for row in scratch_manifest.get("files", [])}
    scratch_selected = {f"scratch_{task_id}/{row['path']}": (row["bytes"], row["sha256"]) for task_id, rows in task_file_inventory.items() for row in rows}
    sqlite_manifest = jload(ARCH / "SQLITE_SHA256_MANIFEST.json", {}) or {}
    sqlite_expected = {row["path"]: (row["size"], row["sha256"]) for row in sqlite_manifest.get("files", [])}
    sqlite_selected = {f"scratch_{task_id}/.local/share/opencode/{row['name']}": (row["bytes"], row["sha256"]) for task_id, value in sqlite_rows.items() for row in value["source_files"]}
    archive_reconciliation = {
        "scratch_selected_files": len(scratch_selected),
        "scratch_manifest_matches": all(path in scratch_expected and scratch_expected[path] == value for path, value in scratch_selected.items()),
        "sqlite_selected_files": len(sqlite_selected),
        "sqlite_manifest_matches": all(path in sqlite_expected and sqlite_expected[path] == value for path, value in sqlite_selected.items()),
        "sqlite_integrity_values": sorted({value["integrity_check"] for value in sqlite_rows.values()}),
    }

    task_records: list[dict[str, Any]] = []
    total_events = collections.Counter()
    for task_id in ASSIGNED:
        event_summaries = task_event_summaries.get(task_id, [])
        event_agg = collections.Counter()
        event_tools = collections.Counter()
        event_finish = collections.Counter()
        event_tests: list[dict[str, Any]] = []
        event_writes: list[dict[str, Any]] = []
        event_errors = 0
        event_tokens = collections.Counter()
        repeats: list[dict[str, Any]] = []
        for item in event_summaries:
            event_agg.update({"events": item["lines"], "bytes": item["bytes"], "step_starts": item["step_starts"], "step_finishes": item["step_finishes"], "tool_errors": item["tool_errors"]})
            event_tools.update(item["tool_counts"])
            event_finish.update(item["finish_reason_counts"])
            event_tests.extend(item["tests_py"])
            event_writes.extend(item["writes_or_edits"])
            event_errors += item["tool_errors"]
            event_tokens.update(item["tokens"])
            repeats.extend(item["dominant_repeats"])
        sqlite_data = sqlite_rows[task_id]
        # Distinct direct tests are keyed by command/output hashes; event and
        # SQLite persistence can represent the same model-facing invocation.
        tests_union: dict[tuple[Any, Any], dict[str, Any]] = {}
        for test in event_tests + sqlite_data["tests_py"]:
            tests_union[(test.get("command_sha256"), test.get("output_sha256"))] = test
        writes = event_writes + sqlite_data["writes_or_edits"]
        host_rows = host.get("by_task", {}).get(task_id, [])
        final_solver = SCRATCH / f"scratch_{task_id}/solver.py"
        final_code = None
        if final_solver.is_file():
            text = final_solver.read_text(errors="replace")
            final_code = {"bytes": final_solver.stat().st_size, "sha256": sha(final_solver), "function_names": re.findall(r"^\s*def\s+([A-Za-z_]\w*)", text, re.M), "line_count": len(text.splitlines())}
        task_records.append({
            "task_id": task_id,
            "scratch_present": (SCRATCH / f"scratch_{task_id}").is_dir(),
            "scratch_file_count": len(task_file_inventory.get(task_id, [])),
            "scratch_files": task_file_inventory.get(task_id, []),
            "journal": journal_summary.get(task_id),
            "helper_calls": helper_calls_by_task.get(task_id, []),
            "session_ids": sorted(task_sessions.get(next(iter(task_sessions), ""), set())) if False else sorted(sid for sid, tids in task_sessions.items() if task_id in tids),
            "event_occurrences": [item for item in event_occurrences if item["task_id"] == task_id],
            "event_summaries": [{key: value for key, value in item.items() if key not in {"path"}} for item in event_summaries],
            "event_aggregate": {"unique_event_files": len(event_summaries), "events": event_agg["events"], "bytes": event_agg["bytes"], "step_starts": event_agg["step_starts"], "step_finishes": event_agg["step_finishes"], "tool_counts": dict(event_tools), "finish_reason_counts": dict(event_finish), "tool_errors": event_errors, "tokens": dict(event_tokens), "writes_or_edits": event_writes, "tests_py": event_tests, "dominant_repeats": repeats},
            "sqlite": sqlite_data,
            "http": {"rows": len(joined.get(task_id, [])), "sequences": compact_ranges([row.get("sequence") for row in joined.get(task_id, [])]), "complete": sum(bool(row.get("complete")) for row in joined.get(task_id, [])), "partial_prefix": sum(bool(row.get("result_present")) and not bool(row.get("complete")) for row in joined.get(task_id, [])), "missing_result": sum(not bool(row.get("result_present")) for row in joined.get(task_id, [])), "root_rows": sum(row.get("session_role") == "root" for row in joined.get(task_id, [])), "helper_rows": sum(row.get("session_role") == "helper" for row in joined.get(task_id, [])), "rows_detail": joined.get(task_id, [])},
            "direct_model_facing_tests": {"unique_count": len(tests_union), "rows": list(tests_union.values())},
            "generated_code": {"final_solver": final_code, "write_edit_count": len(writes), "write_edits": writes},
            "host_final_training_checks": host_rows,
            "completion_markers": {"solver_done": (SCRATCH / f"scratch_{task_id}/solver_done.json").is_file(), "training_verified": (SCRATCH / f"scratch_{task_id}/training_verified.json").is_file()},
        })
        total_events.update({"events": event_agg["events"], "bytes": event_agg["bytes"], "tool_calls": sum(event_tools.values()), "tool_errors": event_errors, "writes": len(writes), "tests_py": len(tests_union), "reasoning_parts": len(sqlite_data["reasoning_parts"]), "reasoning_bytes": sum(part["digest"]["bytes"] for part in sqlite_data["reasoning_parts"]), "messages": sqlite_data["message_rows"], "parts": sqlite_data["part_rows"]})

    joined_rows = [row for row in http_rows if row.get("task_ids") and set(row["task_ids"]).intersection(assigned)]
    assigned_root = [row for row in joined_rows if row.get("session_role") == "root"]
    assigned_helper = [row for row in joined_rows if row.get("session_role") == "helper"]
    complete = [row for row in joined_rows if row.get("complete")]
    partial = [row for row in joined_rows if row.get("result_present") and not row.get("complete")]
    missing = [row for row in joined_rows if not row.get("result_present")]
    filtered = [row for row in joined_rows if isinstance(row.get("prompt_filter"), dict) and row["prompt_filter"].get("requested")]
    http_summary = {
        "archive_requests": len(http_rows),
        "archive_files": sum(1 for path in HTTP.rglob("*") if path.is_file()),
        "archive_bytes": sum(path.stat().st_size for path in HTTP.rglob("*") if path.is_file()),
        "joined_rows": len(joined_rows),
        "joined_root_rows": len(assigned_root),
        "joined_helper_rows": len(assigned_helper),
        "joined_complete_rows": len(complete),
        "joined_partial_prefix_rows": len(partial),
        "joined_missing_result_rows": len(missing),
        "joined_partial_sequences": [row.get("sequence") for row in partial],
        "joined_missing_sequences": [row.get("sequence") for row in missing],
        "unmatched_sequences": unmatched,
        "multi_task_sequences": multi,
        "all_rows": http_rows,
        "prompt_filter": {
            "filtered_rows": len(filtered),
            "original_system_sha256": sorted({value for row in filtered for value in row.get("system_sha256", [])}),
            "forwarded_system_sha256": sorted({value for row in filtered for value in row.get("forwarded_system_sha256", [])}),
            "original_system_chars": sorted({value for row in filtered for value in row.get("system_chars", [])}),
            "model_facing_system_chars": sorted({value for row in filtered for value in row.get("forwarded_system_chars", [])}),
        },
    }

    receipt = {
        "schema": "opencode-challenge-seed2-trace-audit-coverage-v1",
        "generated_date": dt.date.today().isoformat(),
        "run_id": RUN,
        "assigned_task_ids": ASSIGNED,
        "selection": {"method": "lexicographically sorted frozen PLAN task_ids, positions 16-30", "all_task_count": len(all_ids), "all_task_ids_sha256": sha_bytes(canonical(all_ids).encode()), "plan_task_order": all_ids, "computed_last15": computed},
        "provenance": {"model": plan.get("model"), "model_id": plan.get("model_id"), "seed": plan.get("seed"), "task_order_seed": plan.get("task_order_seed"), "challenge_sha256": plan.get("challenge_sha256"), "job_order": plan.get("job_order", "challenge"), "context_size": plan.get("root_context_size"), "output_limit": plan.get("root_output_limit"), "concurrency": plan.get("concurrency"), "external_budget_seconds": plan.get("external_budget_seconds"), "query_gold_labels_read": False, "query_predictions_read": False, "query_scores_read": False, "solver_feedback_bodies_read": False, "remote_or_active_state_modified": False, "sqlite_order": "each copied DB: sessions ORDER BY time_created,id; messages and parts ORDER BY time_created,id; events ORDER BY aggregate_id,seq,id", "reasoning_chunk_bytes": CHUNK_BYTES},
        "source_inventory": source,
        "archive_reconciliation": archive_reconciliation,
        "scratch": {"root": str(SCRATCH), "per_task": task_file_inventory, "event_occurrences": event_occurrences, "unique_event_count": len(unique_events), "unique_event_content": list(unique_events.values()), "journal": journal_summary},
        "sqlite": {"root": str(SQLITE), "per_task": sqlite_rows, "policy": "sealed DB/WAL/SHM triples were copied to disposable writable temp directories before every SQLite connection; no sealed triple was sqlite-opened"},
        "http": http_summary,
        "records": task_records,
        "host_final_training": host,
        "terminal_budget": {key: budget.get(key) for key in ("run_id", "status", "reason", "actual_elapsed_seconds", "budget_seconds", "natural_completion", "terminal_marker_observed", "queue_time_not_charged", "plan_sha256", "started_unix", "cutoff_unix")},
        "aggregate": dict(total_events),
        "limits": {"partial_response_semantics": "partial bodies are observed prefixes only; unknown tails are not semantically observed", "missing_result_semantics": "missing result receipts are not counted as completed turns", "excluded_scratch": (jload(ARCH / "SCRATCH_SHA256_MANIFEST.json", {}) or {}).get("excluded_recursive_dirs", []), "host_check_scope": "host booleans only; no prediction, label, score, or feedback body content retained"},
    }
    cov = OUT / "opencode_challenge_seed2_trace_b_20260914.coverage.json"
    cov.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"coverage": str(cov), "tasks": len(ASSIGNED), "present": sum(bool(row["scratch_present"]) for row in task_records), "http_joined": len(joined_rows), "root": len(assigned_root), "helper": len(assigned_helper), "complete": len(complete), "partial": len(partial), "missing": len(missing), "unique_events": len(unique_events), "reasoning_parts": total_events["reasoning_parts"]}, sort_keys=True))


def _json_ok(line: str) -> bool:
    try:
        json.loads(line)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
