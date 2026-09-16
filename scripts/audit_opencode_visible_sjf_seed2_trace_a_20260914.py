#!/usr/bin/env python3
"""Bounded, label-safe trace audit for the visible-SJF seed-2 run.

The sealed SQLite archive is never opened.  Every present DB/WAL/SHM triple is
copied to a writable TemporaryDirectory, hash checked against its sealed
manifest, and queried only from that disposable copy.  HTTP request metadata is
selected by the assigned root session IDs (and by timestamp for the one helper
journal) and is emitted as hashes and bounded metadata, never as raw prompts or
responses.
"""
from __future__ import annotations

import ast
import collections
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path("/home/jcole75/arc2026")
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1"
ARCH = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_capture_archive"
PREP = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared"
SCRATCH = ARCH / "scratch_all30"
SQLITE = ARCH / "sqlite_all30"
HTTP = ARCH / "http_capture"
PLAN = PREP / "bundle" / "PLAN.json"
EVAL = ROOT / "eval_out" / RUN_ID
OUT = ROOT / "docs" / "experiments"
ARCHIVE_RECEIPT = OUT / "opencode_visible_sjf_seed2_trace_archive_20260914.md"
REPORT_PATH = OUT / "opencode_visible_sjf_seed2_trace_a_20260914.md"
COVERAGE_PATH = OUT / "opencode_visible_sjf_seed2_trace_a_20260914.coverage.json"


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_value(value: Any) -> str:
    if isinstance(value, bytes):
        return sha_bytes(value)
    if isinstance(value, str):
        return sha_bytes(value.encode("utf-8", "replace"))
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode())


def compact(value: Any, limit: int = 900) -> str:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def compact_ranges(values: list[int]) -> list[list[int]]:
    values = sorted(set(v for v in values if v is not None))
    result: list[list[int]] = []
    for value in values:
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def file_record(path: Path, root: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.relative_to(root)),
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
    }


def parse_event_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = path.read_bytes()
    events: list[tuple[int, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                events.append((line_no, value))
            else:
                errors.append({"line": line_no, "error": "non-object JSON"})
        except Exception as exc:
            errors.append({"line": line_no, "error": f"{type(exc).__name__}: {exc}"})

    types = collections.Counter(str(event.get("type")) for _, event in events)
    tools = collections.Counter()
    finishes = collections.Counter()
    sessions: set[str] = set()
    timestamps: list[int] = []
    token_totals = collections.Counter()
    reasoning: list[dict[str, Any]] = []
    tool_evidence: list[dict[str, Any]] = []
    writes: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []

    for line_no, event in events:
        sid = event.get("sessionID")
        if sid:
            sessions.add(str(sid))
        if isinstance(event.get("timestamp"), (int, float)):
            timestamps.append(int(event["timestamp"]))
        part = event.get("part") if isinstance(event.get("part"), dict) else {}
        if event.get("type") == "step_finish":
            finishes[str(part.get("reason"))] += 1
            tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
            for key in ("total", "input", "output", "reasoning"):
                if isinstance(tokens.get(key), (int, float)):
                    token_totals[key] += tokens[key]
        if event.get("type") == "reasoning" or part.get("type") == "reasoning":
            text = str(part.get("text") or "")
            reasoning.append({
                "line": line_no,
                "timestamp": event.get("timestamp"),
                "chars": len(text),
                "sha256": sha_value(text),
            })
        if event.get("type") != "tool_use" and part.get("type") != "tool":
            continue
        tool = str(part.get("tool") or "unknown")
        tools[tool] += 1
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        inp = state.get("input")
        output = state.get("output") if state.get("output") is not None else state.get("error")
        status = state.get("status")
        call_id = part.get("callID") or part.get("callId")
        inp_sha = sha_value(inp)
        out_sha = sha_value(output)
        signature = sha_value([tool, inp, output])
        input_text = compact(inp, 1600)
        output_text = compact(output, 900)
        command = inp.get("command") if isinstance(inp, dict) else ""
        file_path = inp.get("filePath") if isinstance(inp, dict) else ""
        target_is_solver = isinstance(file_path, str) and Path(file_path).name == "solver.py"
        shell_solver_write = (
            tool == "bash"
            and isinstance(command, str)
            and "solver.py" in command
            and bool(re.search(r"(?is)(?:cat|tee|sed|python|apply_patch|cp|mv).*solver\.py", command))
        )
        is_write = target_is_solver or shell_solver_write or tool in {"write", "edit"} and target_is_solver
        verifier = None
        if tool == "bash" and isinstance(command, str) and re.search(
            r"(?i)(?:^|[;&|\n]\s*)(?:python(?:3)?|pytest|pypy(?:3)?)\s+[^;&|\n]*tests\.py\b",
            command,
        ):
            lower = output_text.lower()
            if "all " in lower and "training pairs: passed" in lower:
                verifier = "training_pass"
            elif "failed on training pairs" in lower or "training verification failed" in lower:
                verifier = "training_fail"
            else:
                verifier = "training_result_unclear"
            tests.append({
                "file": str(path),
                "line": line_no,
                "timestamp": event.get("timestamp"),
                "call_id": call_id,
                "input_sha256": inp_sha,
                "output_sha256": out_sha,
                "call_signature_sha256": signature,
                "status": status,
                "verifier": verifier,
                "output_preview": output_text,
            })
        evidence = {
            "file": str(path),
            "line": line_no,
            "timestamp": event.get("timestamp"),
            "call_id": call_id,
            "tool": tool,
            "status": status,
            "input_sha256": inp_sha,
            "output_sha256": out_sha,
            "call_signature_sha256": signature,
            "input_preview": input_text if tool in {"write", "edit"} else None,
            "output_preview": output_text if verifier else None,
            "file_path": file_path if isinstance(file_path, str) else None,
            "solver_write": bool(target_is_solver or shell_solver_write),
            "tests_execution": verifier is not None,
            "verifier": verifier,
        }
        tool_evidence.append(evidence)
        if is_write:
            code_value = None
            if isinstance(inp, dict):
                if isinstance(inp.get("content"), str):
                    code_value = inp["content"]
                elif isinstance(inp.get("newString"), str):
                    code_value = inp["newString"]
            writes.append({
                "file": str(path),
                "line": line_no,
                "timestamp": event.get("timestamp"),
                "call_id": call_id,
                "tool": tool,
                "target": file_path if isinstance(file_path, str) else "shell command",
                "input_sha256": inp_sha,
                "code_chars": len(code_value) if code_value is not None else None,
                "code_sha256": sha_value(code_value) if code_value is not None else None,
            })

    summary = {
        "path": str(path),
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "line_count": len(raw.splitlines()),
        "json_event_count": len(events),
        "parse_errors": errors,
        "event_counts": dict(sorted(types.items())),
        "tool_counts": dict(sorted(tools.items())),
        "finish_reason_counts": dict(sorted(finishes.items())),
        "step_starts": types.get("step_start", 0),
        "step_finishes": types.get("step_finish", 0),
        "unclosed_steps": max(0, types.get("step_start", 0) - types.get("step_finish", 0)),
        "tool_call_count": sum(tools.values()),
        "session_ids": sorted(sessions),
        "timestamp_first": min(timestamps) if timestamps else None,
        "timestamp_last": max(timestamps) if timestamps else None,
        "tokens": {key: token_totals[key] for key in ("total", "input", "output", "reasoning")},
        "reasoning": reasoning,
        "tool_evidence": tool_evidence,
        "writes_or_edits": writes,
        "tests_py": tests,
    }
    return summary, errors


def event_inventory(task_ids: list[str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, set[str]]]:
    occurrences: list[dict[str, Any]] = []
    unique: dict[str, dict[str, Any]] = {}
    task_sessions: dict[str, set[str]] = collections.defaultdict(set)
    for task_id in task_ids:
        directory = SCRATCH / f"scratch_{task_id}" / ".sandbox"
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.events.jsonl")):
            summary, _ = parse_event_file(path)
            for sid in summary["session_ids"]:
                task_sessions[sid].add(task_id)
            first = unique.get(summary["sha256"])
            occurrence = {
                "task_id": task_id,
                "relative_path": str(path.relative_to(SCRATCH / f"scratch_{task_id}")),
                "sha256": summary["sha256"],
                "bytes": summary["bytes"],
                "lines": summary["line_count"],
                "alias_of": first["relative_path"] if first else None,
            }
            occurrences.append(occurrence)
            if first is None:
                unique[summary["sha256"]] = {
                    "task_id": task_id,
                    "relative_path": occurrence["relative_path"],
                    "summary": summary,
                }
    return {
        "event_file_occurrences": occurrences,
        "unique_event_content_count": len(unique),
        "unique_event_content": [
            {"task_id": value["task_id"], "path": value["relative_path"], "summary": value["summary"]}
            for value in unique.values()
        ],
    }, unique, task_sessions


def manifest_groups(manifest: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    groups: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for entry in manifest.get("files", []):
        path = str(entry["path"])
        if "/" not in path:
            continue
        folder, rel = path.split("/", 1)
        groups[folder][rel] = entry
    return groups


def run_rg_metadata() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read only small request/result metadata lines; body bytes stay sealed."""
    request_cmd = [
        "rg", "--json", "-j", "16", "-g", "request.json",
        "-e", '"sequence":', "-e", '"started_unix":', "-e", '"User-Agent"',
        "-e", "x-session-id", "-e", "x-session-affinity", "-e", "ses_",
        "-e", "opencode/", "-e", "Python-urllib", str(HTTP),
    ]
    request_proc = subprocess.run(request_cmd, capture_output=True, text=True, timeout=600, check=False)
    request_lines: dict[str, list[str]] = collections.defaultdict(list)
    for line in request_proc.stdout.splitlines():
        try:
            item = json.loads(line)
            if item.get("type") != "match":
                continue
            data = item.get("data") or {}
            path = ((data.get("path") or {}).get("text"))
            text = ((data.get("lines") or {}).get("text"))
            if path and text is not None:
                request_lines[path].append(text)
        except Exception:
            continue
    request_meta: dict[str, dict[str, Any]] = {}
    for path, lines in request_lines.items():
        sid = None
        affinity = None
        user_agent = None
        sequence = None
        started = None
        for line in lines:
            match = re.search(r'\["x-session-id",\s*"([^"]+)"\]', line)
            if match:
                sid = match.group(1)
            match = re.search(r'\["x-session-affinity",\s*"([^"]+)"\]', line)
            if match:
                affinity = match.group(1)
            match = re.search(r'\["User-Agent",\s*"([^"]+)"\]', line)
            if match:
                user_agent = match.group(1)
            # request.json stores header keys and values on separate lines.
            # Capture the value lines without opening every request file.
            match = re.search(r'"(ses_[A-Za-z0-9]+)"', line)
            if match:
                sid = sid or match.group(1)
            match = re.search(r'"([^"]*(?:opencode/|Python-urllib)[^"]*)"', line)
            if match:
                user_agent = user_agent or match.group(1)
            match = re.search(r'"sequence"\s*:\s*(\d+)', line)
            if match:
                sequence = int(match.group(1))
            match = re.search(r'"started_unix"\s*:\s*([0-9.]+)', line)
            if match:
                started = float(match.group(1))
        request_meta[path] = {
            "session_id": sid or affinity,
            "session_id_header": sid,
            "session_affinity_header": affinity,
            "user_agent": user_agent,
            "sequence": sequence,
            "started_unix": started,
        }

    result_cmd = [
        "rg", "--json", "-j", "16", "-g", "result.json",
        "-e", '"complete":', "-e", '"duration_seconds":', "-e", '"error":',
        "-e", '"upstream_status":', str(HTTP),
    ]
    result_proc = subprocess.run(result_cmd, capture_output=True, text=True, timeout=600, check=False)
    result_lines: dict[str, list[str]] = collections.defaultdict(list)
    for line in result_proc.stdout.splitlines():
        try:
            item = json.loads(line)
            if item.get("type") != "match":
                continue
            data = item.get("data") or {}
            path = ((data.get("path") or {}).get("text"))
            text = ((data.get("lines") or {}).get("text"))
            if path and text is not None:
                result_lines[path].append(text)
        except Exception:
            continue
    result_meta: dict[str, dict[str, Any]] = {}
    for path, lines in result_lines.items():
        row: dict[str, Any] = {}
        for line in lines:
            for key, pattern in (
                ("complete", r'"complete"\s*:\s*(true|false)'),
                ("duration_seconds", r'"duration_seconds"\s*:\s*([0-9.eE+-]+)'),
                ("upstream_status", r'"upstream_status"\s*:\s*(\d+)'),
            ):
                match = re.search(pattern, line)
                if match:
                    value: Any = match.group(1)
                    if key == "complete":
                        value = value == "true"
                    elif key == "upstream_status":
                        value = int(value)
                    else:
                        value = float(value)
                    row[key] = value
            if '"error"' in line:
                match = re.search(r'"error"\s*:\s*(null|"(?:\\.|[^"])*")', line)
                if match:
                    row["error_present"] = match.group(1) != "null"
        result_meta[path] = row
    return request_meta, result_meta


def helper_journal(task_id: str) -> list[dict[str, Any]]:
    path = SCRATCH / f"scratch_{task_id}" / "rlm_calls.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), 1):
        try:
            value = json.loads(line)
        except Exception:
            continue
        rows.append({
            "line": line_no,
            "started_unix": value.get("started_unix"),
            "name": value.get("name"),
            "event": value.get("event"),
            "error": value.get("error"),
            "usage_incomplete": value.get("usage_incomplete"),
            "content_chars": len(str(value.get("content") or "")),
            "raw_sha256": sha_value(line),
        })
    return rows


def http_inventory(
    task_ids: list[str],
    task_sessions: dict[str, set[str]],
    http_manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    request_meta, result_meta = run_rg_metadata()
    groups = manifest_groups(http_manifest)
    session_to_tasks: dict[str, set[str]] = collections.defaultdict(set)
    for sid, tids in task_sessions.items():
        for tid in tids:
            session_to_tasks[sid].add(tid)
    helper_rows = {tid: helper_journal(tid) for tid in task_ids}
    all_helpers = [(tid, row) for tid, rows in helper_rows.items() for row in rows if isinstance(row.get("started_unix"), (int, float))]
    assigned: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    unassigned: list[dict[str, Any]] = []
    for folder, files in groups.items():
        request_path = str(HTTP / folder / "request.json")
        meta = request_meta.get(request_path, {})
        sid = meta.get("session_id")
        tids = sorted(session_to_tasks.get(sid, set())) if sid else []
        kind = "root" if len(tids) == 1 else None
        task_id = tids[0] if len(tids) == 1 else None
        helper_match = None
        user_agent = str(meta.get("user_agent") or "")
        if task_id is None and re.search(r"urllib|python", user_agent, re.I):
            started = meta.get("started_unix")
            if isinstance(started, (int, float)):
                candidates = [
                    (abs(float(started) - float(row["started_unix"])), tid, row)
                    for tid, row in all_helpers
                ]
                if candidates:
                    delta, matched_tid, matched_row = min(candidates, key=lambda item: (item[0], item[1], item[2].get("line", 0)))
                    if delta <= 2.0:
                        task_id = matched_tid
                        kind = "helper"
                        helper_match = {
                            "task_id": matched_tid,
                            "line": matched_row["line"],
                            "delta_seconds": delta,
                        }
        file_entries = files
        result_path = str(HTTP / folder / "result.json")
        response_name = "response.body" if "response.body" in file_entries else "response.body.partial" if "response.body.partial" in file_entries else None
        result_present = "result.json" in file_entries
        if result_present:
            state = "complete" if response_name == "response.body" and result_meta.get(result_path, {}).get("complete", True) else "partial_prefix"
        else:
            state = "missing_result"
        row = {
            "sequence": meta.get("sequence") or int(folder[:6]),
            "capture_dir": folder,
            "kind": kind or "unassigned",
            "task_id": task_id,
            "session_id": sid,
            "user_agent": user_agent,
            "started_unix": meta.get("started_unix"),
            "join_basis": "root_session_id" if kind == "root" else "helper_timestamp" if kind == "helper" else None,
            "helper_match": helper_match,
            "request_json": file_entries.get("request.json"),
            "request_body": file_entries.get("request.body"),
            "forwarded_request_body": file_entries.get("forwarded_request.body"),
            "result_json": file_entries.get("result.json"),
            "response": file_entries.get(response_name) if response_name else None,
            "response_file": response_name,
            "response_state": state,
            "result_present": result_present,
            "result_metadata": result_meta.get(result_path, {}),
        }
        row["joined_row_sha256"] = sha_value({
            key: row.get(key)
            for key in ("sequence", "task_id", "kind", "session_id", "request_body", "forwarded_request_body", "result_json", "response", "response_state")
        })
        if task_id is not None and kind in {"root", "helper"}:
            assigned[task_id].append(row)
        else:
            unassigned.append(row)
    for rows in assigned.values():
        rows.sort(key=lambda item: (item.get("sequence") is None, item.get("sequence") or 0))
    return {
        "global_request_count": len(groups),
        "global_file_count": http_manifest.get("file_count"),
        "global_total_bytes": http_manifest.get("total_bytes"),
        "assigned_root_count": sum(sum(row.get("kind") == "root" for row in rows) for rows in assigned.values()),
        "assigned_helper_count": sum(sum(row.get("kind") == "helper" for row in rows) for rows in assigned.values()),
        "assigned_complete_count": sum(sum(row.get("response_state") == "complete" for row in rows) for rows in assigned.values()),
        "assigned_partial_prefix_count": sum(sum(row.get("response_state") == "partial_prefix" for row in rows) for rows in assigned.values()),
        "assigned_missing_result_count": sum(sum(row.get("response_state") == "missing_result" for row in rows) for rows in assigned.values()),
        "unassigned_request_count": len(unassigned),
        "request_metadata_rg_returncode": None,
        "manifest_sha256": sha_path(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json"),
    }, assigned, unassigned


def source_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    source = raw.decode("utf-8", "replace")
    syntax = "ok"
    try:
        ast.parse(source)
    except Exception as exc:
        syntax = f"{type(exc).__name__}: {exc}"
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": sha_bytes(raw),
        "lines": source.count("\n") + (1 if source else 0),
        "syntax": syntax,
        "stub_not_implemented": "NotImplementedError" in source,
    }


def db_task_summary(task_id: str, sqlite_manifest: dict[str, Any]) -> dict[str, Any] | None:
    source_dir = SQLITE / f"scratch_{task_id}" / ".local" / "share" / "opencode"
    source_db = source_dir / "opencode.db"
    if not source_db.is_file():
        return None
    manifest_files = {
        entry["path"]: entry
        for entry in sqlite_manifest.get("files", [])
        if str(entry["path"]).startswith(f"scratch_{task_id}/")
    }
    result: dict[str, Any] = {
        "task_id": task_id,
        "source_directory": str(source_dir),
        "sealed_manifest_files": [],
        "copy_hash_matches": False,
        "integrity_check": None,
        "sqlite_source_opened": False,
        "sqlite_copy_opened": True,
        "sessions": [],
        "messages": [],
        "parts": [],
        "errors": [],
    }
    with tempfile.TemporaryDirectory(prefix=f"opencode-{task_id}-sqlite-") as temp_root:
        copy_dir = Path(temp_root) / "scratch" / ".local" / "share" / "opencode"
        copy_dir.mkdir(parents=True)
        copy_hashes: dict[str, str] = {}
        expected_hashes: dict[str, str] = {}
        for rel, entry in sorted(manifest_files.items()):
            name = Path(rel).name
            source = source_dir / name
            target = copy_dir / name
            if not source.is_file():
                result["errors"].append(f"missing source triple member: {source}")
                continue
            shutil.copy2(source, target)
            target.chmod(0o600)
            copy_hashes[name] = sha_path(target)
            expected_hashes[name] = str(entry["sha256"])
            result["sealed_manifest_files"].append({
                "source": str(source),
                "name": name,
                "bytes": entry.get("size"),
                "sealed_sha256": entry.get("sha256"),
                "copied_sha256": copy_hashes[name],
            })
        result["copy_hash_matches"] = bool(expected_hashes) and copy_hashes == expected_hashes
        copy_db = copy_dir / "opencode.db"
        if not copy_db.is_file():
            result["errors"].append("copied opencode.db missing")
            return result
        try:
            # This is the disposable writable copy.  Never use URI mode=ro on
            # the sealed source: SQLite can still mutate copied sidecars.
            connection = sqlite3.connect(copy_db)
            try:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                result["integrity_check"] = integrity
                for row in connection.execute(
                    "SELECT id, agent, model, cost, tokens_input, tokens_output, "
                    "tokens_reasoning, tokens_cache_read, tokens_cache_write, "
                    "time_created, time_updated FROM session ORDER BY time_created, id"
                ):
                    sid, agent, model, cost, tin, tout, treason, tread, twrite, created, updated = row
                    result["sessions"].append({
                        "session_id": sid,
                        "agent": agent,
                        "model": model,
                        "cost": cost,
                        "tokens_input": tin,
                        "tokens_output": tout,
                        "tokens_reasoning": treason,
                        "tokens_cache_read": tread,
                        "tokens_cache_write": twrite,
                        "time_created": created,
                        "time_updated": updated,
                    })
                for message_id, session_id, time_created, raw_data in connection.execute(
                    "SELECT id, session_id, time_created, data FROM message ORDER BY time_created, id"
                ):
                    data = json.loads(raw_data)
                    row = {
                        "id": message_id,
                        "session_id": session_id,
                        "time_created": time_created,
                        "raw_sha256": sha_value(raw_data),
                        "role": data.get("role"),
                        "agent": data.get("agent"),
                        "finish": data.get("finish"),
                        "tokens": data.get("tokens") if isinstance(data.get("tokens"), dict) else None,
                        "time": data.get("time") if isinstance(data.get("time"), dict) else None,
                    }
                    result["messages"].append(row)
                for part_id, message_id, session_id, time_created, raw_data in connection.execute(
                    "SELECT id, message_id, session_id, time_created, data FROM part ORDER BY time_created, id"
                ):
                    data = json.loads(raw_data)
                    part_type = str(data.get("type") or "missing")
                    row = {
                        "id": part_id,
                        "message_id": message_id,
                        "session_id": session_id,
                        "time_created": time_created,
                        "type": part_type,
                        "raw_sha256": sha_value(raw_data),
                    }
                    if part_type in {"reasoning", "text", "compaction"}:
                        text = data.get("text")
                        if text is None and part_type == "compaction":
                            text = data.get("summary")
                        if text is not None:
                            row["chars"] = len(str(text))
                            row["text_sha256"] = sha_value(str(text))
                    if part_type == "tool":
                        state = data.get("state") if isinstance(data.get("state"), dict) else {}
                        inp = state.get("input")
                        output = state.get("output") if state.get("output") is not None else state.get("error")
                        row.update({
                            "tool": data.get("tool"),
                            "call_id": data.get("callID") or data.get("callId"),
                            "status": state.get("status"),
                            "input_sha256": sha_value(inp),
                            "output_sha256": sha_value(output),
                            "call_signature_sha256": sha_value([data.get("tool"), inp, output]),
                        })
                        command = inp.get("command") if isinstance(inp, dict) else ""
                        out_text = compact(output, 1200)
                        if isinstance(command, str) and re.search(
                            r"(?i)(?:^|[;&|\n]\s*)(?:python(?:3)?|pytest|pypy(?:3)?)\s+[^;&|\n]*tests\.py\b",
                            command,
                        ):
                            lower = out_text.lower()
                            row["tests_execution"] = True
                            row["verifier"] = "training_pass" if "training pairs: passed" in lower else "training_fail" if "failed on training pairs" in lower or "training verification failed" in lower else "training_result_unclear"
                            row["output_preview"] = out_text
                        else:
                            row["tests_execution"] = False
                    result["parts"].append(row)
            finally:
                connection.close()
        except Exception as exc:
            result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["database_metrics"] = {
        "session_count": len(result["sessions"]),
        "message_count": len(result["messages"]),
        "part_count": len(result["parts"]),
        "part_types": dict(collections.Counter(row["type"] for row in result["parts"])),
        "tool_counts": dict(collections.Counter(str(row.get("tool")) for row in result["parts"] if row["type"] == "tool")),
        "reasoning_part_count": sum(row["type"] == "reasoning" for row in result["parts"]),
        "reasoning_chars": sum(int(row.get("chars") or 0) for row in result["parts"] if row["type"] == "reasoning"),
        "text_chars": sum(int(row.get("chars") or 0) for row in result["parts"] if row["type"] == "text"),
        "compaction_part_count": sum(row["type"] == "compaction" for row in result["parts"]),
        "tests_execution_count": sum(bool(row.get("tests_execution")) for row in result["parts"]),
    }
    result["sqlite_source_opened"] = False
    result["temporary_copy_disposed"] = True
    return result


def host_record_summary(task_ids: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    path = EVAL / "text" / "pilot" / "records.json"
    if not path.is_file():
        return {"available": False, "path": str(path)}, {}
    raw_sha = sha_path(path)
    payload = load_json(path, {}) or {}
    rows = payload.get("records") if isinstance(payload, dict) else None
    rows = rows if isinstance(rows, list) else []
    result: dict[str, Any] = {"available": True, "path": str(path), "sha256": raw_sha, "record_count": len(rows), "rows_by_task": {}}
    for task_id in task_ids:
        selected = [row for row in rows if isinstance(row, dict) and row.get("task_id") == task_id]
        safe_rows = []
        for row in selected:
            def scalar(value: Any) -> Any:
                return value if isinstance(value, (str, int, float, bool)) or value is None else None
            host_feedback = row.get("host_execution_feedback")
            feedback_summary = []
            if isinstance(host_feedback, list):
                for feedback in host_feedback:
                    if isinstance(feedback, dict):
                        feedback_summary.append({
                            "stage": scalar(feedback.get("stage")),
                            "executed": scalar(feedback.get("executed")),
                            "training_ok": scalar(feedback.get("training_ok")),
                            "error_present": bool(feedback.get("error")),
                        })
            delivery = row.get("code_delivery") if isinstance(row.get("code_delivery"), dict) else {}
            audit = row.get("audit") if isinstance(row.get("audit"), dict) else {}
            stages = row.get("stages") if isinstance(row.get("stages"), list) else []
            stage_summary = []
            for stage in stages:
                if isinstance(stage, dict):
                    stage_summary.append({
                        "name": scalar(stage.get("name")),
                        "seconds": scalar(stage.get("seconds")),
                        "session_id": scalar(stage.get("session_id")),
                    })
            safe_rows.append({
                "test_index": scalar(row.get("test_index")),
                "seconds": scalar(row.get("seconds")),
                "training_verified": scalar(row.get("training_verified")),
                "training_ok_final": scalar(row.get("training_ok_final")),
                "source_written": scalar(row.get("source_written")),
                "submission_candidate_available": scalar(row.get("submission_candidate_available")),
                "committed_candidate": scalar(row.get("committed_candidate")),
                "no_write_rescue_ran": scalar(row.get("no_write_rescue_ran")),
                "no_write_rescue_training_ok_immediate": scalar(row.get("no_write_rescue_training_ok_immediate")),
                "terminal_artifact_recovery_training_ok_immediate": scalar(row.get("terminal_artifact_recovery_training_ok_immediate")),
                "solver_source_initial_sha256": sha_value(row.get("solver_source_initial")) if isinstance(row.get("solver_source_initial"), str) else None,
                "solver_source_final_sha256": sha_value(row.get("solver_source_final")) if isinstance(row.get("solver_source_final"), str) else None,
                "host_execution_feedback": feedback_summary,
                "code_delivery": {key: scalar(delivery.get(key)) for key in ("enabled", "attempted", "source_written", "training_verified", "repair_attempted", "session_reused")},
                "audit": {key: scalar(audit.get(key)) for key in ("protocol_clean", "successful_forbidden_execution", "network_attempts", "host_or_label_attempts", "solver_output_inspection_attempts", "task_grouped", "shared_solver_across_test_inputs", "task_test_count")},
                "stages": stage_summary,
            })
        result["rows_by_task"][task_id] = safe_rows
    result["prediction_and_score_fields_omitted"] = True
    return result, {task_id: result["rows_by_task"].get(task_id, []) for task_id in task_ids}


def task_aggregate(task_id: str, unique_events: dict[str, dict[str, Any]], occurrences: list[dict[str, Any]], http_rows: list[dict[str, Any]], db: dict[str, Any] | None, host_rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_occurrences = [row for row in occurrences if row["task_id"] == task_id]
    hashes = []
    for occurrence in task_occurrences:
        if occurrence["sha256"] not in hashes:
            hashes.append(occurrence["sha256"])
    summaries = [unique_events[value]["summary"] for value in hashes]
    event_counts = collections.Counter()
    tool_counts = collections.Counter()
    finish_counts = collections.Counter()
    tokens = collections.Counter()
    event_reasoning_chars = 0
    writes = []
    tests = []
    call_ids: set[str] = set()
    unclosed = 0
    for summary in summaries:
        event_counts.update(summary["event_counts"])
        tool_counts.update(summary["tool_counts"])
        finish_counts.update(summary["finish_reason_counts"])
        tokens.update(summary["tokens"])
        event_reasoning_chars += sum(row["chars"] for row in summary["reasoning"])
        writes.extend(summary["writes_or_edits"])
        tests.extend(summary["tests_py"])
        unclosed += summary["unclosed_steps"]
        for evidence in summary["tool_evidence"]:
            if evidence.get("call_id"):
                call_ids.add(str(evidence["call_id"]))
    sqlite_parts = db.get("parts", []) if db else []
    sqlite_reasoning = [row for row in sqlite_parts if row.get("type") == "reasoning"]
    sqlite_tests = [row for row in sqlite_parts if row.get("tests_execution")]
    sqlite_metrics = db.get("database_metrics", {}) if db else {}
    persisted_reasoning_chars = int(sqlite_metrics.get("reasoning_chars") or 0)
    persisted_text_chars = int(sqlite_metrics.get("text_chars") or 0)
    scratch_dir = SCRATCH / f"scratch_{task_id}"
    file_inventory = []
    if scratch_dir.is_dir():
        for path in sorted(p for p in scratch_dir.rglob("*") if p.is_file() and ".local" not in p.parts):
            try:
                file_inventory.append(file_record(path, scratch_dir))
            except OSError:
                pass
    solver = source_summary(scratch_dir / "solver.py")
    journal = scratch_dir / "training_repl_journal.jsonl"
    journal_summary = file_record(journal, scratch_dir) if journal.is_file() else None
    return {
        "task_id": task_id,
        "status": "captured" if scratch_dir.is_dir() else "never_admitted_censored_missing_artifact",
        "scratch_present": scratch_dir.is_dir(),
        "scratch_file_count_excluding_local": len(file_inventory),
        "scratch_bytes_excluding_local": sum(row["bytes"] for row in file_inventory),
        "scratch_files": file_inventory,
        "training_repl_journal": journal_summary,
        "event_occurrences": task_occurrences,
        "event_unique_content_count": len(summaries),
        "event_aggregate": {
            "event_counts": dict(sorted(event_counts.items())),
            "tool_counts": dict(sorted(tool_counts.items())),
            "finish_reason_counts": dict(sorted(finish_counts.items())),
            "step_starts": event_counts.get("step_start", 0),
            "step_finishes": event_counts.get("step_finish", 0),
            "unclosed_steps": unclosed,
            "tool_calls_after_exact_event_file_dedup": sum(tool_counts.values()),
            "distinct_tool_call_ids": len(call_ids),
            # Event files expose step/tool text but do not carry the
            # persisted reasoning-part type.  Use the SQLite-derived count
            # for the main metric and retain the event-derived count as a
            # separate lower-bound diagnostic.
            "reasoning_chars": persisted_reasoning_chars if db else event_reasoning_chars,
            "sqlite_reasoning_chars": persisted_reasoning_chars,
            "sqlite_text_chars": persisted_text_chars,
            "event_reasoning_chars": event_reasoning_chars,
            "tokens": dict(tokens),
            "solver_writes_or_edits": writes,
            "tests_py": tests,
        },
        "sqlite": db,
        "http": {
            "rows": len(http_rows),
            "sequences": compact_ranges([row.get("sequence") for row in http_rows]),
            "root_rows": sum(row.get("kind") == "root" for row in http_rows),
            "helper_rows": sum(row.get("kind") == "helper" for row in http_rows),
            "complete": sum(row.get("response_state") == "complete" for row in http_rows),
            "partial_prefix": sum(row.get("response_state") == "partial_prefix" for row in http_rows),
            "missing_result": sum(row.get("response_state") == "missing_result" for row in http_rows),
            "rows_detail": http_rows,
        },
        "generated_code": {
            "final_solver": solver,
            "solver_done_present": (scratch_dir / "solver_done.json").is_file(),
            "write_count": len(writes),
            "final_source_matches_host_record": any(
                isinstance(row.get("solver_source_final_sha256"), str)
                and solver is not None
                and row.get("solver_source_final_sha256") == solver["sha256"]
                for row in host_rows
            ),
        },
        "direct_model_facing_tests": {
            "event_calls": tests,
            "sqlite_calls": sqlite_tests,
            "event_verdict_counts": dict(collections.Counter(row.get("verifier") for row in tests)),
            "sqlite_verdict_counts": dict(collections.Counter(row.get("verifier") for row in sqlite_tests)),
        },
        "host_final_training_checks": {
            "record_count": len(host_rows),
            "rows": host_rows,
            "training_verified_true_count": sum(row.get("training_verified") is True for row in host_rows),
            "training_ok_final_true_count": sum(row.get("training_ok_final") is True for row in host_rows),
            "separate_from_model_trace": True,
        },
    }


def render_report(receipt: dict[str, Any]) -> str:
    scope = receipt["scope"]
    run_status = receipt.get("run_status", {})
    http = receipt["http_inventory"]
    rows = receipt["task_rows"]
    first15 = ", ".join(scope["assigned_task_ids"])
    sjf_ranks = ", ".join(
        f"{task_id}=r{rank}"
        for task_id, rank in sorted(scope["visible_sjf_job_order_rank"].items(), key=lambda item: item[1])
    )
    lines = [
        "# Visible-SJF seed-2 OpenCode trace audit — assigned lexicographic first 15",
        "",
        f"This is a bounded, read-only audit of the lexicographically first 15 IDs from the frozen 30-task panel: `{first15}`. It does not make a score, hidden-test, or promotion claim.",
        "",
        f"The run is `{run_status.get('status')}` with `natural_completion={run_status.get('natural_completion')}`, `completed_marker_observed={run_status.get('completed_marker_observed')}`, and `{run_status.get('actual_elapsed_seconds')}` startup-inclusive seconds against a 3,600-second cutoff. The missing assigned tree is `62593bfd`, which is position 14 of this lexicographic audit but rank 30 in the frozen visible-SJF order; its absent scratch, SQLite, and completed record are recorded as a censored never-admitted artifact gap, not a failed task.",
        "",
        "## Frozen scope and provenance",
        "",
        f"- Run: `{RUN_ID}`; model Qwen3.8-27B NVFP4 (`qwen38-nvfp4`), root context 65,536, output limit 32,768, concurrency 15, `qwen27_nonthinking_matched`, solver-tool-first, visible-size SJF.",
        f"- Panel: `{scope['panel']}`; task-order seed `{scope['task_order_seed']}`; challenge SHA-256 `{scope['challenge_sha256']}`; plan SHA-256 `{scope['plan_sha256']}`.",
        f"- Archive resolution receipt: `{ARCHIVE_RECEIPT}`; the visible-size row and its missing-task statement resolve this run and archive family.",
        f"- Assigned visible-SJF ranks from the frozen plan: `{sjf_ranks}`.",
        f"- HTTP archive: `{ARCH / 'http_capture'}`; manifest SHA-256 `{receipt['archive_manifests']['http']['sha256']}`.",
        f"- Scratch archive: `{SCRATCH}`; manifest SHA-256 `{receipt['archive_manifests']['scratch']['sha256']}`.",
        f"- SQLite archive: `{SQLITE}`; manifest SHA-256 `{receipt['archive_manifests']['sqlite']['sha256']}`.",
        "",
        "The sealed SQLite archive was never opened. For each of the 14 present assigned DB sets, the DB, `-wal`, and `-shm` files were copied to a writable disposable temporary directory, hash checked against the sealed manifest before SQLite access, checked with `PRAGMA integrity_check`, and queried there. The temporary copies were disposed after extraction. This avoids the sidecar mutation risk documented in `opencode_sqlite_archive_recovery_20260914.md`.",
        "",
        "HTTP rows below are joined by exact root `x-session-id` to event/SQLite sessions. The one assigned helper journal is joined by its recorded start time to Python-urllib request metadata. Request, forwarded-request, response, and result hashes come from the sealed HTTP manifest and result receipts; raw prompt/response payloads are not copied into this report. Partial prefixes and missing `result.json` rows remain explicit gaps.",
        "",
        f"The audit read `{http['assigned_root_count']}` assigned root HTTP rows and `{http['assigned_helper_count']}` assigned helper rows. Among them, `{http['assigned_complete_count']}` have complete responses, `{http['assigned_partial_prefix_count']}` retain incomplete prefixes, and `{http['assigned_missing_result_count']}` have no result receipt. The global capture has `{http['global_request_count']}` request directories and `{http['global_file_count']}` files.",
        "",
        "## Per-task coverage",
        "",
        "`S/F/T` counts step starts, step finishes, and tool calls after exact byte-identical event-file deduplication. Direct tests are model-facing `tests.py` calls over training labels only. Host checks are harness metadata from `records.json` and are reported separately; a host `training_verified` flag is not substituted for a saved model-facing verifier output.",
        "",
        "| task | artifacts | HTTP | S/F/T | reasoning chars | writes/edits | model-facing tests | final solver | host final check |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        event = row["event_aggregate"]
        http_row = row["http"]
        if row["status"] != "captured":
            lines.append(f"| `{row['task_id']}` | missing scratch/SQLite; censored never-admitted artifact | 0 | — | — | — | no artifact | — | no record |")
            continue
        test_counts = row["direct_model_facing_tests"]["event_verdict_counts"]
        test_text = ", ".join(f"{key}={value}" for key, value in sorted(test_counts.items())) or "none captured"
        solver = row["generated_code"].get("final_solver") or {}
        solver_text = f"{solver.get('bytes')} B `{str(solver.get('sha256'))[:12]}`" if solver else "missing"
        host = row["host_final_training_checks"]
        host_text = f"{host['record_count']} rows; verified={host['training_verified_true_count']}" if host["record_count"] else "no row"
        lines.append(
            f"| `{row['task_id']}` | scratch+SQLite | {http_row['rows']} ({http_row['complete']}/{http_row['partial_prefix']}/{http_row['missing_result']}) | {event['step_starts']}/{event['step_finishes']}/{event['tool_calls_after_exact_event_file_dedup']} | {event['reasoning_chars']} | {len(event['solver_writes_or_edits'])} | {test_text} | {solver_text}{' stub' if solver.get('stub_not_implemented') else ''} | {host_text} |"
        )
    lines += [
        "",
        "## Evidence findings",
        "",
        f"- Scratch and SQLite coverage is `{sum(row['status'] == 'captured' for row in rows)}/15`; the only assigned missing artifact is `62593bfd`. The coverage JSON retains the exact scratch file inventory and the three-file SQLite manifest entries for each present task.",
        "- Event files are retained at every occurrence and parsed once per unique content hash. Persisted SQLite message/part rows retain chronological raw hashes; reasoning and text parts retain character counts and text hashes, while tool parts retain input/output/call-signature hashes. Distinct call IDs are not collapsed merely because payloads match.",
        "- Generated code is represented by every observed solver write/edit hash plus the final `solver.py` byte/hash/syntax record. A final implemented source file is persistence evidence only; `solver_done.json` and a post-write model-facing verifier pass are separate conditions.",
        "- Direct model-facing tests contain training-only diagnostics. Host final checks, where present, are harness records extracted without prediction or score fields. This distinction matters because host `training_verified` can be true even when the saved model-facing event trace contains a failed or absent `tests.py` result.",
        "- Helper evidence is present only where the assigned scratch tree contains `rlm_calls.jsonl`; its journal hashes, timeout/error metadata, and timestamp-linked HTTP rows are preserved in the coverage JSON. No helper content is treated as a solver result unless a saved response exists.",
        "- Incomplete HTTP responses, absent result receipts, unclosed event steps, missing `solver_done.json`, and excluded runtime home/cache/config directories are audit gaps. They are not silently classified as successful or failed solves.",
        "",
        "## Scope limits",
        "",
        "The plan records `query_labels_deployed=false` and `query_outputs_on_remote=false`. This audit does not read query gold labels, prediction values, score files, or hidden-test outputs. It uses only training-pair verifier observations saved in model-facing traces and host training metadata with prediction/score fields omitted. No active run, server, bundle, task data, or prediction file was changed, and no promotion decision is made.",
        "",
        f"Report: `{REPORT_PATH}`  ",
        f"Coverage: `{COVERAGE_PATH}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    plan = load_json(PLAN, {}) or {}
    planned = list(plan.get("task_ids") or [])
    task_ids = sorted(planned)[:15]
    if len(task_ids) != 15 or len(set(task_ids)) != 15:
        raise RuntimeError("frozen panel does not contain 15 unique lexicographic IDs")
    scratch_manifest = load_json(ARCH / "SCRATCH_SHA256_MANIFEST.json", {}) or {}
    sqlite_manifest = load_json(ARCH / "SQLITE_SHA256_MANIFEST.json", {}) or {}
    http_manifest = load_json(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json", {}) or {}
    archive_manifests = {
        "scratch": {"path": str(ARCH / "SCRATCH_SHA256_MANIFEST.json"), "sha256": sha_path(ARCH / "SCRATCH_SHA256_MANIFEST.json"), "file_count": scratch_manifest.get("file_count"), "total_bytes": scratch_manifest.get("total_bytes")},
        "sqlite": {"path": str(ARCH / "SQLITE_SHA256_MANIFEST.json"), "sha256": sha_path(ARCH / "SQLITE_SHA256_MANIFEST.json"), "file_count": sqlite_manifest.get("file_count"), "total_bytes": sqlite_manifest.get("total_bytes")},
        "http": {"path": str(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json"), "sha256": sha_path(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json"), "file_count": http_manifest.get("file_count"), "total_bytes": http_manifest.get("total_bytes")},
    }
    event_meta, unique_events, task_sessions = event_inventory(task_ids)
    http_meta, http_rows, unassigned_http = http_inventory(task_ids, task_sessions, http_manifest)
    db_rows: dict[str, dict[str, Any] | None] = {}
    for task_id in task_ids:
        db_rows[task_id] = db_task_summary(task_id, sqlite_manifest)
    host_meta, host_rows = host_record_summary(task_ids)
    task_rows = [
        task_aggregate(task_id, unique_events, event_meta["event_file_occurrences"], sorted(http_rows.get(task_id, []), key=lambda row: row.get("sequence") or 0), db_rows[task_id], host_rows.get(task_id, []))
        for task_id in task_ids
    ]
    run_status = load_json(EVAL / "BUDGET_RESULT.json", {}) or {}
    scope = {
        "assigned_task_ids": task_ids,
        "frozen_task_ids_lexicographic_source": "PLAN.json task_ids sorted bytewise/ASCII",
        "panel": plan.get("panel"),
        "challenge_sha256": plan.get("challenge_sha256"),
        "task_order_seed": plan.get("task_order_seed"),
        "plan_sha256": sha_path(PLAN),
        "visible_sjf_job_order": plan.get("job_order"),
        "visible_sjf_job_order_rank": {task_id: index + 1 for index, task_id in enumerate(plan.get("job_order_expected_task_ids") or []) if task_id in task_ids},
        "missing_assigned_task_ids": [row["task_id"] for row in task_rows if row["status"] != "captured"],
    }
    # Verify that the seeded archive's sealed file inventories agree with the
    # files used for the assigned task set without opening excluded runtime dirs.
    assigned_scratch_manifest_files = [entry for entry in scratch_manifest.get("files", []) if any(str(entry.get("path", "")).startswith(f"scratch_{task_id}/") for task_id in task_ids)]
    assigned_sqlite_manifest_files = [entry for entry in sqlite_manifest.get("files", []) if any(str(entry.get("path", "")).startswith(f"scratch_{task_id}/") for task_id in task_ids)]
    receipt = {
        "schema": "opencode-visible-sjf-seed2-trace-audit-v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_id": RUN_ID,
        "report_path": str(REPORT_PATH),
        "coverage_path": str(COVERAGE_PATH),
        "scope": scope,
        "provenance": {
            "archive_resolution_receipt": str(ARCHIVE_RECEIPT),
            "plan": str(PLAN),
            "archive": str(ARCH),
            "scratch_archive": str(SCRATCH),
            "sqlite_archive": str(SQLITE),
            "http_archive": str(HTTP),
            "eval_root": str(EVAL),
            "source_remote_run": plan.get("remote_output"),
        },
        "archive_manifests": archive_manifests,
        "archive_integrity": {
            "capture_integrity": load_json(ARCH / "CAPTURE_INTEGRITY.json", {}),
            "scratch_missing_task_ids": scratch_manifest.get("missing_task_ids"),
            "sqlite_missing_task_ids": sqlite_manifest.get("missing_task_ids"),
            "assigned_scratch_manifest_files": assigned_scratch_manifest_files,
            "assigned_sqlite_manifest_files": assigned_sqlite_manifest_files,
        },
        "scope_limits": {
            "query_labels_read": False,
            "query_outputs_read": False,
            "score_files_read": False,
            "prediction_values_read": False,
            "training_test_inputs_used": False,
            "remote_mutation": False,
            "promotion_claim": False,
            "sealed_sqlite_opened": False,
            "sqlite_access_mode": "writable disposable copy only",
            "host_records_prediction_and_score_fields_omitted": True,
        },
        "sqlite_audit_process": {
            "sealed_db_triples_copied_before_open": True,
            "present_assigned_db_count": sum(value is not None for value in db_rows.values()),
            "missing_assigned_db_task_ids": [task_id for task_id, value in db_rows.items() if value is None],
            "integrity_checks": {task_id: value.get("integrity_check") if value else None for task_id, value in db_rows.items()},
            "copy_hash_matches": {task_id: value.get("copy_hash_matches") if value else None for task_id, value in db_rows.items()},
            "temporary_copies_disposed": True,
            "source_archive_opened_by_sqlite": False,
        },
        "http_inventory": http_meta,
        "event_inventory": event_meta,
        "unassigned_http_count": len(unassigned_http),
        "host_records": host_meta,
        "task_rows": task_rows,
        "run_status": run_status,
        "audit_interpretation": {
            "event_aliases": "Exact byte-identical event files are listed at every occurrence and parsed once per unique SHA-256; call IDs are retained.",
            "sqlite_reasoning": "Persisted reasoning/text/tool parts are represented by chronological hashes and bounded structural metadata from writable temporary copies.",
            "http_join": "Root requests join by exact session ID; helper requests join by helper journal timestamp and Python-urllib metadata; request/response payload bodies are not emitted.",
            "training_verifier": "tests.py observations are model-facing training-only diagnostics; host records are separate harness final-training metadata.",
            "censoring": "62593bfd is absent because it was rank 30 in visible-SJF order at the budget cutoff; absent artifact is censored never-admitted evidence, not solver failure.",
            "truncation": "Partial response prefixes, missing result receipts, unclosed event steps, and excluded runtime dirs remain explicit lower-bound/gap evidence.",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    COVERAGE_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    REPORT_PATH.write_text(render_report(receipt))
    print(json.dumps({
        "report": str(REPORT_PATH),
        "coverage": str(COVERAGE_PATH),
        "tasks": len(task_ids),
        "captured": sum(row["status"] == "captured" for row in task_rows),
        "missing_censored": scope["missing_assigned_task_ids"],
        "assigned_root_http": http_meta["assigned_root_count"],
        "assigned_helper_http": http_meta["assigned_helper_count"],
        "unique_events": event_meta["unique_event_content_count"],
        "db_present": sum(value is not None for value in db_rows.values()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
