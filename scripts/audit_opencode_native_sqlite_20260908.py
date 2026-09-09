#!/usr/bin/env python3
"""Read native OpenCode metadata from explicit per-task SQLite databases.

This is a label-safe, read-only audit. It opens each declared database with
SQLite mode=ro and PRAGMA query_only=ON. It parses only structural metadata
from message and part JSON: agent, role, finish reason, token counters,
timing, part type, and tool name. It never emits prompts, reasoning text,
tool inputs/outputs, query grids, or labels.

The task list is explicit on purpose. The script never discovers databases
by scanning a remote run directory, which makes the resulting per-task rows
auditable and prevents accidental cross-run aggregation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any


def _stats() -> dict[str, Any]:
    return {
        "messages": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens_field": 0,
        "missing_token_messages": 0,
        "timed_messages": 0,
        "wall_seconds_sum": 0.0,
        "finish_reasons": Counter(),
    }


def _add_message(stats: dict[str, Any], data: dict[str, Any]) -> None:
    stats["messages"] += 1
    stats["finish_reasons"][str(data.get("finish") or "missing")] += 1
    tokens = data.get("tokens")
    if isinstance(tokens, dict) and any(
        tokens.get(key) is not None for key in ("input", "output", "reasoning", "total")
    ):
        for source, target in (
            ("input", "input_tokens"),
            ("output", "output_tokens"),
            ("reasoning", "reasoning_tokens_field"),
        ):
            value = tokens.get(source)
            if isinstance(value, (int, float)):
                stats[target] += value
    else:
        stats["missing_token_messages"] += 1
    timing = data.get("time") or {}
    start, finish = timing.get("created"), timing.get("completed")
    if isinstance(start, (int, float)) and isinstance(finish, (int, float)) and finish >= start:
        stats["timed_messages"] += 1
        stats["wall_seconds_sum"] += (finish - start) / 1000.0


def _clean_stats(stats: dict[str, Any]) -> dict[str, Any]:
    result = dict(stats)
    result["finish_reasons"] = dict(result["finish_reasons"])
    result["wall_seconds_sum"] = round(float(result["wall_seconds_sum"]), 3)
    return result


def _read_db(database: Path, task_id: str, seen_session_ids: set[str]) -> dict[str, Any]:
    if database.is_symlink() or not database.is_file():
        raise FileNotFoundError(database)
    database = database.absolute()
    build = _stats()
    compaction = _stats()
    part_types: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    sessions: list[dict[str, Any]] = []
    message_count = 0
    part_count = 0
    last_message_created_unix = None
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        query_only = int(connection.execute("PRAGMA query_only").fetchone()[0])
        if query_only != 1:
            raise RuntimeError(f"SQLite query_only was not enabled: {database}")
        for row in connection.execute(
            "SELECT id, agent, model, cost, tokens_input, tokens_output, "
            "tokens_reasoning, tokens_cache_read, tokens_cache_write "
            "FROM session ORDER BY time_created, id"
        ):
            session_id, agent, model, cost, tokens_input, tokens_output, tokens_reasoning, cache_read, cache_write = row
            sessions.append({
                "session_id": session_id,
                "agent": agent,
                "model": model,
                "cost": cost,
                "tokens_input": tokens_input,
                "tokens_output": tokens_output,
                "tokens_reasoning": tokens_reasoning,
                "tokens_cache_read": cache_read,
                "tokens_cache_write": cache_write,
            })
            seen_session_ids.add(str(session_id))
        for _message_id, _session_id, time_created, raw in connection.execute(
            "SELECT id, session_id, time_created, data "
            "FROM message ORDER BY time_created, id"
        ):
            data = json.loads(raw)
            message_count += 1
            if isinstance(time_created, (int, float)):
                timestamp = float(time_created) / 1000.0
                last_message_created_unix = max(last_message_created_unix or timestamp, timestamp)
            if data.get("role") != "assistant":
                continue
            if data.get("agent") == "compaction":
                _add_message(compaction, data)
            else:
                _add_message(build, data)
        for _part_id, _message_id, _session_id, _time_created, raw in connection.execute(
            "SELECT id, message_id, session_id, time_created, data "
            "FROM part ORDER BY time_created, id"
        ):
            data = json.loads(raw)
            part_count += 1
            part_type = str(data.get("type") or "missing")
            part_types[part_type] += 1
            if part_type == "tool":
                tool_counts[str(data.get("tool") or "unknown")] += 1
    wal = database.with_name(database.name + "-wal")
    shm = database.with_name(database.name + "-shm")
    return {
        "task_id": task_id,
        "database": str(database),
        "database_bytes": database.stat().st_size,
        "wal": str(wal),
        "wal_bytes": wal.stat().st_size if wal.is_file() else None,
        "shm": str(shm),
        "shm_bytes": shm.stat().st_size if shm.is_file() else None,
        "sqlite_mode": "ro",
        "pragma_query_only": 1,
        "session_count": len(sessions),
        "sessions": sessions,
        "message_count": message_count,
        "part_count": part_count,
        "assistant_build": _clean_stats(build),
        "assistant_compaction": _clean_stats(compaction),
        "part_types": dict(part_types),
        "tool_counts": dict(tool_counts),
        "last_message_created_unix": last_message_created_unix,
    }


def _merge_stats(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in (
        "messages",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens_field",
        "missing_token_messages",
        "timed_messages",
    ):
        target[key] += source[key]
    target["wall_seconds_sum"] += source["wall_seconds_sum"]
    target["finish_reasons"].update(source["finish_reasons"])


def audit(root: Path, task_ids: Iterable[str]) -> dict[str, Any]:
    task_ids = list(task_ids)
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("explicit unique task IDs are required")
    observed_unix = time.time()
    rows = []
    seen_session_ids: set[str] = set()
    missing: list[str] = []
    build = _stats()
    compaction = _stats()
    part_types: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    session_cost_sum = 0.0
    session_tokens = Counter()
    for task_id in task_ids:
        database = root / f"scratch_{task_id}" / ".local/share/opencode/opencode.db"
        try:
            row = _read_db(database, task_id, seen_session_ids)
        except FileNotFoundError:
            missing.append(task_id)
            continue
        rows.append(row)
        _merge_stats(build, row["assistant_build"])
        _merge_stats(compaction, row["assistant_compaction"])
        for key, value in row["part_types"].items():
            part_types[key] += value
        for key, value in row["tool_counts"].items():
            tool_counts[key] += value
        for session in row["sessions"]:
            session_cost_sum += float(session.get("cost") or 0.0)
            for key, source in (
                ("input", "tokens_input"),
                ("output", "tokens_output"),
                ("reasoning", "tokens_reasoning"),
                ("cache_read", "tokens_cache_read"),
                ("cache_write", "tokens_cache_write"),
            ):
                session_tokens[key] += int(session.get(source) or 0)
    for stats in (build, compaction):
        stats["wall_seconds_sum"] = round(stats["wall_seconds_sum"], 3)
        stats["finish_reasons"] = dict(stats["finish_reasons"])
    return {
        "schema": "opencode-native-sqlite-audit-v1",
        "generated_utc": datetime.fromtimestamp(observed_unix, timezone.utc).isoformat(),
        "observed_unix": observed_unix,
        "scope": {
            "database_root": str(root),
            "explicit_task_ids": task_ids,
            "database_count": len(rows),
            "missing_task_ids": missing,
            "unique_session_count": len(seen_session_ids),
            "sqlite_mode": "ro",
            "pragma_query_only": 1,
            "wal_files_copied": False,
            "raw_prompt_or_part_text_read": False,
            "query_labels_read": False,
        },
        "aggregate": {
            "session_cost_sum": session_cost_sum,
            "session_token_counters": dict(session_tokens),
            "assistant_build": build,
            "assistant_compaction": compaction,
            "part_types": dict(part_types),
            "tool_counts": dict(tool_counts),
        },
        "per_task": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task-id", action="append", dest="task_ids", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.task_ids)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
