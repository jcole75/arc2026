#!/usr/bin/env python3
"""Archive completed OpenCode RLM teacher trajectories for later distillation.

This is a read-only collector.  It never talks to the model, rewrites a solver,
or participates in checkpoint/scoring scheduling.  A task is eligible only when
its local terminal records cover every test index.  Native OpenCode SQLite data
is exported on the remote host inside one read transaction and filtered to the
recorded session IDs before it is streamed to the workstation.  Account,
credential, cache, config-home, and home tables/files are never copied.

The collector is intentionally safe to rerun.  Per-task files, manifests,
and receipts are immutable and content addressed; a COMPLETE.json marker is
published last.  An interrupted copy therefore leaves retryable files but no
false complete marker.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tarfile
import tempfile
import time
from typing import Any, Callable


DEFAULT_RUN_ID = "opencode_rlm_public_eval120_uncapped_20260907"
DEFAULT_SOURCE_RUN_ROOT = Path("/media/jcole75/8T/arc2026-runs") / DEFAULT_RUN_ID
DEFAULT_ARCHIVE_ROOT = DEFAULT_SOURCE_RUN_ROOT / "distillation_archive"
DEFAULT_REMOTE_RUN_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + DEFAULT_RUN_ID
DEFAULT_SSH_HOST = "ubuntu@192.222.56.189"
DEFAULT_SSH_KEY = "/home/jcole75/.ssh/tpu_key"

# These are the only native tables copied.  In particular, account,
# credential, permission, project, event, and todo tables stay out of the
# filtered database.  message/part data contains tool calls and source edits.
NATIVE_TABLES = ("session", "message", "part", "session_message", "session_input")
SAFE_SCRATCH_FILES = (
    "README.md",
    "arc_rlm_support.py",
    "arc_training_repl.py",
    "opencode.json",
    "rlm_config.json",
    "solver.py",
    "tests.py",
    "training_repl_journal.jsonl",
    "rlm_calls.jsonl",
    ".sandbox/opencode.events.jsonl",
    ".sandbox/opencode.raw.stdout",
    ".sandbox/solver.events.jsonl",
)
# The filtered key names remove host labels/solutions if a future records
# schema adds them, while retaining prediction attempts and token counts.
_SECRET_OR_LABEL_FIELD = re.compile(
    r"^(?:gold|solution|solutions|query_labels?|test_outputs?|test_solutions?)$"
    r"|(?:^|_)(?:gold|solution|solutions|query_labels|test_outputs)(?:_|$)",
    re.IGNORECASE,
)
_TASK_ID = re.compile(r"^[0-9a-f]{8}$")


class ArchiveError(RuntimeError):
    """A task could not be archived without weakening the receipt contract."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(unix: float | None = None) -> str:
    value = time.time() if unix is None else float(unix)
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _redact(value: Any) -> Any:
    """Remove explicit label/solution fields without changing model traces."""
    if isinstance(value, dict):
        return {
            str(key): _redact(item)
            for key, item in value.items()
            if not _SECRET_OR_LABEL_FIELD.search(str(key))
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def _read_json_stable(path: Path) -> tuple[Any, str] | None:
    try:
        raw1 = path.read_bytes()
        value = json.loads(raw1.decode("utf-8"))
        raw2 = path.read_bytes()
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if raw1 != raw2:
        return None
    return value, _sha256(raw1)


def _parse_stages(value: Any) -> Any:
    parsed = _jsonish(value)
    return parsed if isinstance(parsed, (dict, list)) else []


def _session_ids(rows: list[dict[str, Any]]) -> list[str]:
    found: set[str] = set()

    def visit(value: Any, key: str | None = None) -> None:
        if isinstance(value, dict):
            for name, item in value.items():
                lowered = str(name).lower()
                if lowered in ("session_id", "sessionid") and isinstance(item, str):
                    if item.startswith("ses_"):
                        found.add(item)
                visit(item, str(name))
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for row in rows:
        if isinstance(row.get("session_id"), str):
            found.add(row["session_id"])
        visit(_parse_stages(row.get("stages")))
    return sorted(found)


def _terminal_task_groups(records: dict[str, Any], challenges: dict[str, Any],
                          policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Return tasks whose records cover every query index exactly by presence."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records.get("records") or []:
        if isinstance(row, dict) and row.get("task_id"):
            grouped[str(row["task_id"])].append(row)
    allowed = policy.get("archive_task_ids") or list(challenges)
    result: list[dict[str, Any]] = []
    for raw_task_id in allowed:
        task_id = str(raw_task_id)
        if not _TASK_ID.fullmatch(task_id):
            continue
        challenge = challenges.get(task_id)
        expected = len(challenge.get("test") or []) if isinstance(challenge, dict) else 0
        rows = grouped.get(task_id, [])
        indices: set[int] = set()
        for row in rows:
            try:
                index = int(row.get("test_index"))
            except (TypeError, ValueError):
                continue
            if 0 <= index < expected:
                indices.add(index)
        if expected <= 0 or indices != set(range(expected)):
            continue
        result.append({
            "task_id": task_id,
            "expected_queries": expected,
            "indices": sorted(indices),
            "rows": rows,
            "session_ids": _session_ids(rows),
        })
    return result


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_immutable(path: Path, data: bytes) -> Path:
    """Publish a complete file at a new pathname without replacing an old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ArchiveError(f"immutable collision: {path}")
        return path
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise ArchiveError(f"immutable collision: {path}")
        else:
            _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def _publish_named(directory: Path, name: str, data: bytes) -> Path:
    """Use a stable name when identical, otherwise retain a hash-suffixed copy."""
    path = directory / name
    if path.exists():
        if not path.is_symlink() and path.read_bytes() == data:
            return path
        stem, suffix = path.stem, path.suffix
        path = directory / f"{stem}.{_sha256(data)[:16]}{suffix}"
    return _publish_immutable(path, data)


def _publish_json(path: Path, value: Any) -> Path:
    return _publish_immutable(path, _json_bytes(value))


def _safe_workspace_file(root: Path, relative: str) -> Path | None:
    """Resolve an allowlisted file without following a symlinked parent."""
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or not root.exists() or root.is_symlink():
        return None
    root_real = root.resolve()
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return None
        if current.exists():
            try:
                if current.resolve() != current:
                    return None
                current.resolve().relative_to(root_real)
            except (OSError, ValueError):
                return None
    return current


def _copy_local_file(source: Path, directory: Path, name: str) -> Path | None:
    try:
        if not source.is_file() or source.is_symlink():
            return None
        data = source.read_bytes()
    except OSError:
        return None
    return _publish_named(directory, name, data)


def _create_filtered_sqlite(source_path: Path, session_ids: list[str],
                            task_id: str, captured_utc: str) -> tuple[bytes, dict[str, Any]]:
    """Make a filtered SQLite database from a local native OpenCode DB."""
    if not source_path.is_file():
        raise ArchiveError(f"native database unavailable: {source_path}")
    source = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True, timeout=15)
    source.row_factory = None
    source.execute("PRAGMA query_only=ON")
    source.execute("BEGIN")
    source_integrity = source.execute("PRAGMA quick_check").fetchone()[0]
    if source_integrity != "ok":
        raise ArchiveError(f"native database quick_check={source_integrity!r}")
    temporary_name = None
    try:
        schemas: list[tuple[str, str, list[str], list[tuple[Any, ...]]]] = []
        for table in NATIVE_TABLES:
            found = source.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not found or not found[0]:
                continue
            columns = [row[1] for row in source.execute(f'PRAGMA table_info("{table}")')]
            if not columns:
                continue
            if table == "session":
                key_column = "id"
            else:
                key_column = "session_id"
            placeholders = ",".join("?" for _ in session_ids)
            if session_ids:
                query = (f'SELECT * FROM "{table}" WHERE "{key_column}" '
                         f"IN ({placeholders}) ORDER BY rowid")
                rows = list(source.execute(query, session_ids))
            else:
                rows = []
            schemas.append((table, found[0], columns, rows))

        descriptor, temporary_name = tempfile.mkstemp(prefix=".filtered-opencode-", suffix=".sqlite3")
        os.close(descriptor)
        target = sqlite3.connect(temporary_name)
        target.execute("PRAGMA journal_mode=DELETE")
        target.execute("PRAGMA foreign_keys=OFF")
        for table, schema, columns, rows in schemas:
            target.execute(schema)
            if rows:
                placeholders = ",".join("?" for _ in columns)
                target.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', rows)
        target.execute(
            "CREATE TABLE archive_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        metadata = {
            "schema": "opencode-rlm-filtered-native-v1",
            "task_id": task_id,
            "session_ids": session_ids,
            "captured_utc": captured_utc,
            "source_tables": [table for table, *_ in schemas],
        }
        target.executemany(
            "INSERT INTO archive_metadata(key,value) VALUES (?,?)",
            [(key, json.dumps(value, sort_keys=True, separators=(",", ":")))
             for key, value in metadata.items()],
        )
        target.commit()
        target.execute("VACUUM")
        target.close()
        data = Path(temporary_name).read_bytes()
        details = {
            "source_integrity": source_integrity,
            "tables": {table: len(rows) for table, _, _, rows in schemas},
            "session_ids": session_ids,
            "sha256": _sha256(data),
            "size": len(data),
        }
        return data, details
    finally:
        source.close()
        if temporary_name:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


# The remote helper is embedded and receives only a base64 JSON request.  It
# never traverses .cache/.config/.home and never writes under the run root.
_REMOTE_EXPORT_SOURCE = r'''import base64, hashlib, json, os, sqlite3, tempfile, time
from pathlib import Path
REQUEST = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
TABLES = ("session", "message", "part", "session_message", "session_input")
SAFE_FILES = ("README.md", "arc_rlm_support.py", "arc_training_repl.py", "opencode.json", "rlm_config.json", "solver.py", "tests.py", "training_repl_journal.jsonl", "rlm_calls.jsonl", ".sandbox/opencode.events.jsonl", ".sandbox/opencode.raw.stdout", ".sandbox/solver.events.jsonl")
def digest(data): return hashlib.sha256(data).hexdigest()
def main():
    db_requested = Path(REQUEST["db_path"])
    scratch_requested = Path(REQUEST["scratch_path"])
    if scratch_requested.is_symlink() or not scratch_requested.is_dir():
        raise RuntimeError("scratch workspace is missing or symlinked")
    scratch = scratch_requested.resolve()
    try:
        db_rel = db_requested.relative_to(scratch_requested)
    except ValueError:
        raise RuntimeError("native database is outside scratch workspace")
    current = scratch_requested
    for part in db_rel.parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError("native database path contains a symlinked parent")
        if current.exists():
            try:
                current.resolve().relative_to(scratch)
            except ValueError:
                raise RuntimeError("native database path escapes scratch workspace")
    db = current
    sessions = [str(x) for x in REQUEST.get("session_ids", [])]
    task_id = str(REQUEST["task_id"])
    captured = str(REQUEST["captured_utc"])
    if not db.is_file() or db.is_symlink():
        raise RuntimeError("native database unavailable or symlinked: " + str(db))
    source = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True, timeout=15)
    source.execute("PRAGMA query_only=ON")
    source.execute("BEGIN")
    source_integrity = source.execute("PRAGMA quick_check").fetchone()[0]
    if source_integrity != "ok":
        raise RuntimeError("native database quick_check=" + repr(source_integrity))
    schemas = []
    try:
        for table in TABLES:
            found = source.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if not found or not found[0]: continue
            columns = [row[1] for row in source.execute('PRAGMA table_info("' + table + '")')]
            if not columns: continue
            key = "id" if table == "session" else "session_id"
            rows = []
            if sessions:
                marks = ",".join("?" for _ in sessions)
                rows = list(source.execute('SELECT * FROM "' + table + '" WHERE "' + key + '" IN (' + marks + ') ORDER BY rowid', sessions))
            schemas.append((table, found[0], columns, rows))
        fd, target_name = tempfile.mkstemp(prefix=".filtered-opencode-", suffix=".sqlite3")
        os.close(fd)
        target = sqlite3.connect(target_name)
        target.execute("PRAGMA journal_mode=DELETE")
        target.execute("PRAGMA foreign_keys=OFF")
        for table, schema, columns, rows in schemas:
            target.execute(schema)
            if rows:
                marks = ",".join("?" for _ in columns)
                target.executemany('INSERT INTO "' + table + '" VALUES (' + marks + ')', rows)
        target.execute("CREATE TABLE archive_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        info = {"schema":"opencode-rlm-filtered-native-v1", "task_id":task_id, "session_ids":sessions, "captured_utc":captured, "source_tables":[x[0] for x in schemas]}
        target.executemany("INSERT INTO archive_metadata(key,value) VALUES (?,?)", [(k,json.dumps(v,sort_keys=True,separators=(",",":"))) for k,v in info.items()])
        target.commit(); target.execute("VACUUM"); target.close()
        data = Path(target_name).read_bytes()
        files = {}
        for rel in SAFE_FILES:
            path = scratch / rel
            try:
                rel_path = Path(rel)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    continue
                current_file = scratch
                safe = True
                for part in rel_path.parts:
                    current_file = current_file / part
                    if current_file.is_symlink():
                        safe = False
                        break
                    if current_file.exists():
                        try:
                            current_file.resolve().relative_to(scratch)
                        except ValueError:
                            safe = False
                            break
                if safe and current_file.is_file() and not current_file.is_symlink():
                    value = current_file.read_bytes()
                    files[rel] = {"sha256":digest(value), "size":len(value), "data_b64":base64.b64encode(value).decode("ascii")}
            except (OSError, ValueError):
                pass
        result = {"ok":True, "sqlite_b64":base64.b64encode(data).decode("ascii"), "sqlite_sha256":digest(data), "sqlite_size":len(data), "source_integrity":source_integrity, "tables":{x[0]:len(x[3]) for x in schemas}, "files":files}
        print(json.dumps(result,separators=(",",":")))
        Path(target_name).unlink(missing_ok=True)
    finally:
        source.close()
def fail(exc):
    print(json.dumps({"ok":False,"error":type(exc).__name__ + ": " + str(exc)},separators=(",",":")))
    raise SystemExit(1)
try: main()
except Exception as exc: fail(exc)
'''


def _remote_export(ssh_host: str, ssh_key: str, db_path: str,
                   scratch_path: str, session_ids: list[str], task_id: str,
                   captured_utc: str, timeout: float = 180.0) -> dict[str, Any]:
    request = {
        "db_path": db_path,
        "scratch_path": scratch_path,
        "session_ids": session_ids,
        "task_id": task_id,
        "captured_utc": captured_utc,
    }
    encoded = base64.b64encode(_json_bytes(request)).decode("ascii")
    source = _REMOTE_EXPORT_SOURCE.replace("__PAYLOAD__", encoded)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if ssh_key:
        command += ["-i", ssh_key]
    command += [ssh_host, "python3", "-"]
    completed = subprocess.run(command, input=source.encode("utf-8"),
                               capture_output=True, timeout=timeout, check=False)
    try:
        response = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        stderr = completed.stderr.decode("utf-8", "replace")[-1000:]
        raise ArchiveError(f"remote export protocol failed: {exc}; stderr={stderr}") from exc
    if not response.get("ok"):
        raise ArchiveError(str(response.get("error") or "remote export failed"))
    response["sqlite_bytes"] = base64.b64decode(response.pop("sqlite_b64"))
    for value in (response.get("files") or {}).values():
        value["data"] = base64.b64decode(value.pop("data_b64"))
    return response


def _record_payload(task: dict[str, Any], source_records_sha: str,
                    run_metadata: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    return _redact({
        "schema": "opencode-rlm-distillation-task-records-v1",
        "task_id": task["task_id"],
        "expected_queries": task["expected_queries"],
        "terminal_indices": task["indices"],
        "source_records_sha256": source_records_sha,
        "policy_sha256": _sha256(_json_bytes(policy)),
        "records": task["rows"],
        "run_metadata": run_metadata,
    })


def _write_evidence(task_dir: Path, task: dict[str, Any], source_records_sha: str,
                    run_metadata: dict[str, Any], policy: dict[str, Any],
                    remote_files: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Write model-facing evidence and return manifest file descriptors."""
    files: list[tuple[str, bytes]] = []
    rows = task["rows"]
    files.append(("records.json", _json_bytes(_record_payload(task, source_records_sha,
                                                              run_metadata, policy))))
    files.append(("metadata.json", _json_bytes(_redact({
        "schema": "opencode-rlm-distillation-task-metadata-v1",
        "run_metadata": run_metadata,
        "policy_sha256": _sha256(_json_bytes(policy)),
        "task_content_sha256": policy.get("task_content_sha256", {}).get(task["task_id"]),
        "task_id": task["task_id"],
        "expected_queries": task["expected_queries"],
        "terminal_indices": task["indices"],
        "session_ids": task["session_ids"],
    }))))

    def values(name: str) -> dict[str, Any]:
        return {str(row.get("test_index")): _redact(row.get(name))
                for row in rows if row.get(name) is not None}

    prompts = values("prompt")
    reasoning = values("reasoning")
    if prompts:
        files.append(("prompts.json", _json_bytes(prompts)))
        first = next(iter(prompts.values()))
        if isinstance(first, str):
            files.append(("prompt.txt", first.encode("utf-8")))
    if reasoning:
        files.append(("reasoning.json", _json_bytes(reasoning)))
        first = next(iter(reasoning.values()))
        if isinstance(first, str):
            files.append(("reasoning.txt", first.encode("utf-8")))

    for output_name, fields in (
        ("model_outputs.json", ("content", "precommit_answer", "final_candidate_generation")),
        ("tool_trace.json", ("tool_trace", "stages")),
        ("verifier_feedback.json", ("host_execution_feedback", "audit", "training_ok_final",
                                     "training_verified", "source_written", "error")),
        ("usage.json", ("usage",)),
        ("settings.json", ("settings",)),
        ("rlm.json", ("rlm",)),
    ):
        payload = {}
        for row in rows:
            index = str(row.get("test_index"))
            entry = {field: _redact(_jsonish(row.get(field))) for field in fields
                     if row.get(field) is not None}
            if entry:
                payload[index] = entry
        if payload:
            files.append((output_name, _json_bytes(payload)))

    # Preserve both the final source and any initial source snapshots.  Native
    # parts remain the authoritative source revision history.
    final_sources = [row.get("solver_source_final") for row in rows
                     if isinstance(row.get("solver_source_final"), str) and row["solver_source_final"]]
    initial_sources = [row.get("solver_source_initial") for row in rows
                       if isinstance(row.get("solver_source_initial"), str) and row["solver_source_initial"]]
    if final_sources:
        files.append(("solver_final.py", final_sources[0].encode("utf-8")))
    if initial_sources:
        files.append(("solver_initial.py", initial_sources[0].encode("utf-8")))

    descriptors: list[dict[str, Any]] = []
    for name, data in files:
        published = _publish_named(task_dir, name, data)
        descriptors.append({"path": published.relative_to(task_dir).as_posix(),
                            "sha256": _sha256(data), "size": len(data),
                            "kind": "evidence"})

    # Prefer the remote copy so source/journal and native DB share a snapshot;
    # use the already synced local file only as a fallback.
    for rel, item in (remote_files or {}).items():
        safe = Path(rel)
        if safe.is_absolute() or ".." in safe.parts or rel.startswith(".home/"):
            continue
        destination = Path("native-files") / safe
        published = _publish_named(task_dir, destination.as_posix(), item["data"])
        descriptors.append({"path": published.relative_to(task_dir).as_posix(),
                            "sha256": _sha256(item["data"]), "size": len(item["data"]),
                            "kind": "native-workspace-file", "source": rel})
    return descriptors


def _build_deterministic_tar(task_dir: Path, descriptors: list[dict[str, Any]]) -> bytes:
    """Pack only the manifest-listed payload files with stable tar metadata."""
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for descriptor in sorted(descriptors, key=lambda item: item["path"]):
            relative = str(descriptor["path"])
            source = task_dir / relative
            if not source.is_file() or source.is_symlink():
                raise ArchiveError(f"tar payload disappeared: {relative}")
            data = source.read_bytes()
            if _sha256(data) != descriptor["sha256"]:
                raise ArchiveError(f"tar payload changed while archiving: {relative}")
            info = tarfile.TarInfo(relative)
            info.size = len(data)
            info.mode = 0o600
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


def _evidence_classification(rows: list[dict[str, Any]], native: dict[str, Any],
                             task_id: str, policy: dict[str, Any]) -> dict[str, Any]:
    """Describe retained evidence, never approve examples for model training.

    A scoped native export is not proof of complete provider-token accounting.
    Retention membership is only permission to consider an item in a later,
    separately audited dataset; it is not a quality or overlap approval.
    """
    flags = []
    for row in rows:
        audit = _jsonish(row.get("audit"))
        flag = audit.get("protocol_clean") if isinstance(audit, dict) else None
        flags.append(flag if isinstance(flag, bool) else None)
    protocol = ("unclean" if False in flags else
                "clean" if flags and all(flag is True for flag in flags) else "unknown")
    native_present = (native.get("status") == "complete"
                      and native.get("source_integrity") == "ok"
                      and (native.get("tables") or {}).get("message", 0) > 0
                      and (native.get("tables") or {}).get("part", 0) > 0)
    reserved = set(policy.get("excluded_from_future_training_ids") or [])
    for ids in (policy.get("reserved_panels") or {}).values():
        reserved.update(ids)
    potential = (task_id in (policy.get("potential_training_task_ids") or [])
                 and task_id not in reserved)
    reasons = []
    if not potential:
        reasons.append("reserved_or_not_in_potential_training_split")
    if protocol != "clean":
        reasons.append("protocol_" + protocol)
    if not native_present:
        reasons.append("native_trace_unavailable")
    reasons.append("dataset_quality_and_content_overlap_review_pending")
    return {
        "trace_completeness": "scoped_native" if native_present else "records_only",
        "protocol_status": protocol,
        "potential_training_split_member": potential,
        "source_training_eligible": False,
        "training_ineligibility_reasons": reasons,
    }


def _existing_classification(task_dir: Path, policy: dict[str, Any],
                             cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """Project old receipts without modifying their immutable evidence."""
    marker = json.loads((task_dir / "COMPLETE.json").read_text())
    cache_key = str(task_dir)
    identity = (marker["receipt_sha256"], _sha256(_json_bytes(policy)))
    if cache is not None and cache_key in cache and cache[cache_key][0] == identity:
        return dict(cache[cache_key][1])
    receipt = json.loads((task_dir / marker["receipt_path"]).read_text())
    manifest = json.loads((task_dir / receipt["manifest_path"]).read_text())
    # Use the manifest-bound record snapshot, never the mutable live records.
    record_file = next(item["path"] for item in manifest["files"]
                       if Path(item["path"]).name == "records.json"
                       or Path(item["path"]).name.startswith("records."))
    rows = json.loads((task_dir / record_file).read_text())["records"]
    classification = {**_evidence_classification(rows, receipt.get("native_export") or {},
                                                 task_dir.name, policy),
                      "classification_basis": "manifest_bound_archived_records_and_native_receipt",
                      "receipt_sha256": marker["receipt_sha256"]}
    if cache is not None:
        cache[cache_key] = (identity, dict(classification))
    return classification


def _archive_complete(task_dir: Path, verified_cache: dict[str, str] | None = None) -> bool:
    """Require marker plus every hash; cache verified immutable markers in watch mode."""
    marker_path = task_dir / "COMPLETE.json"
    marker_pair = _read_json_stable(marker_path)
    if not marker_pair:
        return False
    marker, marker_raw_sha = marker_pair
    if not isinstance(marker, dict) or marker.get("status") != "complete":
        return False
    cache_key = str(task_dir)
    if verified_cache is not None and verified_cache.get(cache_key) == marker_raw_sha:
        return True

    def safe_path(relative: Any) -> Path | None:
        if not isinstance(relative, str):
            return None
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            return None
        path = task_dir / rel
        try:
            path.resolve(strict=False).relative_to(task_dir.resolve())
        except (OSError, ValueError):
            return None
        return path

    receipt = safe_path(marker.get("receipt_path"))
    if receipt is None or receipt.is_symlink() or not receipt.is_file():
        return False
    try:
        receipt_data = receipt.read_bytes()
    except OSError:
        return False
    if _sha256(receipt_data) != marker.get("receipt_sha256"):
        return False
    try:
        receipt_value = json.loads(receipt_data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError):
        return False
    if not isinstance(receipt_value, dict) or receipt_value.get("status") != "complete":
        return False
    if receipt_value.get("query_labels_or_solutions_copied") is not False:
        return False

    manifest = safe_path(receipt_value.get("manifest_path"))
    if manifest is None or manifest.is_symlink() or not manifest.is_file():
        return False
    try:
        manifest_data = manifest.read_bytes()
    except OSError:
        return False
    manifest_hash = _sha256(manifest_data)
    if manifest_hash != receipt_value.get("manifest_sha256") or manifest_hash != marker.get("manifest_sha256"):
        return False
    try:
        manifest_value = json.loads(manifest_data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError):
        return False
    if not isinstance(manifest_value, dict) or manifest_value.get("query_labels_or_solutions_copied") is not False:
        return False
    if any("evidence_classification" in value for value in (marker, receipt_value, manifest_value)):
        classification = manifest_value.get("evidence_classification")
        if (not isinstance(classification, dict)
                or marker.get("evidence_classification") != classification
                or receipt_value.get("evidence_classification") != classification
                or classification.get("source_training_eligible") is not False):
            return False
    descriptors = manifest_value.get("files") or []
    descriptor_hashes = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            return False
        path = safe_path(descriptor.get("path"))
        if path is None or path.is_symlink() or not path.is_file():
            return False
        try:
            data = path.read_bytes()
        except OSError:
            return False
        if _sha256(data) != descriptor.get("sha256") or len(data) != descriptor.get("size"):
            return False
        descriptor_hashes[descriptor["path"]] = descriptor["sha256"]
    if receipt_value.get("files_sha256") != descriptor_hashes:
        return False
    tar_info = manifest_value.get("trajectory_tar") or receipt_value.get("trajectory_tar")
    if not isinstance(tar_info, dict):
        return False
    tar = safe_path(tar_info.get("path"))
    if tar is None or tar.is_symlink() or not tar.is_file():
        return False
    try:
        tar_data = tar.read_bytes()
    except OSError:
        return False
    valid = (_sha256(tar_data) == tar_info.get("sha256")
             and len(tar_data) == tar_info.get("size")
             and receipt_value.get("trajectory_tar") == tar_info)
    if valid and verified_cache is not None:
        verified_cache[cache_key] = marker_raw_sha
    return valid


def archive_task(task: dict[str, Any], source_records_sha: str,
                 source_run_root: Path, remote_run_root: str, archive_root: Path,
                 run_metadata: dict[str, Any], policy: dict[str, Any],
                 ssh_host: str, ssh_key: str,
                 exporter: Callable[..., dict[str, Any]] | None = None,
                 verified_cache: dict[str, str] | None = None,
                 classification_cache: dict[str, Any] | None = None) -> dict[str, Any]:
    task_id = task["task_id"]
    task_dir = archive_root / "tasks" / task_id
    if _archive_complete(task_dir, verified_cache):
        return {"task_id": task_id, "status": "skipped", "reason": "complete marker",
                **_existing_classification(task_dir, policy, classification_cache)}
    captured_utc = _utc()
    scratch_remote = f"{remote_run_root}/pilot/scratch/scratch_{task_id}"
    db_remote = f"{scratch_remote}/.local/share/opencode/opencode.db"
    if exporter is None:
        exporter = _remote_export
    if task["session_ids"]:
        result = exporter(ssh_host, ssh_key, db_remote, scratch_remote,
                          task["session_ids"], task_id, captured_utc)
        native_data = result["sqlite_bytes"]
        table_counts = result.get("tables") or {}
        if result.get("source_integrity") != "ok":
            raise ArchiveError(f"native database integrity={result.get('source_integrity')!r}")
        if table_counts.get("message", 0) <= 0 or table_counts.get("part", 0) <= 0:
            raise ArchiveError("native export has no scoped message/part rows")
        native_details = {
            "status": "complete",
            "source_integrity": result.get("source_integrity"),
            "sha256": _sha256(native_data),
            "size": len(native_data),
            "tables": table_counts,
            "session_ids": task["session_ids"],
        }
        remote_files = result.get("files") or {}
    else:
        # A terminal failure before OpenCode created a session still gets its
        # record/evidence, but is explicitly marked without a native DB.
        native_data = None
        native_details = {"status": "not_available", "reason": "no recorded native session"}
        remote_files = {}

    task_dir.mkdir(parents=True, exist_ok=True)
    descriptors = _write_evidence(task_dir, task, source_records_sha,
                                  run_metadata, policy, remote_files)
    if native_data is not None:
        native_name = f"native/native.{_sha256(native_data)}.sqlite3"
        native_path = _publish_immutable(task_dir / native_name, native_data)
        descriptors.append({"path": native_path.relative_to(task_dir).as_posix(),
                            "sha256": _sha256(native_data), "size": len(native_data),
                            "kind": "filtered-native-sqlite"})

    tar_data = _build_deterministic_tar(task_dir, descriptors)
    tar_hash = _sha256(tar_data)
    tar_path = _publish_immutable(task_dir / f"trajectory.{tar_hash}.tar", tar_data)

    classification = _evidence_classification(task["rows"], native_details, task_id, policy)
    manifest = {
        "schema": "opencode-rlm-distillation-task-manifest-v1",
        "run_id": run_metadata.get("run_id"),
        "task_id": task_id,
        "task_content_sha256": (policy.get("task_content_sha256") or {}).get(task_id),
        "expected_queries": task["expected_queries"],
        "terminal_indices": task["indices"],
        "record_count": len(task["rows"]),
        "source_records_sha256": source_records_sha,
        "session_ids": task["session_ids"],
        "native_export": native_details,
        "evidence_classification": classification,
        "files": sorted(descriptors, key=lambda item: item["path"]),
        "trajectory_tar": {"path": tar_path.relative_to(task_dir).as_posix(),
                           "sha256": tar_hash, "size": len(tar_data)},
        "captured_utc": captured_utc,
        "query_labels_or_solutions_copied": False,
    }
    manifest_data = _json_bytes(manifest)
    manifest_hash = _sha256(manifest_data)
    manifest_path = _publish_immutable(task_dir / f"manifest.{manifest_hash}.json", manifest_data)
    receipt = {
        "schema": "opencode-rlm-distillation-task-receipt-v1",
        "run_id": run_metadata.get("run_id"),
        "task_id": task_id,
        "status": "complete",
        "terminal_record": True,
        "evidence_classification": classification,
        "manifest_sha256": manifest_hash,
        "manifest_path": manifest_path.relative_to(task_dir).as_posix(),
        "files_sha256": {item["path"]: item["sha256"] for item in manifest["files"]},
        "trajectory_tar": manifest["trajectory_tar"],
        "native_export": native_details,
        "source_records_sha256": source_records_sha,
        "captured_utc": captured_utc,
        "query_labels_or_solutions_copied": False,
    }
    receipt_data = _json_bytes(receipt)
    receipt_hash = _sha256(receipt_data)
    receipt_path = _publish_immutable(task_dir / f"receipt.{receipt_hash}.json", receipt_data)
    marker = {
        "schema": "opencode-rlm-distillation-complete-v1",
        "status": "complete",
        "task_id": task_id,
        "manifest_sha256": manifest_hash,
        "receipt_sha256": receipt_hash,
        "receipt_path": receipt_path.relative_to(task_dir).as_posix(),
        "completed_utc": captured_utc,
        "evidence_classification": classification,
    }
    _publish_json(task_dir / "COMPLETE.json", marker)
    return {"task_id": task_id, "status": "archived", "files": len(manifest["files"]),
            "bytes": sum(item["size"] for item in manifest["files"]),
            "native_status": native_details["status"], "captured_utc": captured_utc,
            **classification}


def _write_run_index(archive_root: Path, run_metadata: dict[str, Any],
                     source_records_sha: str, results: list[dict[str, Any]]) -> None:
    archive_root.mkdir(parents=True, exist_ok=True)
    classification_counts: dict[str, dict[str, int]] = {}
    for field in ("trace_completeness", "protocol_status"):
        counts: dict[str, int] = {}
        for result in results:
            value = str(result.get(field, "unavailable"))
            counts[value] = counts.get(value, 0) + 1
        classification_counts[field] = counts
    index = {
        "schema": "opencode-rlm-distillation-run-index-v1",
        "run_id": run_metadata.get("run_id"),
        "generated_utc": _utc(),
        "source_records_sha256": source_records_sha,
        "query_labels_or_solutions_copied": False,
        "evidence_classification_counts": classification_counts,
        "source_training_eligible_count": sum(
            result.get("source_training_eligible") is True for result in results),
        "results": results,
    }
    # The index is a mutable convenience view; task receipts remain immutable.
    target = archive_root / "RUN_INDEX.json"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".RUN_INDEX.", suffix=".tmp",
                                                   dir=archive_root)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_json_bytes(index)); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary_name, target)
        _fsync_directory(archive_root)
    finally:
        try: os.unlink(temporary_name)
        except FileNotFoundError: pass


def run_once(control_root: Path, source_run_root: Path, remote_run_root: str,
             archive_root: Path, ssh_host: str, ssh_key: str,
             max_tasks: int | None = None,
             verified_cache: dict[str, str] | None = None,
             classification_cache: dict[str, Any] | None = None) -> dict[str, Any]:
    policy_path = control_root / "DISTILLATION_RETENTION_POLICY.json"
    if not policy_path.is_file():
        policy_path = archive_root / "RETENTION_POLICY.json"
    policy_pair = _read_json_stable(policy_path)
    if not policy_pair:
        raise ArchiveError(f"retention policy unavailable or changing: {policy_path}")
    policy, policy_raw_sha = policy_pair
    challenge_pair = _read_json_stable(control_root / "bundle/challenges.json")
    records_pair = _read_json_stable(source_run_root / "pilot/records.json")
    if not challenge_pair or not records_pair:
        raise ArchiveError("challenges or records unavailable/changing")
    challenges, _ = challenge_pair
    records, records_sha = records_pair
    if not isinstance(policy, dict) or not isinstance(challenges, dict) or not isinstance(records, dict):
        raise ArchiveError("invalid policy/challenges/records shape")
    tasks = _terminal_task_groups(records, challenges, policy)
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    run_metadata = {
        "schema": "opencode-rlm-distillation-run-metadata-v1",
        "run_id": policy.get("run_id", DEFAULT_RUN_ID),
        "source_records_sha256": records_sha,
        "retention_policy_sha256": policy_raw_sha,
        "archive_task_count": policy.get("archive_task_count"),
        "reserved_panel_exclusions": policy.get("excluded_from_future_training_count"),
        "potential_training_task_count": policy.get("potential_training_task_count"),
        "model_runtime_provenance": "see TEACHER_RUNTIME_PROVENANCE.json",
        "query_labels_or_solutions_copied": False,
    }
    archive_root.mkdir(parents=True, exist_ok=True)
    # Preserve the policy written by the coordinating root; only publish when
    # this worker is the first writer and the bytes agree.
    policy_destination = archive_root / "RETENTION_POLICY.json"
    policy_bytes = policy_path.read_bytes()
    if policy_destination.exists():
        if policy_destination.is_symlink() or policy_destination.read_bytes() != policy_bytes:
            raise ArchiveError(f"retention policy collision: {policy_destination}")
    else:
        _publish_immutable(policy_destination, policy_bytes)
    results: list[dict[str, Any]] = []
    for task in tasks:
        try:
            result = archive_task(task, records_sha, source_run_root, remote_run_root,
                                  archive_root, run_metadata, policy, ssh_host, ssh_key,
                                  verified_cache=verified_cache,
                                  classification_cache=classification_cache)
        except Exception as exc:  # One task must not block the rest of the run.
            result = {"task_id": task["task_id"], "status": "error",
                      "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
    # Keep the previous complete poll visible while this one is running. A
    # per-task replacement made reported coverage fall to one task at every
    # refresh, even though immutable task archives had not disappeared.
    _write_run_index(archive_root, run_metadata, records_sha, results)
    generation_exit_code = None
    try:
        generation_exit_code = int((source_run_root / "GENERATION_EXIT_CODE").read_text().strip())
    except (OSError, ValueError):
        pass
    return {
        "schema": "opencode-rlm-distillation-run-result-v1",
        "run_id": run_metadata["run_id"],
        "source_records_sha256": records_sha,
        "eligible_terminal_tasks": len(tasks),
        "required_archive_tasks": int(policy.get("archive_task_count") or 0),
        "source_terminal_marker": (source_run_root / "TERMINAL").exists(),
        "generation_exit_code": generation_exit_code,
        "results": results,
        "archive_root": str(archive_root),
    }


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-root", type=Path,
                        default=Path("eval_out") / DEFAULT_RUN_ID)
    parser.add_argument("--source-run-root", type=Path, default=DEFAULT_SOURCE_RUN_ROOT)
    parser.add_argument("--remote-run-root", default=DEFAULT_REMOTE_RUN_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--watch", action="store_true",
                        help="repeat until the source run has a TERMINAL marker")
    parser.add_argument("--interval-seconds", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = _args()
    verified_cache: dict[str, str] = {}
    classification_cache: dict[str, Any] = {}
    while True:
        try:
            result = run_once(args.control_root, args.source_run_root, args.remote_run_root,
                              args.archive_root, args.ssh_host, args.ssh_key, args.max_tasks,
                              verified_cache, classification_cache)
            print(json.dumps(result, indent=2, sort_keys=True))
        except Exception as exc:
            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                             indent=2, sort_keys=True))
            if not args.watch:
                return 1
            time.sleep(max(1.0, args.interval_seconds))
            continue
        if not args.watch:
            return 0
        terminal = bool(result.get("source_terminal_marker"))
        required = int(result.get("required_archive_tasks") or 0)
        eligible = int(result.get("eligible_terminal_tasks") or 0)
        errors = [item for item in result.get("results", [])
                  if item.get("status") == "error"]
        # A terminal source with partial records is reported as partial and
        # never presented as a successful complete archive.  If the source is
        # still live, keep polling for newly terminal tasks.
        if terminal and required > 0:
            if eligible >= required and not errors:
                return 0
            generation_exit = result.get("generation_exit_code")
            if generation_exit is not None and generation_exit != 0:
                # Preserve an explicit partial-source outcome without calling
                # it a complete archive.  A known source failure is terminal;
                # transient sync/export errors remain retryable below.
                print(json.dumps({
                    "status": "source_failed_partial",
                    "generation_exit_code": generation_exit,
                    "eligible_terminal_tasks": eligible,
                    "required_archive_tasks": required,
                    "errors": errors,
                }, indent=2, sort_keys=True))
                return 0
            # TERMINAL can race the final records sync.  Keep retrying until
            # all policy tasks are present and archived.
        time.sleep(max(1.0, args.interval_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
