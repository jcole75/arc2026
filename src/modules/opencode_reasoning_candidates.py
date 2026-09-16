"""Extract original Python candidates only from completed OpenCode messages.

This module neither executes code nor reads ARC labels. Callers must run any
verification and query execution outside the model workspace. Sealed databases
must be opened through ``disposable_database``; live readers use a short SQLite
transaction and accept only parts belonging to an observed completed message.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Callable
from typing import Iterator


FENCE = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*(?:\n|$)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


@contextmanager
def disposable_database(database: Path) -> Iterator[sqlite3.Connection]:
    """Read sealed DB/WAL bytes without letting SQLite touch their sidecars."""
    database = database.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="opencode-boundary-read-") as temporary:
        copied = Path(temporary) / database.name
        for suffix in ("", "-wal", "-shm"):
            original = database.with_name(database.name + suffix)
            if original.is_file():
                shutil.copyfile(original, copied.with_name(copied.name + suffix))
        connection = sqlite3.connect(copied)
        try:
            connection.execute("PRAGMA query_only=ON")
            yield connection
        finally:
            connection.close()


def _milliseconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) / 1000 if math.isfinite(value) and value > 0 else None


def complete_transforms(text: str, *, max_source_bytes: int = 200_000) -> list[dict]:
    """Keep complete fences verbatim; never assemble or repair source text."""
    result = []
    for index, match in enumerate(FENCE.finditer(text)):
        source = match.group(1)
        encoded = source.encode("utf-8")
        if len(encoded) > max_source_bytes:
            continue
        try:
            parsed = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if not any(isinstance(node, ast.FunctionDef) and node.name == "transform"
                   for node in parsed.body):
            continue
        result.append({
            "source": source,
            "source_sha256": hashlib.sha256(encoded).hexdigest(),
            "source_bytes": len(encoded),
            "fence_index": index,
            "fence_start": match.start(),
            "fence_end": match.end(),
        })
    return result


def completed_candidates(
    connection: sqlite3.Connection,
    *,
    session_ids: set[str],
    observed_unix: float,
    cutoff_unix: float,
    message_ids: set[str] | None = None,
) -> list[dict]:
    """Return candidates eligible at this observation, ordered without labels.

    Parent completion and part-end timestamps are both required. A part updated
    after its parent completion is rejected, since its final bytes do not prove
    what was available at that boundary. A live caller also supplies message IDs
    from its own event stream, so unrelated/helper sessions cannot enter silently.
    """
    if not math.isfinite(observed_unix) or not math.isfinite(cutoff_unix):
        raise ValueError("observation and cutoff must be finite")
    if not session_ids or message_ids == set() or observed_unix > cutoff_unix:
        return []
    placeholders = ",".join("?" for _ in session_ids)
    query = (
        "SELECT m.id,m.session_id,m.data,p.id,p.time_created,p.time_updated,p.data "
        "FROM message m JOIN part p ON p.message_id=m.id AND p.session_id=m.session_id "
        f"WHERE m.session_id IN ({placeholders}) "
        "ORDER BY m.time_created,m.id,p.time_created,p.id"
    )
    result = []
    for message_id, session_id, raw_message, part_id, created, updated, raw_part in connection.execute(
        query, sorted(session_ids)
    ):
        if message_ids is not None and message_id not in message_ids:
            continue
        try:
            message, part = json.loads(raw_message), json.loads(raw_part)
        except (TypeError, ValueError):
            continue
        if not isinstance(message, dict) or not isinstance(part, dict):
            continue
        message_time, part_time = message.get("time"), part.get("time")
        if not isinstance(message_time, dict) or not isinstance(part_time, dict):
            continue
        completed = _milliseconds(message_time.get("completed"))
        ended = _milliseconds(part_time.get("end"))
        part_updated = _milliseconds(updated)
        part_created = _milliseconds(created)
        if (message.get("role") != "assistant" or part.get("type") not in {"reasoning", "text"}
                or not isinstance(part.get("text"), str)
                or None in (completed, ended, part_updated, part_created)):
            continue
        if not (part_created <= ended <= completed <= observed_unix <= cutoff_unix
                and part_updated <= completed):
            continue
        for candidate in complete_transforms(part["text"]):
            result.append({
                **candidate,
                "message_id": message_id,
                "session_id": session_id,
                "part_id": part_id,
                "source_location": part["type"],
                "boundary_kind": "completed_message",
                "message_completed_unix": completed,
                "part_end_unix": ended,
                "part_updated_unix": part_updated,
                "observed_unix": observed_unix,
                "finish_reason": message.get("finish"),
            })
    return sorted(result, key=lambda row: (
        row["message_completed_unix"], row["message_id"], row["part_id"], row["fence_index"]
    ))


class CompletedCandidateObserver:
    """Observe a live stage event stream without stopping or prompting its model.

    Only ``step_finish`` message IDs emitted in this stage are eligible. A finish
    event can precede the DB completion write; pending IDs are retried. Sink return
    values never affect the model. Sink failures remain retryable until cutoff.
    """

    def __init__(self, database: Path, sink: Callable[[bytes, dict], object], *, cutoff_unix: float,
                 clock: Callable[[], float] | None = None):
        if not math.isfinite(cutoff_unix):
            raise ValueError("candidate observer requires a finite run cutoff")
        self.database = database
        self.sink = sink
        self.cutoff_unix = cutoff_unix
        self.clock = clock or time.time
        self.offset = 0
        self.fragment = b""
        self.pending: dict[str, str] = {}
        self.processed: set[str] = set()
        self.delivered: set[tuple[str, str, int]] = set()
        self.journal: list[dict] = []

    def poll(self, event_path: Path, *, observed_unix: float | None = None,
             stage_returned_at_observation: bool = False) -> None:
        now = self.clock() if observed_unix is None else observed_unix
        if now > self.cutoff_unix:
            return
        with event_path.open("rb") as stream:
            if event_path.stat().st_size < self.offset:
                raise ValueError("stage event stream was truncated; create a fresh stage observer")
            stream.seek(self.offset)
            raw = self.fragment + stream.read()
            self.offset = stream.tell()
        lines = raw.split(b"\n")
        self.fragment = lines.pop()
        for line in lines:
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(event, dict) or event.get("type") != "step_finish":
                continue
            part = event.get("part")
            if not isinstance(part, dict):
                continue
            message, session = part.get("messageID"), part.get("sessionID")
            event_time = _milliseconds(event.get("timestamp"))
            if (isinstance(message, str) and isinstance(session, str)
                    and session == event.get("sessionID") and message not in self.processed
                    and event_time is not None and event_time <= now):
                self.pending[message] = session
        if not self.pending or not self.database.is_file():
            return
        connection = sqlite3.connect(self.database.resolve().as_uri()+"?mode=ro", uri=True, timeout=0.05)
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            candidates = completed_candidates(connection, session_ids=set(self.pending.values()),
                message_ids=set(self.pending), observed_unix=now, cutoff_unix=self.cutoff_unix)
            finished = set()
            placeholders = ",".join("?" for _ in self.pending)
            for message, raw_message in connection.execute(
                f"SELECT id,data FROM message WHERE id IN ({placeholders})", sorted(self.pending)
            ):
                data = json.loads(raw_message)
                completed = _milliseconds((data.get("time") or {}).get("completed"))
                if completed is not None and completed <= now:
                    finished.add(message)
        finally:
            connection.close()
        for candidate in candidates:
            key = (candidate["message_id"], candidate["part_id"], candidate["fence_index"])
            if key in self.delivered:
                continue
            event = {k:v for k,v in candidate.items() if k != "source"}
            event.update(lifecycle_evidence="completed_message_in_live_stage",
                         stage_returned_at_observation=stage_returned_at_observation)
            if self.clock() > self.cutoff_unix:
                self.journal.append({**event,"enqueue_status":"skipped_run_cutoff"})
                continue
            try:
                self.sink(candidate["source"].encode(), dict(event))
            except Exception as exc:
                finished.discard(candidate["message_id"])
                self.journal.append({**event,"enqueue_status":"failed","error_type":type(exc).__name__})
            else:
                self.delivered.add(key)
                finished_unix = self.clock()
                self.journal.append({**event,"publication_finished_unix":finished_unix,
                    "enqueue_status":("accepted" if finished_unix <= self.cutoff_unix
                                      else "published_after_cutoff_ineligible")})
        self.processed.update(finished)
        for message in finished:
            self.pending.pop(message, None)
