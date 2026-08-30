from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .db import connect, initialize


DEFAULT_DB = Path("artifacts/submission_dashboard/submissions.sqlite")
CODEX_HOME = Path.home() / ".codex"
KAGGLE_COMMAND = [
    "wsl.exe", "-d", "Ubuntu-24.04", "--",
    "/home/jcole75/.local/bin/kaggle", "competitions", "submissions",
    "arc-prize-2026-arc-agi-2", "-v",
]
ISO_RE = re.compile(r"20\d\d-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)?")
REF_RE = re.compile(r"\b(?:ref(?:erence)?|submission\s+ref)\s*[`'\"]?(\d{8})\b", re.I)
STATUS_RE = re.compile(r"(?:SubmissionStatus\.)?(PENDING|COMPLETE|FAILED)\b", re.I)
SCORE_RE = re.compile(r"(?:public\s+)?score\s*(?:is|[:=])?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
BOUND_RE = re.compile(
    r"between\s+(?:approximately\s+|roughly\s+|about\s+)?"
    r"(.{2,35}?)\s+and\s+(.{2,35}?)(?=\s+(?:after|from|since)|[.,]?\s*$)",
    re.I,
)


@dataclass(frozen=True)
class Observation:
    ref: int
    observed_at: str
    status: str
    score: float | None
    elapsed: float | None
    source_path: str
    source_kind: str
    excerpt: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_time(value: str) -> str:
    value = value.strip().replace(" UTC", "").replace(" ", "T", 1)
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    if not re.search(r"[+-]\d\d:\d\d$", value):
        value += "+00:00"
    return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def duration_seconds(text: str) -> float | None:
    text = text.strip().lower().replace("~", "")
    match = re.search(
        r"(?:(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?)?\s*"
        r"(?:(\d+(?:\.\d+)?)\s*m(?:in(?:utes?)?)?)?\s*"
        r"(?:(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?)?",
        text,
    )
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = (float(x or 0) for x in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def parse_kaggle_csv(text: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in csv.DictReader(io.StringIO(text)):
        rows.append({
            "ref": int(row["ref"]),
            "file_name": row["fileName"],
            "submitted_at_utc": normalize_time(row["date"]),
            "description": row["description"],
            "status": row["status"].split(".")[-1],
            "public_score": float(row["publicScore"]) if row["publicScore"] else None,
            "private_score": float(row["privateScore"]) if row["privateScore"] else None,
        })
    return rows


def run_kaggle() -> str:
    result = subprocess.run(KAGGLE_COMMAND, check=True, text=True, capture_output=True)
    return result.stdout


def relevant_texts_from_jsonl(path: Path) -> tuple[list[str], int]:
    texts: list[str] = []
    relevant = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not any(token in line for token in (
                    "arc-prize-2026-arc-agi-2", "watch-current-arc-agi-2",
                    "SubmissionStatus.", "public score", "Runtime bounds",
                )):
                    continue
                relevant += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                texts.extend(extract_payload_texts(record))
    except OSError:
        pass
    return texts, relevant


def extract_payload_texts(record: dict) -> list[str]:
    texts: list[str] = []
    payload = record.get("payload", {})
    # Function-call arguments often contain code that mentions both the prior
    # PENDING state and the current COMPLETE state. They are intentions, not
    # observations, so only message text and actual tool output are evidence.
    for key in ("text", "output"):
        value = payload.get(key)
        if isinstance(value, str):
            if len(value) > 20_000:
                value = "\n".join(
                    line for line in value.splitlines()
                    if any(token in line for token in (
                        "SubmissionStatus.", "Runtime bounds", "public score", "status remains PENDING",
                    ))
                )
            texts.append(value)
    content = payload.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                texts.append(item["text"])
    return texts


def split_entries(text: str) -> Iterable[str]:
    positions = [m.start() for m in re.finditer(r"(?m)^\s*-?\s*20\d\d-\d\d-\d\d[T ]", text)]
    if not positions:
        yield text
        return
    for index, start in enumerate(positions):
        yield text[start:positions[index + 1] if index + 1 < len(positions) else len(text)]


def parse_entry(entry: str, source_path: str, source_kind: str) -> tuple[list[Observation], list[tuple]]:
    if re.search(r"apply_patch verification failed|script (?:failed|error)", entry, re.I):
        return [], []
    refs = {int(x) for x in REF_RE.findall(entry)}
    if not refs:
        return [], []
    if not re.search(
        r"SubmissionStatus\.|\b(?:observed|polled|status remains|was still|\|\s*status)\b",
        entry,
        re.I,
    ):
        return [], []
    time_match = ISO_RE.search(entry)
    status_match = STATUS_RE.search(entry)
    if not time_match or not status_match:
        return [], []
    try:
        observed = normalize_time(time_match.group())
    except ValueError:
        return [], []
    status = status_match.group(1).upper()
    score_match = SCORE_RE.search(entry)
    score = float(score_match.group(1)) if score_match and status != "PENDING" else None
    elapsed = None
    elapsed_match = re.search(
        r"elapsed(?:\s+since(?:\s+submission timestamp)?\s+" + ISO_RE.pattern + r"(?:\s+UTC)?)?\s*[:=]?\s*([^\n|]+)",
        entry,
        re.I,
    )
    if elapsed_match:
        elapsed = duration_seconds(elapsed_match.group(1))
    excerpt = " ".join(entry.strip().split())[:700]
    observations = [Observation(ref, observed, status, score, elapsed, source_path, source_kind, excerpt) for ref in refs]
    bounds: list[tuple] = []
    for match in BOUND_RE.finditer(entry):
        lower, upper = duration_seconds(match.group(1)), duration_seconds(match.group(2))
        if lower is not None and upper is not None and lower <= upper:
            bounds.extend((ref, observed, lower, upper, source_path, excerpt) for ref in refs)
    return observations, bounds


def scan_sources(codex_home: Path) -> Iterable[tuple[Path, str, bool, list[str], int]]:
    automation_root = codex_home / "automations"
    if automation_root.exists():
        for path in automation_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".md", ".log", ".json", ".txt"}:
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    relevant = sum(
                        1 for line in text.splitlines()
                        if any(token in line for token in (
                            "arc-prize-2026-arc-agi-2", "watch-current-arc-agi-2",
                            "SubmissionStatus.", "public score", "Runtime bounds",
                        ))
                    )
                    if relevant:
                        yield path, "automation", False, [text], relevant
                except OSError:
                    continue
    for directory, archived in ((codex_home / "sessions", False), (codex_home / "archived_sessions", True)):
        if not directory.exists():
            continue
        try:
            process = subprocess.Popen(
                ["rg", "--json", "-g", "*.jsonl", "watch-current-arc-agi-2|arc-prize-2026-arc-agi-2", str(directory)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                try:
                    event = json.loads(line)
                    if event.get("type") != "match":
                        continue
                    data = event["data"]
                    path = Path(data["path"]["text"])
                    raw_text = data["lines"]["text"]
                    record = json.loads(raw_text)
                    texts = extract_payload_texts(record)
                except (KeyError, json.JSONDecodeError, TypeError):
                    continue
                if texts:
                    yield path, "session", archived, texts, 1
            process.wait()
            continue
        except OSError:
            pass
        for path in directory.rglob("*.jsonl"):
            texts, relevant = relevant_texts_from_jsonl(path)
            if relevant:
                yield path, "session", archived, texts, relevant


def derive_runtimes(conn: sqlite3.Connection) -> None:
    refs = [row[0] for row in conn.execute("SELECT ref FROM submissions")]
    for ref in refs:
        submitted_row = conn.execute(
            "SELECT submitted_at_utc,status,monitored,first_pending_at_utc,first_terminal_at_utc,"
            "runtime_lower_seconds,runtime_upper_seconds FROM submissions WHERE ref=?", (ref,),
        ).fetchone()
        submitted = datetime.fromisoformat(submitted_row[0].replace("Z", "+00:00"))
        first_pending = conn.execute(
            "SELECT observed_at_utc FROM monitor_observations WHERE submission_ref=? AND status='PENDING' "
            "ORDER BY observed_at_utc LIMIT 1", (ref,),
        ).fetchone()
        last_pending = conn.execute(
            "SELECT observed_at_utc FROM monitor_observations WHERE submission_ref=? AND status='PENDING' "
            "ORDER BY observed_at_utc DESC LIMIT 1", (ref,),
        ).fetchone()
        if last_pending:
            terminal = conn.execute(
                "SELECT * FROM monitor_observations WHERE submission_ref=? AND status IN ('COMPLETE','FAILED') "
                "AND observed_at_utc > ? ORDER BY observed_at_utc LIMIT 1", (ref, last_pending[0]),
            ).fetchone()
        else:
            terminal = conn.execute(
                "SELECT * FROM monitor_observations WHERE submission_ref=? AND status IN ('COMPLETE','FAILED') "
                "ORDER BY observed_at_utc LIMIT 1", (ref,),
            ).fetchone()
        lower = upper = terminal_time = None
        if terminal:
            terminal_time = terminal["observed_at_utc"]
            upper = (datetime.fromisoformat(terminal_time.replace("Z", "+00:00")) - submitted).total_seconds()
            pending = conn.execute(
                "SELECT observed_at_utc FROM monitor_observations WHERE submission_ref=? AND status='PENDING' "
                "AND observed_at_utc < ? ORDER BY observed_at_utc DESC LIMIT 1", (ref, terminal_time),
            ).fetchone()
            if pending:
                lower = (datetime.fromisoformat(pending[0].replace("Z", "+00:00")) - submitted).total_seconds()
            bound = conn.execute(
                "SELECT lower_seconds,upper_seconds FROM runtime_bound_evidence WHERE submission_ref=? "
                "AND observed_at_utc <= ? ORDER BY observed_at_utc, (upper_seconds-lower_seconds) LIMIT 1",
                (ref, terminal_time),
            ).fetchone()
            if bound and (lower is None or bound[1] - bound[0] < upper - lower):
                lower, upper = bound[0], bound[1]
        elif submitted_row["status"] in {"COMPLETE", "FAILED"} and submitted_row["runtime_upper_seconds"] is not None:
            # Completed automation directories can be deleted after their final
            # notification. Preserve already-derived terminal evidence instead
            # of erasing trustworthy runtime bounds on the next refresh.
            terminal_time = submitted_row["first_terminal_at_utc"]
            lower = submitted_row["runtime_lower_seconds"]
            upper = submitted_row["runtime_upper_seconds"]
            if not first_pending and submitted_row["first_pending_at_utc"]:
                first_pending = (submitted_row["first_pending_at_utc"],)
        monitored = submitted_row["monitored"] or conn.execute(
            "SELECT EXISTS(SELECT 1 FROM monitor_observations WHERE submission_ref=? "
            "UNION SELECT 1 FROM monitor_references WHERE submission_ref=?)", (ref, ref),
        ).fetchone()[0]
        conn.execute(
            "UPDATE submissions SET monitored=?,first_pending_at_utc=?,first_terminal_at_utc=?,"
            "runtime_lower_seconds=?,runtime_upper_seconds=? WHERE ref=?",
            (monitored, first_pending[0] if first_pending else None, terminal_time, lower, upper, ref),
        )


def ingest(db_path: Path, codex_home: Path, kaggle_csv: str | None = None) -> dict[str, int]:
    conn = connect(db_path)
    initialize(conn)
    now = utc_now()
    rows = parse_kaggle_csv(kaggle_csv if kaggle_csv is not None else run_kaggle())
    with conn:
        for row in rows:
            conn.execute(
                "INSERT INTO submissions(ref,file_name,submitted_at_utc,description,status,public_score,private_score,refreshed_at_utc) "
                "VALUES(:ref,:file_name,:submitted_at_utc,:description,:status,:public_score,:private_score,:refreshed_at_utc) "
                "ON CONFLICT(ref) DO UPDATE SET file_name=excluded.file_name,submitted_at_utc=excluded.submitted_at_utc,"
                "description=excluded.description,status=excluded.status,public_score=excluded.public_score,"
                "private_score=excluded.private_score,refreshed_at_utc=excluded.refreshed_at_utc",
                {**row, "refreshed_at_utc": now},
            )
        known_refs = {int(row[0]) for row in conn.execute("SELECT ref FROM submissions")}
        conn.execute("DELETE FROM monitor_observations")
        conn.execute("DELETE FROM runtime_bound_evidence")
        conn.execute("DELETE FROM monitor_references")
        conn.execute("DELETE FROM monitor_sources")
        observation_map: dict[tuple, list] = {}
        bound_map: dict[tuple, tuple] = {}
        seen_texts: set[int] = set()
        source_paths: set[str] = set()
        reference_counts: dict[tuple[int, str, str, int], int] = {}
        for path, kind, archived, texts, relevant in scan_sources(codex_home):
            found = 0
            for text in texts:
                fingerprint = hash(text)
                if fingerprint in seen_texts:
                    continue
                seen_texts.add(fingerprint)
                for ref_text in REF_RE.findall(text):
                    ref = int(ref_text)
                    if ref in known_refs:
                        key = (ref, str(path), kind, int(archived))
                        reference_counts[key] = reference_counts.get(key, 0) + 1
                for entry in split_entries(text):
                    parsed, bounds = parse_entry(entry, str(path), kind)
                    for obs in parsed:
                        if obs.ref in known_refs:
                            key = (obs.ref, obs.observed_at, obs.status, obs.score, obs.elapsed)
                            if key in observation_map:
                                observation_map[key][1] += 1
                            else:
                                observation_map[key] = [obs, 1]
                            found += 1
                    for bound in bounds:
                        if bound[0] in known_refs:
                            bound_map[bound[:4]] = bound
            conn.execute(
                "INSERT INTO monitor_sources(path,source_kind,archived,scanned_at_utc,relevant_records,observations_found) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET scanned_at_utc=excluded.scanned_at_utc,"
                "relevant_records=monitor_sources.relevant_records+excluded.relevant_records,"
                "observations_found=monitor_sources.observations_found+excluded.observations_found",
                (str(path), kind, int(archived), now, relevant, found),
            )
            source_paths.add(str(path))
        conn.executemany(
            "INSERT INTO monitor_references(submission_ref,source_path,source_kind,archived,mentions) "
            "VALUES(?,?,?,?,?)",
            [(*key, mentions) for key, mentions in reference_counts.items()],
        )
        conn.executemany(
            "INSERT INTO monitor_observations "
            "(submission_ref,observed_at_utc,status,score,elapsed_seconds,source_path,source_kind,excerpt,source_mentions) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (obs.ref, obs.observed_at, obs.status, obs.score, obs.elapsed, obs.source_path,
                 obs.source_kind, obs.excerpt, mentions)
                for obs, mentions in observation_map.values()
            ],
        )
        conn.executemany(
            "INSERT INTO runtime_bound_evidence"
            "(submission_ref,observed_at_utc,lower_seconds,upper_seconds,source_path,excerpt) VALUES(?,?,?,?,?,?)",
            bound_map.values(),
        )
        derive_runtimes(conn)
    unique_observations = conn.execute("SELECT COUNT(*) FROM monitor_observations").fetchone()[0]
    conn.close()
    return {"submissions": len(rows), "sources_scanned": len(source_paths), "observations": unique_observations}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ARC submission history database.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--codex-home", type=Path, default=CODEX_HOME)
    parser.add_argument("--kaggle-csv", type=Path, help="Use a saved Kaggle CSV instead of querying read-only.")
    args = parser.parse_args()
    text = args.kaggle_csv.read_text(encoding="utf-8") if args.kaggle_csv else None
    print(json.dumps(ingest(args.db, args.codex_home, text), indent=2))


if __name__ == "__main__":
    main()
