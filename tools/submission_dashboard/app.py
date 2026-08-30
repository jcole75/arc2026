from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .db import connect
from .ingest import CODEX_HOME, DEFAULT_DB, ingest


STATIC = Path(__file__).with_name("static")
SORTS = {
    "date": "submitted_at_utc DESC",
    "score": "public_score DESC, submitted_at_utc DESC",
    "runtime": "runtime_upper_seconds ASC, submitted_at_utc DESC",
    "ref": "ref DESC",
}


class DashboardHandler(BaseHTTPRequestHandler):
    db_path: Path
    codex_home: Path

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.log_date_time_string()} {fmt % args}")

    def json_response(self, value: object, status: int = 200) -> None:
        body = json.dumps(value, default=dict).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_static(self, name: str, content_type: str) -> None:
        path = STATIC / name
        if not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.serve_static("index.html", "text/html; charset=utf-8")
        elif parsed.path == "/app.js":
            self.serve_static("app.js", "text/javascript; charset=utf-8")
        elif parsed.path == "/style.css":
            self.serve_static("style.css", "text/css; charset=utf-8")
        elif parsed.path == "/api/summary":
            self.summary()
        elif parsed.path == "/api/submissions":
            self.submissions(parse_qs(parsed.query))
        elif re.fullmatch(r"/api/submissions/\d+", parsed.path):
            self.submission_detail(int(parsed.path.rsplit("/", 1)[1]))
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.json_response({"error": "Invalid JSON"}, 400)
            return
        if self.path == "/api/query":
            self.query(payload.get("sql", ""))
        elif self.path == "/api/refresh":
            try:
                self.json_response(ingest(self.db_path, self.codex_home))
            except (OSError, subprocess.SubprocessError) as exc:
                self.json_response({"error": str(exc)}, 500)
        else:
            self.send_error(404)

    def summary(self) -> None:
        conn = connect(self.db_path, readonly=True)
        row = conn.execute(
            "SELECT COUNT(*) total,COUNT(public_score) scored,SUM(monitored) monitored,"
            "MAX(public_score) best,MAX(refreshed_at_utc) refreshed FROM submissions"
        ).fetchone()
        runtimes = [r[0] for r in conn.execute(
            "SELECT (runtime_lower_seconds+runtime_upper_seconds)/2 FROM submissions "
            "WHERE runtime_upper_seconds IS NOT NULL ORDER BY 1"
        )]
        row_dict = dict(row)
        row_dict["median_runtime_seconds"] = runtimes[len(runtimes) // 2] if runtimes else None
        row_dict["archived_sources"] = conn.execute(
            "SELECT COUNT(*) FROM monitor_sources WHERE archived=1 AND relevant_records>0"
        ).fetchone()[0]
        conn.close()
        self.json_response(row_dict)

    def submissions(self, params: dict[str, list[str]]) -> None:
        clauses, values = [], []
        search = params.get("q", [""])[0].strip()
        if search:
            clauses.append("(description LIKE ? OR CAST(ref AS TEXT) LIKE ?)")
            values.extend([f"%{search}%", f"%{search}%"])
        if params.get("status", [""])[0]:
            clauses.append("status=?")
            values.append(params["status"][0])
        if params.get("monitored", [""])[0] == "1":
            clauses.append("monitored=1")
        for key, operator in (("min_score", ">="), ("max_score", "<=")):
            if params.get(key, [""])[0]:
                clauses.append(f"public_score {operator} ?")
                values.append(float(params[key][0]))
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        order = SORTS.get(params.get("sort", ["date"])[0], SORTS["date"])
        conn = connect(self.db_path, readonly=True)
        rows = [dict(row) for row in conn.execute(f"SELECT * FROM submissions {where} ORDER BY {order}", values)]
        conn.close()
        self.json_response(rows)

    def submission_detail(self, ref: int) -> None:
        conn = connect(self.db_path, readonly=True)
        submission = conn.execute("SELECT * FROM submissions WHERE ref=?", (ref,)).fetchone()
        if not submission:
            conn.close()
            self.json_response({"error": "Not found"}, 404)
            return
        observations = [dict(row) for row in conn.execute(
            "SELECT * FROM monitor_observations WHERE submission_ref=? ORDER BY observed_at_utc", (ref,)
        )]
        bounds = [dict(row) for row in conn.execute(
            "SELECT * FROM runtime_bound_evidence WHERE submission_ref=? ORDER BY observed_at_utc", (ref,)
        )]
        references = [dict(row) for row in conn.execute(
            "SELECT * FROM monitor_references WHERE submission_ref=? ORDER BY archived DESC,source_path", (ref,)
        )]
        conn.close()
        self.json_response({"submission": dict(submission), "observations": observations, "bounds": bounds,
                            "references": references})

    def query(self, sql: str) -> None:
        clean = sql.strip().rstrip(";")
        if not re.match(r"^(SELECT|WITH)\b", clean, re.I) or ";" in clean:
            self.json_response({"error": "Only one read-only SELECT or WITH query is allowed."}, 400)
            return
        forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b", re.I)
        if forbidden.search(clean):
            self.json_response({"error": "That statement is not read-only."}, 400)
            return
        conn = connect(self.db_path, readonly=True)
        try:
            conn.execute("PRAGMA query_only=ON")
            cursor = conn.execute(clean)
            columns = [item[0] for item in cursor.description or []]
            rows = [list(row) for row in cursor.fetchmany(501)]
            truncated = len(rows) > 500
            self.json_response({"columns": columns, "rows": rows[:500], "truncated": truncated})
        except sqlite3.Error as exc:
            self.json_response({"error": str(exc)}, 400)
        finally:
            conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local ARC submission dashboard.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--codex-home", type=Path, default=CODEX_HOME)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8876)
    parser.add_argument("--refresh", action="store_true", help="Refresh data before serving.")
    args = parser.parse_args()
    if args.refresh or not args.db.exists():
        print(json.dumps(ingest(args.db, args.codex_home), indent=2))
    handler = type("ConfiguredDashboardHandler", (DashboardHandler,), {
        "db_path": args.db.resolve(), "codex_home": args.codex_home.resolve(),
    })
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"ARC submission dashboard: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
