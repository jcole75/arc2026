from tools.submission_dashboard.db import initialize
from tools.submission_dashboard.ingest import derive_runtimes, duration_seconds, parse_entry, parse_kaggle_csv


def test_parse_kaggle_csv() -> None:
    text = "ref,fileName,date,description,status,publicScore,privateScore\n12345678,submission.json,2026-08-22 00:05:22.810000,Example,SubmissionStatus.COMPLETE,23.19,\n"
    row = parse_kaggle_csv(text)[0]
    assert row["ref"] == 12345678
    assert row["status"] == "COMPLETE"
    assert row["public_score"] == 23.19
    assert row["submitted_at_utc"] == "2026-08-22T00:05:22.810000Z"


def test_duration_seconds() -> None:
    assert duration_seconds("4h 03m 03.809s") == 14583.809
    assert duration_seconds("11h51m16s") == 42676


def test_parse_monitor_entry_and_bounds() -> None:
    entry = """2026-08-22T04:18:39.2167935+00:00 UTC: ref 55679290 | status SubmissionStatus.COMPLETE | score 23.19 | elapsed since 2026-08-22 00:05:22.810 UTC: 4h 13m 16.406s.
Runtime bounds: submission was still pending and runtime is bounded between 4h 03m 03.809s and 4h 13m 16.406s after submission.
"""
    observations, bounds = parse_entry(entry, "memory.md", "automation")
    assert observations[0].ref == 55679290
    assert observations[0].status == "COMPLETE"
    assert observations[0].score == 23.19
    assert observations[0].elapsed == 15196.406
    assert bounds[0][2:4] == (14583.809, 15196.406)


def test_derive_runtimes_preserves_completed_evidence_when_source_is_gone(tmp_path) -> None:
    import sqlite3

    conn = sqlite3.connect(tmp_path / "submissions.sqlite")
    conn.row_factory = sqlite3.Row
    initialize(conn)
    conn.execute(
        "INSERT INTO submissions(ref,file_name,submitted_at_utc,description,status,public_score,"
        "monitored,first_pending_at_utc,first_terminal_at_utc,runtime_lower_seconds,"
        "runtime_upper_seconds,refreshed_at_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (55728713, "submission.json", "2026-08-24T00:39:38.333Z", "Example", "COMPLETE", 28.61,
         1, "2026-08-24T08:00:01.789786Z", "2026-08-24T08:10:00.159019Z",
         26423.457, 27021.826, "2026-08-24T08:10:00.159019Z"),
    )

    derive_runtimes(conn)

    row = conn.execute(
        "SELECT monitored,first_pending_at_utc,first_terminal_at_utc,runtime_lower_seconds,"
        "runtime_upper_seconds FROM submissions WHERE ref=55728713"
    ).fetchone()
    assert tuple(row) == (
        1, "2026-08-24T08:00:01.789786Z", "2026-08-24T08:10:00.159019Z", 26423.457, 27021.826,
    )
