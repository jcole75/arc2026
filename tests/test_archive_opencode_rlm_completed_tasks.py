import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import archive_opencode_rlm_completed_tasks as archive  # noqa: E402


def test_terminal_task_groups_require_every_query_index():
    challenges = {
        "aaaaaaaa": {"test": [{"input": [[0]]}, {"input": [[0]]}]},
        "bbbbbbbb": {"test": [{"input": [[0]]}]},
    }
    records = {"records": [
        {"task_id": "aaaaaaaa", "test_index": 0},
        {"task_id": "bbbbbbbb", "test_index": 0},
    ]}
    policy = {"archive_task_ids": ["aaaaaaaa", "bbbbbbbb"]}

    tasks = archive._terminal_task_groups(records, challenges, policy)

    assert [task["task_id"] for task in tasks] == ["bbbbbbbb"]
    assert tasks[0]["indices"] == [0]


def test_filtered_sqlite_export_scopes_sessions_and_excludes_secrets(tmp_path):
    source_path = tmp_path / "opencode.db"
    con = sqlite3.connect(source_path)
    con.executescript("""
        CREATE TABLE session (id TEXT PRIMARY KEY, title TEXT);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, data TEXT);
        CREATE TABLE account (id TEXT PRIMARY KEY, access_token TEXT);
    """)
    con.executemany("INSERT INTO session VALUES (?, ?)",
                    [("ses_keep", "keep"), ("ses_drop", "drop")])
    con.executemany("INSERT INTO message VALUES (?, ?, ?)",
                    [("msg_keep", "ses_keep", "{}"), ("msg_drop", "ses_drop", "{}")])
    con.executemany("INSERT INTO part VALUES (?, ?, ?, ?)",
                    [("part_keep", "msg_keep", "ses_keep", '{"type":"tool"}'),
                     ("part_drop", "msg_drop", "ses_drop", '{"type":"text"}')])
    con.execute("INSERT INTO account VALUES (?, ?)", ("acct", "secret"))
    con.commit()
    con.close()

    data, details = archive._create_filtered_sqlite(
        source_path, ["ses_keep"], "aaaaaaaa", "2026-09-08T00:00:00+00:00")
    filtered = tmp_path / "filtered.db"
    filtered.write_bytes(data)
    con = sqlite3.connect(filtered)
    tables = {row[0] for row in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "account" not in tables
    assert {row[0] for row in con.execute("SELECT id FROM session")} == {"ses_keep"}
    assert {row[0] for row in con.execute("SELECT id FROM message")} == {"msg_keep"}
    assert {row[0] for row in con.execute("SELECT id FROM part")} == {"part_keep"}
    assert details["tables"]["part"] == 1
    con.close()


def test_archive_task_redacts_labels_publishes_tar_and_is_retry_safe(tmp_path):
    task = {
        "task_id": "aaaaaaaa",
        "expected_queries": 1,
        "indices": [0],
        "rows": [{
            "task_id": "aaaaaaaa", "test_index": 0,
            "prompt": "prompt", "reasoning": "reasoning",
            "content": "model output", "solver_source_final": "def transform(grid): return grid\n",
            "tool_trace": "[]", "host_execution_feedback": "{}", "usage": {"total": 3},
            "gold": [[9]], "solution": [[9]],
        }],
        "session_ids": ["ses_keep"],
    }
    policy = {"task_content_sha256": {"aaaaaaaa": "content-hash"}}
    metadata = {"run_id": "run", "model": "qwen", "query_labels_or_solutions_copied": False}
    calls = []

    def fake_export(*args):
        calls.append(args)
        return {
            "sqlite_bytes": b"sqlite snapshot",
            "source_integrity": "ok",
            "tables": {"session": 1, "message": 1, "part": 1},
            "files": {"solver.py": {"data": b"def transform(grid): return grid\n"}},
        }

    result = archive.archive_task(
        task, "records-hash", tmp_path / "source", "/remote/run",
        tmp_path / "archive", metadata, policy, "host", "key", exporter=fake_export)

    task_dir = tmp_path / "archive" / "tasks" / "aaaaaaaa"
    assert result["status"] == "archived"
    assert (task_dir / "COMPLETE.json").exists()
    marker = json.loads((task_dir / "COMPLETE.json").read_text())
    receipt_path = task_dir / marker["receipt_path"]
    receipt = json.loads(receipt_path.read_text())
    assert hashlib.sha256(receipt_path.read_bytes()).hexdigest() == marker["receipt_sha256"]
    tar_path = task_dir / receipt["trajectory_tar"]["path"]
    assert tar_path.exists()
    assert hashlib.sha256(tar_path.read_bytes()).hexdigest() == receipt["trajectory_tar"]["sha256"]
    records = json.loads((task_dir / "records.json").read_text())
    assert "gold" not in json.dumps(records)
    assert "solution" not in json.dumps(records)
    assert not (task_dir / ".cache").exists()
    assert archive._archive_complete(task_dir)

    skipped = archive.archive_task(
        task, "records-hash", tmp_path / "source", "/remote/run",
        tmp_path / "archive", metadata, policy, "host", "key", exporter=fake_export)
    assert skipped["status"] == "skipped"
    assert skipped["trace_completeness"] == "scoped_native"
    assert skipped["protocol_status"] == "unknown"
    assert skipped["source_training_eligible"] is False
    assert len(calls) == 1

    (task_dir / "records.json").write_bytes(b"tampered")
    assert not archive._archive_complete(task_dir)


def test_safe_workspace_file_rejects_symlinked_parent(tmp_path):
    scratch = tmp_path / "scratch"
    outside = tmp_path / "outside"
    scratch.mkdir()
    outside.mkdir()
    (outside / "solver.py").write_text("source")
    (scratch / ".sandbox").symlink_to(outside, target_is_directory=True)

    assert archive._safe_workspace_file(scratch, ".sandbox/solver.py") is None


def test_archive_task_rejects_empty_native_scope(tmp_path):
    task = {"task_id": "aaaaaaaa", "expected_queries": 1, "indices": [0],
            "rows": [{"task_id": "aaaaaaaa", "test_index": 0}],
            "session_ids": ["ses_keep"]}

    def empty_export(*args):
        return {"sqlite_bytes": b"empty", "source_integrity": "ok",
                "tables": {"session": 1, "message": 0, "part": 0}, "files": {}}

    with pytest.raises(archive.ArchiveError, match="message/part"):
        archive.archive_task(task, "records", tmp_path / "source", "/remote",
                             tmp_path / "archive", {"run_id": "run"}, {},
                             "host", "key", exporter=empty_export)
    assert not (tmp_path / "archive" / "tasks" / "aaaaaaaa" / "COMPLETE.json").exists()


def test_atomic_publish_retry_after_interruption(tmp_path, monkeypatch):
    original = archive.os.link
    interrupted = True

    def fail_once(source, target):
        nonlocal interrupted
        if interrupted:
            interrupted = False
            raise OSError("simulated transfer interruption")
        return original(source, target)

    monkeypatch.setattr(archive.os, "link", fail_once)
    destination = tmp_path / "receipt.json"
    with pytest.raises(OSError):
        archive._publish_immutable(destination, b"complete")
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp"))
    archive._publish_immutable(destination, b"complete")
    assert destination.read_bytes() == b"complete"


def test_run_index_retains_previous_complete_poll_until_refresh_finishes(tmp_path, monkeypatch):
    control, source, output = [tmp_path / name for name in ("control", "source", "archive")]
    ids = ["aaaaaaaa", "bbbbbbbb"]
    fixtures = {
        control / "DISTILLATION_RETENTION_POLICY.json": {"archive_task_ids": ids},
        control / "bundle/challenges.json": {i: {"test": [{"input": [[0]]}]} for i in ids},
        source / "pilot/records.json": {"records": [{"task_id": i, "test_index": 0} for i in ids]},
        output / "RUN_INDEX.json": {"results": [{"task_id": i, "status": "skipped"} for i in ids]},
    }
    for path, data in fixtures.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    previous = (output / "RUN_INDEX.json").read_bytes()
    calls = []

    def fake_archive(task, *args, **kwargs):
        assert (output / "RUN_INDEX.json").read_bytes() == previous
        calls.append(task["task_id"])
        if task["task_id"] == ids[1]:
            raise OSError("temporary export failure")
        return {"task_id": task["task_id"], "status": "skipped"}

    monkeypatch.setattr(archive, "archive_task", fake_archive)
    archive.run_once(control, source, "/remote", output, "host", "key")
    final = json.loads((output / "RUN_INDEX.json").read_text())
    assert calls == ids
    assert [r["task_id"] for r in final["results"]] == ids
    assert [r["status"] for r in final["results"]] == ["skipped", "error"]
    assert final["evidence_classification_counts"]["trace_completeness"] == {"unavailable": 2}
    assert final["source_training_eligible_count"] == 0


@pytest.mark.parametrize("audits,expected", [
    ([{"protocol_clean": True}, {"protocol_clean": True}], "clean"),
    ([{"protocol_clean": True}, {"protocol_clean": False}], "unclean"),
    ([{"protocol_clean": True}, {}], "unknown"),
    ([{"protocol_clean": "true"}], "unknown"),
    ([], "unknown"),
])
def test_classification_requires_explicit_protocol_and_never_approves_training(audits, expected):
    native = {"status": "complete", "source_integrity": "ok",
              "tables": {"message": 3, "part": 7}}
    result = archive._evidence_classification(
        [{"audit": json.dumps(audit)} for audit in audits], native, "aaaaaaaa",
        {"potential_training_task_ids": ["aaaaaaaa"]})
    assert result["protocol_status"] == expected
    assert result["trace_completeness"] == "scoped_native"
    assert result["potential_training_split_member"] is True
    assert result["source_training_eligible"] is False
    assert "dataset_quality_and_content_overlap_review_pending" in result["training_ineligibility_reasons"]


def test_reserved_membership_overrides_potential_split():
    result = archive._evidence_classification([], {}, "aaaaaaaa", {
        "potential_training_task_ids": ["aaaaaaaa"],
        "reserved_panels": {"confirmation": ["aaaaaaaa"]},
    })
    assert result["potential_training_split_member"] is False
    assert result["trace_completeness"] == "records_only"


def test_records_only_archive_is_complete_but_not_a_native_or_training_trajectory(tmp_path):
    task = {"task_id": "aaaaaaaa", "expected_queries": 1, "indices": [0],
            "rows": [{"test_index": 0, "audit": {"protocol_clean": False}}],
            "session_ids": []}
    policy = {"potential_training_task_ids": ["aaaaaaaa"]}
    def no_export(*args):
        pytest.fail("No session ID must not request a remote export")
    result = archive.archive_task(task, "records", tmp_path, "/remote", tmp_path / "archive",
                                  {}, policy, "host", "key", exporter=no_export)
    task_dir = tmp_path / "archive/tasks/aaaaaaaa"
    assert archive._archive_complete(task_dir)
    assert result["trace_completeness"] == "records_only"
    assert result["protocol_status"] == "unclean"
    original = {p.name: p.read_bytes() for p in task_dir.iterdir() if p.is_file()}
    # A later live record cannot rewrite classification of the archived snapshot.
    task["rows"][0]["audit"]["protocol_clean"] = True
    skipped = archive.archive_task(task, "new-records", tmp_path, "/remote", tmp_path / "archive",
                                   {}, policy, "host", "key", exporter=no_export)
    assert skipped["protocol_status"] == "unclean"
    assert skipped["source_training_eligible"] is False
    assert original == {p.name: p.read_bytes() for p in task_dir.iterdir() if p.is_file()}
    cache = {}
    cached = archive._existing_classification(task_dir, policy, cache)
    assert archive._existing_classification(task_dir, policy, cache) == cached
    reserved_policy = {**policy, "excluded_from_future_training_ids": ["aaaaaaaa"]}
    assert archive._existing_classification(task_dir, reserved_policy, cache)["potential_training_split_member"] is False
    marker_path = task_dir / "COMPLETE.json"
    marker = json.loads(marker_path.read_text())
    marker["evidence_classification"]["source_training_eligible"] = True
    marker_path.write_text(json.dumps(marker))
    assert not archive._archive_complete(task_dir)
