import hashlib
import base64
import json
from pathlib import Path
import re
import subprocess

import pytest

from scripts import capture_opencode_rlm_early_sources as capture


def _source() -> bytes:
    return b"def transform(grid):\n    return [list(row) for row in grid]\n"


def _item(data: bytes | None = None) -> dict:
    data = _source() if data is None else data
    return {
        "task_id": "aaaaaaaa",
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "source_bytes": len(data),
        "source_bytes_data": data,
        "remote_path": "/remote/scratch_aaaaaaaa/solver.py",
        "remote_observed_unix": 100.0,
        "remote_stat": {"inode": 9, "size": len(data), "mtime_ns": 10},
        "session_ids": ["ses_example"],
        "session_status": "read_only",
    }


def test_safe_child_rejects_symlinked_parent(tmp_path):
    root = tmp_path / "scratch"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / ".local").symlink_to(outside, target_is_directory=True)

    assert capture._safe_child(root, ".local/share/opencode/opencode.db") is None


def test_training_fixture_selects_only_train_fields():
    challenges = {
        "aaaaaaaa": {
            "train": [{"input": [[1]], "output": [[2]], "solution": [[9]]}],
            "test": [{"input": [[3]], "output": [[4]]}],
            "query_labels": [[4]],
        }
    }

    fixture = capture._training_fixture(challenges, "aaaaaaaa")

    assert fixture == {"train": [{"input": [[1]], "output": [[2]]}]}
    assert set(fixture) == {"train"}
    assert "test" not in json.dumps(fixture)


def test_records_terminal_requires_all_explicit_test_indices():
    challenges = {
        "aaaaaaaa": {"train": [], "test": [{"input": [[1]]}, {"input": [[2]]}]},
        "bbbbbbbb": {"train": [], "test": [{"input": [[3]]}]},
    }
    partial = {"records": [{"task_id": "aaaaaaaa", "test_index": 0},
                            {"task_id": "bbbbbbbb", "test_index": 0}]}
    assert capture._records_terminal_state(partial, challenges) == {
        "aaaaaaaa": False,
        "bbbbbbbb": True,
    }

    complete = {"records": partial["records"] + [
        {"task_id": "aaaaaaaa", "test_index": 1},
    ]}
    assert capture._records_terminal_state(complete, challenges)["aaaaaaaa"] is True


def test_records_terminal_ignores_duplicate_or_implicit_rows():
    challenges = {"aaaaaaaa": {"train": [], "test": [{"input": [[1]]}, {"input": [[2]]}]}}
    rows = {"records": [
        {"task_id": "aaaaaaaa", "test_index": 0},
        {"task_id": "aaaaaaaa", "test_index": 0},
        {"task_id": "aaaaaaaa"},
        {"task_id": "aaaaaaaa", "test_index": True},
        {"task_id": "aaaaaaaa", "test_index": 9},
    ]}
    assert capture._records_terminal_state(rows, challenges) == {"aaaaaaaa": False}


def test_candidate_publication_is_hash_bound_and_not_a_prediction(tmp_path):
    data = _source()
    result = capture._capture_candidate(
        _item(data),
        run_id="run",
        archive_root=tmp_path,
        challenges={"aaaaaaaa": {"train": [{"input": [[1]], "output": [[1]]}]}},
        verifier_source=None,
        records_state={},
    )
    source_sha = hashlib.sha256(data).hexdigest()
    task_dir = tmp_path / "candidates" / "aaaaaaaa"

    assert result["status"] == "captured"
    assert capture._candidate_complete(task_dir, source_sha)
    receipt = json.loads((task_dir / f"{source_sha}.receipt.json").read_text())
    assert receipt["candidate_status"] == "early_source_candidate"
    assert receipt["prediction_available"] is False
    assert receipt["prediction_checkpoint"] is False
    assert receipt["query_execution_performed"] is False
    assert receipt["query_inputs_copied"] is False
    assert receipt["query_labels_or_solutions_copied"] is False
    assert receipt["records_terminal_at_observation"] is None
    assert receipt["records_terminality_source"] == "unknown"
    assert receipt["local_records_terminal_at_observation"] is None
    assert receipt["timing_evidence_class"] == "unknown_remote_records_state"
    assert receipt["session_ids"] == ["ses_example"]
    assert '"input"' not in json.dumps(receipt)


def test_remote_records_metadata_overrides_lagging_local_records(tmp_path):
    data = _source()
    item = _item(data)
    item["_remote_records_metadata"] = {
        "status": "complete",
        "terminal": True,
        "expected_test_count": 1,
        "observed_test_indices": [0],
    }
    item["_remote_records_metadata_observed_unix"] = 101.0
    result = capture._capture_candidate(
        item,
        run_id="run",
        archive_root=tmp_path,
        challenges={"aaaaaaaa": {"train": [{"input": [[1]], "output": [[1]]}],
                                 "test": [{"input": [[2]]}]}},
        verifier_source=None,
        records_state={"aaaaaaaa": False},
    )

    assert result["remote_records_terminal_at_observation"] is True
    receipt = json.loads(next((tmp_path / "candidates" / "aaaaaaaa").glob("*.receipt.json")).read_text())
    assert receipt["records_terminal_at_observation"] is True
    assert receipt["records_terminality_source"] == "remote_records_metadata"
    assert receipt["local_records_terminal_at_observation"] is False
    assert receipt["remote_records_metadata_observed_unix"] == 101.0
    assert receipt["remote_records_observed_test_indices"] == [0]
    assert receipt["timing_evidence_class"] == "remote_records_complete_at_observation"
    assert receipt["preterminal_generation_proven"] is False


def test_remote_records_metadata_unknown_is_explicit(tmp_path):
    data = _source()
    item = _item(data)
    item["_remote_records_metadata"] = {
        "status": "unknown", "terminal": None,
        "expected_test_count": 1, "observed_test_indices": [],
    }
    capture._capture_candidate(
        item,
        run_id="run",
        archive_root=tmp_path,
        challenges={"aaaaaaaa": {"train": []}},
        verifier_source=None,
        records_state={"aaaaaaaa": True},
    )
    receipt = json.loads(next((tmp_path / "candidates" / "aaaaaaaa").glob("*.receipt.json")).read_text())
    assert receipt["records_terminal_at_observation"] is None
    assert receipt["records_terminality_source"] == "unknown"
    assert receipt["timing_evidence_class"] == "unknown_remote_records_state"


def test_remote_scan_preserves_only_records_metadata(monkeypatch):
    payload = {
        "ok": True,
        "records_metadata": {
            "status": "available", "observed_unix": 123.0,
            "tasks": {"aaaaaaaa": {
                "status": "incomplete", "terminal": False,
                "expected_test_count": 2, "observed_test_indices": [0],
            }},
        },
        "candidates": [{k: v for k, v in _item().items()
                        if k != "source_bytes_data"},
                       ],
    }

    payload["candidates"][0]["source_b64"] = base64.b64encode(_source()).decode()

    class Completed:
        stdout = json.dumps(payload).encode()
        stderr = b""

    def fake_run(command, **kwargs):
        request = json.loads(base64.b64decode(
            re.search(r'REQUEST = json.loads\(base64.b64decode\("([^"]+)"\)',
                      kwargs["input"].decode()).group(1)
        ))
        assert request["expected_query_counts"] == {"aaaaaaaa": 2}
        assert request["records_path"].endswith("/pilot/records.json")
        return Completed()

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    items = capture._remote_scan(
        "host", "key", "/run", ["aaaaaaaa"], {},
        expected_query_counts={"aaaaaaaa": 2},
    )
    assert items[0]["_remote_records_metadata"]["terminal"] is False
    assert items[0]["_remote_records_metadata_observed_unix"] == 123.0
    assert items[0]["source_bytes_data"] == _source()


def test_atomic_publish_retry_after_interrupted_link(tmp_path, monkeypatch):
    original = capture.os.link
    interrupted = True

    def fail_once(source, target):
        nonlocal interrupted
        if interrupted:
            interrupted = False
            raise OSError("simulated interrupted publish")
        return original(source, target)

    monkeypatch.setattr(capture.os, "link", fail_once)
    destination = tmp_path / "candidate.py"
    with pytest.raises(OSError, match="interrupted"):
        capture._publish_immutable(destination, b"candidate")
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    capture._publish_immutable(destination, b"candidate")
    assert destination.read_bytes() == b"candidate"


def test_candidate_rejects_hash_mismatch(tmp_path):
    item = _item()
    item["source_sha256"] = "0" * 64

    with pytest.raises(capture.CaptureError, match="hash/size"):
        capture._capture_candidate(
            item,
            run_id="run",
            archive_root=tmp_path,
            challenges={"aaaaaaaa": {"train": []}},
            verifier_source=None,
            records_state={},
        )


def test_verifier_refuses_unsandboxed_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(capture.shutil, "which", lambda name: None)
    called = False

    def fail_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("unsandboxed verifier invocation")

    monkeypatch.setattr(capture.subprocess, "run", fail_run)
    result = capture._run_isolated_training_verifier(
        _source().decode(),
        {"train": [{"input": [[1]], "output": [[1]]}]},
        ("tests", "hash", "test"),
        tmp_path,
    )

    assert result["status"] == "unavailable"
    assert result["isolated"] is False
    assert called is False


def test_isolated_training_verifier_runs_without_query_fixture(tmp_path):
    if not capture.shutil.which("bwrap"):
        pytest.skip("bubblewrap unavailable")
    verifier = '''import json
from pathlib import Path
from solver import transform
data = json.loads(Path("arc_data.json").read_text())
assert set(data) == {"train"}
assert all("test" not in pair and "test_inputs" not in pair for pair in data["train"])
for pair in data["train"]:
    assert transform([list(row) for row in pair["input"]]) == pair["output"]
print("TRAINING_ONLY_VERIFICATION=true")
print("No test input was executed.")
'''
    result = capture._run_isolated_training_verifier(
        _source().decode(),
        {"train": [{"input": [[1]], "output": [[1]]}]},
        (verifier, hashlib.sha256(verifier.encode()).hexdigest(), "test"),
        tmp_path,
    )

    assert result["status"] == "passed"
    assert result["isolated"] is True
    assert result["returncode"] == 0
