from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import run_nvarc_opencode_fallback as runner


def test_outer_writer_publishes_primary_and_acknowledges_after_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    queue = tmp_path / "queue"
    task_dir = queue / "task-1"
    task_dir.mkdir(parents=True)
    primary_source = "def transform(grid):\n    return grid\n"
    source_sha = hashlib.sha256(primary_source.encode()).hexdigest()
    prediction_sha = hashlib.sha256(json.dumps([[[1]]], separators=(",", ":")).encode()).hexdigest()
    row = {
        "task_id": "task-1",
        "task_group_id": "task-1",
        "test_index": 0,
        "attempt_1": [[1]],
        "attempt_2": None,
        "audit": {"protocol_clean": True},
        "primary_commit": {
            "training_verified": True,
            "source_sha256": source_sha,
            "prediction_sha256": prediction_sha,
        },
    }
    payload = {
        "schema": "opencode-primary-before-optional-commit-v1",
        "task_id": "task-1",
        "source_sha256": source_sha,
        "primary_source": primary_source,
        "prediction_sha256": prediction_sha,
        "training_verified": True,
        "training_execution_receipt": {"training_ok": True, "candidates": [[[1]]]},
        "rows": [row],
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    request_sha = hashlib.sha256(raw).hexdigest()
    request = task_dir / f"{request_sha}.request.json"
    request.write_bytes(raw)
    metadata = {"checkpoint_sequence": 0}
    checkpoint_calls = []

    def fake_publish_progress(**kwargs):
        checkpoint_calls.append(kwargs["records"])
        kwargs["metadata"]["checkpoint_sequence"] += 1
        kwargs["metadata"]["last_checkpoint_submission_sha256"] = "a" * 64
        return {"remaining_empty_slots": 0}

    monkeypatch.setattr(runner, "publish_progress", fake_publish_progress)
    records, published = runner.drain_primary_commit_requests(
        queue_root=queue,
        records=[],
        nvarc_submission={},
        challenges={"task-1": {"test": [{"input": [[1]]}]}},
        slot_report={},
        output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json",
        metadata=metadata,
        require_clean_protocol=True,
    )
    assert published == 1
    assert records == [row]
    assert checkpoint_calls == [[row]]
    receipt = json.loads((task_dir / f"{request_sha}.published.json").read_text())
    assert receipt["request_sha256"] == request_sha
    assert receipt["submission_sha256"] == "a" * 64


def test_outer_writer_publishes_alternative_only_after_primary_ack(
    tmp_path: Path, monkeypatch
) -> None:
    queue = tmp_path / "queue"
    task_dir = queue / "task-1"
    task_dir.mkdir(parents=True)
    primary_request_sha = "1" * 64
    (task_dir / f"{primary_request_sha}.published.json").write_text("{}")
    primary = [[[1]]]
    alternative = [[[2]]]
    source = "def transform(grid):\n    return [[2]]\n"
    row = {
        "task_id": "task-1", "task_group_id": "task-1", "test_index": 0,
        "attempt_1": primary[0], "attempt_2": alternative[0],
        "audit": {"protocol_clean": True, "alternative_commit_within_optional_stage": True},
    }
    payload = {
        "schema": "opencode-alternative-before-optional-terminal-v1",
        "task_id": "task-1",
        "primary_request_sha256": primary_request_sha,
        "alternative_source": source,
        "alternative_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "primary_prediction_sha256": hashlib.sha256(
            json.dumps(primary, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "alternative_prediction_sha256": hashlib.sha256(
            json.dumps(alternative, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "query_labels_used": False,
        "optional_deadline_unix": __import__("time").time() + 10,
        "rows": [row],
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    request_sha = hashlib.sha256(raw).hexdigest()
    (task_dir / f"{request_sha}.request.json").write_bytes(raw)
    metadata = {"checkpoint_sequence": 0}

    def fake_publish_progress(**kwargs):
        kwargs["metadata"]["checkpoint_sequence"] += 1
        kwargs["metadata"]["last_checkpoint_submission_sha256"] = "b" * 64
        return {"remaining_empty_slots": 0}

    monkeypatch.setattr(runner, "publish_progress", fake_publish_progress)
    records, published = runner.drain_primary_commit_requests(
        queue_root=queue, records=[], nvarc_submission={},
        challenges={"task-1": {"test": [{"input": [[1]]}]}}, slot_report={},
        output_path=tmp_path / "submission.json", records_path=tmp_path / "records.json",
        metadata=metadata, require_clean_protocol=True,
    )
    assert published == 1
    assert records == [row]
    receipt = json.loads((task_dir / f"{request_sha}.published.json").read_text())
    assert receipt["schema"] == "opencode-alternative-before-optional-publication-v1"
    assert receipt["submission_sha256"] == "b" * 64
