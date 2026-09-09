from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from opencode_early_snapshot_queue import (
    SnapshotQueueCollision,
    SnapshotQueueError,
    create_task_sink,
    iter_complete_requests,
    read_complete_request,
    sanitize_task,
)


TASK_ID = "aaaaaaaa"
CHALLENGE_SHA = "1" * 64
PROVENANCE_SHA = "2" * 64


def task() -> dict:
    return {
        "train": [
            {"input": [[0, 1]], "output": [[1, 0]]},
            {"input": [[2]], "output": [[2]]},
        ],
        "test": [{"input": [[3, 4]]}, {"input": [[5]]}],
    }


def source(text: str = "def transform(grid):\n    return grid\n") -> bytes:
    return text.encode("utf-8")


def event(source_bytes: bytes, *, ordinal: int = 3, observed: float = 100.0) -> dict:
    return {
        "snapshot_index": ordinal,
        "stage": "solver",
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_bytes": len(source_bytes),
        "observed_unix": observed,
        "elapsed_stage_seconds": observed - 90.0,
        "lifecycle_evidence": "in_process_stage_callback",
        "stage_returned_at_observation": False,
        "test_inputs_executed_in_callback": False,
        "source_path": "/agent/scratch_aaaaaaaa/solver.py",
    }


def make_sink(tmp_path: Path, *, scratch: Path | None = None, value: dict | None = None):
    return create_task_sink(
        queue_root=tmp_path / "8T" / "early-queue",
        scratch_root=scratch or tmp_path / "agent-scratch",
        task_id=TASK_ID,
        task=task() if value is None else value,
        challenge_path="/lambda/bundle/challenges.json",
        challenge_sha256=CHALLENGE_SHA,
        provenance_path="/lambda/bundle/PLAN.json",
        provenance_sha256=PROVENANCE_SHA,
        provenance={"run_id": "run-1", "stage": "solver", "variant": "rlm"},
        run_id="run-1",
    )


def test_sanitized_fixture_preserves_training_labels_and_test_inputs_only(tmp_path):
    sink = make_sink(tmp_path)
    data = source()
    result = sink(data, event(data))

    root = tmp_path / "8T" / "early-queue"
    fixture = json.loads((root / result["task_path"]).read_text())
    assert fixture == task()
    assert fixture["train"][0]["output"] == [[1, 0]]
    assert fixture["test"] == [{"input": [[3, 4]]}, {"input": [[5]]}]
    assert result["query_execution_performed"] is False
    assert result["scoring_performed"] is False
    assert result["worker_invoked"] is False

    request = json.loads((root / result["request_path"]).read_text())
    assert request["source_sha256"] == hashlib.sha256(data).hexdigest()
    assert request["source_path"].endswith(".solver.py")
    assert request["task_sha256"] == hashlib.sha256(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert request["challenge_path"] == "/lambda/bundle/challenges.json"
    assert request["provenance_path"] == "/lambda/bundle/PLAN.json"
    assert request["original_stage_event"] == event(data)
    assert "training_metrics" not in request
    assert "gold" not in json.dumps(request).lower()


def test_test_output_is_rejected_before_queue_creation(tmp_path):
    bad = task()
    bad["test"][0]["output"] = [[9]]
    queue_root = tmp_path / "8T" / "early-queue"
    with pytest.raises(SnapshotQueueError, match="test pair"):
        make_sink(tmp_path, value=bad)
    assert not queue_root.exists()


@pytest.mark.parametrize("field", ["solution", "gold", "query_outputs"])
def test_top_level_or_test_label_fields_are_rejected_not_stripped(tmp_path, field):
    bad = task()
    if field == "query_outputs":
        bad[field] = [[[9]]]
    else:
        bad["test"][0][field] = [[9]]
    with pytest.raises(SnapshotQueueError):
        make_sink(tmp_path, value=bad)
    assert not (tmp_path / "8T" / "early-queue").exists()


def test_queue_must_be_outside_agent_scratch(tmp_path):
    scratch = tmp_path / "agent-scratch"
    with pytest.raises(SnapshotQueueError, match="outside agent scratch"):
        create_task_sink(
            queue_root=scratch / "early-queue",
            scratch_root=scratch,
            task_id=TASK_ID,
            task=task(),
            challenge_path="/lambda/bundle/challenges.json",
            challenge_sha256=CHALLENGE_SHA,
            provenance_path="/lambda/bundle/PLAN.json",
            provenance_sha256=PROVENANCE_SHA,
            run_id="run-1",
        )
    # The helper's queue is a sibling, so this control case is valid.
    sink = make_sink(tmp_path, scratch=tmp_path / "different-scratch")
    assert callable(sink)


def test_internal_symlinked_task_parent_is_rejected(tmp_path):
    queue = tmp_path / "queue"
    (queue / "tasks").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (queue / "tasks" / TASK_ID).symlink_to(outside, target_is_directory=True)
    with pytest.raises(SnapshotQueueCollision, match="symlink"):
        create_task_sink(
            queue_root=queue,
            scratch_root=tmp_path / "agent-scratch",
            task_id=TASK_ID,
            task=task(),
            challenge_path="/lambda/bundle/challenges.json",
            challenge_sha256=CHALLENGE_SHA,
            provenance_path="/lambda/bundle/PLAN.json",
            provenance_sha256=PROVENANCE_SHA,
            run_id="run-1",
        )


def test_event_hash_mismatch_and_raw_metrics_fail_closed(tmp_path):
    sink = make_sink(tmp_path)
    data = source()
    bad_hash = event(data)
    bad_hash["source_sha256"] = "0" * 64
    with pytest.raises(SnapshotQueueError, match="source_sha256"):
        sink(data, bad_hash)

    bad_metrics = event(data)
    bad_metrics["training_metrics"] = {"exact_pairs": 1}
    with pytest.raises(SnapshotQueueError, match="forbidden"):
        sink(data, bad_metrics)


def test_same_source_deduplicates_and_preserves_earliest_event(tmp_path):
    data = source()
    sink = make_sink(tmp_path)
    first = sink(data, event(data, ordinal=2, observed=20.0))
    second = sink(data, event(data, ordinal=99, observed=900.0))
    assert first["status"] == "queued"
    assert second["status"] == "deduplicated"
    assert second["first_snapshot_ordinal"] == 0
    assert second["first_observed_unix"] == 20.0

    root = tmp_path / "8T" / "early-queue"
    requests = list((root / "requests" / TASK_ID).glob("*.request.json"))
    markers = list((root / "requests" / TASK_ID).glob("*.COMPLETE.json"))
    assert len(requests) == 1
    assert len(markers) == 1
    request = json.loads(requests[0].read_text())
    assert request["snapshot_ordinal"] == 0
    assert request["original_stage_event"]["snapshot_index"] == 2
    assert request["observed_unix"] == 20.0


def test_new_process_is_restart_safe_and_deduplicates_existing_request(tmp_path):
    data = source()
    first_sink = make_sink(tmp_path)
    first = first_sink(data, event(data, ordinal=1, observed=10.0))
    second_sink = make_sink(tmp_path)
    second = second_sink(data, event(data, ordinal=4, observed=40.0))
    assert second["status"] == "deduplicated"
    assert second["request_id"] == first["request_id"]
    assert second["first_snapshot_ordinal"] == 0


def test_task_global_ordinal_survives_stage_resets_and_process_restart(tmp_path):
    first_source = source()
    second_source = source("def transform(grid):\n    return [[9 for _ in row] for row in grid]\n")
    third_source = source("def transform(grid):\n    return [[8 for _ in row] for row in grid]\n")
    sink = make_sink(tmp_path)
    first = sink(first_source, event(first_source, ordinal=17, observed=10.0))
    second = sink(second_source, event(second_source, ordinal=0, observed=20.0))
    restarted = make_sink(tmp_path)
    third = restarted(third_source, event(third_source, ordinal=0, observed=30.0))

    assert [first["first_snapshot_ordinal"], second["first_snapshot_ordinal"],
            third["first_snapshot_ordinal"]] == [0, 1, 2]
    root = tmp_path / "8T" / "early-queue"
    requests = sorted((root / "requests" / TASK_ID).glob("*.request.json"))
    assert [json.loads(path.read_text())["original_stage_event"]["snapshot_index"]
            for path in requests] == [17, 0, 0]


def test_interrupted_marker_publish_can_retry_without_partial_final_files(tmp_path, monkeypatch):
    data = source()
    sink = make_sink(tmp_path)
    import opencode_early_snapshot_queue as queue

    original_link = queue.os.link
    link_count = 0

    def link_once(source_path, destination):
        nonlocal link_count
        link_count += 1
        if link_count == 3:
            raise OSError("simulated interrupted link")
        return original_link(source_path, destination)

    monkeypatch.setattr(queue.os, "link", link_once)
    with pytest.raises(OSError, match="interrupted"):
        sink(data, event(data))
    root = tmp_path / "8T" / "early-queue"
    assert not list(root.rglob("*.COMPLETE.json"))
    assert not list(root.rglob(".*.tmp"))

    retry = sink(data, event(data, ordinal=8, observed=800.0))
    assert retry["status"] == "queued"
    assert retry["first_snapshot_ordinal"] == 0


def test_tampered_source_or_request_is_not_accepted_as_dedup(tmp_path):
    data = source()
    sink = make_sink(tmp_path)
    result = sink(data, event(data))
    root = tmp_path / "8T" / "early-queue"
    (root / result["source_path"]).write_bytes(b"tampered")
    with pytest.raises(SnapshotQueueCollision, match="hash mismatch"):
        sink(data, event(data))


def test_worker_adapter_binds_marker_to_queue_run_schema(tmp_path):
    data = source()
    sink = make_sink(tmp_path)
    result = sink(data, event(data))
    root = tmp_path / "8T" / "early-queue"
    schema_path = root / "QUEUE_SCHEMA.json"
    schema = json.loads(schema_path.read_text())
    schema["run_id"] = "different-run"
    schema_path.write_text(json.dumps(schema, sort_keys=True, separators=(",", ":")))
    with pytest.raises(SnapshotQueueError, match="queue schema/run binding"):
        read_complete_request(root, result["marker_path"])


def test_missing_fixture_and_recomputed_request_identity_fail_closed(tmp_path):
    data = source()
    sink = make_sink(tmp_path)
    result = sink(data, event(data))
    root = tmp_path / "8T" / "early-queue"
    (root / result["task_path"]).unlink()
    with pytest.raises(SnapshotQueueCollision, match="task fixture is missing"):
        sink(data, event(data))

    # Rebuild a fresh queue and alter both immutable request/marker documents
    # together: content hashes alone must not allow a forged request ID.
    tmp_path2 = tmp_path / "second"
    sink2 = make_sink(tmp_path2)
    result2 = sink2(data, event(data))
    root2 = tmp_path2 / "8T" / "early-queue"
    request_path = root2 / result2["request_path"]
    marker_path = root2 / result2["marker_path"]
    request = json.loads(request_path.read_text())
    marker = json.loads(marker_path.read_text())
    request["request_id"] = "f" * 64
    request_bytes = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    request_path.write_bytes(request_bytes)
    marker["request_id"] = request["request_id"]
    marker["request_sha256"] = hashlib.sha256(request_bytes).hexdigest()
    marker_path.write_text(json.dumps(marker, sort_keys=True, separators=(",", ":")))
    with pytest.raises(SnapshotQueueCollision, match="request ID"):
        sink2(data, event(data))


def test_worker_adapter_consumes_producer_marker_and_hash_bound_artifacts(tmp_path):
    data = source()
    sink = make_sink(tmp_path)
    result = sink(data, event(data, ordinal=6, observed=60.0))
    root = tmp_path / "8T" / "early-queue"

    item = read_complete_request(root, result["marker_path"])
    assert item["source_bytes"] == data
    assert item["task"] == task()
    assert item["marker"]["request_path"] == result["request_path"]
    assert item["request"]["source_sha256"] == result["source_sha256"]
    assert list(iter_complete_requests(root))[0]["paths"] == item["paths"]


def test_sanitize_task_requires_exact_shape():
    with pytest.raises(SnapshotQueueError, match="exactly train and test"):
        sanitize_task({"train": [], "test": [], "solutions": []})
    with pytest.raises(SnapshotQueueError, match="exactly input and output"):
        sanitize_task({"train": [{"input": [[0]]}], "test": []})
