from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import capture_recovered_coder_candidates_20260909 as recovery
from opencode_early_snapshot_queue import create_task_sink, iter_complete_requests


FROZEN_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_pseudocode_recovery_coders_random15_20260909/bundle"
)


def _task() -> dict:
    return {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }


def _source() -> bytes:
    return b"def transform(grid):\n    return grid\n"


def _event(source: bytes) -> dict:
    return {
        "snapshot_index": 0,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_bytes": len(source),
        "observed_unix": 100.0,
        "lifecycle_evidence": "read_only_remote_source_scan",
        "stage_returned_at_observation": None,
    }


def test_durable_queue_replay_contract_uses_nested_request_path(tmp_path):
    source = _source()
    queue = tmp_path / "queue"
    sink = create_task_sink(
        queue_root=queue,
        scratch_root=tmp_path / "scratch",
        task_id="aaaaaaaa",
        task=_task(),
        challenge_path="/frozen/challenges.json",
        challenge_sha256="1" * 64,
        provenance_path="/frozen/PLAN.json",
        provenance_sha256="2" * 64,
        provenance={"producer": "test", "stage": "coder27"},
        run_id="test-recovery",
    )
    sink(source, _event(source))

    saved = next(iter_complete_requests(queue))
    assert "request_path" not in saved
    request_rel = saved["paths"]["request"]
    assert (queue / request_rel).is_file()

    # This is the path shape consumed by the recovery runner.  It must remain
    # queue-relative and point at the immutable request, rather than a caller
    # supplied path or a guessed filename.
    assert request_rel.startswith("requests/aaaaaaaa/")


def test_invalid_execution_id_is_rejected_before_inputs_are_read():
    with pytest.raises(ValueError, match="invalid execution id"):
        recovery.run_once("coder27", "../outside")
    with pytest.raises(ValueError, match="invalid execution id"):
        recovery.run_once("coder27", "bad!")


@pytest.mark.skipif(not FROZEN_BUNDLE.is_dir(), reason="frozen recovery bundle is unavailable")
def test_run_once_replays_durable_queue_and_freezes_checkpoints(tmp_path, monkeypatch):
    """Exercise the real runner admission/queue path without SSH or a worker."""
    bundle = tmp_path / "bundle"
    shutil.copytree(FROZEN_BUNDLE, bundle)
    archive = tmp_path / "archive"
    stage_root = archive / "coder27"
    stage_root.mkdir(parents=True)
    (stage_root / "STATUS.json").write_text(
        json.dumps({"clocks": {"container_start_invoked_unix": 1.0}})
    )
    output = tmp_path / "output"
    monkeypatch.setattr(recovery, "BUNDLE", bundle)
    monkeypatch.setattr(recovery, "ARCHIVE", archive)
    monkeypatch.setattr(recovery, "OUTPUT", output)

    panel = json.loads((bundle / "original_challenges.json").read_text())
    eligible = json.loads((bundle / "challenges.json").read_text())
    task_id = next(iter(eligible))
    queue = output / "coder27" / "source_queue"
    source = _source()
    sink = create_task_sink(
        queue_root=queue,
        task_id=task_id,
        task=panel[task_id],
        challenge_path=bundle / "original_challenges.json",
        challenge_sha256=recovery.ORIGINAL_SHA,
        provenance_path=bundle / "PLAN.json",
        provenance_sha256=recovery.sha((bundle / "PLAN.json").read_bytes()),
        provenance={"producer": "test", "stage": "coder27"},
        run_id=recovery.RUN_ID + "-coder27-sidecar",
    )
    sink(source, _event(source))

    seen_requests: list[Path] = []
    publish_calls: list[Path] = []

    def fake_scan(*_args, **_kwargs):
        return {"ok": True, "candidates": []}

    def fake_worker(request_path, worker_root, config):
        seen_requests.append(Path(request_path))
        assert Path(request_path).is_file()
        assert Path(worker_root).name == "worker"
        return {
            "status": "published",
            "candidate_published": True,
            "candidate_id": "candidate-test",
            "failure_kind": None,
            "error": None,
        }

    def fake_publish(*, worker_root, output_root, **_kwargs):
        publish_calls.append(Path(output_root))
        return {
            "snapshot_id": f"snapshot-{len(publish_calls)}",
            "startup_inclusive_seconds": 1.0,
        }

    monkeypatch.setattr(recovery, "scan", fake_scan)
    monkeypatch.setattr(recovery, "run_queued_request", fake_worker)
    monkeypatch.setattr(recovery, "publish_submission", fake_publish)

    result = recovery.run_once("coder27", "fixture-replay")
    execution_root = output / "coder27" / "executions" / "fixture-replay"
    assert result["status"] == "complete"
    assert result["execution_valid"] is True
    assert len(result["worker_results"]) == 1
    assert len(result["published_checkpoints"]) == 1
    assert seen_requests == [next(queue.glob("requests/*/*.request.json"))]
    assert (execution_root / "EXECUTION.json").is_file()
    assert len(publish_calls) == 2  # per-candidate checkpoint plus final snapshot

    # Same binding is an intentional replay and remains accepted, but a changed
    # worker implementation/configuration must collide with the immutable bind.
    second = recovery.run_once("coder27", "fixture-replay")
    assert second["status"] == "complete"

    @dataclass(frozen=True)
    class ChangedConfig:
        timeout_seconds: float = 999.0

    monkeypatch.setattr(recovery, "WorkerConfig", ChangedConfig)
    with pytest.raises(Exception, match="immutable publication collision"):
        recovery.run_once("coder27", "fixture-replay")
